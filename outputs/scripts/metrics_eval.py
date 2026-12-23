#!/usr/bin/env python3
"""Evaluate Touchline tracking outputs with HOTA, IDF1, MOTA, and metre position errors.

Supports:
1. SoccerTrack v2 GSR (bundled reference-sample.json or full-sequence frame dict)
2. Alfheim raw ZXY CSV (non-commercial research only, timestamp-aligned)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import lap
import numpy as np


UNMATCHED_COST = 1_000_000.0


def match_frame_points(
    predictions: list[tuple[str, float, float]],
    ground_truth: list[tuple[str, float, float]],
    threshold_m: float,
) -> list[tuple[int, int, float]]:
    """Minimum-cost one-to-one Euclidean point assignment within `threshold_m`."""
    if not predictions or not ground_truth:
        return []
    distances = np.empty((len(ground_truth), len(predictions)), dtype=np.float64)
    for gi, (_, gx, gy) in enumerate(ground_truth):
        for pi, (_, px, py) in enumerate(predictions):
            distances[gi, pi] = math.hypot(gx - px, gy - py)
    cost = distances.copy()
    cost[distances > threshold_m] = UNMATCHED_COST
    _, row_assign, _ = lap.lapjv(cost, extend_cost=True, cost_limit=UNMATCHED_COST)
    matches: list[tuple[int, int, float]] = []
    for gi, pi in enumerate(row_assign):
        if pi >= 0:
            dist = float(distances[gi, pi])
            if dist <= threshold_m:
                matches.append((gi, int(pi), dist))
    return matches


def _compute_single_threshold_metrics(
    gt_by_frame: dict[int, list[tuple[str, float, float]]],
    pred_by_frame: dict[int, list[tuple[str, float, float]]],
    frame_indices: list[int],
    threshold_m: float,
) -> dict[str, Any]:
    tp = 0
    fp = 0
    fn = 0
    id_switches = 0
    errors: list[float] = []
    cooccurrence: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    gt_total_counts: dict[str, int] = defaultdict(int)
    pred_total_counts: dict[str, int] = defaultdict(int)
    prev_gt_to_pred: dict[str, str] = {}

    for frame_idx in frame_indices:
        gt = gt_by_frame.get(frame_idx, [])
        preds = pred_by_frame.get(frame_idx, [])
        for gid, _, _ in gt:
            gt_total_counts[gid] += 1
        for pid, _, _ in preds:
            pred_total_counts[pid] += 1

        matches = match_frame_points(preds, gt, threshold_m)
        tp += len(matches)
        fp += len(preds) - len(matches)
        fn += len(gt) - len(matches)

        current_map: dict[str, str] = {}
        for gi, pi, dist in matches:
            gid = gt[gi][0]
            pid = preds[pi][0]
            errors.append(dist)
            current_map[gid] = pid
            cooccurrence[gid][pid] += 1
            if gid in prev_gt_to_pred and prev_gt_to_pred[gid] != pid:
                id_switches += 1
        prev_gt_to_pred.update(current_map)

    # DetA = TP / (TP + FP + FN)
    det_denom = tp + fp + fn
    det_a = (tp / det_denom) if det_denom > 0 else 0.0

    # AssA = (1 / TP) * sum_{(g, p) in TP} TPA(g,p) / (TPA(g,p) + FPA(g,p) + FNA(g,p))
    # where TPA(g,p) = cooccurrence[g][p], FNA = gt_total[g] - TPA, FPA = pred_total[p] - TPA
    if tp > 0:
        ass_sum = 0.0
        for gid, pred_counts in cooccurrence.items():
            for pid, tpa in pred_counts.items():
                fna = gt_total_counts[gid] - tpa
                fpa = pred_total_counts[pid] - tpa
                assoc_iou = tpa / (tpa + fna + fpa) if (tpa + fna + fpa) > 0 else 0.0
                ass_sum += tpa * assoc_iou
        ass_a = ass_sum / tp
    else:
        ass_a = 0.0

    hota = math.sqrt(det_a * ass_a)

    # Global Hungarian IDF1
    gt_ids = sorted(cooccurrence.keys())
    pred_ids = sorted({pid for counts in cooccurrence.values() for pid in counts.keys()})
    idtp = 0
    if gt_ids and pred_ids:
        cost = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for gi, gid in enumerate(gt_ids):
            for pi, pid in enumerate(pred_ids):
                cost[gi, pi] = -float(cooccurrence[gid].get(pid, 0))
        _, row_assign, _ = lap.lapjv(cost, extend_cost=True)
        for gi, pi in enumerate(row_assign):
            if pi >= 0:
                idtp += cooccurrence[gt_ids[gi]].get(pred_ids[int(pi)], 0)

    total_gt = tp + fn
    total_pred = tp + fp
    idf1_denom = total_gt + total_pred
    idf1 = (2.0 * idtp / idf1_denom) if idf1_denom > 0 else 0.0
    mota = (1.0 - (fp + fn + id_switches) / total_gt) if total_gt > 0 else 0.0
    precision = (tp / total_pred) if total_pred > 0 else None
    recall = (tp / total_gt) if total_gt > 0 else None

    err_arr = np.asarray(errors, dtype=np.float64)
    return {
        "thresholdMetres": threshold_m,
        "HOTA": hota,
        "DetA": det_a,
        "AssA": ass_a,
        "IDF1": idf1,
        "MOTA": mota,
        "precision": precision,
        "recall": recall,
        "counts": {
            "groundTruth": total_gt,
            "predictions": total_pred,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "IDTP": idtp,
            "idSwitches": id_switches,
        },
        "positionErrorMetres": {
            "count": len(errors),
            "mean": float(err_arr.mean()) if len(err_arr) else None,
            "median": float(np.percentile(err_arr, 50)) if len(err_arr) else None,
            "p90": float(np.percentile(err_arr, 90)) if len(err_arr) else None,
            "p95": float(np.percentile(err_arr, 95)) if len(err_arr) else None,
        },
    }


def evaluate_tracking_sequences(
    gt_by_frame: dict[int, list[tuple[str, float, float]]],
    pred_by_frame: dict[int, list[tuple[str, float, float]]],
    *,
    primary_threshold_m: float = 5.0,
    hota_thresholds_m: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0),
) -> dict[str, Any]:
    """Compute multi-threshold point-HOTA plus primary-threshold IDF1, MOTA, and metre error."""
    frame_indices = sorted(set(gt_by_frame.keys()) & set(pred_by_frame.keys()))
    if not frame_indices:
        raise ValueError("No overlapping frames between ground truth and predictions.")

    primary = _compute_single_threshold_metrics(gt_by_frame, pred_by_frame, frame_indices, primary_threshold_m)
    alpha_runs = [
        _compute_single_threshold_metrics(gt_by_frame, pred_by_frame, frame_indices, thr)
        for thr in hota_thresholds_m
    ]
    mean_hota = float(np.mean([r["HOTA"] for r in alpha_runs]))
    mean_deta = float(np.mean([r["DetA"] for r in alpha_runs]))
    mean_assa = float(np.mean([r["AssA"] for r in alpha_runs]))

    return {
        "schema": "touchline-tracking-metrics-1.0",
        "evaluatedFrames": len(frame_indices),
        "primaryThresholdMetres": primary_threshold_m,
        "HOTA": mean_hota,
        "DetA": mean_deta,
        "AssA": mean_assa,
        "IDF1": primary["IDF1"],
        "MOTA": primary["MOTA"],
        "precision": primary["precision"],
        "recall": primary["recall"],
        "counts": primary["counts"],
        "positionErrorMetres": primary["positionErrorMetres"],
        "hotaByThreshold": [
            {
                "thresholdMetres": r["thresholdMetres"],
                "HOTA": r["HOTA"],
                "DetA": r["DetA"],
                "AssA": r["AssA"],
            }
            for r in alpha_runs
        ],
        "note": "Point-based pitch-coordinate HOTA/IDF1/MOTA over Euclidean thresholds in metres; not 2D bounding-box TrackEval.",
    }


def load_analysis_predictions(analysis_path: Path, frame_offset: int = 0) -> tuple[dict[str, Any], dict[int, list[tuple[str, float, float]]]]:
    """Load projected person predictions from either analysis.json or analysis.ndjson."""
    pred_by_frame: dict[int, list[tuple[str, float, float]]] = {}
    if analysis_path.suffix.lower() in {".ndjson", ".jsonl"}:
        with analysis_path.open("r", encoding="utf-8") as handle:
            header = json.loads(handle.readline())
            metadata = header["analysis"]
            for line in handle:
                if not line.strip():
                    continue
                frame = json.loads(line)
                f_idx = int(frame["frameIndex"]) + frame_offset
                pts = []
                for idx, obs in enumerate(frame.get("observations", [])):
                    if obs.get("class") != "person":
                        continue
                    proj = obs.get("projection") or {}
                    pt = proj.get("pitchPointMetres")
                    if proj.get("status") == "projected" and isinstance(pt, dict):
                        pid = str(obs.get("id") or f"untracked-{f_idx}-{idx}")
                        pts.append((pid, float(pt["x"]), float(pt["y"])))
                pred_by_frame[f_idx] = pts
    else:
        doc = json.loads(analysis_path.read_text(encoding="utf-8"))
        metadata = doc
        for frame in doc.get("frames", []):
            f_idx = int(frame["frameIndex"]) + frame_offset
            pts = []
            for idx, obs in enumerate(frame.get("observations", [])):
                if obs.get("class") != "person":
                    continue
                proj = obs.get("projection") or {}
                pt = proj.get("pitchPointMetres")
                if proj.get("status") == "projected" and isinstance(pt, dict):
                    pid = str(obs.get("id") or f"untracked-{f_idx}-{idx}")
                    pts.append((pid, float(pt["x"]), float(pt["y"])))
            pred_by_frame[f_idx] = pts
    return metadata, pred_by_frame


def load_alfheim_zxy_ground_truth(
    zxy_csv_path: Path,
    video_start_local_timestamp: str,
    fps: float,
    frame_indices: list[int],
    tolerance_seconds: float = 0.06,
) -> dict[int, list[tuple[str, float, float]]]:
    """Stream Alfheim raw ZXY CSV and align sensor positions to video frame timestamps.

    Keeps sensor tag IDs anonymous and returns per-frame `(tag_id, x_m, y_m)`.
    """
    start_dt = datetime.fromisoformat(video_start_local_timestamp)
    frame_times = {f: start_dt + timedelta(seconds=f / fps) for f in frame_indices}
    min_dt = min(frame_times.values()) - timedelta(seconds=tolerance_seconds)
    max_dt = max(frame_times.values()) + timedelta(seconds=tolerance_seconds)

    # Keep closest sensor sample per (frame, tag) within tolerance.
    best: dict[int, dict[str, tuple[float, float, float]]] = defaultdict(dict)
    sorted_frames = sorted(frame_indices)
    with zxy_csv_path.open("r", encoding="ascii", newline="") as source:
        for row in csv.reader(source):
            if len(row) < 4:
                continue
            ts = datetime.fromisoformat(row[0])
            if ts < min_dt or ts > max_dt:
                continue
            tag = row[1].strip()
            x, y = float(row[2]), float(row[3])
            if not (0.0 <= x <= 105.0 and 0.0 <= y <= 68.0):
                continue
            approx_frame = int(round((ts - start_dt).total_seconds() * fps))
            for candidate in (approx_frame - 1, approx_frame, approx_frame + 1):
                if candidate not in frame_times:
                    continue
                dt_err = abs((ts - frame_times[candidate]).total_seconds())
                if dt_err <= tolerance_seconds:
                    prev = best[candidate].get(tag)
                    if prev is None or dt_err < prev[0]:
                        best[candidate][tag] = (dt_err, x, y)

    return {
        f: [(tag, vals[1], vals[2]) for tag, vals in sorted(best[f].items())]
        for f in sorted_frames
        if best.get(f)
    }


def load_reference_gsr_ground_truth(reference_sample_path: Path, half_frame_offset: int = 0) -> dict[int, list[tuple[str, float, float]]]:
    """Load the 20-frame SoccerTrack v2 GSR ground truth from reference-sample.json."""
    sample = json.loads(reference_sample_path.read_text(encoding="utf-8"))
    gt_by_frame: dict[int, list[tuple[str, float, float]]] = {}
    for frame_str, players in sample.get("groundTruthFrames", {}).items():
        frame_idx = int(frame_str) + half_frame_offset
        gt_by_frame[frame_idx] = [
            (str(p["id"]), float(p["position"][0]), float(p["position"][1]))
            for p in players
        ]
    return gt_by_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True, help="Touchline analysis.json or analysis.ndjson")
    parser.add_argument("--reference-gsr", type=Path, help="Bundled reference-sample.json GSR ground truth")
    parser.add_argument("--alfheim-zxy", type=Path, help="Restricted Alfheim raw ZXY CSV (research only)")
    parser.add_argument("--video-start-timestamp", help="Naive local CET start timestamp for Alfheim ZXY alignment")
    parser.add_argument("--frame-offset", type=int, default=0, help="Frame index offset to align analysis frames with GT")
    parser.add_argument("--threshold-metres", type=float, default=5.0)
    parser.add_argument("--output", type=Path, help="Write evaluation report JSON")
    args = parser.parse_args()

    metadata, pred_by_frame = load_analysis_predictions(args.analysis.resolve(), frame_offset=args.frame_offset)
    if args.reference_gsr:
        gt_by_frame = load_reference_gsr_ground_truth(args.reference_gsr.resolve(), half_frame_offset=args.frame_offset)
        gt_source = "SoccerTrack v2 GSR reference"
    elif args.alfheim_zxy:
        if not args.video_start_timestamp:
            parser.error("--video-start-timestamp is required with --alfheim-zxy")
        fps = float(metadata["source"]["fps"])
        gt_by_frame = load_alfheim_zxy_ground_truth(
            args.alfheim_zxy.resolve(),
            args.video_start_timestamp,
            fps,
            sorted(pred_by_frame.keys()),
        )
        gt_source = "Alfheim ZXY (non-commercial research only)"
    else:
        parser.error("Provide either --reference-gsr or --alfheim-zxy")

    report = evaluate_tracking_sequences(gt_by_frame, pred_by_frame, primary_threshold_m=args.threshold_metres)
    report["groundTruthSource"] = gt_source
    report["analysisSource"] = str(args.analysis.resolve())
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(
        f"HOTA {report['HOTA']:.3f} (DetA {report['DetA']:.3f}, AssA {report['AssA']:.3f}) | "
        f"IDF1 {report['IDF1']:.3f} | MOTA {report['MOTA']:.3f} | "
        f"Median err {report['positionErrorMetres']['median'] or 0:.2f} m"
    )


if __name__ == "__main__":
    main()
