#!/usr/bin/env python3
"""Run 3-segment baseline (kickoff, mid-play/GSR-aligned, high-action) and speed sweep.

Writes outputs to gitignored `outputs/data/runs/` and saves a compact reproducible
summary JSON to `outputs/data/video-demo/speed-and-segment-benchmark.json`.
"""

from __future__ import annotations

import json
import sys
import time
from argparse import Namespace
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[0]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import analyze_video
from metrics_eval import (
    evaluate_tracking_sequences,
    load_analysis_predictions,
    load_reference_gsr_ground_truth,
)


def make_args(
    video: Path,
    model: Path,
    output: Path,
    calibration: Path,
    *,
    start_frame: int = 0,
    max_frames: int = 50,
    chunk_frames: int = 25,
    image_size: int = 640,
    crop_pitch_roi: bool = False,
    tile_cols: int = 1,
    detect_fps: float | None = None,
    hwaccel: str = "cpu",
    four_way_teams: bool = True,
    reid: bool = True,
    ball_kalman: bool = True,
    no_annotated_video: bool = True,
    overlay_style: str = "broadcast",
    device: str = "GPU",
) -> Namespace:
    return Namespace(
        video=str(video),
        config=str(ROOT / "touchline.config.json"),
        model=str(model),
        tracker="bytetrack.yaml",
        calibration=str(calibration),
        allow_calibration_reuse=True,
        shot_calibrations=None,
        output=str(output),
        device=device,
        confidence=0.25,
        image_size=image_size,
        start_frame=start_frame,
        max_frames=max_frames,
        chunk_frames=chunk_frames,
        resume=False,
        crop_pitch_roi=crop_pitch_roi,
        roi=None,
        tile_rows=1,
        tile_cols=tile_cols,
        detect_fps=detect_fps,
        hwaccel=hwaccel,
        camera_mode="fixed",
        reanchor_interval=30,
        shot_classifier=False,
        ball_kalman=ball_kalman,
        four_way_teams=four_way_teams,
        reid=reid,
        jersey_ocr=False,
        lineup=None,
        overlay_style=overlay_style,
        no_annotated_video=no_annotated_video,
        format="ndjson",
        json_frame_limit=3000,
    )


def main() -> None:
    full_video = Path(r"C:\Users\aksha\Downloads\118575_panorama_1st_half.mp4")
    short_clip = ROOT / "data" / "video-demo" / "118575.f0-19.mp4"
    ref_sample = ROOT / "data" / "video-demo" / "reference-sample.json"
    runs_root = ROOT / "data" / "runs" / "benchmark-118575"
    runs_root.mkdir(parents=True, exist_ok=True)

    m_s_int8 = ROOT / ".cache-models" / "yolo11s-int8-ov"
    m_n_int8 = ROOT / ".cache-models" / "yolo11n-int8-ov"
    m_s_fp16 = ROOT / ".cache-models" / "yolo11s-fp16-ov"

    # 1. Three-segment baseline on full 45-min video (kickoff, mid-play GSR-aligned @6000, high-action @35000)
    segments = [
        {"name": "kickoff", "startFrame": 0, "maxFrames": 50},
        {"name": "midplay_gsr_aligned", "startFrame": 6000, "maxFrames": 50},
        {"name": "high_action", "startFrame": 35000, "maxFrames": 50},
    ]
    segment_results = []
    gt_20 = load_reference_gsr_ground_truth(ref_sample, half_frame_offset=0)

    if full_video.is_file():
        for seg in segments:
            out_dir = runs_root / f"seg_{seg['name']}"
            # Render broadcast annotated MP4 for the GSR-aligned mid-play segment so it is inspectable
            render_video = seg["name"] == "midplay_gsr_aligned"
            args = make_args(
                full_video,
                m_s_int8,
                out_dir,
                ref_sample,
                start_frame=seg["startFrame"],
                max_frames=seg["maxFrames"],
                chunk_frames=25,
                crop_pitch_roi=True,
                tile_cols=3,
                detect_fps=None,
                hwaccel="auto",
                no_annotated_video=not render_video,
            )
            meta = analyze_video.run(args)
            manifest = json.loads((out_dir / "run-manifest.json").read_text(encoding="utf-8"))
            entry = {
                "segment": seg["name"],
                "startFrame": seg["startFrame"],
                "framesProcessed": meta["frameCountProcessed"],
                "deviceResolved": meta["processing"]["deviceResolved"],
                "decodeBackend": meta["processing"]["decodeBackend"],
                "pitchRoi": meta["processing"]["pitchRoi"],
                "secondsPerFrame": manifest["timing"]["secondsPerFrame"],
                "fps": manifest["timing"]["decodeAndInferenceFramesPerSecond"],
                "projectedFullHalfHours": round((71850 * manifest["timing"]["secondsPerFrame"]) / 3600.0, 2)
                if manifest["timing"]["secondsPerFrame"] else None,
                "chunksWritten": len(list((out_dir / "chunks").glob("*.ndjson"))),
            }
            if seg["name"] == "midplay_gsr_aligned":
                _, preds = load_analysis_predictions(out_dir / "analysis.ndjson", frame_offset=0)
                eval_20 = {f: preds[f] for f in range(20) if f in preds}
                entry["gsrEvaluation20Frames"] = evaluate_tracking_sequences(gt_20, eval_20)
            segment_results.append(entry)

    # 2. Speed optimization sweep on the GSR-aligned 20-frame excerpt
    sweep_configs = [
        {"label": "yolo11s-fp16-full", "model": m_s_fp16, "crop": False, "tiles": 1, "detect_fps": None, "hwaccel": "cpu"},
        {"label": "yolo11s-int8-full", "model": m_s_int8, "crop": False, "tiles": 1, "detect_fps": None, "hwaccel": "cpu"},
        {"label": "yolo11n-int8-full", "model": m_n_int8, "crop": False, "tiles": 1, "detect_fps": None, "hwaccel": "cpu"},
        {"label": "yolo11s-int8-crop-tile3", "model": m_s_int8, "crop": True, "tiles": 3, "detect_fps": None, "hwaccel": "auto"},
        {"label": "yolo11s-int8-crop-tile3-5fps", "model": m_s_int8, "crop": True, "tiles": 3, "detect_fps": 5.0, "hwaccel": "auto"},
        {"label": "yolo11n-int8-crop-tile3-5fps", "model": m_n_int8, "crop": True, "tiles": 3, "detect_fps": 5.0, "hwaccel": "auto"},
    ]
    sweep_results = []
    for cfg in sweep_configs:
        out_dir = runs_root / f"sweep_{cfg['label']}"
        args = make_args(
            short_clip,
            cfg["model"],
            out_dir,
            ref_sample,
            start_frame=0,
            max_frames=20,
            chunk_frames=0,
            crop_pitch_roi=cfg["crop"],
            tile_cols=cfg["tiles"],
            detect_fps=cfg["detect_fps"],
            hwaccel=cfg["hwaccel"],
            no_annotated_video=True,
        )
        meta = analyze_video.run(args)
        manifest = json.loads((out_dir / "run-manifest.json").read_text(encoding="utf-8"))
        _, preds = load_analysis_predictions(out_dir / "analysis.ndjson", frame_offset=0)
        ev = evaluate_tracking_sequences(gt_20, preds)
        spf = manifest["timing"]["secondsPerFrame"]
        sweep_results.append({
            "label": cfg["label"],
            "model": cfg["model"].name,
            "deviceResolved": meta["processing"]["deviceResolved"],
            "decodeBackend": meta["processing"]["decodeBackend"],
            "pitchRoi": meta["processing"]["pitchRoi"],
            "tileCols": cfg["tiles"],
            "detectFps": cfg["detect_fps"] or 25.0,
            "secondsPerFrame": spf,
            "effectiveFps": manifest["timing"]["decodeAndInferenceFramesPerSecond"],
            "projectedFullHalfHours": round((71850 * spf) / 3600.0, 2) if spf else None,
            "HOTA": round(ev["HOTA"], 4),
            "IDF1": round(ev["IDF1"], 4),
            "MOTA": round(ev["MOTA"], 4),
            "precision": round(ev["precision"], 4) if ev["precision"] is not None else None,
            "recall": round(ev["recall"], 4) if ev["recall"] is not None else None,
            "medianErrorMetres": round(ev["positionErrorMetres"]["median"], 3) if ev["positionErrorMetres"]["median"] is not None else None,
        })

    # 3. Also compute HOTA/IDF1/MOTA on the existing bundled YOLO26s reference analysis for direct comparison
    _, bundled_preds = load_analysis_predictions(ROOT / "data" / "video-demo" / "yolo26s-analysis" / "analysis.json")
    bundled_eval = evaluate_tracking_sequences(gt_20, bundled_preds)

    summary = {
        "schema": "touchline-segment-and-speed-benchmark-1.0",
        "generatedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sourceVideo": str(full_video.name),
        "threeSegmentBaseline": segment_results,
        "speedSweep": sweep_results,
        "bundledYolo26sHotaReference": {
            "model": "yolo26s.pt (imgsz=1600, CPU baseline)",
            "HOTA": round(bundled_eval["HOTA"], 4),
            "DetA": round(bundled_eval["DetA"], 4),
            "AssA": round(bundled_eval["AssA"], 4),
            "IDF1": round(bundled_eval["IDF1"], 4),
            "MOTA": round(bundled_eval["MOTA"], 4),
            "medianErrorMetres": round(bundled_eval["positionErrorMetres"]["median"], 3),
        },
        "alfheimNote": "Alfheim raw ZXY CSV validated separately in gitignored outputs/data/raw/alfheim-research-only/ (non-commercial research only; excluded from public outputs).",
    }
    summary_path = ROOT / "data" / "video-demo" / "speed-and-segment-benchmark.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
