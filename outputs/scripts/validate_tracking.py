#!/usr/bin/env python3
"""Acceptance measurement for detection, identity, team and position accuracy on SoccerTrack v2 (CC BY 4.0).

Data (not stored in the repository): videos/118575.mp4 and annotations/boxes.parquet from
https://huggingface.co/datasets/trackbench/soccertrack_v2, mirroring https://github.com/AtomScott/SoccerTrack-v2.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from touchline import ball as ball_tools
from touchline import identity, motmetrics, pace, roles as role_tools
from touchline.calibration import Calibration
from touchline.schema import match_from_records


def load_truth(boxes: Path, sequence: str, start: int, count: int) -> list[dict]:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(boxes, filters=[("sequence", "=", sequence)])
    table = table.filter((pc.field("frame") >= start) & (pc.field("frame") < start + count))
    frames: list[dict] = [{} for _ in range(count)]
    for row in table.to_pylist():
        frames[row["frame"] - start][row["track_id"]] = [row["x"], row["y"], row["x"] + row["w"], row["y"] + row["h"]]
    return frames


def read_records(path: Path) -> tuple[dict, list[dict]]:
    with path.open(encoding="utf-8") as handle:
        metadata = json.loads(handle.readline())["analysis"]
        return metadata, [json.loads(line) for line in handle]


def predictions(records: list[dict]) -> list[dict]:
    return [{o["id"]: o["boxXYXY"] for o in r["observations"] if o["class"] == "person"} for r in records]


def reference_teams(truth: list[dict], reference: Path, calibration: Calibration) -> dict:
    """Carry the 20 hand-labelled reference frames' home/away onto the parquet track ids.

    The bundled calibration sits about 2 m off the labelled positions, so matching first estimates
    that offset (for matching only; position error is reported uncorrected).
    """
    import lap

    sample = json.loads(reference.read_text(encoding="utf-8"))
    offset = np.zeros(2)
    votes: Counter = Counter()
    for attempt in range(3):
        offsets, votes = [], Counter()
        for key, points in sample["groundTruthFrames"].items():
            if int(key) >= len(truth):
                continue
            ids = list(truth[int(key)])
            projected = [np.asarray(calibration.project((b[0] + b[2]) / 2, b[3])) for b in truth[int(key)].values()]
            cost = np.asarray([[np.linalg.norm(q - offset - p["position"]) for q in projected] for p in points])
            _, assigned, _ = lap.lapjv(cost, extend_cost=True, cost_limit=6.0 if attempt == 0 else 3.0)
            for i, j in enumerate(assigned):
                if j >= 0:
                    offsets.append(projected[j] - points[i]["position"])
                    votes[ids[j], points[i]["team"]] += 1
        offset = np.median(offsets, axis=0)
    teams = {}
    for track_id in {t for t, _ in votes}:
        best = max(("home", "away"), key=lambda team: votes[track_id, team])
        if votes[track_id, best] >= 0.8 * (votes[track_id, "home"] + votes[track_id, "away"]):
            teams[track_id] = best
    return teams


def team_accuracy(truth: list[dict], records: list[dict], teams: dict) -> dict:
    votes: Counter = Counter()
    total = 0
    for t, record in zip(truth, records):
        predicted = {o["id"]: o for o in record["observations"] if o["class"] == "person"}
        for truth_id, predicted_id, _ in motmetrics.match_frame(t, {k: v["boxXYXY"] for k, v in predicted.items()}):
            if truth_id in teams:
                total += 1
                votes[teams[truth_id], predicted[predicted_id].get("teamCluster") or "unknown"] += 1
    best = max(votes[("home", "team-a")] + votes[("away", "team-b")], votes[("home", "team-b")] + votes[("away", "team-a")])
    unknown = votes[("home", "unknown")] + votes[("away", "unknown")]
    return {"matchedDetections": total, "accuracy": best / max(1, total), "unknownShare": unknown / max(1, total)}


def position_error(truth: list[dict], records: list[dict], reference: Path, calibration: Calibration) -> dict:
    """Absolute error against labelled metres (20 frames) and pixel-only error against every labelled box."""
    sample = json.loads(reference.read_text(encoding="utf-8"))
    absolute = []
    for index, points in sample["groundTruthFrames"].items():
        record = records[int(index)] if int(index) < len(records) else None
        if not record:
            continue
        predicted = [o["projection"]["pitchPointMetres"] for o in record["observations"]
                     if o["class"] == "person" and (o.get("projection") or {}).get("status") in ("projected", "outside-pitch")]
        if not predicted:
            continue
        cost = np.asarray([[np.hypot(p["position"][0] - q["x"], p["position"][1] - q["y"]) for q in predicted] for p in points])
        import lap

        _, assigned, _ = lap.lapjv(cost, extend_cost=True, cost_limit=5.0)
        absolute += [cost[i, j] for i, j in enumerate(assigned) if j >= 0]
    relative = []
    for t, record in zip(truth, records):
        predicted = {o["id"]: o for o in record["observations"] if o["class"] == "person"}
        for truth_id, predicted_id, _ in motmetrics.match_frame(t, {k: v["boxXYXY"] for k, v in predicted.items()}):
            x1, y1, x2, y2 = t[truth_id]
            reference_point = calibration.project((x1 + x2) / 2, y2)
            point = (predicted[predicted_id].get("projection") or {}).get("pitchPointMetres")
            if reference_point and point:
                relative.append(np.hypot(reference_point[0] - point["x"], reference_point[1] - point["y"]))
    summary = lambda v: {"n": len(v), "medianM": float(np.median(v)) if v else None, "p90M": float(np.percentile(v, 90)) if v else None}
    return {"againstLabelledMetres": summary(absolute), "boxFootVsLabelledBox": summary(relative)}


def pace_comparison(truth: list[dict], records: list[dict], metadata: dict, calibration: Calibration) -> dict:
    """Running metrics from the pipeline against the same metrics from the labelled boxes, same calibration."""
    fps = metadata["source"]["fps"]
    labelled = []
    for index, boxes in enumerate(truth):
        observations = []
        for track_id, (x1, y1, x2, y2) in boxes.items():
            point = calibration.project((x1 + x2) / 2, y2)
            if point:
                observations.append({"id": str(track_id), "class": "person", "boxXYXY": [x1, y1, x2, y2], "teamCluster": "team-a",
                                     "projection": {"status": "projected", "pitchPointMetres": {"x": point[0], "y": point[1]}, "sigmaMetres": 0.5}})
        labelled.append({"frameIndex": index, "timeSeconds": index / fps, "shotType": "panorama", "observations": observations})
    result = {}
    for name, frames in (("labelledBoxes", labelled), ("pipeline", records)):
        players = pace.analyse(match_from_records(metadata, frames))["players"]
        minutes = sum(p["overall"]["minutes"] for p in players)
        distance = sum(p["overall"]["distanceM"] for p in players)
        result[name] = {"tracks": len(players), "playerMinutes": round(minutes, 2), "distanceM": round(distance, 1),
                        "metresPerPlayerMinute": round(distance / max(minutes, 1e-9), 1),
                        "topSpeedKmh": max((p["overall"]["topSpeedKmh"] for p in players), default=None),
                        "sprints": sum(p["overall"]["sprints"] for p in players)}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="folder holding videos/118575.mp4 and annotations/boxes.parquet")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=750)
    parser.add_argument("--reuse", action="store_true", help="reuse an existing analysis in --work")
    parser.add_argument("--sequence", default="118575",
                        help="match id; only 118575 has a calibration, so others report detection and identity only")
    parser.add_argument("extra", nargs="*", help="extra analyzer arguments after --")
    args = parser.parse_args()
    reference = ROOT / "data" / "video-demo" / "reference-sample.json"
    calibrated = args.sequence == "118575"
    analysis = args.work / "analysis.ndjson"
    if not (args.reuse and analysis.is_file()):
        command = [sys.executable, str(SCRIPTS / "analyze_live.py"), str(args.data / "videos" / f"{args.sequence}.mp4"), "--output", str(args.work),
                   "--start-frame", str(args.start), "--max-frames", str(args.frames),
                   *(["--calibration", str(reference)] if calibrated else []), *args.extra]
        subprocess.run(command, check=True)
    metadata, records = read_records(analysis)
    calibration = Calibration.from_file(reference) if calibrated else None
    truth = load_truth(args.data / "annotations" / "boxes.parquet", args.sequence, args.start, len(records))

    result = {"dataset": f"SoccerTrack v2 match {args.sequence} panorama (CC BY 4.0)", "frames": [args.start, args.start + len(records) - 1],
              "analyzerFps": metadata["processing"].get("decodeAndInferenceFramesPerSecond")}
    result["before"] = motmetrics.evaluate(truth, predictions(records))
    id_map, links = identity.relink(records, metadata.get("tracks"), metadata["source"]["fps"])
    identity.apply_id_map(records, id_map)
    result["afterRelinking"] = motmetrics.evaluate(truth, predictions(records))
    result["links"] = len(links)
    result["ball"] = ball_tools.smooth_and_fill(records, metadata["source"]["fps"])
    classified = role_tools.classify(records, metadata.get("tracks"), metadata["source"]["fps"])
    role_tools.apply_roles(records, classified)
    result["roles"] = dict(Counter(v["role"] for v in classified.values()))
    if calibrated:
        if args.start == 0:
            teams = reference_teams(truth, reference, calibration)
            result["team"] = {**team_accuracy(truth, records, teams), "labelledPlayers": len(teams)}
            result["position"] = position_error(truth, records, reference, calibration)
        result["pace"] = pace_comparison(truth, records, metadata, calibration)
    (args.work / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
