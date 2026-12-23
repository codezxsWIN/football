#!/usr/bin/env python3
"""Evaluate complete Touchline NDJSON against shipped SoccerTrack v2 GSR.

Ground truth is streamed into a temporary SQLite table, avoiding a full in-memory
copy of SoccerNet-COCO annotation files that can exceed several gigabytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

try:
    import ijson
    import lap
    import numpy as np
except ImportError as error:
    print("Missing evaluation dependencies. Install scripts/requirements-evaluation.txt.", file=sys.stderr)
    raise SystemExit(2) from error


VALIDATION_SCHEMA = "touchline-soccertrack-gsr-validation-1.0"
ANALYSIS_SCHEMA = "touchline-video-analysis-1.0"
REPORT_SCHEMA = "touchline-fullmatch-position-benchmark-1.0"
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
SCORING_ROLES = {"player", "goalkeeper"}
UNMATCHED_COST = 1_000_000.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number; got {value!r}.")
    return float(value)


def read_analysis_header(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as source:
        first_line = source.readline()
    if not first_line:
        raise ValueError("Analysis NDJSON file is empty.")
    record = json.loads(first_line)
    if record.get("recordType") != "metadata" or not isinstance(record.get("analysis"), dict):
        raise ValueError("Analysis NDJSON must start with its metadata record.")
    metadata = record["analysis"]
    if metadata.get("schema") != ANALYSIS_SCHEMA or metadata.get("frameStorage") != "ndjson":
        raise ValueError("Unsupported Touchline analysis NDJSON schema.")
    return metadata


def prepare_ground_truth(database: sqlite3.Connection, gsr_path: Path, first_image_id: int, image_count: int) -> tuple[int, Counter[str], Counter[str]]:
    database.execute("CREATE TABLE ground_truth (frame_index INTEGER NOT NULL, track_id TEXT, role TEXT NOT NULL, x REAL NOT NULL, y REAL NOT NULL)")
    database.execute("CREATE INDEX ground_truth_frame_idx ON ground_truth(frame_index)")
    insert = []
    role_counts: Counter[str] = Counter()
    team_counts: Counter[str] = Counter()
    object_annotation_count = 0
    scored_count = 0
    with gsr_path.open("rb") as source:
        for index, annotation in enumerate(ijson.items(source, "annotations.item")):
            if annotation.get("supercategory") != "object":
                continue
            object_annotation_count += 1
            attributes = annotation.get("attributes")
            if not isinstance(attributes, dict):
                raise ValueError(f"Object annotation {index} has no nested attributes object.")
            role = str(attributes.get("role", "unknown"))
            role_counts[role] += 1
            team_counts[str(attributes.get("team")) if attributes.get("team") is not None else "unknown"] += 1
            if role not in SCORING_ROLES:
                continue

            raw_image_id = annotation.get("image_id")
            try:
                frame_index = int(raw_image_id) - first_image_id
            except (TypeError, ValueError) as error:
                raise ValueError(f"Object annotation {index} has invalid image_id {raw_image_id!r}.") from error
            if frame_index < 0 or frame_index >= image_count:
                raise ValueError(f"Object annotation {index} image_id {raw_image_id!r} is outside the validated frame range.")
            pitch = annotation.get("bbox_pitch")
            if not isinstance(pitch, dict):
                raise ValueError(f"Object annotation {index} has no nested bbox_pitch object.")
            # SoccerTrack GSR pitch positions use a centre origin. The panoramic TCAP
            # calibration and its matching GT-derived fixture use a bottom-left origin.
            x = finite_number(pitch.get("x_bottom_middle"), f"annotation {index} x_bottom_middle") + PITCH_LENGTH_M / 2
            y = finite_number(pitch.get("y_bottom_middle"), f"annotation {index} y_bottom_middle") + PITCH_WIDTH_M / 2
            track_id = annotation.get("track_id")
            insert.append((frame_index, str(track_id) if track_id is not None else None, role, x, y))
            scored_count += 1
            if len(insert) >= 8192:
                database.executemany("INSERT INTO ground_truth VALUES (?, ?, ?, ?, ?)", insert)
                insert.clear()
    if insert:
        database.executemany("INSERT INTO ground_truth VALUES (?, ?, ?, ?, ?)", insert)
    if scored_count == 0:
        raise ValueError("GSR contains no player or goalkeeper observations to score.")
    database.commit()
    return object_annotation_count, scored_count, role_counts, team_counts


def match_frame(predictions: list[tuple[str | None, float, float]], ground_truth: list[tuple[str | None, float, float]], threshold_m: float) -> list[tuple[int, int, float]]:
    if not predictions or not ground_truth:
        return []
    distances = np.empty((len(ground_truth), len(predictions)), dtype=np.float64)
    for ground_index, (_, ground_x, ground_y) in enumerate(ground_truth):
        for prediction_index, (_, predicted_x, predicted_y) in enumerate(predictions):
            distances[ground_index, prediction_index] = math.hypot(ground_x - predicted_x, ground_y - predicted_y)
    cost = distances.copy()
    cost[distances > threshold_m] = UNMATCHED_COST
    _, row_assignment, column_assignment = lap.lapjv(cost, extend_cost=True, cost_limit=UNMATCHED_COST)
    matches = []
    for ground_index, prediction_index in enumerate(row_assignment):
        if prediction_index < 0:
            continue
        distance = float(distances[ground_index, prediction_index])
        if distance <= threshold_m:
            matches.append((ground_index, prediction_index, distance))
    return matches


def evaluate(video_path: Path, analysis_path: Path, gsr_path: Path, validation_path: Path, threshold_m: float = 5.0, require_complete: bool = True) -> dict[str, Any]:
    video_path, analysis_path, gsr_path, validation_path = (path.resolve() for path in (video_path, analysis_path, gsr_path, validation_path))
    for path in (video_path, analysis_path, gsr_path, validation_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input does not exist: {path}")
    if not math.isfinite(threshold_m) or threshold_m <= 0:
        raise ValueError("Position matching threshold must be a finite positive number of metres.")

    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if validation.get("schema") != VALIDATION_SCHEMA:
        raise ValueError("Use a validation report from validate_soccertrack_gsr.py for this exact video/GSR pair.")
    video_hash = sha256_file(video_path)
    gsr_hash = sha256_file(gsr_path)
    if validation.get("source", {}).get("videoSha256") != video_hash or validation.get("source", {}).get("gsrSha256") != gsr_hash:
        raise ValueError("The validation report does not match the supplied source video and GSR content.")

    analysis = read_analysis_header(analysis_path)
    if analysis.get("source", {}).get("sha256") != video_hash:
        raise ValueError("YOLO analysis was created from a different source video.")
    source_frames = analysis.get("source", {}).get("sourceFrameCount")
    processed_frames = analysis.get("frameCountProcessed")
    if source_frames != validation.get("video", {}).get("frameCount"):
        raise ValueError("YOLO source frame count differs from the validated video/GSR frame count.")
    if require_complete and processed_frames != source_frames:
        raise ValueError(f"Full-sequence scoring requires all {source_frames:,} video frames; analysis has {processed_frames:,}.")
    if analysis.get("pitch", {}).get("origin") != "bottom-left":
        raise ValueError("This SoccerTrack evaluator requires bottom-left pitch coordinates; no implicit projection transform is applied.")
    first_image_id = validation.get("gsr", {}).get("firstImageId")
    image_count = validation.get("gsr", {}).get("imageCount")
    if not isinstance(first_image_id, int) or not isinstance(image_count, int):
        raise ValueError("Validation report is missing the GSR frame ID base or image count.")

    started = time.perf_counter()
    matched_errors: list[float] = []
    prediction_count = 0
    reference_count = 0
    outside_count = 0
    rejected_count = 0
    frames_seen = 0
    frame_matches = 0
    previous_frame_index = -1
    with tempfile.TemporaryDirectory(prefix="touchline-gsr-evaluation-") as temp_dir:
        database_path = Path(temp_dir) / "ground-truth.sqlite3"
        database = sqlite3.connect(database_path)
        try:
            database.execute("PRAGMA journal_mode=OFF")
            database.execute("PRAGMA synchronous=OFF")
            object_annotation_count, _, role_counts, team_counts = prepare_ground_truth(database, gsr_path, first_image_id, image_count)
            with analysis_path.open("r", encoding="utf-8") as analysis_file:
                analysis_file.readline()  # metadata header already validated
                for line_number, line in enumerate(analysis_file, start=2):
                    record = json.loads(line)
                    if record.get("frameIndex") != previous_frame_index + 1:
                        raise ValueError(f"Analysis NDJSON frame order is not consecutive at line {line_number}.")
                    frame_index = int(record["frameIndex"])
                    if frame_index >= processed_frames:
                        raise ValueError("Analysis NDJSON contains more frames than its metadata declares.")
                    if not math.isclose(float(record.get("timeSeconds")), frame_index / analysis["source"]["fps"], rel_tol=0, abs_tol=0.5 / analysis["source"]["fps"]):
                        raise ValueError(f"Frame {frame_index} timestamp does not align with the declared source frame clock.")
                    previous_frame_index = frame_index
                    frames_seen += 1
                    truth_rows = database.execute(
                        "SELECT track_id, x, y FROM ground_truth WHERE frame_index = ?", (frame_index,)
                    ).fetchall()
                    reference_count += len(truth_rows)
                    ground_truth = [(row[0], row[1], row[2]) for row in truth_rows]
                    predictions = []
                    for observation in record.get("observations", []):
                        if observation.get("class") != "person":
                            continue
                        projection = observation.get("projection") or {}
                        if projection.get("status") == "outside-pitch":
                            outside_count += 1
                            continue
                        if projection.get("status") != "projected" or not isinstance(projection.get("pitchPointMetres"), dict):
                            rejected_count += 1
                            continue
                        point = projection["pitchPointMetres"]
                        x = finite_number(point.get("x"), f"prediction frame {frame_index} x")
                        y = finite_number(point.get("y"), f"prediction frame {frame_index} y")
                        predictions.append((str(observation.get("id")) if observation.get("id") is not None else None, x, y))
                    prediction_count += len(predictions)
                    matches = match_frame(predictions, ground_truth, threshold_m)
                    frame_matches += len(matches)
                    matched_errors.extend(error for _, _, error in matches)
            if frames_seen != processed_frames:
                raise ValueError(f"Analysis NDJSON contains {frames_seen:,} frames; metadata declares {processed_frames:,}.")
            if require_complete and frames_seen != source_frames:
                raise ValueError(f"Analysis NDJSON ends after {frames_seen:,} frames; source declares {source_frames:,}.")
        finally:
            database.close()

    precision = frame_matches / prediction_count if prediction_count else None
    recall = frame_matches / reference_count if reference_count else None
    errors_array = np.asarray(matched_errors, dtype=np.float64)
    return {
        "schema": REPORT_SCHEMA,
        "scope": "Full-sequence pitch-position comparison of Touchline video-derived YOLO detections against SoccerTrack player/goalkeeper GSR annotations. This report does not claim detector box mAP or official GS-HOTA/TrackEval metrics.",
        "source": {
            "videoSha256": video_hash,
            "gsrSha256": gsr_hash,
            "analysisFile": str(analysis_path),
            "analysisSchema": analysis.get("schema"),
            "model": analysis["processing"].get("model"),
            "weightsSha256": analysis["processing"].get("weightsSha256"),
            "tracker": analysis["processing"].get("tracker"),
            "pitchOrigin": analysis["pitch"].get("origin"),
            "calibrationVersion": analysis.get("calibration", {}).get("version"),
            "shotCalibrationSha256": analysis["processing"].get("shotCalibrationSha256"),
            "datasetLicense": validation.get("datasetLicense"),
        },
        "evaluation": {
            "frames": frames_seen,
            "sourceFrames": source_frames,
            "durationSeconds": frames_seen / float(analysis["source"]["fps"]),
            "thresholdMetres": threshold_m,
            "assignment": "Per-frame minimum-cost one-to-one assignment by Euclidean pitch distance; pairs over the threshold are left unmatched.",
            "groundTruthCoordinateConversion": "Centre-origin GSR metres converted to the calibrated bottom-left 105 x 68 m pitch by adding 52.5 m to x and 34 m to y, as documented for the pinned Touchline panorama reference.",
        },
        "counts": {
            "groundTruthPlayerAndGoalkeeperPositions": reference_count,
            "allGroundTruthObjectAnnotations": object_annotation_count,
            "groundTruthRoles": dict(sorted(role_counts.items())),
            "groundTruthTeams": dict(sorted(team_counts.items())),
            "validProjectedPersonPositions": prediction_count,
            "matchedPositionsWithinThreshold": frame_matches,
            "outsidePitchProjectionsRejected": outside_count,
            "otherUnprojectedOrRejectedPersonDetections": rejected_count,
        },
        "precision": precision,
        "recall": recall,
        "matchedPositionErrorMetres": {
            "count": len(matched_errors),
            "mean": float(errors_array.mean()) if len(errors_array) else None,
            "median": float(np.percentile(errors_array, 50)) if len(errors_array) else None,
            "p90": float(np.percentile(errors_array, 90)) if len(errors_array) else None,
        },
        "officialIdentityMetrics": "Not computed by this point-position assignment report. Use the official SoccerTrack GS-HOTA protocol for persistent identity evaluation.",
        "runtimeSeconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Exact video validated with the labels")
    parser.add_argument("--analysis", type=Path, required=True, help="Full Touchline analysis.ndjson")
    parser.add_argument("--gsr", type=Path, required=True, help="Matching shipped SoccerTrack v2 GSR JSON")
    parser.add_argument("--validation-report", type=Path, required=True, help="Hash-bound report from validate_soccertrack_gsr.py")
    parser.add_argument("--output", type=Path, help="Benchmark report path; defaults to <analysis stem>.fullmatch-benchmark.json")
    parser.add_argument("--threshold-metres", type=float, default=5.0)
    parser.add_argument("--allow-partial-sequence", action="store_true", help="For explicitly partial fixtures only; the report still records frame coverage.")
    args = parser.parse_args()
    report = evaluate(args.video, args.analysis, args.gsr, args.validation_report, args.threshold_metres, not args.allow_partial_sequence)
    output = args.output.resolve() if args.output else args.analysis.resolve().with_name("fullmatch-benchmark.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Scored {report['evaluation']['frames']:,}/{report['evaluation']['sourceFrames']:,} frames · "
        f"{report['counts']['matchedPositionsWithinThreshold']:,}/{report['counts']['validProjectedPersonPositions']:,} valid projections matched · "
        f"position precision {report['precision'] if report['precision'] is not None else float('nan'):.1%} · "
        f"recall {report['recall'] if report['recall'] is not None else float('nan'):.1%} · report {output}"
    )


if __name__ == "__main__":
    main()
