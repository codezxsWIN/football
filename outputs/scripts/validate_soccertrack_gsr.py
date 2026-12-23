#!/usr/bin/env python3
"""Stream-validate a shipped SoccerTrack v2 GSR file against its source video.

SoccerTrack v2 GSR files are multi-gigabyte SoccerNet-COCO JSON objects. This
validator intentionally reads their image and annotation arrays incrementally;
it never materializes the complete JSON document in memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator

try:
    import cv2
    import ijson
except ImportError as error:
    print(
        "Missing evaluation dependencies. Install scripts/requirements-evaluation.txt.",
        file=sys.stderr,
    )
    raise SystemExit(2) from error


DATASET_URL = "https://huggingface.co/datasets/atomscott/soccertrack-v2"
DATASET_LICENSE = "CC BY 4.0"


def iter_array(path: Path, prefix: str) -> Iterator[dict[str, Any]]:
    with path.open("rb") as source:
        yield from ijson.items(source, prefix)


def read_info(path: Path) -> dict[str, Any]:
    with path.open("rb") as source:
        info = next(ijson.items(source, "info"), None)
    if not isinstance(info, dict):
        raise ValueError("GSR file is missing the shipped SoccerNet-COCO `info` object.")
    return info


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def numeric(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)) or not math.isfinite(value):
        raise ValueError(f"GSR {label} must be a finite number; got {value!r}.")
    return float(value)


def validate(video_path: Path, gsr_path: Path) -> dict[str, Any]:
    video_path = video_path.resolve()
    gsr_path = gsr_path.resolve()
    if not video_path.is_file() or not gsr_path.is_file():
        raise FileNotFoundError("Both the source video and GSR JSON must exist locally.")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open source video: {video_path}")
    try:
        video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = float(capture.get(cv2.CAP_PROP_FPS))
        video_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if video_frames <= 0 or not math.isfinite(video_fps) or video_fps <= 0:
        raise ValueError("Source video must expose a finite frame count and frame rate.")

    info = read_info(gsr_path)
    declared_fps = numeric(info.get("frame_rate"), "info.frame_rate")
    if abs(video_fps - declared_fps) > 0.01:
        raise ValueError(f"Video frame rate {video_fps:g} fps does not match GSR {declared_fps:g} fps.")

    image_count = 0
    first_image_id = None
    last_image_id = None
    prior_image_id = None
    for image in iter_array(gsr_path, "images.item"):
        raw_image_id = image.get("image_id")
        if isinstance(raw_image_id, bool) or not isinstance(raw_image_id, (str, int)):
            raise ValueError(f"Image record {image_count} has an invalid image_id: {raw_image_id!r}.")
        image_id = int(raw_image_id)
        if prior_image_id is not None and image_id != prior_image_id + 1:
            raise ValueError(f"GSR image IDs are not contiguous at {prior_image_id} → {image_id}.")
        if image_count == 0:
            first_image_id = image_id
        prior_image_id = last_image_id = image_id
        image_count += 1
    if not image_count or first_image_id is None or last_image_id is None:
        raise ValueError("GSR file contains no image records.")
    if image_count != video_frames:
        raise ValueError(f"GSR has {image_count:,} images but the source video has {video_frames:,} frames.")
    if info.get("seq_length") is not None and int(info["seq_length"]) != image_count:
        raise ValueError(f"GSR info.seq_length ({info['seq_length']}) differs from its {image_count:,} image records.")

    role_counts: Counter[str] = Counter()
    team_counts: Counter[str] = Counter()
    player_ids: set[str] = set()
    min_x = min_y = math.inf
    max_x = max_y = -math.inf
    first_annotation_frame = None
    last_annotation_frame = None
    object_annotations = 0
    ignored_annotation_kinds: Counter[str] = Counter()

    for annotation in iter_array(gsr_path, "annotations.item"):
        kind = str(annotation.get("supercategory", ""))
        if kind != "object":
            ignored_annotation_kinds[kind or "unknown"] += 1
            continue

        raw_image_id = annotation.get("image_id")
        if isinstance(raw_image_id, bool) or not isinstance(raw_image_id, (str, int)):
            raise ValueError(f"Object annotation {object_annotations} has invalid image_id {raw_image_id!r}.")
        frame_index = int(raw_image_id) - first_image_id
        if frame_index < 0 or frame_index >= image_count:
            raise ValueError(f"Object annotation image_id {raw_image_id!r} is outside the contiguous image range.")

        attributes = annotation.get("attributes")
        pitch_box = annotation.get("bbox_pitch")
        if not isinstance(attributes, dict) or not isinstance(pitch_box, dict):
            raise ValueError(f"Object annotation {object_annotations} is missing nested attributes or bbox_pitch.")
        if "x_bottom_middle" not in pitch_box or "y_bottom_middle" not in pitch_box:
            raise ValueError(f"Object annotation {object_annotations} is missing its pitch bottom-middle point.")
        x = numeric(pitch_box["x_bottom_middle"], "bbox_pitch.x_bottom_middle")
        y = numeric(pitch_box["y_bottom_middle"], "bbox_pitch.y_bottom_middle")
        role = str(attributes.get("role", "unknown"))
        team = attributes.get("team")
        role_counts[role] += 1
        team_counts[str(team) if team is not None else "unknown"] += 1
        player_id = attributes.get("player_id")
        if player_id is not None:
            player_ids.add(str(player_id))
        first_annotation_frame = frame_index if first_annotation_frame is None else min(first_annotation_frame, frame_index)
        last_annotation_frame = frame_index if last_annotation_frame is None else max(last_annotation_frame, frame_index)
        min_x, max_x = min(min_x, x), max(max_x, x)
        min_y, max_y = min(min_y, y), max(max_y, y)
        object_annotations += 1

    if not object_annotations:
        raise ValueError("GSR file contains no player/object annotations.")

    return {
        "schema": "touchline-soccertrack-gsr-validation-1.0",
        "dataset": DATASET_URL,
        "datasetLicense": DATASET_LICENSE,
        "source": {
            "videoPath": str(video_path),
            "videoSha256": sha256_file(video_path),
            "videoBytes": video_path.stat().st_size,
            "gsrPath": str(gsr_path),
            "gsrSha256": sha256_file(gsr_path),
            "gsrBytes": gsr_path.stat().st_size,
        },
        "video": {"width": video_width, "height": video_height, "fps": video_fps, "frameCount": video_frames},
        "gsr": {
            "releaseVersion": str(info.get("version", "unknown")),
            "declaredSequenceLength": info.get("seq_length"),
            "frameRate": declared_fps,
            "imageCount": image_count,
            "firstImageId": first_image_id,
            "lastImageId": last_image_id,
            "firstAnnotatedFrameIndex": first_annotation_frame,
            "lastAnnotatedFrameIndex": last_annotation_frame,
            "objectAnnotationCount": object_annotations,
            "uniquePlayerIds": len(player_ids),
            "roles": dict(sorted(role_counts.items())),
            "teams": dict(sorted(team_counts.items())),
            "ignoredAnnotationKinds": dict(sorted(ignored_annotation_kinds.items())),
            "pitchCoordinateConvention": "Shipped bbox_pitch bottom-middle coordinates, centre-origin metres per official format documentation.",
            "pitchCoordinateBoundsObserved": {"xMin": min_x, "xMax": max_x, "yMin": min_y, "yMax": max_y},
            "touchlineCoordinateTransform": "Not applied. Check origin and axis directions against the exact camera calibration before comparing pitch positions.",
        },
        "validation": {
            "videoFrameCountMatchesGsrImages": True,
            "videoFpsMatchesGsr": True,
            "imageIdsContiguous": True,
            "objectAnnotationsReferenceValidFrames": True,
            "coordinateValuesFinite": True,
            "processing": "Streaming ijson passes; full JSON document was not loaded into memory.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="The exact SoccerTrack half video matching the GSR file")
    parser.add_argument("--gsr", type=Path, required=True, help="Shipped SoccerNet-COCO GSR JSON for that same half")
    parser.add_argument("--output", type=Path, help="Validation report path; defaults to <GSR stem>.validation.json")
    args = parser.parse_args()
    report = validate(args.video, args.gsr)
    output = args.output.resolve() if args.output else args.gsr.resolve().with_suffix(".validation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Validated {report['video']['frameCount']:,} source frames against "
        f"{report['gsr']['objectAnnotationCount']:,} GSR object annotations "
        f"({report['gsr']['uniquePlayerIds']:,} player IDs). Report: {output}"
    )


if __name__ == "__main__":
    main()
