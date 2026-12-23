#!/usr/bin/env python3
"""Stream and validate the restricted, research-only Alfheim raw ZXY CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


SCHEMA = "touchline-alfheim-zxy-validation-1.0"
EXPECTED_COLUMNS = 9


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate(path: Path) -> dict[str, Any]:
    path = path.resolve()
    tag_ids: set[str] = set()
    previous_by_tag: dict[str, datetime] = {}
    sensor_intervals: list[float] = []
    records = 0
    out_of_pitch = 0
    clock_regressions = 0
    x_min = y_min = float("inf")
    x_max = y_max = float("-inf")
    first_time: datetime | None = None
    last_time: datetime | None = None

    try:
        with path.open("r", encoding="ascii", newline="") as source:
            for line_number, row in enumerate(csv.reader(source), start=1):
                if len(row) != EXPECTED_COLUMNS:
                    raise ValueError(f"Line {line_number}: expected 9 fields, found {len(row)}.")
                try:
                    timestamp = datetime.fromisoformat(row[0])
                    tag_id = row[1].strip()
                    if not tag_id:
                        raise ValueError("empty anonymized tag ID")
                    x, y = float(row[2]), float(row[3])
                    remaining = [float(value) for value in row[4:]]
                except (ValueError, OverflowError) as error:
                    raise ValueError(f"Line {line_number}: invalid timestamp or numeric field ({error}).") from error
                if timestamp.tzinfo is not None:
                    raise ValueError(f"Line {line_number}: expected the documented local CET wall-clock timestamp.")
                if not math.isfinite(x) or not math.isfinite(y) or not all(math.isfinite(value) for value in remaining):
                    raise ValueError(f"Line {line_number}: non-finite measurement.")
                if first_time is None:
                    first_time = timestamp
                last_time = timestamp
                tag_ids.add(tag_id)
                previous = previous_by_tag.get(tag_id)
                if previous is not None:
                    interval = (timestamp - previous).total_seconds()
                    if interval < 0:
                        clock_regressions += 1
                    elif interval > 0:
                        sensor_intervals.append(interval)
                previous_by_tag[tag_id] = timestamp
                x_min, x_max = min(x_min, x), max(x_max, x)
                y_min, y_max = min(y_min, y), max(y_max, y)
                if not (0 <= x <= 105 and 0 <= y <= 68):
                    # The source documentation says warm-ups and throw-ins can be out of bounds.
                    out_of_pitch += 1
                records += 1
    except OSError as error:
        raise ValueError(f"Could not read source CSV: {error}") from error

    if records == 0 or first_time is None or last_time is None:
        raise ValueError("The source CSV contains no position records.")
    return {
        "schema": SCHEMA,
        "scope": "Source-format and timestamp validation only; no named-player identity, movement profile, or video alignment is claimed.",
        "source": {
            "filename": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "licenseAndRestrictions": "Alfheim dataset: non-commercial research only; no player re-identification or player/club performance profiling.",
            "timestampConvention": "Naive local CET timestamps as documented by the dataset; explicit video alignment is still required.",
            "pitchMetres": [105, 68],
            "coordinateOrigin": "bottom-left",
        },
        "validation": {
            "recordCount": records,
            "anonymizedSensorCount": len(tag_ids),
            "firstLocalTimestamp": first_time.isoformat(sep=" "),
            "lastLocalTimestamp": last_time.isoformat(sep=" "),
            "durationSeconds": (last_time - first_time).total_seconds(),
            "timestampRegressionsWithinSensor": clock_regressions,
            "medianPositiveIntervalSecondsWithinSensor": statistics.median(sensor_intervals) if sensor_intervals else None,
            "outOfPitchPositionRecordCount": out_of_pitch,
            "xRangeMetres": [x_min, x_max],
            "yRangeMetres": [y_min, y_max],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Official raw ZXY CSV for one match half")
    parser.add_argument("--output", type=Path, help="Write the aggregate validation report as JSON")
    args = parser.parse_args()
    try:
        report = validate(args.csv)
    except ValueError as error:
        print(f"Validation failed: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(f"Validated {report['validation']['recordCount']:,} rows · SHA-256 {report['source']['sha256']} · {args.output}")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
