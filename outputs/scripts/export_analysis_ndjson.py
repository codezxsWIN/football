#!/usr/bin/env python3
"""Convert a short Touchline analysis.json array to seekable JSON Lines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def export_analysis(source: Path, output: Path | None = None) -> Path:
    document = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != "touchline-video-analysis-1.0":
        raise ValueError("Source must be a Touchline touchline-video-analysis-1.0 JSON analysis.")
    frames = document.pop("frames", None)
    if not isinstance(frames, list) or len(frames) != document.get("frameCountProcessed"):
        raise ValueError("Analysis frame array must match frameCountProcessed before conversion.")
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict) or frame.get("frameIndex") != index:
            raise ValueError(f"Frame {index} is missing or out of order.")
    document["frameStorage"] = "ndjson"
    document["ndjsonRecordFormat"] = "One metadata record, followed by one frame record per processed frame; UTF-8 JSON Lines with a trailing newline."
    output = output or source.with_name("analysis.ndjson")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps({"recordType": "metadata", "analysis": document}, separators=(",", ":")) + "\n")
        for frame in frames:
            handle.write(json.dumps(frame, separators=(",", ":")) + "\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path, help="Short Touchline analysis.json array")
    parser.add_argument("--output", type=Path, help="Output file; defaults to analysis.ndjson beside the source")
    args = parser.parse_args()
    print(f"Wrote {export_analysis(args.analysis, args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
