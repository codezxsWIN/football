#!/usr/bin/env python3
"""Index the official Alfheim panorama segment directory without downloading video."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse
from urllib.request import Request, urlopen


DEFAULT_URL = "https://datasets.simula.no/downloads/alfheim/2013-11-07/First%20Half/panorama/"
SEGMENT = re.compile(r"^(?P<index>\d+)_(?P<stamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?)\.h264$")
SEGMENT_SECONDS = 3.0  # Measured from the decoded 75-frame, 25 fps opening segment.


class Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)


def build_index(html: bytes, directory_url: str = DEFAULT_URL) -> dict:
    try:
        decoded = html.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("Directory listing is not UTF-8 HTML.") from error
    parser = Links()
    parser.feed(decoded)
    entries = []
    for href in parser.hrefs:
        filename = unquote(href.rsplit("/", 1)[-1])
        match = SEGMENT.fullmatch(filename)
        if not match:
            continue
        try:
            timestamp = datetime.fromisoformat(match.group("stamp"))
        except ValueError as error:
            raise ValueError(f"Invalid segment timestamp in {filename}.") from error
        entries.append({
            "sequence": int(match.group("index")),
            "filename": filename,
            "startLocalTimestamp": timestamp.isoformat(sep=" "),
            "url": urljoin(directory_url, href),
        })
    entries.sort(key=lambda entry: entry["sequence"])
    if not entries:
        raise ValueError("No timestamped .h264 segments found; refusing to treat an error page as an empty match.")
    if len({entry["sequence"] for entry in entries}) != len(entries):
        raise ValueError("Directory listing contains duplicate segment sequence numbers.")

    gaps = []
    for previous, current in zip(entries, entries[1:]):
        delta = (datetime.fromisoformat(current["startLocalTimestamp"]) - datetime.fromisoformat(previous["startLocalTimestamp"])).total_seconds()
        if current["sequence"] != previous["sequence"] + 1 or delta > 3.2 or delta <= 0:
            gaps.append({
                "afterSequence": previous["sequence"],
                "beforeSequence": current["sequence"],
                "startDeltaSeconds": round(delta, 6),
                "sequenceContinuous": current["sequence"] == previous["sequence"] + 1,
            })
    first = datetime.fromisoformat(entries[0]["startLocalTimestamp"])
    last = datetime.fromisoformat(entries[-1]["startLocalTimestamp"])
    return {
        "schema": "touchline-alfheim-segment-index-1.0",
        "scope": "Official directory metadata only. Segment-start clocks do not establish frame-level video/telemetry synchronization.",
        "source": {
            "directoryUrl": directory_url,
            "directoryHtmlSha256": hashlib.sha256(html).hexdigest(),
            "terms": "Alfheim dataset: non-commercial research only; no player re-identification or player/club performance profiling.",
            "measuredSegmentDurationSeconds": SEGMENT_SECONDS,
            "durationBasis": "opening segment decoded as 75 frames at 25 fps; verify each downloaded segment before stitching",
        },
        "summary": {
            "segmentCount": len(entries),
            "firstSequence": entries[0]["sequence"],
            "lastSequence": entries[-1]["sequence"],
            "firstStartLocalTimestamp": entries[0]["startLocalTimestamp"],
            "lastStartLocalTimestamp": entries[-1]["startLocalTimestamp"],
            "nominalCoverageSeconds": round((last - first).total_seconds() + SEGMENT_SECONDS, 6),
            "sequenceOrClockGapCount": len(gaps),
            "sequenceOrClockGaps": gaps,
            "videoTelemetrySyncStatus": "not verified; overlapping clocks only",
        },
        "segments": entries,
    }


def fetch(url: str) -> bytes:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "datasets.simula.no":
        raise ValueError("Only HTTPS directory listings from datasets.simula.no are accepted.")
    request = Request(url, headers={"User-Agent": "Touchline-research-segment-index/1.0"})
    with urlopen(request, timeout=45) as response:
        if response.status != 200:
            raise ValueError(f"Directory server returned HTTP {response.status}.")
        return response.read(8 * 1024 * 1024 + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL, help="Official panorama directory URL")
    parser.add_argument("--html", type=Path, help="Use a saved directory listing instead of the network (for reproducible parsing)")
    parser.add_argument("--output", type=Path, required=True, help="Write the segment timeline JSON")
    args = parser.parse_args()
    try:
        html = args.html.read_bytes() if args.html else fetch(args.url)
        if len(html) > 8 * 1024 * 1024:
            raise ValueError("Directory listing exceeded the 8 MiB safety limit.")
        result = build_index(html, args.url)
    except (OSError, ValueError, TimeoutError) as error:
        print(f"Segment indexing failed: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary = result["summary"]
    print(f"Indexed {summary['segmentCount']} segments · {summary['nominalCoverageSeconds'] / 60:.2f} nominal min · {summary['sequenceOrClockGapCount']} gaps · {args.output}")
    print("Clock overlap does not prove frame-level telemetry synchronization.")


if __name__ == "__main__":
    main()
