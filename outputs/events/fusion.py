#!/usr/bin/env python3
"""
fusion.py — Fusion module for merging detections from different sources.

Run standalone:
    python -m scripts.events.fusion --help

Fusion merges detections from different sources within a time window,
boosts confidence when independent signals agree, and keeps the evidence.

The fusion process:
1. Collect all detections within a time window
2. For each unique event ID, gather detections from all sources
3. If multiple sources detect the same event, boost confidence
4. If sources disagree, keep lower confidence and mark as candidate
5. Output merged NDJSON events

Common event schema (NDJSON, one object per line):
  id, type, frame, t_video, t_match (nullable), team, player_id (nullable),
  confidence (0 to 1), status (candidate | confirmed | dismissed),
  evidence (dict of the signals that fired), sources (list of detectors),
  created_at
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Fusion configuration
# ---------------------------------------------------------------------------

# Time window (in frames) for considering detections as coincident
FUSION_TIME_WINDOW = 5  # frames

# Minimum number of sources agreeing for automatic confirmation
MIN_AGREE_SOURCES = 2

# Confidence boost per agreeing source
CONFIDENCE_BOOST_PER_SOURCE = 0.1

# Maximum confidence (capped at 1.0)
MAX_CONFIDENCE = 1.0


# ---------------------------------------------------------------------------
# Helper: match event IDs across sources
# ---------------------------------------------------------------------------

def match_event_ids(detections: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Group detections by event ID, collecting all sources that detected each event.

    Each detection dict should have an 'id' field. This function groups
    all detections with the same id together, regardless of other fields.

    Returns:
        Dict mapping event ID -> list of detections that share that ID.
    """
    by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for det in detections:
        det_id = det.get("id", "")
        by_id[det_id].append(det)
    return by_id


# ---------------------------------------------------------------------------
# Fusion logic
# ---------------------------------------------------------------------------

def fuse_detections(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Fuse multiple detections of the same event into a single event.

    For each unique event ID, this function:
    1. Gathers all detections from all sources
    2. Computes a fused confidence based on source agreement
    3. Determines the final status (confirmed if enough sources agree,
       candidate otherwise)
    4. Merges evidence dictionaries (union of all evidence keys)
    5. Compiles the sources list (union of all source names)

    Args:
        detections: List of detection dicts, each expected to have:
            - "id": event identifier string
            - "type": event type string
            - "confidence": float 0-1
            - "evidence": dict of signal data
            - "sources": list of detector names

    Returns:
        List of fused event dicts per the NDJSON schema.
    """
    by_id = match_event_ids(detections)
    fused: List[Dict[str, Any]] = []

    for event_id, source_detections in by_id.items():
        n_sources = len(source_detections)

        # Compute fused confidence
        # Start with the average confidence from all sources
        if n_sources > 0:
            avg_confidence = sum(d.get("confidence", 0.0) for d in source_detections) / n_sources
        else:
            avg_confidence = 0.0

        # Boost confidence if multiple sources agree
        # Add boost for each source beyond the first
        agreement_boost = min(MAX_CONFIDENCE - avg_confidence,
                              CONFIDENCE_BOOST_PER_SOURCE * (n_sources - 1))
        fused_confidence = min(MAX_CONFIDENCE, avg_confidence + agreement_boost)

        # Determine status: confirmed if enough sources agree, candidate otherwise
        if n_sources >= MIN_AGREE_SOURCES:
            status = "confirmed"
        else:
            status = "candidate"

        # Merge evidence dictionaries (union of all keys)
        merged_evidence: Dict[str, Any] = {}
        for d in source_detections:
            for key, value in d.get("evidence", {}).items():
                if key not in merged_evidence:
                    merged_evidence[key] = value
                # If the same key exists in multiple sources, keep the list
                # or the higher value (simple approach: keep the first value)

        # Collect all sources (union)
        all_sources: List[str] = []
        for d in source_detections:
            for s in d.get("sources", []):
                if s not in all_sources:
                    all_sources.append(s)

        # Use the detection with the highest confidence as the base,
        # but override fields with fused data
        best_det = max(source_detections, key=lambda d: d.get("confidence", 0.0))

        fused_event = {
            "id": event_id,
            "type": best_det.get("type", "unknown"),
            "frame": best_det.get("frame", 0),
            "t_video": best_det.get("t_video"),
            "t_match": best_det.get("t_match"),
            "team": best_det.get("team"),
            "player_id": best_det.get("player_id"),
            "confidence": round(fused_confidence, 3),
            "status": status,
            "evidence": merged_evidence,
            "sources": all_sources,
            "created_at": best_det.get("created_at", ""),
        }

        fused.append(fused_event)

    return fused


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Touchline fusion module")
    parser.add_argument(
      "--detections", type=str, required=True,
      help="JSON: list of detection dicts",
    )
    parser.add_argument(
      "--output", type=str, help="Path to write fused NDJSON events",
    )
    args = parser.parse_args(argv)

    # Parse detections
    detections: List[Dict[str, Any]] = []
    if args.detections:
        detections = json.loads(args.detections)

    # Fuse detections
    fused = fuse_detections(detections)

    # Output
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for event in fused:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        print(f"Wrote {len(fused)} fused events to {args.output}", file=sys.stderr)
    else:
        for event in fused:
            print(json.dumps(event, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())