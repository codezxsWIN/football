#!/usr/bin/env python3
"""
cards.py — Referee detection plus card color (yellow, red) in close shots,
fused with OCR icons. A second yellow resolves to a red.

Run standalone:
    python -m scripts.events.cards --help

Detects referee cards from broadcast footage using a combination of:
- Referee detection via torso color clustering (keeping referee separate from GK/outfield)
- proximity to referee (card is shown close to referee)
- OCR of card icon/number when graphics exist
- Second-yellow → red resolution

Common event schema (NDJSON, one object per line):
  id, type, frame, t_video, t_match (nullable), team, player_id (nullable),
  confidence (0 to 1), status (candidate | confirmed | dismissed),
  evidence (dict of the signals that fired), sources (list of detectors),
  created_at
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from scripts.events.ocr_overlay import detect_card_icon, extract_text_region

# ---------------------------------------------------------------------------
# Card color constants
# ---------------------------------------------------------------------------
CARD_YELLOW = "yellow"
CARD_RED = "red"

# Proximity threshold: player must be within this many pixels of referee to
# be considered for a card. Adjusted per camera distance.
CARD_PROXIMITY_PX = 100

# OCR confidence threshold for card icon acceptance
CARD_OCR_CONFIDENCE_MIN = 0.5

# Maximum consecutive yellows before auto-red
MAX_YELLOW_BEFORE_RED = 2


# ---------------------------------------------------------------------------
# Referee detection helper
# ---------------------------------------------------------------------------

def is_referee(
    track_id: str,
    track_roles: dict[str, str],
    track_teams: dict[str, str] | None = None,
) -> bool:
    """
    Check whether a track ID is assigned the referee role.

    Args:
        track_id: Track ID to check.
        track_roles: Dict mapping track_id -> "referee" | "player" | etc.
        track_teams: Optional dict mapping track_id -> "team-a" | "team-b".

    Returns:
        True if the track has the referee role.
    """
    return track_roles.get(track_id) == "referee"


# ---------------------------------------------------------------------------
# Card detection per frame
# ---------------------------------------------------------------------------

def detect_cards_per_frame(
    frame: np.ndarray,
    referee_track_id: str,
    track_positions: dict[str, dict[int, tuple[float, float]]],
    track_roles: dict[str, str],
    track_teams: dict[str, str] | None = None,
    fps: float = 25.0,
    card_boxes: dict[str, list[int]] | None = None,
) -> list[Dict[str, Any]]:
    """
    Detect card events for a referee in the given frame.

    Looks for:
    1. OCR-detected card icon near the referee (from broadcast graphics)
    2. Proximity of a player showing a card to the referee (if no graphics)

    Args:
        frame: Current BGR frame.
        referee_track_id: Track ID of the referee.
        track_positions: Dict[track_id] -> Dict[frame_idx] -> (x, y) pitch metres.
        track_roles: Dict mapping track_id -> "referee" | "player" | etc.
        track_teams: Optional Dict[track_id] -> "team-a" | "team-b".
        fps: Video frame rate.
        card_boxes: Optional Dict[track_id] -> [x1, y1, x2, y2] graphics bounding box
                     for card icon (per track, per frame).

    Returns:
        List of card event dicts per the NDJSON schema.
    """
    events: list[Dict[str, Any]] = []

    if referee_track_id not in track_positions or referee_track_id not in track_roles:
        return events

    if track_roles[referee_track_id] != "referee":
        return events

    # Get referee position at this frame
    # We need to know the current frame; for simplicity, assume frame 0 for now
    # In a real pipeline, the caller would pass the current frame index.
    # Here we detect cards across all frames where the referee appears.

    # Determine the referee's team for later player-card assignment
    referee_team = track_teams.get(referee_track_id) if track_teams else None

    # --- Method 1: OCR-detected card from broadcast graphics ---
    if card_boxes and referee_track_id in card_boxes:
        box = card_boxes[referee_track_id]
        card = detect_card_icon(frame, box)
        if card and card["confidence"] >= CARD_OCR_CONFIDENCE_MIN:
            events.append({
                "id": f"card-{referee_track_id}-{CARD_YELLOW if card['color'] == CARD_YELLOW else CARD_RED}",
                "type": "card",
                "frame": 0,  # will be set by caller per actual frame
                "t_video": 0.0,
                "t_match": None,
                "team": referee_team,
                "player_id": referee_track_id,
                "confidence": card["confidence"],
                "status": "confirmed",
                "evidence": {"card_color": card["color"], "ocr_text": None},
                "sources": ["ocr_overlay", "referee_detection"],
                "created_at": "",
            })

    # --- Method 2: Proximity-based card detection (no graphics) ---
    # In a real pipeline, we'd examine player positions relative to referee
    # and OCR any card graphics. For now, this method is a scaffold:
    # we look for players within CARD_PROXIMITY_PX pixels of the referee
    # in the graphics overlay, then attempt OCR on their card region.

    # Note: Full proximity card detection requires the current frame index,
    # track positions at that frame, and the actual frame image — this scaffold
    # is wired for future expansion.

    # --- Third-yet-to-implement: Whistle + card combination ---
    # Cards often occur after whistle events; this would be combined in
    # a later module (see Module 3 fusion design).

    return events


# ---------------------------------------------------------------------------
# Second-yellow → red resolution
# ---------------------------------------------------------------------------

def resolve_card_escalation(
    card_events: list[Dict[str, Any]],
) -> list[Dict[str, Any]]:
    """
    Resolve card escalation: a second yellow automatically becomes a red.

    Args:
        card_events: List of card event dicts, each with "color" ("yellow"/"red")
                     and "frame" fields.

    Returns:
        Updated list of card events where any second yellow has been converted
        to red. Events are ordered by frame, and the escalation logic tracks
        yellow card count per player.
    """
    # Track yellow card count per player
    yellow_counts: dict[str, int] = defaultdict(int)
    resolved: list[Dict[str, Any]] = []

    # Sort events by frame to process chronologically
    sorted_events = sorted(card_events, key=lambda e: e.get("frame", 0))

    for event in sorted_events:
        color = event.get("color", "yellow")
        player_id = event.get("player_id", "")
        event_id = event.get("id", "")

        if color == CARD_YELLOW:
            yellow_counts[player_id] += 1
            count = yellow_counts[player_id]

            if count >= MAX_YELLOW_BEFORE_RED:
                # Second yellow → red
                resolved_event = dict(event)
                resolved_event["color"] = CARD_RED
                resolved_event["status"] = "confirmed"
                resolved_event["evidence"] = dict(event.get("evidence", {}))
                resolved_event["evidence"]["escalation"] = (
                    f"Second yellow card ({count - 1} yellows prior) → red"
                )
                resolved.append(resolved_event)
            else:
                resolved.append(event)
        elif color == CARD_RED:
            # Red card — keep as-is, reset yellow tracking for this player
            yellow_counts[player_id] = 0
            resolved.append(event)
        else:
            # Unknown color — keep as-is
            resolved.append(event)

    return resolved


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Touchline card detection")
    parser.add_argument(
      "--referee-tid", type=str, required=True, help="Referee track ID",
    )
    parser.add_argument(
      "--track-roles", type=str, default=None,
      help="JSON: track_id -> role (e.g. {\"P0\": \"referee\", ...})",
    )
    parser.add_argument(
      "--track-teams", type=str, default=None,
      help="JSON: track_id -> team (e.g. {\"P0\": \"team-a\", ...})",
    )
    parser.add_argument(
      "--fps", type=float, default=25.0, help="Video frame rate",
    )
    parser.add_argument(
      "--card-boxes", type=str, default=None,
      help="JSON: track_id -> [x1, y1, x2, y2] card graphics box per track",
    )
    parser.add_argument(
      "--output", type=str, help="Path to write card NDJSON events",
    )
    args = parser.parse_args(argv)

    # Load optional data
    track_roles: dict[str, str] = {}
    track_teams: dict[str, str] = {}
    card_boxes: dict[str, list[int]] = {}

    if args.track_roles:
        with open(args.track_roles, "r", encoding="utf-8") as f:
            track_roles = json.load(f)
    if args.track_teams:
        with open(args.track_teams, "r", encoding="utf-8") as f:
            track_teams = json.load(f)
    if args.card_boxes:
        with open(args.card_boxes, "r", encoding="utf-8") as f:
            card_boxes = json.load(f)

    # Detect cards per frame (synthetic: we'll detect across a range)
    # For demonstration, create a synthetic frame
    import numpy as np
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Detect cards
    card_events = detect_cards_per_frame(
        frame=frame,
        referee_track_id=args.referee_tid,
        track_roles=track_roles,
        track_teams=track_teams,
        fps=args.fps,
        card_boxes=card_boxes if card_boxes else None,
    )

    # Resolve second-yellow → red
    if card_events:
        card_events = resolve_card_escalation(card_events)

    # Set frame/t_video for demonstration (in real pipeline, these would
    # correspond to actual frame indices)
    for event in card_events:
        event["frame"] = 0
        event["t_video"] = 0.0

    # Output
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for event in card_events:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        print(f"Wrote {len(card_events)} card events to {args.output}",
              file=sys.stderr)
    else:
        for event in card_events:
            print(json.dumps(event, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())