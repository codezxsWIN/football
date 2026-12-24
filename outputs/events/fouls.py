#!/usr/bin/env python3
"""
fouls.py — Foul suggestions from contact proximity, sudden deceleration,
player falling signals, whistle timing and play-state stop.

Run standalone:
    python -m scripts.events.fouls --help

Foul suggestions are exactly that: suggestions only, for human confirmation.
They are not automatic calls. A foul is suggested when multiple independent
signals coincide within a time window.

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

from scripts.events.whistle import detect_whistles
from scripts.events.ocr_overlay import extract_text_region

# ---------------------------------------------------------------------------
# Foul signal thresholds
# ---------------------------------------------------------------------------

# Minimum duration of a fall signal (seconds)
FALL_MIN_DURATION = 0.5

# Minimum acceleration magnitude for a foul signal (m/s²)
FOUL_ACCEL_THRESH = 3.0

# Time window for signal coincidence (seconds)
FOUL_SIGNAL_WINDOW = 2.0

# Minimum confidence for a foul suggestion
FOUL_CONFIDENCE_MIN = 0.3

# Maximum players involved in a single foul suggestion
MAX_FOUL_PLAYERS = 5


# ---------------------------------------------------------------------------
# Fall detection heuristic
# ---------------------------------------------------------------------------

def detect_fall(
    prev_positions: dict[str, tuple[float, float]],
    curr_positions: dict[str, tuple[float, float]],
    prev_speeds: dict[str, float],
    curr_speeds: dict[str, float],
    track_ids: List[str],
    fps: float,
) -> dict[str, bool]:
    """
    Heuristic fall detection: a player goes from high speed to zero
    displacement in a short time, indicating they may have fallen.

    Returns dict mapping track_id -> True if fall detected.
    """
    fall_candidates: dict[str, bool] = {}

    for tid in track_ids:
        if tid not in curr_positions or tid not in prev_positions:
            fall_candidates[tid] = False
            continue

        # Check speed drop: from fast to stationary
        speed_drop = prev_speeds.get(tid, 0) - curr_speeds.get(tid, 0)
        if speed_drop < 1.0:  # not much speed drop
            fall_candidates[tid] = False
            continue

        # Check displacement: player moved very little despite speed
        px_prev, py_prev = prev_positions.get(tid, (0, 0))
        px_curr, py_curr = curr_positions.get(tid, (0, 0))
        disp = math.hypot(px_curr - px_prev, py_curr - py_prev)
        if disp > 5.0:  # player moved significantly — not a fall
            fall_candidates[tid] = False
            continue

    return fall_candidates


# ---------------------------------------------------------------------------
# Sudden deceleration heuristic
# ---------------------------------------------------------------------------

def detect_deceleration_foul(
    prev_speeds: dict[str, float],
    curr_speeds: dict[str, float],
    track_ids: List[str],
    fps: float,
) -> dict[str, float]:
    """
    Detect sudden deceleration events that may indicate a foul.

    Returns dict mapping track_id -> deceleration magnitude (m/s²)
    for players exceeding the threshold.
    """
    foul_candidates: dict[str, float] = {}

    dt = 1.0 / fps  # time per frame

    for tid in track_ids:
        prev_s = prev_speeds.get(tid, 0)
        curr_s = curr_speeds.get(tid, 0)
        speed_change = prev_s - curr_s  # positive = deceleration

        if speed_change < FOUL_ACCEL_THRESH:
            foul_candidates[tid] = 0.0
            continue

        # Deceleration per frame
        decel_magnitude = speed_change / dt
        foul_candidates[tid] = round(min(1.0, decel_magnitude / 10.0), 3)

    return foul_candidates


# ---------------------------------------------------------------------------
# Contact proximity foul suggestion
# ---------------------------------------------------------------------------

def suggest_foul_contact_proximity(
    player_positions: dict[str, tuple[float, float]],
    referee_position: tuple[float, float],
    player_teams: dict[str, str],
    proximity_px: float = 50.0,
) -> dict[str, dict[str, Any]]:
    """
    Suggest a foul when two players make abnormal contact proximity.

    A foul is suggested when two players from opposite teams are within
    proximity_px pixels (in the graphic overlay) and one's speed drops
    abruptly.

    Returns dict mapping player_id -> foul suggestion dict.
    """
    suggestions: dict[str, dict[str, Any]] = {}

    player_list = list(player_positions.keys())

    for i, pid1 in enumerate(player_list):
        for pid2 in player_list[i + 1 :]:
            # Only consider opposite teams
            t1 = player_teams.get(pid1)
            t2 = player_teams.get(pid2)
            if t1 is None or t2 is None or t1 == t2:
                continue

            x1, y1 = player_positions[pid1]
            x2, y2 = player_positions[pid2]
            dist = math.hypot(x2 - x1, y2 - y1)

            if dist >= proximity_px:
                continue

    # No implemented suggestions returned yet — scaffold for future expansion
    return suggestions


# ---------------------------------------------------------------------------
# Foul suggestion synthesis from multiple signals
# ---------------------------------------------------------------------------

def synthesize_foul_suggestions(
    foul_signals: dict[str, dict[str, Any]],
    whistle_events: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Synthesize foul suggestions from multiple independent signals.

    Each signal contributes confidence (0-1). The final foul confidence
    is a weighted combination. If a whistle event coincides with the foul
    window, confidence is boosted.

    Args:
        foul_signals: Dict of signal_name -> {confidence, evidence, ...}
        whistle_events: Optional list of whistle event dicts (from detect_whistles)

    Returns:
        List of foul suggestion dicts per the NDJSON foul event schema.
    """
    if not foul_signals:
        return []

    # Aggregate confidence across signals
    signal_names = list(foul_signals.keys())
    n_signals = len(signal_names)

    # Simple weighted average — each signal contributes equally
    total_confidence = sum(signals[s]["confidence"] for s in signal_names) / n_signals

    # Check for coincident whistle
    whistle_boost = 0.0
    if whistle_events:
        # If there's a whistle within 2 seconds of the foul signals, boost confidence
        for whist in whistle_events:
            whist_frame = whist.get("frame", 0)
            # Check if any foul signal has a frame near the whistle
            for sig_name, sig_data in foul_signals.items():
                sig_frame = sig_data.get("frame", 0)
                if abs(sig_frame - whist_frame) <= FOUL_SIGNAL_WINDOW * 25:  # 25 fps per second
                    whistle_boost = 0.2  # modest boost
                    break

    final_confidence = min(1.0, total_confidence + whistle_boost)

    if final_confidence < FOUL_CONFIDENCE_MIN:
        return []

    # Build foul event
    foul_event = {
        "id": f"foul-{len(foul_signals)}",
        "type": "foul",
        "frame": max(sig.get("frame", 0) for sig in foul_signals.values()),
        "t_video": None,  # will be filled by pipeline
        "t_match": None,
        "team": None,
        "player_id": None,
        "confidence": round(final_confidence, 3),
        "status": "candidate",
        "evidence": {
            "signals": {name: data.get("evidence", {}) for name, data in foul_signals.items()},
            "total_signals": n_signals,
            "whitenboost": whistle_boost,
        },
        "sources": list(foul_signals.keys()),
        "created_at": "",
    }

    return [foul_event]


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Touchline foul suggestion")
    parser.add_argument(
      "--foul-signals", type=str, default=None,
      help="JSON: signal_name -> {confidence, frame, evidence}",
    )
    parser.add_argument(
      "--whistles", type=str, default=None,
      help="JSON: list of whistle event dicts",
    )
    parser.add_argument(
      "--fps", type=float, default=25.0, help="Video frame rate",
    )
    parser.add_argument(
      "--output", type=str, help="Path to write foul NDJSON events",
    )
    args = parser.parse_args(argv)

    # Parse foul signals
    foul_signals: dict[str, dict[str, Any]] = {}
    if args.foul_signals:
        for name, data in json.loads(args.foul_signals).items():
            foul_signals[name] = data

    # Parse whistle events
    whistle_events: list[dict[str, Any]] = []
    if args.whistles:
        whistle_events = json.loads(args.whistles)

    # Synthesize foul suggestions
    suggestions = synthesize_foul_suggestions(foul_signals, whistle_events)

    # Output
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for suggestion in suggestions:
                f.write(json.dumps(suggestion, ensure_ascii=False) + "\n")
        print(f"Wrote {len(suggestions)} foul suggestions to {args.output}",
              file=sys.stderr)
    else:
        for suggestion in suggestions:
            print(json.dumps(suggestion, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())