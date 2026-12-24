#!/usr/bin/env python3
"""
action_spotting.py — Optional SoccerNet-style action spotting module.

Run standalone:
    python -m scripts.events.action_spotting --help

Detects actions (goals, shots, corners, throw-ins, goal kicks, free kicks,
penalties, substitutions, injuries and VAR checks) from broadcast footage
using a model trained on SoccerNet-style labels.

If no model or SoccerNet access exists, the module must fail soft with a
clear message — it should never raise an error or crash.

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
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Action type enum
# ---------------------------------------------------------------------------

ACTION_GOAL = "goal"
ACTION_SHOT = "shot"
ACTION_CORNER = "corner"
ACTION_THROW_IN = "throw_in"
ACTION_GOAL_KICK = "goal_kick"
ACTION_FREE_KICK = "free_kick"
ACTION_PENALTY = "penalty"
ACTION_SUBSTITUTION = "substitution"
ACTION_INJURY = "injury"
ACTION_VAR_CHECK = "var_check"

VALID_ACTIONS: Tuple[str, ...] = (
    ACTION_GOAL,
    ACTION_SHOT,
    ACTION_CORNER,
    ACTION_THROW_IN,
    ACTION_GOAL_KICK,
    ACTION_FREE_KICK,
    ACTION_PENALTY,
    ACTION_SUBSTITUTION,
    ACTION_INJURY,
    ACTION_VAR_CHECK,
)


# ---------------------------------------------------------------------------
# Action spotting: graceful degradation
# ---------------------------------------------------------------------------

def spot_actions(
    features: dict[str, Any],
    *,
    model_available: bool = False,
    model_path: str | None = None,
) -> list[dict[str, Any]]:
    """
    Spot actions in a video clip.

    In a real pipeline, this would run a trained model (e.g. SlowFast, 
    I3D, or a lightweight CNN) on video frames and post-process detections.

    Args:
        features: Dict of extracted spatiotemporal features from the video clip.
        model_available: Whether a trained model is available on this system.
        model_path: Path to the trained model weights (if available).

    Returns:
        List of action event dicts per the NDJSON schema.

    When model_available is False (the common case when SoccerNet access
    is pending an NDA), the module must fail soft: return an empty list
    and print a clear informational message, never an error traceback.
    """
    if not model_available:
        # Soft failure: no model, no crash. Inform the user and return empty.
        print(
            "INFO: action_spotting.py: SoccerNet model not available. "
            "SoccerNet access is pending an NDA. Action spotting is disabled "
            "until the model is provided. See documentation for details.",
            file=sys.stderr,
        )
        return []

    # TODO: When model is available, run inference and return action events.
    # For now, return empty list so the pipeline continues gracefully.
    return []


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Touchline action spotting")
    parser.add_argument(
      "--features", type=str, default=None,
      help="JSON dict of spatiotemporal features extracted from a video clip",
    )
    parser.add_argument(
      "--model-available", action="store_true",
      help="Flag: a trained model is available on this system",
    )
    parser.add_argument(
      "--model-path", type=str, default=None,
      help="Path to trained model weights (if available)",
    )
    parser.add_argument(
      "--output", type=str, help="Path to write action NDJSON events",
    )
    args = parser.parse_args(argv)

    # Extract a minimal features dict for demonstration; in real pipeline
    # this would be a rich dict of CNN/RNN features from the clip.
    features: dict[str, Any] = {}
    if args.features:
        try:
            features = json.loads(args.features)
        except json.JSONDecodeError:
            print("ERROR: --features must be a valid JSON string", file=sys.stderr)
            return 1

    # Spot actions with graceful degradation
    actions = spot_actions(
        features,
        model_available=args.model_available,
        model_path=args.model_path,
    )

    # Output
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for action in actions:
                f.write(json.dumps(action, ensure_ascii=False) + "\n")
        print(f"Wrote {len(actions)} action events to {args.output}", file=sys.stderr)
    else:
        for action in actions:
            print(json.dumps(action, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())