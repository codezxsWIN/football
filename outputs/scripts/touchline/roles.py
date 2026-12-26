"""Classify every track as player, goalkeeper, referee, staff or other, with a confidence.

These are rules over kit colour and position, not a trained classifier. With no pitch calibration only
the colour clue is available, so non-team people are reported with low confidence.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .calibration import pitch_zone
from .schema import PITCH_LENGTH, TEAMS


def classify(records: list[dict], appearance: dict | None, fps: float, frame_size: tuple[int, int] | None = None) -> dict[str, dict]:
    """Return id -> {role, confidence, team, evidence}."""
    tracks: dict[str, dict] = {}
    for record in records:
        for observation in record.get("observations", []):
            if observation.get("class") != "person" or not observation.get("id"):
                continue
            track = tracks.setdefault(observation["id"], {"teams": Counter(), "xy": [], "px": [], "zones": Counter(), "n": 0})
            track["n"] += 1
            track["teams"][observation.get("teamCluster") or "unknown"] += 1
            x1, y1, x2, y2 = observation["boxXYXY"]
            track["px"].append(((x1 + x2) / 2, y2))
            projection = observation.get("projection") or {}
            point = projection.get("pitchPointMetres")
            if point and projection.get("status") in ("projected", "outside-pitch"):
                xy = (point["x"], point["y"])
                track["xy"].append(xy)
                track["zones"][pitch_zone(xy)] += 1

    result: dict[str, dict] = {}
    for track_id, track in tracks.items():
        team_votes = {t: track["teams"][t] for t in TEAMS if track["teams"][t]}
        team = max(team_votes, key=team_votes.get) if team_votes else "unknown"
        team_share = team_votes.get(team, 0) / track["n"] if team != "unknown" else 0.0
        xy = np.asarray(track["xy"]) if track["xy"] else None
        evidence = {"teamColourShare": round(team_share, 2), "samples": track["n"]}
        duration_weight = min(1.0, track["n"] / (2 * fps))

        if xy is not None and len(xy) >= fps:
            off = 1 - track["zones"]["on"] / len(xy)
            median = np.median(xy, axis=0)
            evidence.update(medianMetres=[round(float(v), 1) for v in median], offPitchShare=round(float(off), 2))
            if off > 0.6:
                technical = abs(median[0] - PITCH_LENGTH / 2) < 20 and track["zones"]["touchline"] > track["zones"]["off"]
                result[track_id] = {"role": "staff" if technical else "other", "confidence": 0.6 * duration_weight + 0.2, "team": "unknown", "evidence": evidence}
                continue
            near_goal = float(np.mean((xy[:, 0] < 16.5) | (xy[:, 0] > PITCH_LENGTH - 16.5)))
            central_y = 20 < median[1] < 48
            if near_goal > 0.7 and central_y and team_share < 0.6:
                result[track_id] = {"role": "goalkeeper", "confidence": 0.45 + 0.3 * near_goal * duration_weight, "team": team, "evidence": evidence}
                continue
            if team == "unknown" or team_share < 0.35:
                steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
                speed = float(np.median(steps) * fps) if len(steps) else 0.0
                moving = speed > 0.4
                role = "referee" if moving and near_goal < 0.5 else "other"
                result[track_id] = {"role": role, "confidence": 0.35 + 0.2 * duration_weight, "team": "unknown", "evidence": {**evidence, "medianSpeedMps": round(speed, 2)}}
                continue
            result[track_id] = {"role": "player", "confidence": 0.5 + 0.45 * team_share * duration_weight, "team": team, "evidence": evidence}
            continue

        if team == "unknown" or team_share < 0.35:
            # Without metres, a distinct kit that keeps moving across the pitch is most likely the referee.
            travel = float(np.ptp(np.asarray(track["px"])[:, 0])) if len(track["px"]) > 1 else 0.0
            width = frame_size[0] if frame_size else 1920
            role = "referee" if travel > 0.08 * width and track["n"] > 2 * fps else "other"
            result[track_id] = {"role": role, "confidence": 0.2 + 0.15 * duration_weight, "team": "unknown", "evidence": evidence}
        else:
            result[track_id] = {"role": "player", "confidence": 0.4 + 0.45 * team_share * duration_weight, "team": team, "evidence": evidence}

    # A goalkeeper whose kit looks like a team's: the deepest player of a team, almost always near the goal line.
    if any(t["xy"] for t in tracks.values()):
        for team in TEAMS:
            if any(r["role"] == "goalkeeper" and r["team"] == team for r in result.values()):
                continue
            members = [(tid, np.asarray(tracks[tid]["xy"])) for tid, r in result.items() if r["team"] == team and r["role"] == "player" and len(tracks[tid]["xy"]) >= fps]
            for tid, xy in members:
                depth = np.minimum(xy[:, 0], PITCH_LENGTH - xy[:, 0])
                if np.median(depth) < 11 and np.mean(depth < 16.5) > 0.8:
                    result[tid] = {**result[tid], "role": "goalkeeper", "confidence": 0.55}
    for entry in result.values():
        entry["confidence"] = round(float(min(0.95, entry["confidence"])), 2)
    return result


def apply_roles(records: list[dict], roles: dict[str, dict]) -> None:
    for record in records:
        for observation in record.get("observations", []):
            entry = roles.get(observation.get("id"))
            if entry and observation.get("class") == "person":
                observation["role"] = entry["role"]
                observation["roleConfidence"] = entry["confidence"]
                if entry["role"] in ("player", "goalkeeper") and entry["team"] in TEAMS:
                    observation["teamCluster"] = entry["team"]
                    observation["teamConfidence"] = entry["evidence"].get("teamColourShare", 0.0)
