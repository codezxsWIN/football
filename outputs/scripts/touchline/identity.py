"""Re-link broken tracks so one person keeps one ID.

A tracklet that starts shortly after another ends is joined to it when the motion predicts it, the kit
colour agrees and the teams do not conflict. Each link carries a confidence.
"""
from __future__ import annotations

from collections import Counter

import lap
import numpy as np

from .schema import TEAMS


def _tracklets(records: list[dict]) -> dict[str, dict]:
    tracks: dict[str, dict] = {}
    for index, record in enumerate(records):
        pan = np.asarray(record.get("pan", (0.0, 0.0)), np.float64)
        for observation in record.get("observations", []):
            if observation.get("class") != "person" or not observation.get("id"):
                continue
            x1, y1, x2, y2 = observation["boxXYXY"]
            projection = observation.get("projection") or {}
            point = projection.get("pitchPointMetres") if projection.get("status") == "projected" else None
            track = tracks.setdefault(observation["id"], {"frames": [], "pixels": [], "metres": [], "heights": [], "teams": Counter(), "shots": set()})
            track["frames"].append(index)
            track["pixels"].append(np.array([(x1 + x2) / 2, y2], np.float64) - pan)  # camera pan removed
            track["metres"].append((point["x"], point["y"]) if point else None)
            track["heights"].append(max(1, y2 - y1))
            track["teams"][observation.get("teamCluster") or "unknown"] += 1
            track["shots"].add(record.get("cameraShotId"))
    return tracks


def _team(track: dict) -> str:
    votes = {team: track["teams"][team] for team in TEAMS if track["teams"][team]}
    return max(votes, key=votes.get) if votes else "unknown"


def _predict(track: dict, key: str, gap_seconds: float, fps: float) -> np.ndarray | None:
    points = [p for p in track[key][-12:] if p is not None]
    if not points:
        return None
    last = np.asarray(points[-1], np.float64)
    if len(points) < 3:
        return last
    velocity = (last - np.asarray(points[0], np.float64)) / (len(points) - 1) * fps
    return last + velocity * min(gap_seconds, 0.8)


def relink(records: list[dict], appearance: dict | None, fps: float, max_gap_seconds: float = 3.0,
           colour_gate: float = 30.0, base_metres: float = 1.5, speed_metres: float = 5.0) -> tuple[dict[str, str], list[dict]]:
    """Return (old id -> surviving id, links). `appearance` maps id -> {"colour": [L, a, b]}."""
    appearance = appearance or {}
    tracks = _tracklets(records)
    ids = list(tracks)
    n = len(ids)
    if n < 2:
        return {}, []
    cost = np.full((n, n), 1e6)
    reasons: dict[tuple[int, int], dict] = {}
    for i, a in enumerate(ids):
        first = tracks[a]
        end = first["frames"][-1]
        for j, b in enumerate(ids):
            second = tracks[b]
            gap = (second["frames"][0] - end) / fps
            if i == j or not 0 < gap <= max_gap_seconds or first["shots"] != second["shots"]:
                continue
            team_a, team_b = _team(first), _team(second)
            if team_a != team_b and "unknown" not in (team_a, team_b):
                continue
            colour_a, colour_b = (appearance.get(k, {}).get("colour") for k in (a, b))
            colour = float(np.linalg.norm(np.subtract(colour_a, colour_b))) if colour_a and colour_b else colour_gate * 0.6
            if colour > colour_gate:
                continue
            metric = first["metres"][-1] is not None and second["metres"][0] is not None
            if metric:
                predicted = _predict(first, "metres", gap, fps)
                offset = float(np.linalg.norm(predicted - np.asarray(second["metres"][0])))
                reach = base_metres + speed_metres * gap
            else:
                predicted = _predict(first, "pixels", gap, fps)
                offset = float(np.linalg.norm(predicted - second["pixels"][0]))
                height = float(np.median(first["heights"][-12:]))
                reach = height * (0.8 + 1.8 * gap)
            if offset > reach:
                continue
            cost[i, j] = offset / reach + colour / colour_gate * 0.6 + gap / max_gap_seconds * 0.4
            reasons[i, j] = {"gapSeconds": round(gap, 2), "offset": round(offset, 2), "unit": "m" if metric else "px", "colourDistance": round(colour, 1)}

    _, assigned, _ = lap.lapjv(cost, extend_cost=True, cost_limit=2.0)
    successor = {i: int(j) for i, j in enumerate(assigned) if j >= 0 and cost[i, j] < 2.0}
    links, id_map = [], {}
    heads = set(successor) - set(successor.values())
    for head in sorted(heads, key=lambda i: tracks[ids[i]]["frames"][0]):
        node = head
        while node in successor:
            following = successor[node]
            id_map[ids[following]] = ids[head]
            links.append({"from": ids[node], "to": ids[following], "into": ids[head],
                          "confidence": round(float(np.clip(1 - cost[node, following] / 2, 0.05, 0.95)), 2), **reasons[node, following]})
            node = following
    return id_map, links


def split_team_changes(records: list[dict], label, fps: float) -> tuple[dict[str, str], dict[str, str]]:
    """Split a track whose shirt colour changes team for about a second: it has jumped to another player.

    `label(observation)` gives the team suggested by that frame's shirt. Observations are relabelled in
    place; returns ({track id: team}, {new id: the id it was split from}).
    """
    series: dict[str, list] = {}
    for record in records:
        for observation in record.get("observations", []):
            if observation.get("class") == "person" and observation.get("id"):
                series.setdefault(observation["id"], []).append((observation, label(observation)))
    numbers = [int(i[1:]) for i in series if i[1:].isdigit()]
    next_number = max(numbers, default=0) + 1
    window, persist = max(1, round(fps / 2)), max(2, round(fps))
    teams: dict[str, str] = {}
    created: dict[str, str] = {}
    for track, items in series.items():
        votes = np.array([[shirt == team for team in TEAMS] for _, shirt in items], np.int64)
        totals = np.vstack([np.zeros(2, np.int64), votes.cumsum(axis=0)])
        low = np.maximum(np.arange(len(items)) - window, 0)
        high = np.minimum(np.arange(len(items)) + window + 1, len(items))
        local = totals[high] - totals[low]
        cuts, current, run = [0], None, 0
        for index, counts in enumerate(local):
            if counts[0] == counts[1]:
                run = 0
                continue
            team = int(counts[1] > counts[0])
            if current is None:
                current = team
            run = run + 1 if team != current else 0
            if run >= persist:
                cuts.append(index - run + 1)
                current, run = team, 0
        for number, (begin, end) in enumerate(zip(cuts, cuts[1:] + [len(items)])):
            counts = votes[begin:end].sum(axis=0)
            team = TEAMS[int(counts.argmax())] if counts.sum() >= 0.4 * (end - begin) else "unknown"
            identifier = track
            if number:
                identifier, next_number = f"P{next_number:04d}", next_number + 1
                created[identifier] = track
            teams[identifier] = team
            for observation, _ in items[begin:end]:
                observation["id"], observation["teamCluster"] = identifier, team
    if created:
        _follow_events(records, created)
    return teams, created


def _follow_events(records: list[dict], created: dict[str, str]) -> None:
    latest: dict[str, str] = {}
    for record in records:
        for observation in record.get("observations", []):
            identifier = observation.get("id")
            if identifier:
                latest[created.get(identifier, identifier)] = identifier
        for event in record.get("events", []):
            if "players" in event:
                event["players"] = [latest.get(p, p) for p in event["players"]]


def apply_id_map(records: list[dict], id_map: dict[str, str]) -> None:
    for record in records:
        for observation in record.get("observations", []):
            if observation.get("id") in id_map:
                observation["originalId"] = observation["id"]
                observation["id"] = id_map[observation["id"]]
        for event in record.get("events", []):
            if "players" in event:
                event["players"] = [id_map.get(p, p) for p in event["players"]]
