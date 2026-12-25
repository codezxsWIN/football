"""Combine candidate events from different detectors.

Events of compatible types close in time are merged into one. Confidence is raised with a noisy-OR,
1 - product(1 - c), but only across independent sources: events that share a source (for example a
foul suggestion that already used the whistle, and that whistle) contribute only their maximum.
Events of different teams, players, shirt numbers or card colours are never merged.
"""
from __future__ import annotations

import copy

from .cards import card_colour

MAX_CONFIDENCE = 0.99
# Families of compatible types; within a family the earliest listed type names the merged event.
FAMILIES = (
    ("goal", "score_change"),
    ("foul_suggestion", "whistle"),
    ("red_card", "card", "yellow_card"),
    ("possible_offside", "offside_flag"),
)


def _family(kind: str):
    return next((family for family in FAMILIES if kind in family), (kind,))


def _values(event: dict) -> dict:
    evidence = event.get("evidence") or {}
    return {"team": event.get("team"), "player": event.get("player_id"), "jersey": evidence.get("jerseyNumber"),
            "colour": "red" if event.get("type") == "red_card" else card_colour(event)}


def _near(first: dict, second: dict, window_s: float) -> bool:
    gap = second["t_video"] - first["t_video"]
    if abs(gap) <= window_s:
        return True
    # A scoreboard or banner reports late: it may follow the action by up to `lookbackS`.
    for late, other, delay in ((first, second, -gap), (second, first, gap)):
        lookback = (late.get("evidence") or {}).get("lookbackS")
        if (lookback and not (other.get("evidence") or {}).get("lookbackS")
                and not set(late.get("sources", [])) & set(other.get("sources", [])) and 0 <= delay <= lookback):
            return True
    return False


def compatible(first: dict, second: dict, window_s: float) -> bool:
    if _family(first["type"]) != _family(second["type"]) or not _near(first, second, window_s):
        return False
    a, b = _values(first), _values(second)
    if any(a[key] is not None and b[key] is not None and a[key] != b[key] for key in a):
        return False
    evidence_a, evidence_b = first.get("evidence") or {}, second.get("evidence") or {}
    if "decrease" in (evidence_a.get("direction"), evidence_b.get("direction")) and first["type"] != second["type"]:
        return False  # a disallowed goal is not a goal
    players_a, players_b = evidence_a.get("players"), evidence_b.get("players")
    return not (players_a and players_b and not set(players_a) & set(players_b))


def combined_confidence(events: list[dict]) -> tuple[float, int]:
    """(confidence, number of independent evidence groups)."""
    groups: list[tuple[set, float]] = []
    for event in events:
        sources = set(event.get("sources") or ["unknown"])
        best = event["confidence"]
        for group in [g for g in groups if g[0] & sources]:
            sources |= group[0]
            best = max(best, group[1])
            groups.remove(group)
        groups.append((sources, best))
    miss = 1.0
    for _, confidence in groups:
        miss *= 1 - confidence
    return min(MAX_CONFIDENCE, 1 - miss), len(groups)


def _merge(cluster: list[dict]) -> dict:
    family = _family(cluster[0]["type"])
    # Prefer the leading type, then a timestamp that is not delayed by graphics, then confidence.
    primary = min(cluster, key=lambda e: (family.index(e["type"]), bool((e.get("evidence") or {}).get("lookbackS")),
                                          -e["confidence"]))
    timed = min(cluster, key=lambda e: (bool((e.get("evidence") or {}).get("lookbackS")),
                                        e["type"] != primary["type"], -e["confidence"]))
    merged = copy.deepcopy(primary)
    merged["frame"], merged["t_video"] = timed["frame"], timed["t_video"]
    for key in ("team", "player_id", "t_match"):
        if merged.get(key) is None:
            merged[key] = next((e[key] for e in [timed, *cluster] if e.get(key) is not None), None)
    evidence: dict = {}
    for event in sorted(cluster, key=lambda e: e is primary):  # the primary's values win
        evidence.update(copy.deepcopy(event.get("evidence") or {}))
    confidence, independent = combined_confidence(cluster)
    evidence["independentSources"] = independent
    evidence["fusedFrom"] = [{k: copy.deepcopy(e.get(k)) for k in
                              ("id", "type", "frame", "t_video", "confidence", "sources", "evidence")} for e in cluster]
    merged["evidence"] = evidence
    merged["sources"] = list(dict.fromkeys(s for e in cluster for s in e.get("sources", [])))
    merged["confidence"] = round(confidence, 3)
    merged["status"] = "candidate"
    return merged


def fuse(events: list[dict], window_s: float = 5.0) -> list[dict]:
    """Merge compatible candidates. Human-reviewed events (status not "candidate") pass through."""
    reviewed = [copy.deepcopy(e) for e in events if e.get("status", "candidate") != "candidate"]
    clusters: list[list[dict]] = []
    for event in sorted((e for e in events if e.get("status", "candidate") == "candidate"),
                        key=lambda e: (e["t_video"], e["type"])):
        # complete linkage: compatible with every member, so merges cannot chain across time or teams
        options = [c for c in clusters if all(compatible(member, event, window_s) for member in c)]
        if options:
            min(options, key=lambda c: min(abs(m["t_video"] - event["t_video"]) for m in c)).append(event)
        else:
            clusters.append([event])
    fused = [_merge(c) if len(c) > 1 else copy.deepcopy(c[0]) for c in clusters]
    return sorted(fused + reviewed, key=lambda e: e["t_video"])
