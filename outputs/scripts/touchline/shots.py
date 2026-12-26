"""Camera shot type, replay detection and whether the ball is in play. All are candidates with confidence."""
from __future__ import annotations

import numpy as np

from .schema import PITCH_LENGTH, PITCH_WIDTH, TRACKABLE_SHOTS


def classify_frame(grass_share: float, box_heights: list[float], frame_size: tuple[int, int], edge_share: float = 0.0) -> str:
    """panorama | wide | tight | graphics from one frame (replays need context; see mark_replays)."""
    return classify_frame_scored(grass_share, box_heights, frame_size, edge_share)[0]


def classify_frame_scored(grass_share: float, box_heights: list[float], frame_size: tuple[int, int], edge_share: float = 0.0) -> tuple[str, float]:
    """(shot type, confidence). Confidence grows with the distance from the rule's thresholds."""
    width, height = frame_size
    median = float(np.median(box_heights)) / height if box_heights else 0.0

    def score(margin: float) -> float:
        return round(float(min(0.9, max(0.3, 0.5 + 2.5 * margin))), 2)

    if grass_share < 0.12 and (edge_share > 0.12 or not box_heights):
        return "graphics", score(0.12 - grass_share)
    if median > 0.28 or grass_share < 0.2:
        return "tight", score(max(median - 0.28, 0.2 - grass_share))
    if width / height >= 2.2 and grass_share >= 0.25:
        return "panorama", score(min(width / height - 2.2, grass_share - 0.25) + 0.1)
    if median > 0.2 and len(box_heights) < 6:
        return "tight", score(median - 0.2)
    # Few people visible leaves less to judge the zoom level by.
    margin = min(0.28 - median, grass_share - 0.2) - (0.1 if len(box_heights) < 4 else 0.0)
    return "wide", score(margin)


def mark_replays(records: list[dict], overlay: list[bool | None] | None, fps: float) -> list[dict]:
    """Mark whole shots as replays when the scoreboard vanishes or the footage is slow motion.

    `overlay[i]` says whether the broadcast scoreboard was visible at frame i (None if not read). A shot
    is also split where the scoreboard disappears, since a replay can start with a wipe rather than a cut.
    """
    if not records:
        return []
    usually_overlaid = False
    if overlay:
        read = [v for v in overlay if v is not None]
        usually_overlaid = len(read) >= 10 and np.mean(read) > 0.6
    cuts = {index for index in range(1, len(records)) if records[index].get("cameraShotId") != records[index - 1].get("cameraShotId")}
    splits = set(cuts)
    if usually_overlaid:
        splits |= {index for index in range(1, len(records))
                   if overlay[index] is not None and overlay[index - 1] is not None and overlay[index] != overlay[index - 1]}
    edges = [0, *sorted(splits), len(records)]
    found = []
    for begin, end in zip(edges, edges[1:]):
        reasons, confidence = [], 0.0
        graphics = sum(r.get("shotType") == "graphics" for r in records[begin:end]) > (end - begin) / 2
        if usually_overlaid and not graphics:
            values = [v for v in overlay[begin:end] if v is not None]
            after_cut = begin in cuts
            if values and np.mean(values) < 0.2 and begin > 0 and 2 * fps <= end - begin < 45 * fps and (after_cut or (end - begin) >= 3 * fps):
                reasons.append("scoreboard hidden")
                confidence = 0.65 if after_cut else 0.5
        duplicates = [r.get("duplicateFrame", False) for r in records[begin:end]]
        if (end - begin) >= fps and np.mean(duplicates) > 0.3:
            reasons.append("repeated frames (slow motion)")
            confidence = 1 - (1 - confidence) * 0.5
        if reasons:
            for record in records[begin:end]:
                record["shotType"] = "replay"
                record["shotConfidence"] = round(confidence, 2)
            found.append({"startFrame": begin, "endFrame": end - 1, "reasons": reasons, "confidence": round(confidence, 2)})
    return found


def live_states(records: list[dict], fps: float, whistle_times: list[float] = ()) -> dict:
    """Set record['live'] (True/False/None) and record['liveConfidence'] from the ball, shot and whistles."""
    positions: list[np.ndarray | None] = []
    for record in records:
        ball = next((o for o in record.get("observations", []) if o.get("class") == "ball"), None)
        projection = (ball or {}).get("projection") or {}
        point = projection.get("pitchPointMetres") if projection.get("status") in ("projected", "outside-pitch") else None
        if point:
            positions.append(np.array([point["x"], point["y"]]))
        elif ball:
            x1, y1, x2, y2 = ball["boxXYXY"]
            pan = np.asarray(record.get("pan", (0.0, 0.0)))
            heights = [o["boxXYXY"][3] - o["boxXYXY"][1] for o in record["observations"] if o.get("class") == "person"]
            metres_per_pixel = 1.8 / (np.median(heights) if heights else 60)  # rough: a player is about 1.8 m
            positions.append((np.array([(x1 + x2) / 2, (y1 + y2) / 2]) - pan) * metres_per_pixel)
        else:
            positions.append(None)

    window, unseen = int(2 * fps), 0
    dead_since = None  # a ball that went out or stopped and then vanished is probably still dead
    counts = {"live": 0, "dead": 0, "unknown": 0}
    for index, record in enumerate(records):
        position = positions[index]
        unseen = 0 if position is not None else unseen + 1
        state, confidence = None, 0.0
        if record.get("shotType", "unknown") not in TRACKABLE_SHOTS:
            state, confidence = None, 0.0
        elif position is None:
            if unseen <= fps and index:
                state, confidence = records[index - 1].get("live"), records[index - 1].get("liveConfidence", 0.0) * 0.98
            elif dead_since is not None and index - dead_since <= 30 * fps:
                state, confidence = False, 0.4
        else:
            calibrated = any((o.get("projection") or {}).get("status") == "projected" for o in record["observations"])
            outside = calibrated and not (-0.7 <= position[0] <= PITCH_LENGTH + 0.7 and -0.7 <= position[1] <= PITCH_WIDTH + 0.7)
            recent = [p for p in positions[max(0, index - window):index + 1] if p is not None]
            spread = float(np.ptp(np.asarray(recent), axis=0).max()) if len(recent) >= fps else None
            if outside:
                state, confidence = False, 0.7
            elif spread is not None and spread < 0.6:
                state, confidence = False, 0.55
            else:
                state, confidence = True, 0.65 if calibrated else 0.5
        time = record.get("timeSeconds", index / fps)
        if state and any(0 <= time - w <= 4 for w in whistle_times):
            moving = positions[index] is not None and index >= fps and positions[int(index - fps)] is not None and np.linalg.norm(positions[index] - positions[int(index - fps)]) > 3
            if not moving:
                state, confidence = False, 0.6
        record["live"], record["liveConfidence"] = state, round(float(confidence), 2)
        if state is False and position is not None:
            dead_since = index
        elif state:
            dead_since = None
        counts["unknown" if state is None else "live" if state else "dead"] += 1
    return counts
