"""Camera shot type, replay detection and whether the ball is in play. All are candidates with confidence."""
from __future__ import annotations

import numpy as np

from .schema import PITCH_LENGTH, PITCH_WIDTH, TRACKABLE_SHOTS


def classify_frame(grass_share: float, box_heights: list[float], frame_size: tuple[int, int], edge_share: float = 0.0) -> str:
    """panorama | wide | tight | graphics from one frame (replays need context; see mark_replays)."""
    width, height = frame_size
    median = float(np.median(box_heights)) / height if box_heights else 0.0
    if grass_share < 0.12 and (edge_share > 0.12 or not box_heights):
        return "graphics"
    if median > 0.28 or grass_share < 0.2:
        return "tight"
    if width / height >= 2.2 and grass_share >= 0.25:
        return "panorama"
    if median > 0.2 and len(box_heights) < 6:
        return "tight"
    return "wide"


def mark_replays(records: list[dict], overlay: list[bool | None] | None, fps: float) -> list[dict]:
    """Mark whole shots as replays when the scoreboard vanishes or the footage is slow motion.

    `overlay[i]` says whether the broadcast scoreboard was visible at frame i (None if not read).
    """
    if not records:
        return []
    segments: list[tuple[int, int]] = []
    start = 0
    for index in range(1, len(records) + 1):
        if index == len(records) or records[index].get("cameraShotId") != records[start].get("cameraShotId"):
            segments.append((start, index))
            start = index
    usually_overlaid = False
    if overlay:
        read = [v for v in overlay if v is not None]
        usually_overlaid = len(read) >= 10 and np.mean(read) > 0.6
    found = []
    for begin, end in segments:
        reasons, confidence = [], 0.0
        if usually_overlaid:
            values = [v for v in overlay[begin:end] if v is not None]
            if values and np.mean(values) < 0.2 and begin > 0 and (end - begin) / fps < 45:
                reasons.append("scoreboard hidden")
                confidence = 0.65
        duplicates = [r.get("duplicateFrame", False) for r in records[begin:end]]
        if (end - begin) >= fps and np.mean(duplicates) > 0.3:
            reasons.append("repeated frames (slow motion)")
            confidence = 1 - (1 - confidence) * 0.5
        if reasons:
            for record in records[begin:end]:
                record["shotType"] = "replay"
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
