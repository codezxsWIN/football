"""Foul suggestions from player motion, falls, stoppages and whistles.

A suggestion needs several signals together:
  1. close contact between opponents (metres if calibrated, else overlapping boxes), AND
  2. a reaction by one of them: sudden deceleration or a fall (box turns wide and short), AND
  3. a consequence: play stops (ball stationary or not live) and/or a whistle within a few seconds.
No single signal produces anything. Whether it was a foul, and by whom, is never decided here.

Falls judged from box shape also occur for slides, crouching, occlusion and tracking errors.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

import numpy as np

from ..schema import TEAMS, TRACKABLE_SHOTS, Frame, Match, distance, make_event

SOURCE = "foul_heuristics"
WHISTLE_SOURCE = "audio_whistle"
NOTE = "Suggestion only. Whether this was a foul, and by which player, is for a human to decide."
CONTACT_M = 1.2
CONTACT_OVERLAP = 0.1  # intersection / smaller box area
PLAYER_HEIGHT_M = 1.8  # pixel-to-metre scale when the video is not calibrated
MAX_CONFIDENCE = 0.8


@dataclass
class _Track:
    times: list = field(default_factory=list)
    points: list = field(default_factory=list)  # metres, or camera-compensated pixels
    shapes: list = field(default_factory=list)  # (height / frame median height, width / height) or None
    scales: list = field(default_factory=list)  # metres per unit of `points`

    def add(self, t, point, shape, scale):
        self.times.append(t)
        self.points.append(point)
        self.shapes.append(shape)
        self.scales.append(scale)

    def nearest(self, t: float, tolerance: float = 0.15) -> int | None:
        i = bisect_left(self.times, t)
        options = [j for j in (i - 1, i) if 0 <= j < len(self.times) and abs(self.times[j] - t) <= tolerance]
        return min(options, key=lambda j: abs(self.times[j] - t)) if options else None

    def between(self, start: float, end: float) -> range:
        return range(bisect_left(self.times, start), bisect_right(self.times, end))

    def speed(self, start: float, end: float) -> float | None:
        a, b = self.nearest(start), self.nearest(end)
        if a is None or b is None or self.times[b] - self.times[a] < 0.3:
            return None
        return distance(self.points[a], self.points[b]) * self.scales[a] / (self.times[b] - self.times[a])


def _foot(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, box[3]


def _camera_shifts(frames: list[Frame]) -> dict[int, tuple[float, float]]:
    """Cumulative image motion per frame, estimated from the median movement of all players."""
    shifts, total, previous = {}, np.zeros(2), {}
    previous_index = None
    for frame in frames:
        current = {p.id: _foot(p.box) for p in frame.players if p.box is not None and p.observed}
        common = [k for k in current if k in previous]
        if previous_index is not None and frame.index - previous_index <= 2 and len(common) >= 4:
            total = total + np.median([np.subtract(current[k], previous[k]) for k in common], axis=0)
        shifts[frame.index] = (float(total[0]), float(total[1]))
        previous, previous_index = current, frame.index
    return shifts


def _build(match: Match, frames: list[Frame]):
    shifts = _camera_shifts(frames)
    tracks: dict[str, _Track] = {}
    ball = _Track()
    for frame in frames:
        heights = [p.box[3] - p.box[1] for p in frame.players if p.box is not None and p.on_field]
        median_height = float(np.median(heights)) if heights else None
        scale = PLAYER_HEIGHT_M / median_height if median_height else None
        dx, dy = shifts[frame.index]
        for p in frame.players:
            if not p.on_field or not p.observed:
                continue
            shape = None
            if p.box is not None and median_height:
                width, height = p.box[2] - p.box[0], p.box[3] - p.box[1]
                if height > 0:
                    shape = (height / median_height, width / height)
            if match.calibrated:
                if p.xy is None:
                    continue
                tracks.setdefault(p.id, _Track()).add(frame.time, p.xy, shape, 1.0)
            elif p.box is not None and scale:
                x, y = _foot(p.box)
                tracks.setdefault(p.id, _Track()).add(frame.time, (x - dx, y - dy), shape, scale)
        b = frame.ball
        if b is not None and b.state == "observed":
            if match.calibrated and b.xy is not None:
                ball.add(frame.time, b.xy, None, 1.0)
            elif not match.calibrated and b.box is not None and scale:
                centre = ((b.box[0] + b.box[2]) / 2 - dx, (b.box[1] + b.box[3]) / 2 - dy)
                ball.add(frame.time, centre, None, scale)
    return tracks, ball


def _contacts(match: Match, frames: list[Frame], contact_m: float) -> list[dict]:
    """Contact episodes between opponents."""
    pairs: dict[tuple, list] = {}
    for frame in frames:
        players = [p for p in frame.players if p.on_field and p.observed and p.team in TEAMS]
        first = [p for p in players if p.team == TEAMS[0]]
        second = [p for p in players if p.team == TEAMS[1]]
        for a in first:
            for b in second:
                if match.calibrated and a.xy is not None and b.xy is not None:
                    measure = distance(a.xy, b.xy)
                    if measure > contact_m:
                        continue
                    mode = "metres"
                elif a.box is not None and b.box is not None:
                    width = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
                    height = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
                    if width <= 0 or height <= 0:
                        continue
                    areas = [(p.box[2] - p.box[0]) * (p.box[3] - p.box[1]) for p in (a, b)]
                    measure = width * height / max(1e-6, min(areas))
                    mean_height = ((a.box[3] - a.box[1]) + (b.box[3] - b.box[1])) / 2
                    # overlapping boxes at different depths are occlusion, not contact
                    if measure < CONTACT_OVERLAP or abs(a.box[3] - b.box[3]) > 0.2 * mean_height:
                        continue
                    mode = "boxOverlap"
                else:
                    continue
                pairs.setdefault((a.id, b.id), []).append((frame.index, frame.time, measure, mode))
    episodes = []
    for players, hits in pairs.items():
        group = [hits[0]]
        for hit in hits[1:] + [None]:
            if hit is not None and hit[1] - group[-1][1] <= 0.5:
                group.append(hit)
                continue
            if len(group) >= 2:
                mode = group[0][3]
                values = [h[2] for h in group if h[3] == mode]
                episodes.append({"players": players, "frame": group[0][0], "start": group[0][1], "end": group[-1][1],
                                 "mode": mode, "measure": min(values) if mode == "metres" else max(values)})
            group = [hit]
    return episodes


def _deceleration(track: _Track, t: float) -> tuple[float, float] | None:
    before = track.speed(t - 0.7, t - 0.1)
    if before is None or before < 3.0:
        return None
    after = [s for s in (track.speed(t + a, t + a + 0.6) for a in (0.1, 0.3, 0.5)) if s is not None]
    if not after or min(after) > 0.4 * before or before - min(after) < 2.0:
        return None
    return before, min(after)


def _fall(track: _Track, t: float) -> bool:
    baseline = [track.shapes[i] for i in track.between(t - 3.0, t - 0.3) if track.shapes[i]]
    if len(baseline) < 5:
        return False
    height, aspect = np.median(np.array(baseline), axis=0)
    run_start = None
    count = 0
    for i in track.between(t - 0.2, t + 2.0):
        shape = track.shapes[i]
        if shape and shape[1] >= max(0.9, 1.7 * aspect) and shape[0] <= 0.7 * height:
            run_start = track.times[i] if run_start is None else run_start
            count += 1
            if count >= 3 and track.times[i] - run_start >= 0.2:
                return True
        else:
            run_start, count = None, 0
    return False


def _ball_still(ball: _Track, start: float, end: float) -> float | None:
    """Start time of a one-second window in [start, end] where the ball stays within 1 m."""
    indices = ball.between(start, end)
    for i in indices:
        window = [j for j in ball.between(ball.times[i], min(end, ball.times[i] + 1.0))]
        if len(window) < 5 or ball.times[window[-1]] - ball.times[i] < 0.8:
            continue
        if all(distance(ball.points[i], ball.points[j]) * ball.scales[i] <= 1.0 for j in window):
            return ball.times[i]
    return None


def _not_live(frames: list[Frame], times: list, start: float, end: float) -> float | None:
    first = None
    for frame in frames[bisect_left(times, start):bisect_right(times, end)]:
        if frame.live is False and frame.live_confidence >= 0.5:
            first = frame.time if first is None else first
            if frame.time - first >= 0.5:
                return first
        else:
            first = None
    return None


def suggest_fouls(match: Match, whistles: list[dict] | None = None, *, contact_m: float = CONTACT_M) -> list[dict]:
    """"foul_suggestion" candidates. `whistles` are whistle events or `detect_whistles` results."""
    frames = [f for f in match.frames if f.shot in TRACKABLE_SHOTS]  # replays would repeat incidents
    if not frames:
        return []
    times = [f.time for f in frames]
    tracks, ball = _build(match, frames)
    heard = sorted((float(w.get("t_video", w.get("start"))), float(w.get("confidence", 0.5)))
                   for w in whistles or [] if w.get("t_video", w.get("start")) is not None)
    found = []
    for contact in _contacts(match, frames, contact_m):
        t = contact["start"]
        slowed, fell = [], []
        for player in contact["players"]:
            track = tracks.get(player)
            if track is None:
                continue
            if change := _deceleration(track, t):
                slowed.append({"player": player, "fromMps": round(change[0], 1), "toMps": round(change[1], 1)})
            if _fall(track, t):
                fell.append(player)
        if not slowed and not fell:
            continue
        stoppage = None
        already_stopped = (_ball_still(ball, t - 2.0, t - 0.2) is not None
                           or _not_live(frames, times, t - 2.0, t - 0.2) is not None)
        if not already_stopped:
            if (still := _ball_still(ball, t + 0.3, t + 5.0)) is not None:
                stoppage = {"kind": "ball_stationary", "t": round(still, 2)}
            elif (dead := _not_live(frames, times, t + 0.3, t + 5.0)) is not None:
                stoppage = {"kind": "not_live", "t": round(dead, 2)}
        near = [(c, wt) for wt, c in heard if t - 0.5 <= wt <= t + 4.0 and c >= 0.3]
        whistle = max(near) if near else None
        if stoppage is None and whistle is None:
            continue
        confidence = (0.2 + 0.15 * bool(slowed) + 0.2 * bool(fell) + 0.1 * bool(stoppage)
                      + (0.2 * min(1.0, whistle[0] / 0.6) if whistle else 0.0))
        if contact["mode"] != "metres":
            confidence *= 0.9
        signals = ["contact"] + [name for name, present in (("deceleration", slowed), ("fall", fell),
                                                            ("stoppage", stoppage), ("whistle", whistle)) if present]
        evidence = {"note": NOTE, "players": list(contact["players"]), "signals": signals,
                    "contactMode": contact["mode"], "contactEndT": round(contact["end"], 2),
                    ("contactDistanceMetres" if contact["mode"] == "metres" else "boxOverlap"): round(contact["measure"], 2)}
        if slowed:
            evidence["deceleration"] = slowed
        if fell:
            evidence["fell"] = fell
        if stoppage:
            evidence["stoppage"] = stoppage
        if whistle:
            evidence["whistle"] = {"t": round(whistle[1], 2), "confidence": whistle[0]}
        found.append(make_event(
            "foul_suggestion", contact["frame"], t, confidence=min(MAX_CONFIDENCE, confidence), evidence=evidence,
            sources=[SOURCE] + ([WHISTLE_SOURCE] if whistle else []),
            event_id=f"foul_suggestion-{contact['frame']}-{contact['players'][0]}-{contact['players'][1]}"))

    kept: list[dict] = []
    for event in sorted(found, key=lambda e: -e["confidence"]):  # one suggestion per incident
        if not any(abs(event["t_video"] - other["t_video"]) <= 3.0
                   and set(event["evidence"]["players"]) & set(other["evidence"]["players"]) for other in kept):
            kept.append(event)
    return sorted(kept, key=lambda e: e["t_video"])
