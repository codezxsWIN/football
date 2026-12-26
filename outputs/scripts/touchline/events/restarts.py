"""Throw-in, corner, shot and goal candidates from the ball's path on a calibrated pitch.

These work without the optional action-spotting model. They rest on projected ball positions, which
are wrong while the ball is in the air and missing whenever the ball is not seen, so every result is a
candidate with a modest confidence (measured precision in docs/ACCURACY.md). Goal kicks and free kicks
are not detected.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..schema import PITCH_LENGTH, PITCH_WIDTH, TEAMS, TRACKABLE_SHOTS, Match, make_event

GOAL_Y = (30.34, 37.66)
CORNER_RADIUS_M = 3.0
TOUCHLINE_M = 1.0
SHOT_SPEED_MS = 15.0
SHOT_RANGE_M = 25.0
SHOT_MARGIN_M = 5.0  # how far wide of a post a shot may be heading
CONTROL_M = 2.5


def _ball_track(match: Match) -> tuple[np.ndarray, np.ndarray]:
    """(times, [n x 2] ball positions, NaN where unknown) over all frames."""
    times = np.array([f.time for f in match.frames], float)
    xy = np.full((len(match.frames), 2), np.nan)
    for i, frame in enumerate(match.frames):
        if frame.shot in TRACKABLE_SHOTS and frame.ball is not None and frame.ball.xy is not None:
            xy[i] = frame.ball.xy
    return times, xy


def _velocity(xy: np.ndarray, fps: float) -> np.ndarray:
    """Velocity over +/-0.12 s; NaN where either end is missing."""
    k = max(1, int(round(0.12 * fps)))
    out = np.full_like(xy, np.nan)
    if len(xy) > 2 * k:
        out[k:-k] = (xy[2 * k:] - xy[:-2 * k]) * fps / (2 * k)
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _nearest(match: Match, index: int, point: np.ndarray, limit: float = CONTROL_M):
    best, distance = None, limit
    for player in match.frames[index].players:
        if player.xy is not None and player.on_field:
            d = float(np.hypot(player.xy[0] - point[0], player.xy[1] - point[1]))
            if d < distance:
                best, distance = player, d
    return best


def _event(match: Match, kind: str, index: int, confidence: float, player=None, team: str | None = None, **evidence) -> dict:
    frame = match.frames[index]
    team = team if team in TEAMS else (player.team if player is not None and player.team in TEAMS else None)
    return make_event(kind, frame.index, frame.time, team=team, player_id=player.id if player is not None else None,
                      confidence=confidence, sources=["ball_path"], evidence=evidence)


def _restarts_from(match: Match, xy: np.ndarray, zone: np.ndarray, wide: np.ndarray, leave_m: float) -> list[tuple[int, int]]:
    """(last frame at the spot, first frame of the visit) where play restarts from a zone: nothing was
    seen outside the zone's surroundings in the 2 s before (the ball was dead or waiting there), and it
    then moves at least `leave_m` away within 1.5 s."""
    fps = match.fps
    found = []
    seen = np.isfinite(xy).all(axis=1)
    for start, end in _runs(zone):
        before = slice(max(0, start - int(2 * fps)), start)
        if (seen[before] & ~wide[before]).any():
            continue
        last = end - 1
        after = xy[end:end + int(1.5 * fps)]
        after = after[np.isfinite(after).all(axis=1)]
        if not len(after) or np.linalg.norm(after - xy[last], axis=1).max() < leave_m:
            continue
        found.append((last, start))
    return found


def _corners(match: Match, times: np.ndarray, xy: np.ndarray) -> list[dict]:
    corners = np.array([(0.0, 0.0), (0.0, PITCH_WIDTH), (PITCH_LENGTH, 0.0), (PITCH_LENGTH, PITCH_WIDTH)])
    events = []
    for corner in corners:
        distance = np.nan_to_num(np.linalg.norm(xy - corner, axis=1), nan=1e9)
        for last, start in _restarts_from(match, xy, distance <= CORNER_RADIUS_M, distance <= 6.0, 5.0):
            taker = _nearest(match, last, xy[last], 3.0)
            events.append(_event(match, "corner", last, 0.5, taker))
    return events


def _throw_ins(match: Match, times: np.ndarray, xy: np.ndarray) -> list[dict]:
    events = []
    between_corners = np.nan_to_num((xy[:, 0] > 3) & (xy[:, 0] < PITCH_LENGTH - 3)).astype(bool)
    for edge, inward in ((0.0, 1.0), (PITCH_WIDTH, -1.0)):
        depth = np.nan_to_num((xy[:, 1] - edge) * inward, nan=1e9)  # metres infield from this line
        for last, start in _restarts_from(match, xy, (depth <= TOUCHLINE_M) & between_corners, depth <= 3.0, 3.0):
            after = (xy[last:last + int(1.5 * match.fps), 1] - edge) * inward
            if not np.isfinite(after).any() or np.nanmax(after) < 2.0:
                continue
            taker = _nearest(match, last, xy[last], 3.0)
            events.append(_event(match, "throw_in", last, 0.45, taker))
    return events


def _shots(match: Match, times: np.ndarray, xy: np.ndarray, velocity: np.ndarray, direction) -> list[dict]:
    """A fast ball near a goal, heading between the posts (with a margin for misses)."""
    fps = match.fps
    speed = np.hypot(velocity[:, 0], velocity[:, 1])
    events, last = [], -10 * fps
    for i in np.flatnonzero(np.nan_to_num(speed) >= SHOT_SPEED_MS):
        if i - last < 2 * fps:
            continue
        x, y = xy[i]
        vx, vy = velocity[i]
        goal_x = PITCH_LENGTH if vx > 0 else 0.0
        if abs(goal_x - x) > SHOT_RANGE_M or abs(vx) < 1e-6:
            continue
        crossing = y + vy * (goal_x - x) / vx
        if not GOAL_Y[0] - SHOT_MARGIN_M <= crossing <= GOAL_Y[1] + SHOT_MARGIN_M:
            continue
        # Someone must have just struck it.
        back = max(0, i - int(0.4 * fps))
        shooter = next((p for j in range(i, back - 1, -1) if np.isfinite(xy[j]).all() and (p := _nearest(match, j, xy[j]))), None)
        if shooter is None:
            continue
        sign, sure = direction(shooter.team, match.frames[i].period) if shooter.team in TEAMS else (0, 0.0)
        if sure >= 0.3 and (sign > 0) != (goal_x > PITCH_LENGTH / 2):
            continue  # a pass back towards their own goal
        last = i
        events.append(_event(match, "shot", i, 0.35, shooter, speedKmh=round(float(speed[i]) * 3.6), onTarget=bool(GOAL_Y[0] <= crossing <= GOAL_Y[1])))
    return events


def _attacking(direction, goal_x: float, period: int) -> str | None:
    """The team attacking the goal at `goal_x`, when the attack direction is reasonably sure."""
    for team in TEAMS:
        sign, sure = direction(team, period)
        if sure >= 0.3 and (sign > 0) == (goal_x > PITCH_LENGTH / 2):
            return team
    return None


def _goals(match: Match, times: np.ndarray, xy: np.ndarray, shots: list[dict], direction) -> list[dict]:
    """The ball is last seen at a goal mouth, and the next restart is a kick-off from the centre spot."""
    centre = np.array([PITCH_LENGTH / 2, PITCH_WIDTH / 2])
    distance = np.nan_to_num(np.linalg.norm(xy - centre, axis=1), nan=1e9)
    seen = np.flatnonzero(np.isfinite(xy).all(axis=1))
    events = []
    for _, start in _restarts_from(match, xy, distance <= 2.0, distance <= 6.0, 3.0):
        away = seen[(seen < start) & (times[seen] >= times[start] - 120) & (distance[seen] > 6.0)]
        if not len(away):
            continue
        i = int(away[-1])
        x, y = xy[i]
        gap = times[start] - times[i]
        if min(x, PITCH_LENGTH - x) > 6 or not GOAL_Y[0] - 4 <= y <= GOAL_Y[1] + 4 or gap < 5:
            continue
        shot = next((s for s in reversed(shots) if 0 <= times[i] - s["t_video"] <= 4), None)
        team = _attacking(direction, PITCH_LENGTH if x > PITCH_LENGTH / 2 else 0.0, match.frames[i].period)
        events.append(_event(match, "goal", i, 0.5 if shot else 0.35, team=team or (shot["team"] if shot else None),
                             kickOffSeconds=round(float(gap), 1)))
    return events


def detect_restarts(match: Match) -> list[dict]:
    if not match.calibrated or len(match.frames) < 3:
        return []
    times, xy = _ball_track(match)
    if not np.isfinite(xy).any():
        return []
    velocity = _velocity(xy, match.fps)
    direction = lru_cache(maxsize=None)(match.attack_direction)  # each call scans the whole match
    shots = _shots(match, times, xy, velocity, direction)
    events = shots + _corners(match, times, xy) + _throw_ins(match, times, xy) + _goals(match, times, xy, shots, direction)
    return sorted(events, key=lambda e: (e["frame"], e["type"]))
