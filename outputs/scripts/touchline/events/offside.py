"""Possible offside at the instant a pass is played.

At `startFrame` an attacker is in a possible offside position when strictly beyond both the
second-last opponent (the goalkeeper counts) and the ball, inside the opponents' half; level is
onside. The confidence is the probability that all those margins are truly positive, given position
(or calibration) error and timing error, multiplied by the confidence in the attacking direction.
It is always labelled "possible offside": whether the player was actively involved is for a human.

When no defending goalkeeper is identified among the visible players, the keeper is assumed to be
out of shot behind everyone, so the line is the deepest visible defender. This avoids false flags at
the cost of missing some if a visible keeper was classified as an outfield player.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.special import ndtr

from ..schema import PITCH_LENGTH, TEAMS, TRACKABLE_SHOTS, Match, Player, make_event

log = logging.getLogger(__name__)

SOURCE = "offside_geometry"
LABEL = "possible offside"
NOTE = "Position only. A human must judge whether the player was actively involved."
HALF = PITCH_LENGTH / 2
DEFAULT_SIGMA_M = 1.0
DEFAULT_RELATIVE_SPEED = 4.0  # m/s, used when velocities cannot be measured
TIMING_ERROR_S = 0.12
MAX_SPEED = 12.0
EXEMPT_RESTARTS = {"throw_in", "goal_kick", "corner"}


def _depth(xy, direction: int) -> float:
    """Distance from the attackers' own goal line; larger is closer to the opponents' goal."""
    return xy[0] if direction == 1 else PITCH_LENGTH - xy[0]


def _sigma(observation, default: float, interpolated: bool) -> float:
    sigma = observation.sigma if observation.sigma and observation.sigma > 0 else default
    return sigma * (1.5 if interpolated else 1.0)


def _depth_speed(frames: dict, centre: int, player_id, direction: int, fps: float, window_s: float = 0.4) -> float | None:
    """Least-squares velocity along the attack around the pass, or None."""
    reach = max(2, int(round(window_s * fps)))
    times, depths = [], []
    for index in range(centre - reach, centre + reach + 1):
        frame = frames.get(index)
        for player in frame.players if frame else ():
            if player.id == player_id and player.xy is not None and player.observed:
                times.append(frame.time)
                depths.append(_depth(player.xy, direction))
                break
    if len(times) < 3 or times[-1] - times[0] < 0.2:
        return None
    return float(np.clip(np.polyfit(times, depths, 1)[0], -MAX_SPEED, MAX_SPEED))


def _probability(attacker: float, attacker_sigma: float, line: float, line_sigma: float,
                 ball: float, ball_sigma: float) -> float:
    """P(attacker beyond line, beyond ball and past halfway) for independent Gaussian errors."""
    z = np.linspace(-6, 6, 1201)
    weights = np.exp(-0.5 * z * z)
    weights /= weights.sum()
    a = attacker + max(attacker_sigma, 0.01) * z
    return float(np.sum(weights * (a > HALF) * ndtr((a - line) / max(line_sigma, 0.01))
                        * ndtr((a - ball) / max(ball_sigma, 0.01))))


def involved_only(flags: list[dict]) -> tuple[list[dict], int]:
    """Keep the flag for the player the pass went to: standing offside without playing the ball is no offence.

    Other team-mates in an offside position at that pass are listed on the kept event. Returns
    (events, number of passes where only non-receivers were offside).
    """
    by_pass: dict = {}
    for flag in flags:
        by_pass.setdefault((flag["frame"], flag["team"]), []).append(flag)
    kept, dropped = [], 0
    for group in by_pass.values():
        receiver = next((f for f in group if f["evidence"].get("isReceiver")), None)
        if receiver is None:
            dropped += 1
            continue
        receiver["evidence"]["otherPlayersInOffsidePosition"] = [f["player_id"] for f in group if f is not receiver]
        kept.append(receiver)
    return kept, dropped


def detect_offside(match: Match, passes: list[dict], *, timing_error_s: float = TIMING_ERROR_S,
                   default_sigma: float | None = None, min_confidence: float = 0.5,
                   skipped: list | None = None) -> list[dict]:
    """"possible_offside" candidates for passes like {"team", "from", "to", "startFrame"}.

    Passes that cannot be judged are appended to `skipped` as {"pass", "frame", "reason"}.
    A pass dict with restart/kind "throw_in", "goal_kick" or "corner" cannot produce offside.
    """
    def skip(item, reason):
        log.debug("offside: pass at frame %s skipped: %s", item.get("startFrame"), reason)
        if skipped is not None:
            skipped.append({"pass": item, "frame": item.get("startFrame"), "reason": reason})

    if not match.calibrated:
        for item in passes:
            skip(item, "video is not calibrated: no pitch positions to compare")
        return []
    default_sigma = default_sigma or float(match.meta.get("calibrationErrorMetres") or DEFAULT_SIGMA_M)
    frames = {frame.index: frame for frame in match.frames}
    directions: dict = {}
    events = []
    for item in passes:
        team, start = item.get("team"), item.get("startFrame")
        if team not in TEAMS:
            skip(item, "passing team unknown")
            continue
        if str(item.get("restart") or item.get("kind") or "").lower().replace("-", "_") in EXEMPT_RESTARTS:
            skip(item, "no offside offence directly from this restart")
            continue
        frame = frames.get(start)
        if frame is None:
            skip(item, "pass frame not in the analysis")
            continue
        if frame.shot not in TRACKABLE_SHOTS:
            skip(item, f"shot type '{frame.shot}' cannot be used for positions")
            continue
        key = (team, frame.period)
        if key not in directions:
            directions[key] = match.attack_direction(team, frame.period)
        direction, direction_confidence = directions[key]
        if direction_confidence <= 0:
            skip(item, "attacking direction unknown")
            continue

        def depth_of(player: Player) -> float:
            return _depth(player.xy, direction)

        opponent = TEAMS[1] if team == TEAMS[0] else TEAMS[0]
        visible = [p for p in frame.players if p.on_field and p.xy is not None]
        defenders = [p for p in visible if p.team == opponent]
        keeper_seen = any(p.role == "goalkeeper" for p in defenders)
        if not keeper_seen:  # a keeper deep in this half is the defending one, whatever the kit says
            strays = [p for p in visible if p.role == "goalkeeper" and depth_of(p) > 70]
            if strays:
                defenders.append(max(strays, key=depth_of))
                keeper_seen = True
        if len(defenders) < 2:
            skip(item, f"only {len(defenders)} defender(s) visible; the second-last opponent cannot be placed")
            continue
        defenders.sort(key=depth_of, reverse=True)
        if keeper_seen:
            line_player, basis = defenders[1], "second-last opponent (goalkeeper counted)"
        else:
            line_player, basis = defenders[0], "deepest visible defender (goalkeeper not visible, assumed last)"

        passer = next((p for p in visible if p.id == item.get("from")), None)
        if frame.ball is not None and frame.ball.xy is not None:
            ball_depth = _depth(frame.ball.xy, direction)
            ball_sigma = _sigma(frame.ball, default_sigma, frame.ball.state == "interpolated")
            ball_source = "ball"
        elif passer is not None:
            ball_depth = depth_of(passer)
            ball_sigma = float(np.hypot(_sigma(passer, default_sigma, not passer.observed), 0.7))
            ball_source = "passer position (ball not seen)"
        else:
            skip(item, "ball position unknown")
            continue

        line_depth = depth_of(line_player)
        line_sigma = _sigma(line_player, default_sigma, not line_player.observed)
        line_speed = _depth_speed(frames, start, line_player.id, direction, match.fps)
        carrier_speed = None if passer is None else _depth_speed(frames, start, passer.id, direction, match.fps)
        for attacker in visible:
            if attacker.team != team or attacker.id == item.get("from") or attacker in defenders:
                continue
            depth = depth_of(attacker)
            margin_line, margin_ball = depth - line_depth, depth - ball_depth
            if min(margin_line, margin_ball, depth - HALF) <= 1e-6:  # level is onside
                continue
            attacker_sigma = _sigma(attacker, default_sigma, not attacker.observed)
            speed = _depth_speed(frames, start, attacker.id, direction, match.fps)
            line_relative = DEFAULT_RELATIVE_SPEED if speed is None or line_speed is None else abs(speed - line_speed)
            ball_relative = DEFAULT_RELATIVE_SPEED if speed is None or carrier_speed is None else abs(speed - carrier_speed)
            line_timing, ball_timing = timing_error_s * line_relative, timing_error_s * ball_relative
            probability = _probability(depth, attacker_sigma, line_depth, float(np.hypot(line_sigma, line_timing)),
                                       ball_depth, float(np.hypot(ball_sigma, ball_timing)))
            confidence = probability * direction_confidence
            if confidence < min_confidence:
                continue
            evidence = {
                "label": LABEL, "note": NOTE,
                "marginMetres": round(min(margin_line, margin_ball), 2),
                "marginToLineMetres": round(margin_line, 2), "marginToBallMetres": round(margin_ball, 2),
                "attackerSigmaMetres": round(attacker_sigma, 2), "defenderSigmaMetres": round(line_sigma, 2),
                "ballSigmaMetres": round(ball_sigma, 2), "timingErrorS": timing_error_s,
                "relativeSpeedMps": round(line_relative, 2),
                "relativeSpeedMeasured": speed is not None and line_speed is not None,
                "combinedSigmaMetres": round(float(np.sqrt(attacker_sigma ** 2 + line_sigma ** 2 + line_timing ** 2)), 2),
                "probability": round(probability, 3), "attackDirection": direction,
                "attackDirectionConfidence": round(direction_confidence, 3), "lineBasis": basis,
                "lineDefender": line_player.id, "ballSource": ball_source,
                "passFrom": item.get("from"), "passTo": item.get("to"), "isReceiver": attacker.id == item.get("to"),
            }
            events.append(make_event("possible_offside", start, frame.time, team=team, player_id=attacker.id,
                                     confidence=confidence, evidence=evidence, sources=[SOURCE]))
    return events
