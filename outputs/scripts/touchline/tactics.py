"""Tactical metrics from calibrated player and ball positions.

Only frames that are not marked dead (``live is False``) and whose shot is trackable are used.
Everything here is an automatic estimate; events are candidates for human review.

Definitions
-----------
* Ball control: the nearest on-field player within about 2 m (slightly wider with position
  uncertainty). A frame is "contested" (no owner) when an opponent is almost as close. Control must
  persist for 0.3 s to count.
* Pass: control moves between team-mates within 5 s, with no stoppage or untracked break. The two
  players are at least 2 m apart (that separation is ``lengthM``) and the ball moves at least 1 m.
  Turnover: control moves to the other team within the same time limits.
* PPDA of X: completed opponent passes starting within 60% of the pitch from the opponent's own goal,
  divided by X's turnovers won there. Challenges, fouls and blocked passes are not detected.
* Compactness: median over frames of the mean distance (m) of visible outfield players to their
  centroid. Needs 7 or more visible outfield players.
* Line height: median distance (m) from the own goal line to the second-deepest visible outfield
  player, so that one dropping player (or an unlabelled goalkeeper) does not set the line.
* Back-line width: median lateral spread (m) of the deepest 3-5 outfield players (the number in the
  estimated back line, otherwise 4).
* Formation: lines clustered from each player's average depth relative to the team centroid. With
  8 or 9 reliably tracked outfield players the numbers add up to less than 10.
* Pitch control: a simple time-to-intercept MODEL (0.7 s reaction at current velocity, then 5 m/s),
  not a measurement. Grids and pass-network positions are oriented with the team attacking +x
  (for pitch control: team-a attacking +x); rows are y, columns are x.
"""
from __future__ import annotations

import math

import numpy as np

from .schema import PITCH_LENGTH, PITCH_WIDTH, TEAMS, TRACKABLE_SHOTS, Match, distance, make_event

CONTROL_RADIUS_M = 2.0
HOLD_S = 0.3
HOLD_GAP_S = 0.4
MAX_TRANSIT_S = 5.0
BREAK_S = 1.0
MIN_PASS_M = 2.0
MIN_BALL_TRAVEL_M = 1.0
PPDA_ZONE = 0.6
MIN_OUTFIELD = 7
MIN_FORMATION_PLAYERS = 8
MIN_CONTROL_PLAYERS = 5
DEFAULT_SIGMA_M = 0.5
GRID_X, GRID_Y = 21, 14
REACTION_S, MAX_SPEED_MS, ARRIVAL_SPREAD_S = 0.7, 5.0, 0.45


def analyse(match: Match) -> dict:
    """Possession, passing, turnovers, pressing, team shape and pitch control."""
    if not match.calibrated:
        return _unavailable("The video is not calibrated, so positions in metres are unavailable.")
    if not match.frames or not match.fps or match.fps <= 0:
        return _unavailable("The match has no frames or no valid frame rate.")
    usable = [f for f in match.frames if f.live is not False and f.shot in TRACKABLE_SHOTS]
    if not any(p.xy is not None and p.on_field and p.team in TEAMS for f in usable for p in f.players):
        return _unavailable("No calibrated on-field team players in live, trackable frames.")

    dt = 1.0 / match.fps
    directions = {(team, period): match.attack_direction(team, period)
                  for team in TEAMS for period in match.periods()}
    stretches = _stretches(usable)

    spells = _spells(usable, stretches, dt)
    passes, pass_details, turnovers, turnover_details = _transitions(spells, usable, directions)
    possession = _possession(spells, usable, dt)
    shape = _Shape(usable, directions, dt)
    pitch_control = _pitch_control(usable, stretches, directions, match.fps)

    events = []
    for item, detail in zip(passes, pass_details):
        events.append(make_event(
            "pass", item["startFrame"], detail["time"], team=item["team"], player_id=item["from"],
            confidence=item["confidence"], sources=["tactics"],
            evidence={"from": item["from"], "to": item["to"], "lengthM": item["lengthM"],
                      "endFrame": item["endFrame"]}))
    for item, detail in zip(turnovers, turnover_details):
        events.append(make_event(
            "turnover", item["frame"], detail["time"], team=item["team"], player_id=detail["winner"],
            confidence=item["confidence"], sources=["tactics"], evidence={"lostBy": detail["loser"]}))
    events.sort(key=lambda e: (e["frame"], e["type"]))

    notes = [
        "Possession, passes and turnovers are inferred from player-ball proximity; they are candidates. "
        "Aerial balls, deflections and players hidden from the camera can cause misses or false events.",
        "Only completed passes are listed; incomplete passes appear only as turnovers.",
        "Team shape uses visible players only; camera framing can bias width, depth and compactness.",
        "Pitch control is a model of who could arrive first, not a measurement.",
        "Offside is not assessed.",
    ]
    if not spells:
        notes.append("No confirmed ball control was found (ball missing, or never held near a player).")
    unknown_live = sum(f.live is None for f in usable) / len(usable)
    if unknown_live > 0.5:
        notes.append("Ball-in-play state is unknown for most frames, so stoppages may be included.")
        possession["confidence"] = round(possession["confidence"] * 0.85, 3)
    for (team, period), (_, confidence) in directions.items():
        if confidence < 0.3:
            notes.append(f"Attack direction of {team} in period {period} is uncertain; line height, formation, "
                         "PPDA zones and map orientation may be mirrored.")

    return {
        "available": True, "reason": None,
        "possession": possession,
        "chains": _chains(spells, passes, usable),
        "passes": passes,
        "passNetwork": {team: _network(team, passes, pass_details) for team in TEAMS},
        "turnovers": turnovers,
        "ppda": {team: _ppda(team, passes, pass_details, turnovers, turnover_details, directions)
                 for team in TEAMS},
        "formation": shape.formation,
        "compactness": shape.compactness,
        "lineHeight": shape.line_height,
        "backLineWidth": shape.back_width,
        "pitchControl": pitch_control,
        "series": shape.series,
        "events": events,
        "notes": notes,
    }


def _unavailable(reason: str) -> dict:
    empty = lambda: {team: {"value": None, "confidence": 0.0} for team in TEAMS}
    return {
        "available": False, "reason": reason,
        "possession": {"value": None, "confidence": 0.0}, "chains": [], "passes": [],
        "passNetwork": {team: {"nodes": [], "edges": []} for team in TEAMS}, "turnovers": [],
        "ppda": {team: {"value": None, "confidence": 0.0, "note": reason} for team in TEAMS},
        "formation": empty(), "compactness": empty(), "lineHeight": empty(), "backLineWidth": empty(),
        "pitchControl": {"value": None, "grid": None, "confidence": 0.0},
        "series": {"time": [], **{team: {"lineHeight": [], "compactness": []} for team in TEAMS}},
        "events": [], "notes": [reason],
    }


def _depth(x: float, direction: int) -> float:
    """Distance from the own goal line for a team attacking in `direction`."""
    return x if direction > 0 else PITCH_LENGTH - x


def _oriented(xy, direction: int) -> tuple[float, float]:
    return (xy[0], xy[1]) if direction > 0 else (PITCH_LENGTH - xy[0], PITCH_WIDTH - xy[1])


def _stretches(usable: list) -> list[int]:
    """Number continuous runs of usable frames; stoppages, long cut-aways and period changes split them."""
    result, current = [], 0
    for i, frame in enumerate(usable):
        if i and (frame.period != usable[i - 1].period or frame.time - usable[i - 1].time > BREAK_S):
            current += 1
        result.append(current)
    return result


# --- ball control, passes, possession ---------------------------------------------------------

def _controller(frame):
    """(player, confidence) for the player controlling the ball in this frame, or None."""
    ball = frame.ball
    if ball is None or ball.xy is None:
        return None
    near = [(distance(p.xy, ball.xy), i, p) for i, p in enumerate(frame.players)
            if p.xy is not None and p.on_field]
    if not near:
        return None
    gap, _, player = min(near)
    combined = math.hypot(DEFAULT_SIGMA_M if player.sigma is None else player.sigma,
                          DEFAULT_SIGMA_M if ball.sigma is None else ball.sigma)
    radius = CONTROL_RADIUS_M + min(0.5 * combined, 1.0)
    if gap > radius or player.team not in TEAMS:
        return None
    margin = max(0.3, 0.5 * combined)
    if any(p.team != player.team and d <= radius and d - gap < margin for d, _, p in near):
        return None
    confidence = ((1 - 0.5 * (gap / radius) ** 2) / (1 + (combined / 2) ** 2)
                  * ball.confidence * (1.0 if ball.state == "observed" else 0.6)
                  * math.sqrt(max(player.confidence, 0.0)) * (1.0 if player.observed else 0.7))
    return player, max(0.0, min(1.0, confidence))


def _spells(usable: list, stretches: list[int], dt: float) -> list[dict]:
    """Confirmed spells of individual ball control, in time order."""
    spells: list[dict] = []
    run = None

    def flush():
        if run is None:
            return
        held = run["end_t"] - run["start_t"] + dt
        if held < HOLD_S - 1e-6 or len(run["scores"]) * dt < 0.6 * HOLD_S:
            return
        previous = spells[-1] if spells else None
        if (previous and previous["id"] == run["id"] and previous["stretch"] == run["stretch"]
                and run["start_t"] - previous["end_t"] <= MAX_TRANSIT_S):
            for key in ("end_t", "end_i", "end_ball", "end_xy"):
                previous[key] = run[key]
            previous["scores"] += run["scores"]
        else:
            spells.append(run)

    for i, frame in enumerate(usable):
        found = _controller(frame)
        if found is None:
            continue
        player, score = found
        if (run and run["id"] == player.id and run["team"] == player.team and run["stretch"] == stretches[i]
                and frame.time - run["end_t"] <= HOLD_GAP_S + 1e-6):
            run.update(end_t=frame.time, end_i=i, end_ball=frame.ball.xy, end_xy=player.xy)
            run["scores"].append(score)
        else:
            flush()
            run = {"id": player.id, "team": player.team, "stretch": stretches[i], "period": frame.period,
                   "start_t": frame.time, "start_i": i, "start_ball": frame.ball.xy, "start_xy": player.xy,
                   "end_t": frame.time, "end_i": i, "end_ball": frame.ball.xy, "end_xy": player.xy,
                   "scores": [score]}
    flush()
    for spell in spells:
        held = spell["end_t"] - spell["start_t"] + dt
        spell["confidence"] = float(np.mean(spell["scores"])) * (0.7 + 0.3 * min(1.0, held))
    return spells


def _linked(a: dict, b: dict) -> bool:
    return a["stretch"] == b["stretch"] and b["start_t"] - a["end_t"] <= MAX_TRANSIT_S


def _transitions(spells: list[dict], usable: list, directions: dict):
    passes, pass_details, turnovers, turnover_details = [], [], [], []
    for a, b in zip(spells, spells[1:]):
        if not _linked(a, b) or a["id"] == b["id"]:
            continue
        between = usable[a["end_i"] + 1:b["start_i"]]
        seen = (sum(f.ball is not None and f.ball.xy is not None and f.ball.state == "observed" for f in between)
                / len(between)) if between else 1.0
        transit = b["start_t"] - a["end_t"]
        confidence = (min(a["confidence"], b["confidence"]) * (0.6 + 0.4 * seen)
                      * (1 - 0.3 * transit / MAX_TRANSIT_S) * 0.9)
        confidence = round(float(min(0.9, max(0.0, confidence))), 3)
        if a["team"] != b["team"]:
            turnovers.append({"team": b["team"], "frame": usable[b["start_i"]].index, "confidence": confidence})
            turnover_details.append({"time": b["start_t"], "period": b["period"], "winner": b["id"],
                                     "loser": a["id"], "ball": b["start_ball"]})
            continue
        length = distance(a["end_xy"], b["start_xy"])
        if length < MIN_PASS_M or distance(a["end_ball"], b["start_ball"]) < MIN_BALL_TRAVEL_M:
            continue
        passes.append({"team": a["team"], "from": a["id"], "to": b["id"],
                       "startFrame": usable[a["end_i"]].index, "endFrame": usable[b["start_i"]].index,
                       "lengthM": round(length, 2), "completed": True, "confidence": confidence})
        direction = directions[(a["team"], a["period"])][0]
        pass_details.append({"time": a["end_t"], "period": a["period"], "origin": a["end_xy"],
                             "fromXY": _oriented(a["end_xy"], direction),
                             "toXY": _oriented(b["start_xy"], direction)})
    return passes, pass_details, turnovers, turnover_details


def _possession(spells: list[dict], usable: list, dt: float) -> dict:
    seconds = {team: 0.0 for team in TEAMS}
    for i, spell in enumerate(spells):
        following = spells[i + 1] if i + 1 < len(spells) else None
        if following and _linked(spell, following):
            seconds[spell["team"]] += following["start_t"] - spell["start_t"]
        else:
            seconds[spell["team"]] += spell["end_t"] - spell["start_t"] + dt
    total = sum(seconds.values())
    if total < 1.0:
        return {"value": None, "confidence": 0.0}
    share = round(100 * seconds[TEAMS[0]] / total, 1)
    covered = min(1.0, total / (len(usable) * dt))
    quality = float(np.mean([s["confidence"] for s in spells]))
    confidence = 0.95 * quality * math.sqrt(covered) * min(1.0, total / 30) ** 0.25
    return {"value": {TEAMS[0]: share, TEAMS[1]: round(100 - share, 1)},
            "confidence": round(float(min(0.95, confidence)), 3)}


def _chains(spells: list[dict], passes: list[dict], usable: list) -> list[dict]:
    groups: list[list[dict]] = []
    for spell in spells:
        if groups and groups[-1][-1]["team"] == spell["team"] and _linked(groups[-1][-1], spell):
            groups[-1].append(spell)
        else:
            groups.append([spell])
    chains = []
    for group in groups:
        start, end = usable[group[0]["start_i"]].index, usable[group[-1]["end_i"]].index
        chains.append({
            "team": group[0]["team"], "startFrame": start, "endFrame": end,
            "passes": sum(p["team"] == group[0]["team"] and start <= p["startFrame"] and p["endFrame"] <= end
                          for p in passes),
            "confidence": round(float(np.mean([s["confidence"] for s in group])), 3),
        })
    return chains


def _network(team: str, passes: list[dict], details: list[dict]) -> dict:
    positions: dict[str, list] = {}
    made: dict[str, int] = {}
    edges: dict[tuple, int] = {}
    for item, detail in zip(passes, details):
        if item["team"] != team:
            continue
        positions.setdefault(item["from"], []).append(detail["fromXY"])
        positions.setdefault(item["to"], []).append(detail["toXY"])
        made[item["from"]] = made.get(item["from"], 0) + 1
        key = (item["from"], item["to"])
        edges[key] = edges.get(key, 0) + 1
    nodes = [{"id": player, "x": round(float(np.mean([p[0] for p in points])), 2),
              "y": round(float(np.mean([p[1] for p in points])), 2), "passes": made.get(player, 0)}
             for player, points in sorted(positions.items())]
    return {"nodes": nodes, "edges": [{"from": a, "to": b, "count": n} for (a, b), n in sorted(edges.items())]}


def _ppda(team, passes, pass_details, turnovers, turnover_details, directions) -> dict:
    opponent = TEAMS[1] if team == TEAMS[0] else TEAMS[0]
    limit = PPDA_ZONE * PITCH_LENGTH

    def in_zone(point, period):
        return _depth(point[0], directions[(opponent, period)][0]) <= limit

    allowed = [p for p, d in zip(passes, pass_details) if p["team"] == opponent and in_zone(d["origin"], d["period"])]
    actions = [t for t, d in zip(turnovers, turnover_details)
               if t["team"] == team and in_zone(d["ball"], d["period"])]
    note = (f"{len(allowed)} opponent passes / {len(actions)} turnovers won in the zone. Only turnovers count as "
            "defensive actions (challenges, fouls and blocks are not detected), so this is not comparable "
            "with published PPDA and tends to read higher.")
    if not actions:
        return {"value": None, "confidence": 0.0, "note": "No defensive action detected in the zone. " + note}
    quality = float(np.mean([e["confidence"] for e in allowed + actions]))
    direction_confidence = min(c for (t, _), (_, c) in directions.items() if t == opponent)
    confidence = 0.5 * quality * min(1.0, len(actions) / 10) * (0.5 + 0.5 * direction_confidence)
    return {"value": round(len(allowed) / len(actions), 2), "confidence": round(float(confidence), 3), "note": note}


# --- team shape -------------------------------------------------------------------------------

def _split_lines(depths: list[float], k: int) -> tuple[float, list[int]]:
    """Optimal 1-D k-means on sorted depths: (sum of squared errors, line sizes from deepest)."""
    n = len(depths)

    def cost(i, j):
        part = depths[i:j]
        mean = sum(part) / len(part)
        return sum((v - mean) ** 2 for v in part)

    best = {(0, 0): (0.0, [])}
    for lines in range(1, k + 1):
        for end in range(lines, n + 1):
            options = [(best[(lines - 1, start)][0] + cost(start, end), best[(lines - 1, start)][1] + [end - start])
                       for start in range(lines - 1, end) if (lines - 1, start) in best]
            best[(lines, end)] = min(options, key=lambda o: o[0])
    return best[(k, n)]


def _centres(depths: list[float], sizes: list[int]) -> list[float]:
    centres, start = [], 0
    for size in sizes:
        centres.append(sum(depths[start:start + size]) / size)
        start += size
    return centres


def _fit_formation(depths: list[float]) -> tuple[list[int], float]:
    """(line sizes, separation score in [0, 1]) choosing three lines unless four fit far better."""
    depths = sorted(depths)
    error, sizes = _split_lines(depths, 3)
    error4, sizes4 = _split_lines(depths, 4)
    centres4 = _centres(depths, sizes4)
    if error4 < 0.4 * error and min(np.diff(centres4)) >= 4.0:
        error, sizes = error4, sizes4
    gap = float(min(np.diff(_centres(depths, sizes))))
    spread = math.sqrt(error / len(depths))
    return sizes, float(np.clip(gap / (spread + 1e-6) / 5, 0.2, 1.0)) * float(np.clip(gap / 8, 0.2, 1.0))


class _Shape:
    """Line height, compactness, back-line width, formation and their once-per-second series."""

    def __init__(self, usable: list, directions: dict, dt: float):
        samples = {team: {"height": [], "compact": [], "width": {3: [], 4: [], 5: []}, "visible": [], "sigma": []}
                   for team in TEAMS}
        relative: dict[tuple, dict] = {}
        eligible: dict[tuple, int] = {}
        buckets: dict[int, dict] = {}
        for frame in usable:
            bucket = buckets.setdefault(int(frame.time + 1e-9),
                                        {team: {"height": [], "compact": []} for team in TEAMS})
            for team in TEAMS:
                players = [p for p in frame.players
                           if p.team == team and p.role == "player" and p.xy is not None]
                if len(players) < MIN_OUTFIELD:
                    continue
                direction = directions[(team, frame.period)][0]
                points = [_oriented(p.xy, direction) for p in players]
                cx = sum(p[0] for p in points) / len(points)
                cy = sum(p[1] for p in points) / len(points)
                compact = sum(math.hypot(x - cx, y - cy) for x, y in points) / len(points)
                ordered = sorted(points)
                height = ordered[1][0]
                data = samples[team]
                data["height"].append(height)
                data["compact"].append(compact)
                for k in (3, 4, 5):
                    lateral = [p[1] for p in ordered[:k]]
                    data["width"][k].append(max(lateral) - min(lateral))
                data["visible"].append(len(players))
                data["sigma"].append(sum(DEFAULT_SIGMA_M if p.sigma is None else p.sigma for p in players)
                                     / len(players))
                bucket[team]["height"].append(height)
                bucket[team]["compact"].append(compact)

                key = (team, frame.period)
                eligible[key] = eligible.get(key, 0) + 1
                per_player = relative.setdefault(key, {})
                for player, (x, _) in zip(players, points):
                    entry = per_player.setdefault(player.id, [0.0, 0])
                    entry[0] += x - cx
                    entry[1] += 1

        self.formation, self.compactness, self.line_height, self.back_width = {}, {}, {}, {}
        for team in TEAMS:
            data = samples[team]
            periods = {}
            for (name, period), per_player in relative.items():
                if name == team:
                    periods[str(period)] = self._formation(per_player, eligible[(name, period)], dt,
                                                           directions[(team, period)][1])
            if periods:
                main = max(periods, key=lambda p: (periods[p]["value"] is not None, eligible[(team, int(p))]))
                self.formation[team] = {**periods[main], "periods": periods}
            else:
                self.formation[team] = {"value": None, "confidence": 0.0, "periods": {}}

            if not data["height"]:
                for target in (self.compactness, self.line_height, self.back_width):
                    target[team] = {"value": None, "confidence": 0.0}
                continue
            coverage = len(data["height"]) / len(usable)
            visible = min(1.0, float(np.mean(data["visible"])) / 10)
            sigma = float(np.mean(data["sigma"]))
            base = 0.95 * math.sqrt(coverage) * visible ** 2 / (1 + (sigma / 2) ** 2)
            direction = min(c for (t, _), (_, c) in directions.items() if t == team)
            back = self.formation[team]["value"]
            back = int(np.clip(int(back.split("-")[0]), 3, 5)) if back else 4
            self.compactness[team] = {"value": round(float(np.median(data["compact"])), 2),
                                      "confidence": round(base, 3)}
            self.line_height[team] = {"value": round(float(np.median(data["height"])), 2),
                                      "confidence": round(base * (0.4 + 0.6 * direction), 3)}
            self.back_width[team] = {"value": round(float(np.median(data["width"][back])), 2),
                                     "confidence": round(base * 0.8, 3), "players": back}

        times = sorted(buckets)
        self.series = {"time": times}
        for team in TEAMS:
            self.series[team] = {
                name: [round(float(np.mean(buckets[t][team][key])), 2) if buckets[t][team][key] else None
                       for t in times]
                for name, key in (("lineHeight", "height"), ("compactness", "compact"))}

    @staticmethod
    def _formation(per_player: dict, frames: int, dt: float, direction_confidence: float) -> dict:
        needed = max(1.0 / dt, 0.3 * frames)
        reliable = sorted((e for e in per_player.values() if e[1] >= needed - 1e-6),
                          key=lambda e: -e[1])[:10]
        if len(reliable) < MIN_FORMATION_PLAYERS:
            return {"value": None, "confidence": 0.0}
        sizes, separation = _fit_formation([total / count for total, count in reliable])
        confidence = (0.7 * separation * (len(reliable) / 10) ** 2 * math.sqrt(float(np.clip(frames * dt / 300, 0.2, 1)))
                      * (0.5 + 0.5 * direction_confidence))
        return {"value": "-".join(str(s) for s in sizes), "confidence": round(float(confidence), 3)}


# --- pitch control ----------------------------------------------------------------------------

def _pitch_control(usable: list, stretches: list[int], directions: dict, fps: float) -> dict:
    xs = (np.arange(GRID_X) + 0.5) * PITCH_LENGTH / GRID_X
    ys = (np.arange(GRID_Y) + 0.5) * PITCH_WIDTH / GRID_Y
    cells = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    lag = max(1, int(round(0.5 * fps)))
    total = np.zeros(len(cells))
    used, seconds, visibility, sigmas, last_second = 0, set(), [], [], None
    for i, frame in enumerate(usable):
        second = int(frame.time + 1e-9)
        seconds.add(second)
        if second == last_second:
            continue
        players = [p for p in frame.players if p.xy is not None and p.on_field and p.team in TEAMS]
        counts = [sum(p.team == team for p in players) for team in TEAMS]
        if min(counts) < MIN_CONTROL_PLAYERS:
            continue
        last_second = second
        # Velocity from about 0.5 s earlier, or later at the start of a stretch.
        j = i - lag if i >= lag and stretches[i - lag] == stretches[i] else min(i + lag, len(usable) - 1)
        other = usable[j]
        elapsed = frame.time - other.time
        previous = {}
        if stretches[j] == stretches[i] and 0.2 <= abs(elapsed) <= 1.0:
            previous = {p.id: p.xy for p in other.players if p.xy is not None}
        position = np.array([p.xy for p in players], dtype=float)
        velocity = np.array([((p.xy[0] - previous[p.id][0]) / elapsed, (p.xy[1] - previous[p.id][1]) / elapsed)
                             if p.id in previous else (0.0, 0.0) for p in players])
        speed = np.linalg.norm(velocity, axis=1, keepdims=True)
        velocity *= np.minimum(1.0, 10.0 / np.maximum(speed, 1e-9))
        reached = position + velocity * REACTION_S
        arrival = REACTION_S + np.linalg.norm(cells[None, :, :] - reached[:, None, :], axis=2) / MAX_SPEED_MS
        is_a = np.array([p.team == TEAMS[0] for p in players])
        lead = arrival[~is_a].min(axis=0) - arrival[is_a].min(axis=0)
        probability = 1.0 / (1.0 + np.exp(-np.clip(lead / ARRIVAL_SPREAD_S, -30, 30)))
        if directions[(TEAMS[0], frame.period)][0] < 0:
            probability = probability[::-1]  # rotate 180 degrees: team-a attacks +x
        total += probability
        used += 1
        visibility.append(min(1.0, min(counts) / 11))
        sigmas.append(np.mean([DEFAULT_SIGMA_M if p.sigma is None else p.sigma for p in players]))
    if not used:
        return {"value": None, "grid": None, "confidence": 0.0}
    grid = total / used
    share = round(float(grid.mean()), 4)
    confidence = (0.6 * math.sqrt(used / len(seconds)) * float(np.mean(visibility))
                  / (1 + (float(np.mean(sigmas)) / 2) ** 2))
    return {"value": {TEAMS[0]: share, TEAMS[1]: round(1 - share, 4)},
            "grid": np.round(grid.reshape(GRID_Y, GRID_X), 3).tolist(),
            "confidence": round(float(confidence), 3)}
