"""Physical ("pace") metrics from calibrated player tracks.

Method
------
* Only observed samples of on-field players in trackable shots are used; stoppages are included.
  Boxes much shorter than the player's usual height (feet hidden) are treated as gaps.
* A trajectory is cut at gaps longer than 0.2 s, at period changes and at impossible position jumps.
  Nothing is smoothed, differentiated or accumulated across a cut.
* Velocity is the slope of a moving straight-line fit (the first derivative of a quadratic
  Savitzky-Golay filter). The window is 1.0 s, widened up to 2.0 s when the measured jitter is high.
  The half window at each end of a segment holds the nearest full-window velocity.
* The part of the speed caused by measured jitter is removed in quadrature, so a jittery but
  stationary player does not accumulate as much false distance.
* Acceleration is the slope of the (not noise-corrected) smoothed speed over +/-0.2 s.
* Top speed is the highest mean speed over at least 0.5 s (up to 1 s as jitter rises), so a single
  jump cannot set it and the upward bias of a maximum of noisy values is limited, not removed.

Limits: the jitter correction assumes roughly frame-independent noise. Noise that drifts across
frames cannot be removed; it is flagged when detectable, widens distanceSigmaM and lowers confidence,
but slow drift (for example calibration wobble) can be indistinguishable from movement. Smoothing
shortens short sprints and accelerations, more so when tracking is noisy.

Stats fields: ``minutes`` is measured time with a valid speed; ``coverage`` and ``gapSeconds`` are
relative to the whole period/block (time off the pitch is unknown and counts as a gap). For teams
they are in player-seconds against 11 players. ``sprintDistanceM`` is distance inside counted
sprints; ``hsrDistanceM`` is all distance at 19.8 km/h or more, sprints included.
"""
from __future__ import annotations

import math
from array import array

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_coeffs

from .schema import PITCH_LENGTH, PITCH_WIDTH, TEAMS, TRACKABLE_SHOTS, Match

SPRINT_MS = 25.2 / 3.6
HSR_MS = 19.8 / 3.6
MAX_MS = 37.0 / 3.6
ACCEL_MS2 = 3.0
SPRINT_MIN_S = 1.0
ACCEL_MIN_S = 0.5
GAP_MAX_S = 0.2
MIN_SEGMENT_S = 0.5
DEFAULT_SIGMA_M = 0.5
SCALE_SIGMA = 0.02  # assumed relative scale error of the pitch calibration
WINDOW_MIN_S, WINDOW_MAX_S = 1.0, 2.0
TARGET_SPEED_NOISE_MS = 0.2
TEAM_SIZE = 11
BAND_NAMES = ("standing", "walking", "jogging", "running", "highSpeed", "sprinting")
BAND_EDGES_KMH = (0.7, 7.2, 14.4, 19.8, 25.2)
ZONE_NAMES = ("defensive", "middle", "attacking")
HEATMAP_CELL_M = 5
HEATMAP_SHAPE = (math.ceil(PITCH_WIDTH / HEATMAP_CELL_M), math.ceil(PITCH_LENGTH / HEATMAP_CELL_M))
_ON_FIELD = ("player", "goalkeeper")
_INTERVAL_KEYS = ("t", "dt", "speed", "peak", "valid", "period", "x", "y", "sigma", "bias", "var", "sprint",
                  "drift", "correlated")
_EVENT_KINDS = ("sprint", "acceleration", "deceleration", "invalid")


def analyse(match: Match, *, block_minutes: float = 15) -> dict:
    """Per-player and per-team physical metrics. See the module docstring for definitions."""
    if block_minutes <= 0:
        raise ValueError("block_minutes must be positive")
    if not match.calibrated:
        return _unavailable("The video is not calibrated, so positions in metres are unavailable.")
    if not match.frames or not match.fps or match.fps <= 0:
        return _unavailable("The match has no frames or no valid frame rate.")

    tracks, spans = _collect(match)
    if not any(track["data"] for track in tracks.values()):
        return _unavailable("No observed, calibrated positions of on-field players in trackable shots.")

    block_s = block_minutes * 60.0
    durations = {p: end - start + 1.0 / match.fps for p, (start, end) in spans.items()}
    directions = {(team, p): match.attack_direction(team, p) for team in TEAMS for p in spans}

    players, skipped = [], 0
    team_parts: dict[str, list] = {team: [] for team in TEAMS}
    for player_id in sorted(tracks):
        track = tracks[player_id]
        roles = track["roles"]
        on_field = sum(roles.get(r, 0) for r in _ON_FIELD)
        if not track["data"] or on_field * 2 < sum(roles.values()):
            continue
        measured = _measure(track["data"], 1.0 / match.fps)
        if measured is None:
            skipped += 1
            continue
        team = max(track["teams"], key=track["teams"].get) if track["teams"] else "unknown"
        _orient(measured, team, directions)
        _assign_blocks(measured, spans, block_s)
        role = "goalkeeper" if roles.get("goalkeeper", 0) > roles.get("player", 0) else "player"
        players.append(_player_entry(player_id, team, role, measured, durations, block_s))
        if team in TEAMS:
            team_parts[team].append(measured)

    teams, team_periods, team_blocks = {}, {}, {}
    total_duration = sum(durations.values())
    for team in TEAMS:
        merged = _merge(team_parts[team])
        teams[team] = _stats(merged, total_duration, slots=TEAM_SIZE, zones=True)
        team_periods[team] = {str(p): _stats(merged, d, period=p, slots=TEAM_SIZE, zones=True)
                              for p, d in durations.items()}
        team_blocks[team] = [
            {"period": p, "startMinute": _minute(k, block_s),
             "stats": _stats(merged, min(block_s, d - k * block_s), period=p, block=k, slots=TEAM_SIZE, zones=True)}
            for p, d in durations.items() for k in range(math.ceil(d / block_s - 1e-9))]

    players.sort(key=lambda item: (item["team"], item["id"]))
    notes = [
        "Distances cover observed tracking only; gaps are never filled or extrapolated.",
        "Values are estimates from video. distanceSigmaM covers jitter, noise correction and an assumed "
        f"{SCALE_SIGMA:.0%} calibration scale error; it does not cover identity switches or systematic drift.",
        "With jittery tracking, short sprints and accelerations can be missed and top speed reads high "
        "(synthetic tests: roughly +1 to +2.5 km/h for 0.3-1 m frame-independent jitter).",
        "Stoppages are included in physical load; replays, close-ups and graphics are treated as gaps.",
        "Team coverage and gapSeconds are player-seconds against 11 players. Heatmaps are oriented so the "
        "player's team attacks towards +x (rows are y, columns are x).",
    ]
    for (team, period), (_, confidence) in directions.items():
        if confidence < 0.3:
            notes.append(f"Attack direction of {team} in period {period} is uncertain; "
                         "defensive and attacking zones may be swapped.")
    if skipped:
        notes.append(f"{skipped} track(s) had no continuous segment of {MIN_SEGMENT_S} s and were not measured.")
    correlated = sum(p["smoothing"]["correlatedJitter"] for p in players)
    if correlated:
        notes.append(f"{correlated} track(s) show position noise that drifts across frames. It cannot be smoothed "
                     "away: distance and top speed are likely too high, and their confidence is reduced.")
    return {"available": True, "reason": None, "players": players, "teams": teams,
            "teamPeriods": team_periods, "teamBlocks": team_blocks, "notes": notes}


def _unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason, "players": [], "teams": {team: None for team in TEAMS},
            "teamPeriods": {}, "teamBlocks": {}, "notes": [reason]}


def _minute(block: int, block_s: float):
    value = block * block_s / 60.0
    return int(value) if float(value).is_integer() else round(value, 2)


def _truncated(match: Match) -> set[tuple[int, str]]:
    """(frame index, player id) where the box is much shorter than that player's usual one nearby in
    time: the feet are hidden, so the position is wrong (often by several metres on the far side)."""
    heights: dict[str, list] = {}
    for frame in match.frames:
        for p in frame.players:
            if p.box is not None and p.observed:
                heights.setdefault(p.id, []).append((frame.index, p.box[3] - p.box[1]))
    half = max(1, int(round(2 * match.fps)))
    found: set[tuple[int, str]] = set()
    for player_id, series in heights.items():
        values = np.array([h for _, h in series], dtype=float)
        if len(values) >= 5:
            usual = median_filter(values, size=2 * half + 1, mode="nearest")
            found.update((series[i][0], player_id) for i in np.flatnonzero(values < 0.75 * usual))
    return found


def _collect(match: Match):
    """Gather per-track samples (time, period, x, y, sigma, confidence) and the period time spans."""
    hidden_feet = _truncated(match)
    tracks: dict[str, dict] = {}
    spans: dict[int, list[float]] = {}
    for frame in match.frames:
        t, period = frame.time, frame.period
        span = spans.get(period)
        if span is None:
            spans[period] = [t, t]
        else:
            span[0], span[1] = min(span[0], t), max(span[1], t)
        if frame.shot not in TRACKABLE_SHOTS:
            continue
        for p in frame.players:
            track = tracks.get(p.id)
            if track is None:
                track = tracks[p.id] = {"data": array("d"), "roles": {}, "teams": {}}
            role = p.role
            track["roles"][role] = track["roles"].get(role, 0) + 1
            if role not in _ON_FIELD:
                continue
            if p.team in TEAMS:
                track["teams"][p.team] = track["teams"].get(p.team, 0) + 1
            xy = p.xy
            if xy is None or not p.observed or (frame.index, p.id) in hidden_feet:
                continue
            x, y = xy
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            sigma = p.sigma
            track["data"].extend((t, period, x, y, DEFAULT_SIGMA_M if sigma is None else sigma, p.confidence))
    return tracks, dict(sorted(spans.items()))


def _odd_window(seconds: float, step: float, limit: int) -> int:
    n = 2 * int(round(seconds / step / 2)) + 1
    return max(3, min(n, limit if limit % 2 else limit - 1))


def _measure(data: array, nominal_step: float) -> dict | None:
    rows = np.frombuffer(data, dtype=float).reshape(-1, 6)
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    rows = rows[np.concatenate(([True], np.diff(rows[:, 0]) > 1e-9))]
    if len(rows) < 2:
        return None

    # Frame-to-frame jitter from second differences (motion barely contributes to these).
    steps = np.diff(rows[:, 0])
    typical = float(np.median(steps))
    regular = np.abs(steps - typical) < 0.25 * typical
    regular = regular[1:] & regular[:-1]
    quick_jitter = 0.0
    if regular.sum() >= 10:
        second = np.abs(np.diff(rows[:, 2:4], n=2, axis=0))[regular]
        quick_jitter = math.sqrt(float(np.mean((np.median(second, axis=0) * 1.4826) ** 2)) / 6)

    def impossible(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        allowance = MAX_MS * (b[:, 0] - a[:, 0]) + 5 * np.hypot(np.maximum(a[:, 4], quick_jitter),
                                                                 np.maximum(b[:, 4], quick_jitter))
        return np.hypot(b[:, 2] - a[:, 2], b[:, 3] - a[:, 3]) > allowance

    # A single wild sample between two consistent neighbours is dropped rather than splitting the track.
    bad = impossible(rows[:-1], rows[1:])
    lone = np.flatnonzero(bad[:-1] & bad[1:]) + 1
    lone = lone[~impossible(rows[lone - 1], rows[lone + 1])]
    invalid = [(rows[i, 0], rows[i, 1]) for i in lone]
    rows = np.delete(rows, lone, axis=0)

    steps = np.diff(rows[:, 0])
    gap = steps > GAP_MAX_S + 1e-6
    jumps = impossible(rows[:-1], rows[1:]) & ~gap
    invalid += [(rows[i + 1, 0], rows[i + 1, 1]) for i in np.flatnonzero(jumps)]
    cuts = np.flatnonzero(gap | jumps | (np.diff(rows[:, 1]) != 0)) + 1

    segments = []
    for segment in np.split(rows, cuts):
        duration = segment[-1, 0] - segment[0, 0]
        if len(segment) < 3 or duration < MIN_SEGMENT_S - 1e-6:
            continue
        n = max(len(segment), int(round(duration / nominal_step)) + 1)
        dt = duration / (n - 1)
        grid = segment[0, 0] + dt * np.arange(n)
        gx = np.interp(grid, segment[:, 0], segment[:, 2])
        gy = np.interp(grid, segment[:, 0], segment[:, 3])
        index = np.clip(np.rint((segment[:, 0] - segment[0, 0]) / dt).astype(int), 0, n - 1)
        segments.append((segment, grid, gx, gy, index, dt))
    if not segments:
        return None

    jitter, correlated = _residual_jitter(segments, quick_jitter)
    step = float(np.median([s[5] for s in segments]))
    window_s = float(np.clip((12 * jitter ** 2 * step / TARGET_SPEED_NOISE_MS ** 2) ** (1 / 3),
                             WINDOW_MIN_S, WINDOW_MAX_S))

    intervals = {key: [] for key in _INTERVAL_KEYS}
    events = {kind: [] for kind in _EVENT_KINDS}
    events["invalid"] += invalid
    for segment, grid, gx, gy, _, dt in segments:
        _measure_segment(segment, grid, gx, gy, dt, window_s, jitter, correlated, intervals, events)
    result = {key: np.concatenate(value) for key, value in intervals.items()}
    result["events"] = {kind: np.array(value, dtype=float).reshape(-1, 2) for kind, value in events.items()}
    result["jitter"], result["window"], result["drifting"] = jitter, window_s, correlated
    result["confidence"] = np.full(len(result["t"]), float(np.mean(rows[:, 5])))
    return result


def _residual_jitter(segments, fallback: float) -> tuple[float, bool]:
    """(noise level, noise is correlated between frames) from residuals around a 1 s quadratic fit.

    Frame-independent noise leaves residuals that are almost uncorrelated from one frame to the next;
    drifting noise leaves strongly correlated ones, and then the noise level is an under-estimate.
    """
    residuals, leverage = [], []
    product = power = 0.0
    for segment, _, gx, gy, index, dt in segments:
        n = _odd_window(1.0, dt, 10 ** 9)
        if len(gx) < n or n < 5:
            continue
        kernel = savgol_coeffs(n, 2)
        half = n // 2
        inside = (index >= half) & (index < len(gx) - half)
        for axis, grid_values in ((2, gx), (3, gy)):
            fitted = np.correlate(grid_values, kernel, "valid")
            residual = segment[inside, axis] - fitted[index[inside] - half]
            residuals.append(np.abs(residual))
            if len(segment) == len(gx):  # resampled data would look correlated by construction
                product += float(np.dot(residual[1:], residual[:-1]))
                power += float(np.dot(residual, residual))
        leverage.append(kernel[half])
    if not residuals:
        return fallback, False
    # Each axis is estimated separately (projection noise is often much larger in one direction).
    variances = []
    for axis in (residuals[0::2], residuals[1::2]):
        pooled = np.concatenate(axis)
        if not len(pooled):
            return fallback, False
        variances.append((float(np.median(pooled)) * 1.4826) ** 2)
    jitter = math.sqrt(sum(variances) / 2 / (1 - float(np.median(leverage))))
    return jitter, jitter > 0.03 and power > 0 and product / power > 0.2


def _runs(mask: np.ndarray, dt: float, minimum: float) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True intervals lasting at least `minimum` seconds."""
    if not mask.any():
        return []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if (b - a) * dt >= minimum - 1e-6]


def _measure_segment(segment, grid, gx, gy, dt, window_s, jitter, correlated, intervals, events) -> None:
    n = len(grid)
    window = _odd_window(window_s, dt, n)
    half = window // 2
    k = np.arange(-half, half + 1, dtype=float)
    slope = k / (np.sum(k * k) * dt)
    mean = np.full(window, 1.0 / window)
    velocity, smoothed = [], []
    for values in (gx, gy):
        v = np.pad(np.correlate(values, slope, "valid"), half, mode="edge")
        centre = np.correlate(values, mean, "valid")
        offsets = np.arange(1, half + 1) * dt
        position = np.concatenate((centre[0] - v[0] * offsets[::-1], centre, centre[-1] + v[-1] * offsets))
        velocity.append(v)
        smoothed.append(position)
    speed = np.hypot(*velocity)

    # Variance of one velocity component: white noise through the slope filter.
    unit_variance = 12.0 / (window * (window ** 2 - 1) * dt ** 2) * (n / len(segment))
    corrected = np.sqrt(np.maximum(speed ** 2 - 2 * jitter ** 2 * unit_variance, 0.0))
    interval_speed = 0.5 * (corrected[1:] + corrected[:-1])
    valid = (corrected[1:] <= MAX_MS) & (corrected[:-1] <= MAX_MS)
    period = segment[0, 1]
    events["invalid"] += [(t, period) for t in grid[corrected > MAX_MS]]

    lag = max(1, int(round(0.2 / dt)))
    ahead = np.minimum(np.arange(n) + lag, n - 1)
    behind = np.maximum(np.arange(n) - lag, 0)
    acceleration = (speed[ahead] - speed[behind]) / ((ahead - behind) * dt)
    acceleration = 0.5 * (acceleration[1:] + acceleration[:-1])
    for kind, sign in (("acceleration", 1), ("deceleration", -1)):
        for start, _ in _runs((sign * acceleration >= ACCEL_MS2 - 1e-9) & valid, dt, ACCEL_MIN_S):
            events[kind].append((grid[start], period))
    sprint = np.zeros(n - 1, dtype=bool)
    for start, end in _runs((interval_speed >= SPRINT_MS - 1e-9) & valid, dt, SPRINT_MIN_S):
        sprint[start:end] = True
        events["sprint"].append((grid[start], period))

    # Top speed must be held for at least half a second, so a single bad jump cannot set it.
    peak = interval_speed
    span = min(n - 1, int(round(max(0.5, float(np.clip((jitter - 0.05) / 0.25, 0, 1))) / dt)))
    if span > 1:
        box = np.ones(span)
        total = np.convolve(interval_speed * valid, box, "valid")
        count = np.convolve(valid.astype(float), box, "valid")
        left = (span - 1) // 2
        peak = np.pad(total / np.maximum(count, 1), (left, n - 1 - len(total) - left), mode="edge")

    sigma = np.interp(grid[:-1], segment[:, 0], segment[:, 4])
    effective = np.maximum(sigma, jitter)
    bias = speed - corrected
    intervals["t"].append(grid[:-1])
    intervals["dt"].append(np.full(n - 1, dt))
    intervals["speed"].append(interval_speed)
    intervals["peak"].append(peak)
    intervals["valid"].append(valid)
    intervals["period"].append(np.full(n - 1, period))
    intervals["x"].append(0.5 * (smoothed[0][1:] + smoothed[0][:-1]))
    intervals["y"].append(0.5 * (smoothed[1][1:] + smoothed[1][:-1]))
    intervals["sigma"].append(effective)
    intervals["bias"].append(0.5 * (bias[1:] + bias[:-1]) * dt)
    # Random distance error: velocity noise decorrelates over about one smoothing window.
    intervals["var"].append(effective ** 2 * unit_variance * window * dt * dt)
    intervals["sprint"].append(sprint)
    # Drifting noise adds false distance that cannot be corrected, so it widens the uncertainty.
    wander = 3 * jitter if correlated else 0.0
    intervals["drift"].append(wander ** 2 / np.maximum(interval_speed, max(wander, 1e-9)) * dt)
    intervals["correlated"].append(np.full(n - 1, correlated))


def _orient(measured: dict, team: str, directions: dict) -> None:
    """Rotate positions so the player's team attacks towards +x."""
    x, y = measured["x"], measured["y"]
    measured["oriented"] = team in TEAMS
    if team not in TEAMS:
        return
    for period in np.unique(measured["period"]):
        if directions[(team, int(period))][0] < 0:
            mask = measured["period"] == period
            x[mask] = PITCH_LENGTH - x[mask]
            y[mask] = PITCH_WIDTH - y[mask]


def _assign_blocks(measured: dict, spans: dict, block_s: float) -> None:
    def blocks(times: np.ndarray, periods: np.ndarray) -> np.ndarray:
        result = np.zeros(len(times), dtype=int)
        for period, (start, _) in spans.items():
            mask = periods == period
            result[mask] = np.floor((times[mask] - start) / block_s + 1e-9).astype(int)
        return result

    measured["block"] = blocks(measured["t"], measured["period"])
    measured["eventBlocks"] = {kind: blocks(value[:, 0], value[:, 1]) for kind, value in measured["events"].items()}


def _merge(parts: list[dict]) -> dict | None:
    if not parts:
        return None
    merged = {key: np.concatenate([p[key] for p in parts]) for key in _INTERVAL_KEYS + ("block", "confidence")}
    merged["events"] = {k: np.concatenate([p["events"][k] for p in parts]) for k in _EVENT_KINDS}
    merged["eventBlocks"] = {k: np.concatenate([p["eventBlocks"][k] for p in parts]) for k in _EVENT_KINDS}
    return merged


def _stats(data: dict | None, duration: float, *, period: int | None = None, block: int | None = None,
           slots: int = 1, zones: bool = True) -> dict:
    expected = duration * slots
    observed, counts, used = 0.0, {kind: 0 for kind in _EVENT_KINDS}, None
    if data is not None:
        mask = np.ones(len(data["t"]), dtype=bool)
        if period is not None:
            mask &= data["period"] == period
        if block is not None:
            mask &= data["block"] == block
        observed = float(data["dt"][mask].sum())
        used = mask & data["valid"]
        for kind in _EVENT_KINDS:
            event_mask = np.ones(len(data["events"][kind]), dtype=bool)
            if period is not None:
                event_mask &= data["events"][kind][:, 1] == period
            if block is not None:
                event_mask &= data["eventBlocks"][kind] == block
            counts[kind] = int(event_mask.sum())
    coverage = min(1.0, observed / expected) if expected > 0 else 0.0
    gap = round(max(0.0, expected - observed), 2)
    time = float(data["dt"][used].sum()) if used is not None else 0.0
    if time <= 0:
        return {"minutes": 0.0, "distanceM": None, "distanceSigmaM": None, "topSpeedKmh": None,
                "meanSpeedKmh": None, "sprints": None, "sprintDistanceM": None, "hsrDistanceM": None,
                "accelerations": None, "decelerations": None,
                "speedBandsSeconds": {name: None for name in BAND_NAMES},
                "zoneDistanceM": {name: None for name in ZONE_NAMES}, "coverage": round(coverage, 4),
                "gapSeconds": gap, "invalidSamples": counts["invalid"], "confidence": 0.0}

    dt, speed = data["dt"][used], data["speed"][used]
    step_distance = speed * dt
    total = float(step_distance.sum())
    sigma = math.sqrt(float(data["var"][used].sum()) + (0.5 * float(data["bias"][used].sum())) ** 2
                      + float(data["drift"][used].sum()) ** 2 + (SCALE_SIGMA * total) ** 2)
    band = np.digitize(speed * 3.6 + 1e-7, BAND_EDGES_KMH)
    band_seconds = np.bincount(band, weights=dt, minlength=len(BAND_NAMES))
    if zones:
        zone = np.digitize(data["x"][used], (PITCH_LENGTH / 3, 2 * PITCH_LENGTH / 3))
        zone_distance = np.bincount(zone, weights=step_distance, minlength=3)
        zone_values = {name: round(float(v), 2) for name, v in zip(ZONE_NAMES, zone_distance)}
    else:
        zone_values = {name: None for name in ZONE_NAMES}
    noise = float(data["sigma"][used].mean())
    detection = float(np.clip(data["confidence"][used].mean(), 0, 1))
    confidence = 0.95 * coverage / (1 + noise ** 2) * (time / observed) * (0.5 + 0.5 * detection)
    confidence *= 1 - 0.4 * float(data["correlated"][used].mean())
    return {
        "minutes": round(time / 60, 3),
        "distanceM": round(total, 2),
        "distanceSigmaM": round(sigma, 2),
        "topSpeedKmh": round(float(data["peak"][used].max()) * 3.6, 2),
        "meanSpeedKmh": round(total / time * 3.6, 2),
        "sprints": counts["sprint"],
        "sprintDistanceM": round(float(step_distance[data["sprint"][used]].sum()), 2),
        "hsrDistanceM": round(float(step_distance[speed >= HSR_MS - 1e-9].sum()), 2),
        "accelerations": counts["acceleration"],
        "decelerations": counts["deceleration"],
        "speedBandsSeconds": {name: round(float(v), 2) for name, v in zip(BAND_NAMES, band_seconds)},
        "zoneDistanceM": zone_values,
        "coverage": round(coverage, 4),
        "gapSeconds": gap,
        "invalidSamples": counts["invalid"],
        "confidence": round(float(min(0.95, max(0.0, confidence))), 3),
    }


def _player_entry(player_id: str, team: str, role: str, measured: dict, durations: dict, block_s: float) -> dict:
    zones = measured["oriented"]
    overall = _stats(measured, sum(durations.values()), zones=zones)
    periods, blocks, rates = {}, [], []
    elapsed = 0.0
    for period, duration in durations.items():
        if np.any(measured["period"] == period):
            periods[str(period)] = _stats(measured, duration, period=period, zones=zones)
        for k in range(math.ceil(duration / block_s - 1e-9)):
            if not np.any((measured["period"] == period) & (measured["block"] == k)):
                continue
            length = min(block_s, duration - k * block_s)
            stats = _stats(measured, length, period=period, block=k, zones=zones)
            blocks.append({"period": period, "startMinute": _minute(k, block_s), "stats": stats})
            if stats["minutes"] >= min(3.0, block_s / 120):
                rates.append(((elapsed + k * block_s + length / 2) / 900.0, stats["hsrDistanceM"] / stats["minutes"],
                              stats["minutes"], stats["confidence"]))
        elapsed += duration

    grid = np.zeros(HEATMAP_SHAPE)
    used = measured["valid"]
    row = np.clip((measured["y"][used] // HEATMAP_CELL_M).astype(int), 0, HEATMAP_SHAPE[0] - 1)
    column = np.clip((measured["x"][used] // HEATMAP_CELL_M).astype(int), 0, HEATMAP_SHAPE[1] - 1)
    np.add.at(grid, (row, column), measured["dt"][used])
    return {
        "id": player_id, "team": team, "role": role, "overall": overall, "periods": periods, "blocks": blocks,
        "fatigue": _fatigue(rates),
        "heatmap": {"cellMetres": HEATMAP_CELL_M, "seconds": np.round(grid, 2).tolist()},
        "smoothing": {"windowSeconds": round(measured["window"], 2), "jitterM": round(measured["jitter"], 3),
                      "correlatedJitter": bool(measured["drifting"])},
    }


def _fatigue(rates: list[tuple]) -> dict:
    """Weighted trend of high-speed metres per observed minute across blocks (negative = declining)."""
    if len(rates) < 3:
        return {"trendPercentPer15Min": None, "confidence": 0.0,
                "note": f"Not enough data: {len(rates)} block(s) with enough observed time, 3 needed."}
    x, y, weight, confidence = (np.array(column) for column in zip(*rates))
    mean_x, mean_y = np.average(x, weights=weight), np.average(y, weights=weight)
    spread = float(np.sum(weight * (x - mean_x) ** 2))
    if mean_y < 1.0 or spread <= 0:
        return {"trendPercentPer15Min": None, "confidence": 0.0,
                "note": "Too little high-speed running (under 1 m per observed minute) for a meaningful trend."}
    slope = float(np.sum(weight * (x - mean_x) * (y - mean_y))) / spread
    return {"trendPercentPer15Min": round(float(slope / mean_y * 100), 2),
            "confidence": round(float(min(0.6, 0.15 * (len(rates) - 1)) * confidence.mean()), 3),
            "note": "Change in high-speed metres per observed minute. Game state, tactics, role changes and "
                    "camera coverage also affect this; it is not a fitness measurement."}
