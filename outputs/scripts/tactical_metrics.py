#!/usr/bin/env python3
"""Tactical & physical football metrics with Savitzky-Golay smoothing and explicit confidence flags.

Computes:
- Savitzky-Golay smoothed player & ball speeds with physical caps (12 m/s player, 40 m/s ball)
- Per-frame line height, back-line width, team compactness, offside line, and back-line metre connectors
- Distance covered, sprint counts, possession, pass detection, pass network
- Velocity-aware pitch control grid and pressing metric (pressure count + PPDA)
- Per-frame & per-metric confidence levels (`high` | `medium` | `low`) with explicit reasons
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

try:
    from scipy.signal import savgol_filter
except ImportError:
    savgol_filter = None


PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0


def _fallback_savgol_smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Moving-average fallback when scipy is unavailable."""
    if len(values) < 3 or window < 3:
        return values.copy()
    k = min(window, len(values))
    if k % 2 == 0:
        k -= 1
    pad = k // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.ones(k, dtype=np.float64) / k
    return np.convolve(padded, kernel, mode="valid")


def smooth_trajectory_and_speed(
    times: list[float],
    xs: list[float],
    ys: list[float],
    *,
    window: int = 7,
    poly_order: int = 2,
    max_speed_mps: float = 12.0,
    max_gap_seconds: float = 0.5,
) -> dict[str, Any]:
    """Smooth (x, y) positions with Savitzky-Golay and compute physically capped speed (m/s).

    Splits at time gaps > `max_gap_seconds` so missing spans are never bridged.
    Returns smoothed `xs`, `ys`, `vx`, `vy`, `speedMps`, `cappedFlags`, and `outlierCount`.
    """
    n = len(times)
    if n == 0:
        return {"xs": [], "ys": [], "vx": [], "vy": [], "speedMps": [], "capped": [], "outlierCount": 0}
    if n == 1:
        return {"xs": list(xs), "ys": list(ys), "vx": [0.0], "vy": [0.0], "speedMps": [0.0], "capped": [False], "outlierCount": 0}

    smooth_x = np.asarray(xs, dtype=np.float64).copy()
    smooth_y = np.asarray(ys, dtype=np.float64).copy()
    vx = np.zeros(n, dtype=np.float64)
    vy = np.zeros(n, dtype=np.float64)
    speeds = np.zeros(n, dtype=np.float64)
    capped = [False] * n
    outliers = 0

    # Partition into contiguous segments separated by gaps <= max_gap_seconds.
    seg_start = 0
    segments: list[tuple[int, int]] = []
    for i in range(1, n):
        if times[i] - times[i - 1] > max_gap_seconds or times[i] <= times[i - 1]:
            segments.append((seg_start, i))
            seg_start = i
    segments.append((seg_start, n))

    for start, end in segments:
        seg_len = end - start
        sx = smooth_x[start:end]
        sy = smooth_y[start:end]
        st = np.asarray(times[start:end], dtype=np.float64)
        if seg_len >= 5:
            win = min(window, seg_len if seg_len % 2 == 1 else seg_len - 1)
            if win >= max(3, poly_order + 2):
                if savgol_filter is not None:
                    sx = savgol_filter(sx, window_length=win, polyorder=poly_order)
                    sy = savgol_filter(sy, window_length=win, polyorder=poly_order)
                else:
                    sx = _fallback_savgol_smooth(sx, win)
                    sy = _fallback_savgol_smooth(sy, win)
        smooth_x[start:end] = sx
        smooth_y[start:end] = sy

        for k in range(seg_len):
            idx = start + k
            if seg_len == 1:
                continue
            if k == 0:
                dt = st[1] - st[0]
                dx, dy = sx[1] - sx[0], sy[1] - sy[0]
            elif k == seg_len - 1:
                dt = st[-1] - st[-2]
                dx, dy = sx[-1] - sx[-2], sy[-1] - sy[-2]
            else:
                dt = st[k + 1] - st[k - 1]
                dx, dy = sx[k + 1] - sx[k - 1], sy[k + 1] - sy[k - 1]
            if dt <= 1e-6:
                continue
            v_x, v_y = dx / dt, dy / dt
            spd = math.hypot(v_x, v_y)
            if spd > max_speed_mps:
                scale = max_speed_mps / spd
                v_x *= scale
                v_y *= scale
                spd = max_speed_mps
                capped[idx] = True
                outliers += 1
            vx[idx] = v_x
            vy[idx] = v_y
            speeds[idx] = spd

    return {
        "xs": smooth_x.tolist(),
        "ys": smooth_y.tolist(),
        "vx": vx.tolist(),
        "vy": vy.tolist(),
        "speedMps": speeds.tolist(),
        "capped": capped,
        "outlierCount": outliers,
    }


def convex_hull_area(points: list[tuple[float, float]]) -> float:
    """Compute 2D convex hull area in square metres using Andrew's monotone chain."""
    unique = sorted(set((round(p[0], 4), round(p[1], 4)) for p in points))
    if len(unique) < 3:
        return 0.0

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    area = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def compute_team_tactical_shape(
    players: list[dict[str, Any]],
    *,
    defending_goal_x: float = 0.0,
    back_line_count: int = 4,
    max_connector_dist_m: float = 18.0,
) -> dict[str, Any] | None:
    """Compute line height, back-line width, compactness, offside line, and adjacent defender connectors."""
    if not players:
        return None
    xs = [p["x"] for p in players]
    ys = [p["y"] for p in players]
    ordered_by_depth = sorted(players, key=lambda p: abs(p["x"] - defending_goal_x))

    # Exclude goalkeeper (deepest player within 14 m of own goal) when estimating outfield back line.
    outfield = ordered_by_depth
    if len(ordered_by_depth) > back_line_count and abs(ordered_by_depth[0]["x"] - defending_goal_x) <= 14.0:
        outfield = ordered_by_depth[1:]

    back_line = outfield[: min(back_line_count, len(outfield))]
    line_height = float(np.mean([abs(p["x"] - defending_goal_x) for p in back_line])) if back_line else None
    back_line_ys = [p["y"] for p in back_line]
    back_line_width = (max(back_line_ys) - min(back_line_ys)) if len(back_line_ys) >= 2 else 0.0

    # Offside line = second-last defender (including GK).
    offside_player = ordered_by_depth[1] if len(ordered_by_depth) >= 2 else ordered_by_depth[0]
    offside_line_x = float(offside_player["x"])

    # Adjacent back-line pairs sorted top-to-bottom in y for broadcast metre badges (e.g. 5 m, 3 m, 4 m).
    back_sorted_y = sorted(back_line, key=lambda p: p["y"])
    connectors = []
    for left, right in zip(back_sorted_y, back_sorted_y[1:]):
        dist = math.hypot(right["x"] - left["x"], right["y"] - left["y"])
        if dist <= max_connector_dist_m:
            connectors.append({
                "fromId": left["id"],
                "toId": right["id"],
                "distanceMetres": round(dist, 2),
                "fromPixel": left.get("pixel"),
                "toPixel": right.get("pixel"),
            })

    return {
        "playerCount": len(players),
        "lineHeightMetres": round(line_height, 2) if line_height is not None else None,
        "backLineWidthMetres": round(back_line_width, 2),
        "compactnessLengthMetres": round(max(xs) - min(xs), 2),
        "compactnessWidthMetres": round(max(ys) - min(ys), 2),
        "compactnessHullAreaSqMetres": round(convex_hull_area([(p["x"], p["y"]) for p in players]), 1),
        "offsideLineXMetres": round(offside_line_x, 2),
        "backLineIds": [p["id"] for p in back_sorted_y],
        "backLineConnectors": connectors,
    }


def compute_pitch_control_grid(
    players: list[dict[str, Any]],
    *,
    grid_step_m: float = 5.0,
    max_player_speed_mps: float = 7.5,
    reaction_time_s: float = 0.35,
) -> dict[str, Any]:
    """Velocity-aware Spearman-style pitch control grid on a 105 x 68 m pitch."""
    team_a = [p for p in players if p.get("team") == "team-a"]
    team_b = [p for p in players if p.get("team") == "team-b"]
    if not team_a or not team_b:
        return {"teamAControl": None, "teamBControl": None, "gridStepMetres": grid_step_m, "cells": []}

    cols = int(math.ceil(PITCH_LENGTH / grid_step_m))
    rows = int(math.ceil(PITCH_WIDTH / grid_step_m))
    xs = np.array([(c + 0.5) * grid_step_m for c in range(cols)], dtype=np.float64)
    ys = np.array([(r + 0.5) * grid_step_m for r in range(rows)], dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)  # shape (rows, cols)

    def min_tti(group: list[dict[str, Any]]) -> np.ndarray:
        best = np.full(gx.shape, np.inf, dtype=np.float64)
        for p in group:
            px = p["x"] + p.get("vx", 0.0) * reaction_time_s
            py = p["y"] + p.get("vy", 0.0) * reaction_time_s
            dist = np.hypot(gx - px, gy - py)
            tti = reaction_time_s + dist / max_player_speed_mps
            best = np.minimum(best, tti)
        return best

    tti_a = min_tti(team_a)
    tti_b = min_tti(team_b)
    # Smooth logistic conversion of time-to-intercept advantage (seconds) -> probability [0, 1].
    prob_a = 1.0 / (1.0 + np.exp(3.0 * (tti_a - tti_b)))
    mean_a = float(prob_a.mean())
    return {
        "teamAControl": round(mean_a, 4),
        "teamBControl": round(1.0 - mean_a, 4),
        "gridStepMetres": grid_step_m,
        "rows": rows,
        "cols": cols,
        "probTeamA": np.round(prob_a, 3).tolist(),
    }


def compute_match_tactical_analytics(
    frames: list[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full tactical & physical metrics over a Touchline frame sequence.

    Enriches frames in a new structure and returns summary stats, events (passes/sprints),
    pass network, pressing stats, and explicit low-confidence markers.
    """
    cfg = config or {}
    savgol_win = int(cfg.get("savgolWindow", 7))
    savgol_poly = int(cfg.get("savgolPolyOrder", 2))
    max_player_speed = float(cfg.get("maxPlayerSpeedMps", 12.0))
    max_ball_speed = float(cfg.get("maxBallSpeedMps", 40.0))
    sprint_thr = float(cfg.get("sprintSpeedThresholdMps", 7.0))
    sprint_min_dur = float(cfg.get("sprintMinDurationSeconds", 1.0))
    poss_radius = float(cfg.get("possessionRadiusMetres", 2.5))
    pass_min_dist = float(cfg.get("passMinDistanceMetres", 4.0))
    press_radius = float(cfg.get("pressingRadiusMetres", 5.0))
    back_line_n = int(cfg.get("backLinePlayerCount", 4))
    low_conf_min_players = int(cfg.get("lowConfidenceMinPlayers", 6))
    low_conf_max_sens = float(cfg.get("lowConfidenceMaxSensitivityMPerPx", 0.65))

    # 1. Collect per-track trajectories for Savitzky-Golay smoothing.
    track_points: dict[str, list[tuple[int, float, float, float]]] = defaultdict(list)
    ball_points: list[tuple[int, float, float, float]] = []

    for f_pos, frame in enumerate(frames):
        t = float(frame["timeSeconds"])
        for obs in frame.get("observations", []):
            proj = obs.get("projection") or {}
            pt = proj.get("pitchPointMetres")
            if proj.get("status") != "projected" or not isinstance(pt, dict):
                continue
            if obs.get("class") == "ball":
                ball_points.append((f_pos, t, float(pt["x"]), float(pt["y"])))
            elif obs.get("class") == "person" and obs.get("id"):
                track_points[str(obs["id"])].append((f_pos, t, float(pt["x"]), float(pt["y"])))

    smoothed_by_frame_track: dict[tuple[int, str], dict[str, Any]] = {}
    player_stats: dict[str, dict[str, Any]] = {}
    total_speed_outliers = 0

    for track_id, pts in track_points.items():
        pts.sort(key=lambda item: item[1])
        f_indices = [p[0] for p in pts]
        times = [p[1] for p in pts]
        xs = [p[2] for p in pts]
        ys = [p[3] for p in pts]
        sm = smooth_trajectory_and_speed(
            times, xs, ys,
            window=savgol_win,
            poly_order=savgol_poly,
            max_speed_mps=max_player_speed,
        )
        total_speed_outliers += sm["outlierCount"]

        # Distance covered & sprint count from smoothed positions/speeds.
        dist_m = 0.0
        sprints = 0
        sprint_start_t: float | None = None
        for i in range(len(times)):
            smoothed_by_frame_track[(f_indices[i], track_id)] = {
                "x": sm["xs"][i],
                "y": sm["ys"][i],
                "vx": sm["vx"][i],
                "vy": sm["vy"][i],
                "speedMps": sm["speedMps"][i],
                "speedKmh": sm["speedMps"][i] * 3.6,
                "speedCapped": sm["capped"][i],
            }
            if i > 0:
                dt = times[i] - times[i - 1]
                if 0 < dt <= 0.5 and not sm["capped"][i]:
                    step = math.hypot(sm["xs"][i] - sm["xs"][i - 1], sm["ys"][i] - sm["ys"][i - 1])
                    if step / dt <= max_player_speed:
                        dist_m += step
            if sm["speedMps"][i] >= sprint_thr:
                if sprint_start_t is None:
                    sprint_start_t = times[i]
            else:
                if sprint_start_t is not None and (times[i - 1] - sprint_start_t) >= sprint_min_dur:
                    sprints += 1
                sprint_start_t = None
        if sprint_start_t is not None and (times[-1] - sprint_start_t) >= sprint_min_dur:
            sprints += 1

        valid_speeds = [s for s in sm["speedMps"] if s > 0]
        player_stats[track_id] = {
            "id": track_id,
            "samples": len(times),
            "distanceMetres": round(dist_m, 2),
            "sprintCount": sprints,
            "peakSpeedKmh": round(max(sm["speedMps"]) * 3.6, 2) if sm["speedMps"] else 0.0,
            "avgSpeedKmh": round(float(np.mean(valid_speeds)) * 3.6, 2) if valid_speeds else 0.0,
            "avgPositionMetres": [round(float(np.mean(sm["xs"])), 2), round(float(np.mean(sm["ys"])), 2)],
            "speedOutliersCapped": sm["outlierCount"],
        }

    ball_speed_by_frame: dict[int, dict[str, Any]] = {}
    if ball_points:
        ball_points.sort(key=lambda item: item[1])
        bsm = smooth_trajectory_and_speed(
            [b[1] for b in ball_points],
            [b[2] for b in ball_points],
            [b[3] for b in ball_points],
            window=min(5, savgol_win),
            poly_order=min(2, savgol_poly),
            max_speed_mps=max_ball_speed,
        )
        for i, (f_pos, _, _, _) in enumerate(ball_points):
            ball_speed_by_frame[f_pos] = {
                "x": bsm["xs"][i],
                "y": bsm["ys"][i],
                "vx": bsm["vx"][i],
                "vy": bsm["vy"][i],
                "speedMps": bsm["speedMps"][i],
                "speedKmh": bsm["speedMps"][i] * 3.6,
                "capped": bsm["capped"][i],
            }

    # Determine each team's defending goal side from average x across the segment.
    team_xs: dict[str, list[float]] = defaultdict(list)
    for frame in frames:
        for obs in frame.get("observations", []):
            tc = obs.get("teamCluster")
            proj = obs.get("projection") or {}
            pt = proj.get("pitchPointMetres")
            if tc in {"team-a", "team-b"} and proj.get("status") == "projected" and isinstance(pt, dict):
                team_xs[tc].append(float(pt["x"]))
    mean_a_x = float(np.mean(team_xs["team-a"])) if team_xs["team-a"] else 35.0
    mean_b_x = float(np.mean(team_xs["team-b"])) if team_xs["team-b"] else 70.0
    goal_x = {
        "team-a": 0.0 if mean_a_x <= mean_b_x else PITCH_LENGTH,
        "team-b": PITCH_LENGTH if mean_a_x <= mean_b_x else 0.0,
    }

    # 2. Per-frame tactical metrics, possession, passes, pressing, pitch control & confidence.
    per_frame_metrics: list[dict[str, Any]] = []
    possession_frames = {"team-a": 0, "team-b": 0, "contested-or-unknown": 0}
    passes: list[dict[str, Any]] = []
    pass_edges: dict[tuple[str, str], int] = defaultdict(int)
    press_counts: list[int] = []
    defensive_actions = {"team-a": 0, "team-b": 0}
    opponent_passes = {"team-a": 0, "team-b": 0}

    last_possessor: dict[str, Any] | None = None

    for f_pos, frame in enumerate(frames):
        t = float(frame["timeSeconds"])
        frame_players: list[dict[str, Any]] = []
        sensitivities: list[float] = []
        for obs in frame.get("observations", []):
            if obs.get("class") != "person" or not obs.get("id"):
                continue
            tid = str(obs["id"])
            kin = smoothed_by_frame_track.get((f_pos, tid))
            if kin is None:
                continue
            proj = obs.get("projection") or {}
            sens = proj.get("sensitivityMetresPerPixel")
            if isinstance(sens, (int, float)) and math.isfinite(sens):
                sensitivities.append(float(sens))
            team = obs.get("teamCluster") or "unknown"
            if tid in player_stats:
                player_stats[tid]["team"] = team
                if obs.get("displayName"):
                    player_stats[tid]["displayName"] = obs["displayName"]
            frame_players.append({
                "id": tid,
                "team": team,
                "x": kin["x"],
                "y": kin["y"],
                "vx": kin["vx"],
                "vy": kin["vy"],
                "speedKmh": kin["speedKmh"],
                "pixel": obs.get("imageGroundPoint"),
            })

        team_a_players = [p for p in frame_players if p["team"] == "team-a"]
        team_b_players = [p for p in frame_players if p["team"] == "team-b"]
        shape_a = compute_team_tactical_shape(team_a_players, defending_goal_x=goal_x["team-a"], back_line_count=back_line_n)
        shape_b = compute_team_tactical_shape(team_b_players, defending_goal_x=goal_x["team-b"], back_line_count=back_line_n)

        # Ball & possession
        ball_kin = ball_speed_by_frame.get(f_pos)
        possessor = None
        pressing_opponents = 0
        if ball_kin is not None and frame_players:
            nearest = min(frame_players, key=lambda p: math.hypot(p["x"] - ball_kin["x"], p["y"] - ball_kin["y"]))
            dist_to_ball = math.hypot(nearest["x"] - ball_kin["x"], nearest["y"] - ball_kin["y"])
            if dist_to_ball <= poss_radius and nearest["team"] in {"team-a", "team-b"}:
                possessor = {"id": nearest["id"], "team": nearest["team"], "distanceMetres": round(dist_to_ball, 2)}
                possession_frames[nearest["team"]] += 1
                opp_team = "team-b" if nearest["team"] == "team-a" else "team-a"
                pressing_opponents = sum(
                    1
                    for p in frame_players
                    if p["team"] == opp_team and math.hypot(p["x"] - nearest["x"], p["y"] - nearest["y"]) <= press_radius
                )
                press_counts.append(pressing_opponents)
                if pressing_opponents > 0:
                    defensive_actions[opp_team] += 1

                # Detect pass when possession transfers between two different teammates.
                if last_possessor is not None:
                    if last_possessor["team"] == nearest["team"] and last_possessor["id"] != nearest["id"]:
                        pass_dist = math.hypot(nearest["x"] - last_possessor["x"], nearest["y"] - last_possessor["y"])
                        dt_pass = t - last_possessor["timeSeconds"]
                        if pass_dist >= pass_min_dist and 0.12 <= dt_pass <= 5.0:
                            passes.append({
                                "fromId": last_possessor["id"],
                                "toId": nearest["id"],
                                "team": nearest["team"],
                                "startFrame": last_possessor["frameIndex"],
                                "endFrame": frame["frameIndex"],
                                "startTime": last_possessor["timeSeconds"],
                                "endTime": t,
                                "distanceMetres": round(pass_dist, 2),
                                "avgSpeedKmh": round((pass_dist / dt_pass) * 3.6, 1),
                            })
                            pass_edges[(last_possessor["id"], nearest["id"])] += 1
                            opponent_passes[opp_team] += 1
                last_possessor = {
                    "id": nearest["id"],
                    "team": nearest["team"],
                    "x": nearest["x"],
                    "y": nearest["y"],
                    "frameIndex": frame["frameIndex"],
                    "timeSeconds": t,
                }
            else:
                possession_frames["contested-or-unknown"] += 1
        else:
            possession_frames["contested-or-unknown"] += 1

        # Compute pitch control every 5th frame (or when frame count is short) for speed.
        pitch_control = (
            compute_pitch_control_grid(frame_players)
            if (len(frames) <= 100 or f_pos % 5 == 0)
            else None
        )

        # Confidence tagging so HUD never shows false precision.
        low_reasons: list[str] = []
        if len(frame_players) < low_conf_min_players:
            low_reasons.append(f"Only {len(frame_players)} projected players visible (< {low_conf_min_players}).")
        if frame.get("detectionMode") == "interpolated":
            low_reasons.append("Keyframe-interpolated frame.")
        med_sens = float(np.median(sensitivities)) if sensitivities else None
        if med_sens is not None and med_sens > low_conf_max_sens:
            low_reasons.append(f"High projection sensitivity ({med_sens:.2f} m/px).")
        if ball_kin is None:
            low_reasons.append("No ground-projected ball position.")

        confidence = "high" if not low_reasons else ("medium" if len(low_reasons) == 1 and "ball" in low_reasons[0].lower() else "low")

        per_frame_metrics.append({
            "frameIndex": frame["frameIndex"],
            "timeSeconds": t,
            "confidence": confidence,
            "lowConfidenceReasons": low_reasons,
            "projectedPlayers": len(frame_players),
            "teamA": shape_a,
            "teamB": shape_b,
            "ball": {
                "speedKmh": round(ball_kin["speedKmh"], 1),
                "x": round(ball_kin["x"], 2),
                "y": round(ball_kin["y"], 2),
                "capped": ball_kin["capped"],
                "confidence": "low",
                "reason": "Ball ground height is estimated/unverified.",
            } if ball_kin else None,
            "possession": possessor,
            "pressingOpponentsNearBall": pressing_opponents,
            "pitchControl": {
                "teamAControl": pitch_control["teamAControl"],
                "teamBControl": pitch_control["teamBControl"],
            } if pitch_control else None,
            "playerKinematics": {
                p["id"]: {
                    "speedKmh": round(p["speedKmh"], 1),
                    "vx": round(p["vx"], 2),
                    "vy": round(p["vy"], 2),
                }
                for p in frame_players
            },
        })

    # Pass network nodes + edges
    pass_network = {
        "nodes": [
            {
                "id": tid,
                "team": stats.get("team", "unknown"),
                "displayName": stats.get("displayName"),
                "avgPositionMetres": stats["avgPositionMetres"],
            }
            for tid, stats in sorted(player_stats.items())
        ],
        "edges": [
            {"fromId": src, "toId": dst, "count": cnt}
            for (src, dst), cnt in sorted(pass_edges.items(), key=lambda kv: -kv[1])
        ],
    }

    total_poss_known = possession_frames["team-a"] + possession_frames["team-b"]
    return {
        "schema": "touchline-tactical-metrics-1.0",
        "smoothing": {
            "method": "Savitzky-Golay" if savgol_filter is not None else "moving-average-fallback",
            "window": savgol_win,
            "polyOrder": savgol_poly,
            "maxPlayerSpeedMps": max_player_speed,
            "maxBallSpeedMps": max_ball_speed,
            "speedOutliersCapped": total_speed_outliers,
        },
        "summary": {
            "frames": len(frames),
            "trackedPlayers": len(player_stats),
            "possessionShare": {
                "teamA": round(possession_frames["team-a"] / total_poss_known, 4) if total_poss_known else None,
                "teamB": round(possession_frames["team-b"] / total_poss_known, 4) if total_poss_known else None,
                "knownPossessionFrames": total_poss_known,
                "unknownFrames": possession_frames["contested-or-unknown"],
            },
            "passCount": len(passes),
            "avgPressingOpponentsNearBall": round(float(np.mean(press_counts)), 2) if press_counts else None,
            "ppdaEstimate": {
                "teamA": round(opponent_passes["team-a"] / defensive_actions["team-a"], 2) if defensive_actions["team-a"] else None,
                "teamB": round(opponent_passes["team-b"] / defensive_actions["team-b"], 2) if defensive_actions["team-b"] else None,
            },
            "defendingGoalX": goal_x,
        },
        "players": sorted(player_stats.values(), key=lambda p: -p["distanceMetres"]),
        "passes": passes,
        "passNetwork": pass_network,
        "frames": per_frame_metrics,
    }
