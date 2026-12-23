#!/usr/bin/env python3
"""Broadcast-style tactical overlay renderer for OpenCV video frames.

Draws:
- Team-colored perspective ground ellipses under players' feet (team-a, team-b, GK, referee)
- Dashed distance connectors + rounded metre badges (e.g., 5 m, 3 m, 4 m)
- Floating player name/ID pill + directional movement arrow
- Top translucent HUD bar (LINE HEIGHT, PLAYER SPEED, BACK LINE WIDTH, BALL SPEED)
  with explicit low-confidence markers so HUD never presents false precision
- Optional live 2D minimap/radar synced to the current frame
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


# BGR colors matching broadcast aesthetic
TEAM_COLORS_BGR = {
    "team-a": (72, 92, 232),      # warm red/coral
    "team-b": (212, 198, 92),     # broadcast cyan/teal
    "goalkeeper": (72, 206, 240), # amber/gold
    "referee": (175, 175, 185),   # neutral silver
    "unknown": (110, 227, 183),   # mint green
}


def _draw_rounded_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    radius: int = 8,
    alpha: float = 0.82,
) -> None:
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(img.shape[1] - 1, pt2[0]), min(img.shape[0] - 1, pt2[1])
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    overlay = img[y1:y2 + 1, x1:x2 + 1].copy()
    mask = np.zeros((y2 - y1 + 1, x2 - x1 + 1), dtype=np.uint8)
    w, h = x2 - x1, y2 - y1
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    overlay[mask > 0] = color
    blended = cv2.addWeighted(overlay, alpha, img[y1:y2 + 1, x1:x2 + 1], 1.0 - alpha, 0)
    img[y1:y2 + 1, x1:x2 + 1] = blended


def _draw_dashed_line(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_px: int = 10,
    gap_px: int = 8,
) -> None:
    dist = math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])
    if dist < 2:
        return
    dx = (pt2[0] - pt1[0]) / dist
    dy = (pt2[1] - pt1[1]) / dist
    step = dash_px + gap_px
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash_px)
        p0 = (int(round(pt1[0] + dx * pos)), int(round(pt1[1] + dy * pos)))
        p1 = (int(round(pt1[0] + dx * end)), int(round(pt1[1] + dy * end)))
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)
        pos += step


def draw_ground_ellipse(
    img: np.ndarray,
    box_xyxy: list[int],
    color_bgr: tuple[int, int, int],
    *,
    highlighted: bool = False,
) -> None:
    """Draw a broadcast translucent perspective ellipse under a player's feet."""
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    cx = (x1 + x2) // 2
    cy = y2
    box_w = max(12, x2 - x1)
    rx = max(12, int(round(box_w * (0.72 if highlighted else 0.58))))
    ry = max(5, int(round(rx * 0.34)))

    x0 = max(0, cx - rx - 3)
    y0 = max(0, cy - ry - 3)
    xe = min(img.shape[1], cx + rx + 4)
    ye = min(img.shape[0], cy + ry + 4)
    if xe <= x0 or ye <= y0:
        return
    roi = img[y0:ye, x0:xe]
    layer = roi.copy()
    local_center = (cx - x0, cy - y0)
    cv2.ellipse(layer, local_center, (rx, ry), 0, 0, 360, color_bgr, -1, cv2.LINE_AA)
    cv2.addWeighted(layer, 0.34 if highlighted else 0.26, roi, 0.66 if highlighted else 0.74, 0, roi)
    rim_color = tuple(min(255, int(c + 40)) for c in color_bgr)
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, rim_color, 2 if highlighted else 1, cv2.LINE_AA)


def draw_hud_bar(
    img: np.ndarray,
    *,
    line_height_m: float | None,
    player_label: str,
    player_speed_kmh: float | None,
    back_line_width_m: float | None,
    ball_speed_kmh: float | None,
    confidence: str = "high",
    show_low_confidence: bool = True,
) -> None:
    """Render top translucent 4-column broadcast HUD bar."""
    h, w = img.shape[:2]
    bar_h = max(52, min(86, int(h * 0.095)))
    bar_top = max(8, int(h * 0.015))
    margin_x = max(14, int(w * 0.02))
    _draw_rounded_rect(img, (margin_x, bar_top), (w - margin_x, bar_top + bar_h), (24, 28, 25), radius=8, alpha=0.82)

    low_suffix = " *" if (show_low_confidence and confidence == "low") else ""
    items = [
        ("LINE HEIGHT", f"{line_height_m:.0f} m{low_suffix}" if line_height_m is not None else "n/a"),
        (f"{player_label.upper()} SPEED", f"{player_speed_kmh:.0f} km/h{low_suffix}" if player_speed_kmh is not None else "n/a"),
        ("BACK LINE WIDTH", f"{back_line_width_m:.0f} m{low_suffix}" if back_line_width_m is not None else "n/a"),
        ("BALL SPEED", f"{ball_speed_kmh:.0f} km/h*" if ball_speed_kmh is not None else "n/a"),
    ]
    col_w = (w - 2 * margin_x) / len(items)
    label_scale = max(0.38, min(0.58, w / 2400.0))
    val_scale = max(0.62, min(1.05, w / 1450.0))

    for idx, (label, val) in enumerate(items):
        cx = int(round(margin_x + (idx + 0.5) * col_w))
        if idx > 0:
            div_x = int(round(margin_x + idx * col_w))
            cv2.line(img, (div_x, bar_top + 10), (div_x, bar_top + bar_h - 10), (72, 82, 76), 1, cv2.LINE_AA)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, label_scale, 1)
        cv2.putText(img, label, (cx - lw // 2, bar_top + int(bar_h * 0.34)), cv2.FONT_HERSHEY_SIMPLEX, label_scale, (195, 205, 198), 1, cv2.LINE_AA)
        val_color = (140, 195, 245) if (show_low_confidence and confidence == "low") else (245, 248, 244)
        (vw, vh), _ = cv2.getTextSize(val, cv2.FONT_HERSHEY_SIMPLEX, val_scale, 2)
        cv2.putText(img, val, (cx - vw // 2, bar_top + int(bar_h * 0.80)), cv2.FONT_HERSHEY_SIMPLEX, val_scale, val_color, 2, cv2.LINE_AA)


def draw_minimap_radar(
    img: np.ndarray,
    observations: list[dict[str, Any]],
    *,
    pitch_origin: str = "top-left",
) -> None:
    """Draw a compact synced 2D tactical minimap in the bottom-right corner."""
    h, w = img.shape[:2]
    map_w = max(180, min(320, int(w * 0.22)))
    map_h = int(round(map_w * 68.0 / 105.0))
    pad = max(12, int(w * 0.015))
    x0 = w - map_w - pad
    y0 = h - map_h - pad
    if x0 < 0 or y0 < 0:
        return

    _draw_rounded_rect(img, (x0 - 6, y0 - 6), (x0 + map_w + 6, y0 + map_h + 6), (26, 44, 32), radius=8, alpha=0.84)
    # Pitch outline & halfway line
    cv2.rectangle(img, (x0, y0), (x0 + map_w, y0 + map_h), (210, 224, 212), 1, cv2.LINE_AA)
    cv2.line(img, (x0 + map_w // 2, y0), (x0 + map_w // 2, y0 + map_h), (210, 224, 212), 1, cv2.LINE_AA)
    cv2.circle(img, (x0 + map_w // 2, y0 + map_h // 2), max(8, map_h // 7), (210, 224, 212), 1, cv2.LINE_AA)

    for obs in observations:
        proj = obs.get("projection") or {}
        pt = proj.get("pitchPointMetres")
        if proj.get("status") != "projected" or not isinstance(pt, dict):
            continue
        px = float(pt["x"])
        py = float(pt["y"])
        if pitch_origin == "bottom-left":
            py = 68.0 - py
        mx = x0 + int(round((px / 105.0) * map_w))
        my = y0 + int(round((py / 68.0) * map_h))
        if obs.get("class") == "ball":
            cv2.circle(img, (mx, my), 3, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            color = TEAM_COLORS_BGR.get(obs.get("teamCluster") or "unknown", TEAM_COLORS_BGR["unknown"])
            cv2.circle(img, (mx, my), 4, color, -1, cv2.LINE_AA)
            cv2.circle(img, (mx, my), 4, (20, 24, 20), 1, cv2.LINE_AA)


def render_broadcast_frame(
    frame: np.ndarray,
    frame_record: dict[str, Any],
    frame_metrics: dict[str, Any] | None = None,
    *,
    highlighted_track_id: str | None = None,
    pitch_origin: str = "top-left",
    overlay_config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Render full broadcast-style tactical graphics onto a copy of `frame`."""
    cfg = overlay_config or {}
    out = frame.copy()
    observations = frame_record.get("observations", [])
    kinematics = (frame_metrics or {}).get("playerKinematics", {})

    # Pick highlighted player (explicit or fastest valid tracked player in frame).
    if highlighted_track_id is None and kinematics:
        highlighted_track_id = max(kinematics.keys(), key=lambda tid: kinematics[tid].get("speedKmh", 0.0))

    # 1. Ground ellipses under players' feet.
    if cfg.get("showGroundEllipses", True):
        for obs in observations:
            if obs.get("class") == "ball":
                x1, y1, x2, y2 = obs["boxXYXY"]
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                color = (140, 215, 255) if obs.get("trackState") == "kalman-predicted" else (255, 255, 255)
                cv2.circle(out, (cx, cy), max(6, (x2 - x1) // 2), color, 2, cv2.LINE_AA)
                continue
            color = TEAM_COLORS_BGR.get(obs.get("teamCluster") or "unknown", TEAM_COLORS_BGR["unknown"])
            is_hi = obs.get("id") is not None and obs.get("id") == highlighted_track_id
            draw_ground_ellipse(out, obs["boxXYXY"], color, highlighted=is_hi)

    # 2. Dashed distance connectors + metre pills between defending back-line players.
    if cfg.get("showDistanceConnectors", True) and frame_metrics:
        team_shape = frame_metrics.get("teamB") or frame_metrics.get("teamA")
        for conn in (team_shape or {}).get("backLineConnectors", []):
            p1, p2 = conn.get("fromPixel"), conn.get("toPixel")
            if not p1 or not p2:
                continue
            pt1 = (int(round(p1[0])), int(round(p1[1])))
            pt2 = (int(round(p2[0])), int(round(p2[1])))
            _draw_dashed_line(out, pt1, pt2, (220, 232, 224), thickness=2)
            mx, my = (pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2
            badge = f"{conn['distanceMetres']:.0f} m"
            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            _draw_rounded_rect(out, (mx - tw // 2 - 8, my - th - 8), (mx + tw // 2 + 8, my + 6), (26, 30, 28), radius=6, alpha=0.86)
            cv2.putText(out, badge, (mx - tw // 2, my - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 248, 244), 2, cv2.LINE_AA)

    # 3. Highlighted player name/ID pill + white directional movement arrow.
    highlight_label = "PLAYER"
    highlight_speed = None
    for obs in observations:
        tid = obs.get("id")
        if not tid or tid != highlighted_track_id:
            continue
        highlight_label = obs.get("displayName") or tid
        x1, y1, x2, y2 = obs["boxXYXY"]
        cx = (x1 + x2) // 2
        (tw, th), _ = cv2.getTextSize(highlight_label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        pill_y2 = max(th + 16, y1 - 8)
        _draw_rounded_rect(out, (cx - tw // 2 - 10, pill_y2 - th - 12), (cx + tw // 2 + 10, pill_y2), (24, 28, 26), radius=7, alpha=0.88)
        cv2.putText(out, highlight_label, (cx - tw // 2, pill_y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 250, 246), 2, cv2.LINE_AA)

        kin = kinematics.get(tid)
        if kin:
            highlight_speed = kin.get("speedKmh")
            if cfg.get("showMovementArrows", True):
                vx, vy = float(kin.get("vx", 0.0)), float(kin.get("vy", 0.0))
                speed_mps = math.hypot(vx, vy)
                if speed_mps >= 0.4:
                    scale_px = min(140.0, max(35.0, speed_mps * 18.0))
                    ux, uy = vx / speed_mps, vy / speed_mps
                    if pitch_origin == "bottom-left":
                        uy = -uy
                    end_pt = (int(round(cx + ux * scale_px)), int(round(y2 + uy * scale_px * 0.55)))
                    cv2.arrowedLine(out, (cx, y2), end_pt, (250, 252, 250), 2, cv2.LINE_AA, tipLength=0.18)

    # 4. Top translucent HUD bar.
    if cfg.get("showHudBar", True):
        primary_shape = (frame_metrics or {}).get("teamB") or (frame_metrics or {}).get("teamA") or {}
        ball_info = (frame_metrics or {}).get("ball") or {}
        draw_hud_bar(
            out,
            line_height_m=primary_shape.get("lineHeightMetres"),
            player_label=highlight_label,
            player_speed_kmh=highlight_speed,
            back_line_width_m=primary_shape.get("backLineWidthMetres"),
            ball_speed_kmh=ball_info.get("speedKmh"),
            confidence=(frame_metrics or {}).get("confidence", "low"),
            show_low_confidence=cfg.get("showLowConfidenceMarkers", True),
        )

    # 5. Live 2D minimap/radar.
    if cfg.get("showMinimap", True):
        draw_minimap_radar(out, observations, pitch_origin=pitch_origin)

    return out
