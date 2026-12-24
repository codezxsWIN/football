#!/usr/bin/env python3
"""Broadcast moving-camera hybrid homography tracker and shot classifier.

Combines periodic pitch-line/keypoint re-anchoring with player-masked optical flow,
a four-class shot classifier (wide, tight, replay, graphics), and Touchline's luma
cut guard so only wide live shots project onto the pitch and cuts never carry stale
homographies.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np


PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0


def luma_signature(frame: np.ndarray) -> np.ndarray:
    """Compute the 32x18 float32 grayscale signature used by Touchline's cut guard."""
    small = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return gray.astype(np.float32)


def is_luma_cut(
    previous_sig: np.ndarray | None,
    current_sig: np.ndarray,
    mean_threshold: float = 34.0,
    changed_fraction_threshold: float = 0.32,
) -> tuple[bool, float, float]:
    """Reuse Touchline's coarse luma cut guard; returns (is_cut, mean_diff, changed_frac)."""
    if previous_sig is None:
        return False, 0.0, 0.0
    diff = np.abs(current_sig - previous_sig)
    mean_diff = float(diff.mean())
    changed_frac = float((diff >= 28.0).mean())
    return (mean_diff >= mean_threshold and changed_frac >= changed_fraction_threshold), mean_diff, changed_frac


def compute_green_pitch_ratio(frame: np.ndarray) -> float:
    """Fraction of pixels falling in turf-green HSV range."""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 35)
    return float(mask.mean())


def classify_shot(
    frame: np.ndarray,
    person_boxes_xyxy: list[list[int]] | None = None,
    *,
    previous_luma: np.ndarray | None = None,
    min_wide_green_ratio: float = 0.28,
    max_tight_median_box_height_frac: float = 0.28,
    min_wide_player_count: int = 4,
    graphics_edge_density_threshold: float = 0.22,
    replay_transition_active: bool = False,
) -> dict[str, Any]:
    """Classify a broadcast frame into wide | tight | replay | graphics.

    Only `wide` shots should be projected onto pitch coordinates.
    """
    height, width = frame.shape[:2]
    green_ratio = compute_green_pitch_ratio(frame)
    small_gray = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(small_gray, 80, 180)
    edge_density = float((edges > 0).mean())

    boxes = person_boxes_xyxy or []
    box_heights = [max(0, b[3] - b[1]) / max(1, height) for b in boxes if len(b) == 4]
    median_box_h = float(np.median(box_heights)) if box_heights else 0.0
    player_count = len(box_heights)

    cur_sig = luma_signature(frame)
    cut, mean_diff, changed_frac = is_luma_cut(previous_luma, cur_sig)

    # Check replay wipe / high-intensity transition banner or explicit replay flag
    bright_wipe = float((small_gray >= 235).mean()) >= 0.45
    if replay_transition_active or (cut and bright_wipe):
        shot_type = "replay"
        reason = "Replay transition or bright wipe detected."
    elif green_ratio < 0.14 or (green_ratio < min_wide_green_ratio and edge_density >= graphics_edge_density_threshold):
        shot_type = "graphics"
        reason = f"Low pitch turf ratio ({green_ratio:.2f}) or heavy overlay graphics (edge density {edge_density:.2f})."
    elif median_box_h > max_tight_median_box_height_frac or (green_ratio >= 0.14 and player_count > 0 and player_count < min_wide_player_count and median_box_h > 0.18):
        shot_type = "tight"
        reason = f"Close-up player framing (median box height {median_box_h:.2f} of frame, {player_count} detections)."
    elif green_ratio >= min_wide_green_ratio:
        shot_type = "wide"
        reason = f"Wide pitch view (green ratio {green_ratio:.2f}, {player_count} detections)."
    else:
        shot_type = "tight"
        reason = f"Insufficient pitch turf visibility ({green_ratio:.2f}) for wide projection."

    return {
        "shotType": shot_type,
        "projectable": shot_type == "wide",
        "greenRatio": round(green_ratio, 4),
        "edgeDensity": round(edge_density, 4),
        "medianBoxHeightFraction": round(median_box_h, 4),
        "playerCount": player_count,
        "lumaCut": cut,
        "lumaMeanDiff": round(mean_diff, 3),
        "lumaChangedFraction": round(changed_frac, 4),
        "reason": reason,
    }


def build_player_mask(
    frame_shape: tuple[int, int],
    boxes_xyxy: list[list[int]],
    padding_px: int = 10,
) -> np.ndarray:
    """Build a uint8 feature-tracking mask (255=background/pitch, 0=masked players/ball)."""
    height, width = frame_shape[:2]
    mask = np.full((height, width), 255, dtype=np.uint8)
    for box in boxes_xyxy:
        if len(box) != 4:
            continue
        x1 = max(0, int(box[0]) - padding_px)
        y1 = max(0, int(box[1]) - padding_px)
        x2 = min(width, int(box[2]) + padding_px)
        y2 = min(height, int(box[3]) + padding_px)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 0
    return mask


def detect_pitch_line_anchors(frame: np.ndarray) -> dict[str, Any]:
    """Detect pitch turf boundary & dominant white field lines for homography re-anchoring.

    Returns detected line segments and candidate corner intersections when a full/wide
    pitch quadrilateral is visible. Works standalone without external weights; a
    YOLO-Pose pitch-keypoint model can also be plugged into HybridHomographyTracker.
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    turf = ((hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 35)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    turf = cv2.morphologyEx(turf, cv2.MORPH_CLOSE, kernel)

    white = ((hsv[:, :, 1] <= 75) & (hsv[:, :, 2] >= 165)).astype(np.uint8) * 255
    dilated_turf = cv2.dilate(turf, kernel, iterations=2)
    pitch_lines = cv2.bitwise_and(white, dilated_turf)
    edges = cv2.Canny(pitch_lines, 50, 150)
    raw_lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=max(30, width // 25), maxLineGap=20)
    lines = [] if raw_lines is None else [line[0].tolist() for line in raw_lines]

    # Estimate convex hull of largest turf region as a coarse fallback anchor quad.
    contours, _ = cv2.findContours(turf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quad = None
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) >= 0.2 * width * height:
            hull = cv2.convexHull(largest)
            eps = 0.02 * cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, eps, True)
            if len(approx) == 4:
                pts = approx.reshape(4, 2).astype(np.float64)
                # Order TL, TR, BR, BL
                s = pts.sum(axis=1)
                d = np.diff(pts, axis=1).reshape(-1)
                quad = np.asarray([
                    pts[int(np.argmin(s))],
                    pts[int(np.argmin(d))],
                    pts[int(np.argmax(s))],
                    pts[int(np.argmax(d))],
                ], dtype=np.float64)

    return {
        "lineCount": len(lines),
        "lines": lines[:64],
        "turfQuad": quad.tolist() if quad is not None else None,
    }


def estimate_frame_delta_homography(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    player_mask: np.ndarray,
    max_corners: int = 300,
    min_inliers: int = 12,
) -> tuple[np.ndarray | None, int, float]:
    """Estimate inter-frame planar homography H_{prev->curr} via player-masked PyrLK optical flow.

    Returns (homography_3x3_or_None, inlier_count, median_reprojection_error_px).
    """
    pts0 = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=12,
        mask=player_mask,
    )
    if pts0 is None or len(pts0) < min_inliers:
        return None, 0, float("inf")

    pts1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts0, None)
    if pts1 is None or status is None:
        return None, 0, float("inf")

    valid = status.reshape(-1) == 1
    src = pts0.reshape(-1, 2)[valid]
    dst = pts1.reshape(-1, 2)[valid]
    if len(src) < min_inliers:
        return None, len(src), float("inf")

    # Exclude points that landed inside a masked player box in the current frame.
    h, w = player_mask.shape[:2]
    inside = (
        (dst[:, 0] >= 0) & (dst[:, 0] < w)
        & (dst[:, 1] >= 0) & (dst[:, 1] < h)
    )
    src, dst = src[inside], dst[inside]
    if len(src) < min_inliers:
        return None, len(src), float("inf")

    dst_int = np.round(dst).astype(int)
    # Clamp indices to valid range to avoid out-of-bounds
    dst_int[:, 0] = np.clip(dst_int[:, 0], 0, player_mask.shape[1] - 1)
    dst_int[:, 1] = np.clip(dst_int[:, 1], 0, player_mask.shape[0] - 1)
    bg_only = player_mask[dst_int[:, 1], dst_int[:, 0]] > 0
    src, dst = src[bg_only], dst[bg_only]
    if len(src) < min_inliers:
        return None, len(src), float("inf")

    delta_h, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if delta_h is None or inliers is None or not np.isfinite(delta_h).all():
        return None, 0, float("inf")
    inlier_mask = inliers.reshape(-1).astype(bool)
    inlier_count = int(inlier_mask.sum())
    if inlier_count < min_inliers or np.linalg.cond(delta_h) > 1e10:
        return None, inlier_count, float("inf")

    projected = cv2.perspectiveTransform(src[inlier_mask].reshape(-1, 1, 2), delta_h).reshape(-1, 2)
    reproj_err = float(np.median(np.linalg.norm(projected - dst[inlier_mask], axis=1)))
    return delta_h, inlier_count, reproj_err


@dataclass
class CameraFrameState:
    homography: np.ndarray | None
    calibration_version: str | None
    shot_type: str
    projectable: bool
    homography_source: str
    flow_inliers: int
    estimated_drift_px: float
    luma_cut: bool
    reason: str


class HybridHomographyTracker:
    """Hybrid moving-camera homography tracker.

    - Re-anchors every `reanchor_interval` frames using a supplied keypoint/line anchor
      callable (e.g. YOLO-Pose pitch keypoints or calibrated line matcher).
    - Bridges intermediate frames using player-masked Lucas-Kanade optical flow.
    - Resets immediately on luma cuts and skips projection on non-wide shots.
    """

    def __init__(
        self,
        initial_homography: np.ndarray | None = None,
        *,
        reanchor_interval: int = 30,
        max_drift_px: float = 6.0,
        min_flow_inliers: int = 12,
        player_mask_padding_px: int = 10,
        luma_cut_mean: float = 34.0,
        luma_cut_frac: float = 0.32,
        anchor_fn: Callable[[np.ndarray], np.ndarray | None] | None = None,
        shot_classifier_enabled: bool = True,
    ) -> None:
        self.current_h: np.ndarray | None = initial_homography.copy() if initial_homography is not None else None
        self.reanchor_interval = max(1, int(reanchor_interval))
        self.max_drift_px = float(max_drift_px)
        self.min_flow_inliers = int(min_flow_inliers)
        self.player_mask_padding_px = int(player_mask_padding_px)
        self.luma_cut_mean = float(luma_cut_mean)
        self.luma_cut_frac = float(luma_cut_frac)
        self.anchor_fn = anchor_fn
        self.shot_classifier_enabled = shot_classifier_enabled

        self._prev_gray: np.ndarray | None = None
        self._prev_luma: np.ndarray | None = None
        self._frames_since_anchor = 0
        self._accumulated_drift_px = 0.0
        self._anchor_epoch = 1 if initial_homography is not None else 0

    def _version_tag(self, source: str) -> str | None:
        if self.current_h is None:
            return None
        digest = hashlib.sha256(self.current_h.astype(np.float64).tobytes()).hexdigest()[:10]
        return f"hybrid-e{self._anchor_epoch}-{source}-{digest}"

    def _try_reanchor(self, frame: np.ndarray) -> bool:
        if self.anchor_fn is None:
            return False
        candidate = self.anchor_fn(frame)
        if candidate is None or candidate.shape != (3, 3) or not np.isfinite(candidate).all():
            return False
        if np.linalg.cond(candidate) > 1e12:
            return False
        self.current_h = candidate.astype(np.float64).copy()
        self._frames_since_anchor = 0
        self._accumulated_drift_px = 0.0
        self._anchor_epoch += 1
        return True

    def update(
        self,
        frame: np.ndarray,
        person_and_ball_boxes: list[list[int]] | None = None,
    ) -> CameraFrameState:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        sig = luma_signature(frame)
        cut, _, _ = is_luma_cut(self._prev_luma, sig, self.luma_cut_mean, self.luma_cut_frac)

        shot_info = (
            classify_shot(frame, person_and_ball_boxes, previous_luma=self._prev_luma)
            if self.shot_classifier_enabled
            else {"shotType": "wide", "projectable": True, "reason": "Shot classifier disabled."}
        )
        self._prev_luma = sig

        if cut:
            self._prev_gray = gray
            self.current_h = None
            self._frames_since_anchor = 0
            self._accumulated_drift_px = 0.0
            if shot_info["projectable"] and self._try_reanchor(frame):
                return CameraFrameState(
                    homography=self.current_h.copy(),
                    calibration_version=self._version_tag("reanchored"),
                    shot_type=shot_info["shotType"],
                    projectable=True,
                    homography_source="reanchored-after-cut",
                    flow_inliers=0,
                    estimated_drift_px=0.0,
                    luma_cut=True,
                    reason="Luma cut detected; tracker reset and homography re-anchored.",
                )
            return CameraFrameState(
                homography=None,
                calibration_version=None,
                shot_type=shot_info["shotType"],
                projectable=False,
                homography_source="cut-reset",
                flow_inliers=0,
                estimated_drift_px=0.0,
                luma_cut=True,
                reason="Luma cut detected; old homography invalidated awaiting re-anchor.",
            )

        if not shot_info["projectable"]:
            self._prev_gray = gray
            return CameraFrameState(
                homography=None,
                calibration_version=None,
                shot_type=shot_info["shotType"],
                projectable=False,
                homography_source="skipped-shot-type",
                flow_inliers=0,
                estimated_drift_px=self._accumulated_drift_px,
                luma_cut=False,
                reason=shot_info["reason"],
            )

        # First frame or periodic / drift-triggered re-anchor
        need_reanchor = (
            self.current_h is None
            or (self.anchor_fn is not None and self._frames_since_anchor >= self.reanchor_interval)
            or (self.anchor_fn is not None and self._accumulated_drift_px >= self.max_drift_px)
        )
        if need_reanchor and self._try_reanchor(frame):
            self._prev_gray = gray
            return CameraFrameState(
                homography=self.current_h.copy(),
                calibration_version=self._version_tag("anchor"),
                shot_type=shot_info["shotType"],
                projectable=True,
                homography_source="anchor",
                flow_inliers=0,
                estimated_drift_px=0.0,
                luma_cut=False,
                reason="Homography anchored from pitch keypoints/lines.",
            )

        if self.current_h is None:
            self._prev_gray = gray
            return CameraFrameState(
                homography=None,
                calibration_version=None,
                shot_type=shot_info["shotType"],
                projectable=False,
                homography_source="missing-anchor",
                flow_inliers=0,
                estimated_drift_px=0.0,
                luma_cut=False,
                reason="No initial homography or pitch anchor available.",
            )

        # First valid frame with an initial homography needs no flow step yet.
        if self._prev_gray is None:
            self._prev_gray = gray
            self._frames_since_anchor = 1
            return CameraFrameState(
                homography=self.current_h.copy(),
                calibration_version=self._version_tag("initial"),
                shot_type=shot_info["shotType"],
                projectable=True,
                homography_source="initial-anchor",
                flow_inliers=0,
                estimated_drift_px=0.0,
                luma_cut=False,
                reason="Using initial homography anchor.",
            )

        mask = build_player_mask(gray.shape, person_and_ball_boxes or [], padding_px=self.player_mask_padding_px)
        delta_h, inliers, reproj_err = estimate_frame_delta_homography(
            self._prev_gray, gray, mask, min_inliers=self.min_flow_inliers
        )
        self._prev_gray = gray

        if delta_h is None:
            # Try emergency re-anchor before declaring stale
            if self._try_reanchor(frame):
                return CameraFrameState(
                    homography=self.current_h.copy(),
                    calibration_version=self._version_tag("reanchored"),
                    shot_type=shot_info["shotType"],
                    projectable=True,
                    homography_source="reanchored-flow-fallback",
                    flow_inliers=inliers,
                    estimated_drift_px=0.0,
                    luma_cut=False,
                    reason="Optical flow lacked inliers; recovered via pitch re-anchor.",
                )
            return CameraFrameState(
                homography=None,
                calibration_version=None,
                shot_type=shot_info["shotType"],
                projectable=False,
                homography_source="flow-lost",
                flow_inliers=inliers,
                estimated_drift_px=self._accumulated_drift_px,
                luma_cut=False,
                reason=f"Player-masked optical flow lost lock ({inliers} inliers < {self.min_flow_inliers}).",
            )

        try:
            inv_delta = np.linalg.inv(delta_h)
            propagated = self.current_h @ inv_delta
            if abs(propagated[2, 2]) > 1e-12:
                propagated = propagated / propagated[2, 2]
        except np.linalg.LinAlgError:
            return CameraFrameState(
                homography=None,
                calibration_version=None,
                shot_type=shot_info["shotType"],
                projectable=False,
                homography_source="singular-flow",
                flow_inliers=inliers,
                estimated_drift_px=self._accumulated_drift_px,
                luma_cut=False,
                reason="Optical flow homography update was singular.",
            )

        self.current_h = propagated
        self._frames_since_anchor += 1
        self._accumulated_drift_px += reproj_err
        return CameraFrameState(
            homography=self.current_h.copy(),
            calibration_version=self._version_tag("flow"),
            shot_type=shot_info["shotType"],
            projectable=True,
            homography_source="optical-flow",
            flow_inliers=inliers,
            estimated_drift_px=round(self._accumulated_drift_px, 3),
            luma_cut=False,
            reason=f"Propagated homography via player-masked flow ({inliers} inliers, drift {self._accumulated_drift_px:.2f} px).",
        )
