"""Pixel-to-pitch calibration with an uncertainty estimate for every position.

Fixed cameras: one homography (from >= 4 clicked landmarks) or the bundled spherical panorama model.
Moving cameras: the clicked calibration is carried forward frame to frame with optical flow, so the
uncertainty grows until the next camera cut, after which positions are unknown until re-calibrated.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from .schema import PITCH_LENGTH, PITCH_WIDTH

# Pitch landmarks (metres, bottom-left origin) offered in the calibration UI.
LANDMARKS = {
    "corner-bottom-left": (0.0, 0.0), "corner-top-left": (0.0, 68.0),
    "corner-bottom-right": (105.0, 0.0), "corner-top-right": (105.0, 68.0),
    "halfway-bottom": (52.5, 0.0), "halfway-top": (52.5, 68.0), "centre-spot": (52.5, 34.0),
    "circle-bottom": (52.5, 24.85), "circle-top": (52.5, 43.15),
    "left-area-bottom-outer": (0.0, 13.84), "left-area-top-outer": (0.0, 54.16),
    "left-area-bottom-inner": (16.5, 13.84), "left-area-top-inner": (16.5, 54.16),
    "right-area-bottom-outer": (105.0, 13.84), "right-area-top-outer": (105.0, 54.16),
    "right-area-bottom-inner": (88.5, 13.84), "right-area-top-inner": (88.5, 54.16),
    "left-six-bottom": (5.5, 24.84), "left-six-top": (5.5, 43.16),
    "right-six-bottom": (99.5, 24.84), "right-six-top": (99.5, 43.16),
    "left-penalty-spot": (11.0, 34.0), "right-penalty-spot": (94.0, 34.0),
}


def _apply(matrix: np.ndarray, u: float, v: float) -> tuple[float, float] | None:
    w = matrix[2, 0] * u + matrix[2, 1] * v + matrix[2, 2]
    if abs(w) < 1e-9:
        return None
    x = (matrix[0, 0] * u + matrix[0, 1] * v + matrix[0, 2]) / w
    y = (matrix[1, 0] * u + matrix[1, 1] * v + matrix[1, 2]) / w
    return (float(x), float(y)) if math.isfinite(x) and math.isfinite(y) else None


class Calibration:
    """`project(u, v)` returns pitch metres or None. `rms` is the fit error in metres."""

    def __init__(self, project, rms: float, moving: bool = False, source: str = "", matrix: np.ndarray | None = None):
        self.base_project = project
        self.rms = float(rms)
        self.moving = moving
        self.source = source
        self.matrix = matrix  # image -> pitch at the reference frame (planar only)
        self.to_reference = np.eye(3)  # current image -> reference image
        self.drift = 0.0  # metres of accumulated propagation uncertainty
        self.valid = True
        self._previous_gray: np.ndarray | None = None

    # ---- construction
    @classmethod
    def from_points(cls, image_points, pitch_points, *, moving: bool = False, source: str = "clicked landmarks") -> "Calibration":
        image = np.asarray(image_points, np.float64)
        pitch = np.asarray(pitch_points, np.float64)
        if image.shape != pitch.shape or image.ndim != 2 or image.shape[0] < 4:
            raise ValueError("Calibration needs at least four matching image and pitch points.")
        if np.any(pitch < -0.01) or np.any(pitch[:, 0] > PITCH_LENGTH + 0.01) or np.any(pitch[:, 1] > PITCH_WIDTH + 0.01):
            raise ValueError("Pitch points must lie on the 105 x 68 m pitch.")
        matrix, _ = cv2.findHomography(image, pitch, cv2.RANSAC if len(image) > 4 else 0, 2.0)
        if matrix is None or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e12:
            raise ValueError("Those points do not define a stable mapping; pick points that are not on one line.")
        residual = np.asarray([np.subtract(_apply(matrix, *p), q) for p, q in zip(image, pitch)])
        rms = float(np.sqrt((residual ** 2).sum(axis=1).mean()))
        # Four points fit exactly and say nothing about error, so assume at least half a metre.
        return cls(lambda u, v: _apply(matrix, u, v), max(rms, 0.5 if len(image) == 4 else 0.2), moving, source, matrix)

    @classmethod
    def from_file(cls, path: Path) -> "Calibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") == "touchline-video-reference-1.1" and data.get("projection", {}).get("type") == "spherical":
            from analyze_video import project_spherical

            camera = data["projection"]["camera"]
            residual = data["projection"].get("upstreamFitResidualMetres")
            rms = float(residual if isinstance(residual, (int, float)) else 1.0)

            def project(u, v):
                point = project_spherical(camera, u, v)
                return (float(point[0]), float(point[1])) if point else None

            return cls(project, rms, False, "spherical panorama model")
        pitch = data.get("pitchPointsMetres") or [LANDMARKS[name] for name in data["landmarks"]]
        if data.get("pitchOrigin") == "top-left":
            pitch = [[x, PITCH_WIDTH - y] for x, y in pitch]
        return cls.from_points(data["imagePoints"], pitch, moving=data.get("camera") == "moving")

    def describe(self) -> dict:
        return {"source": self.source, "rmsMetres": round(self.rms, 3), "camera": "moving" if self.moving else "fixed"}

    # ---- moving cameras
    def follow(self, frame: np.ndarray, boxes: np.ndarray) -> None:
        """Track camera motion on a moving camera; call once per frame, in order."""
        if not self.moving or not self.valid:
            return
        from broadcast_camera import build_player_mask, estimate_frame_delta_homography

        scale = 640 / frame.shape[1]
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self._previous_gray is not None:
            mask = build_player_mask(gray.shape, [[c * scale for c in box] for box in boxes], padding_px=4)
            delta, inliers, error = estimate_frame_delta_homography(self._previous_gray, gray, mask)
            if delta is None:
                self.drift += 0.5  # a frame we could not follow
                if self.drift > 8:
                    self.valid = False
            else:
                scaling = np.diag([scale, scale, 1.0])
                full = np.linalg.inv(scaling) @ delta @ scaling  # previous -> current, in full pixels
                self.to_reference = self.to_reference @ np.linalg.inv(full)
                self.drift += 0.004 + 0.002 * min(error, 5.0)
        self._previous_gray = gray

    def cut(self) -> None:
        """A new shot: a moving-camera calibration no longer applies."""
        if self.moving:
            self.valid = False

    # ---- projection
    def project(self, u: float, v: float) -> tuple[float, float] | None:
        if not self.valid:
            return None
        if self.moving:
            point = _apply(self.to_reference, u, v)
            return self.base_project(*point) if point else None
        return self.base_project(u, v)

    def locate(self, u: float, v: float, pixel_sigma: float) -> tuple[tuple[float, float], float] | None:
        """(pitch position, 1-sigma metres) for an image point whose own error is `pixel_sigma`."""
        point = self.project(u, v)
        if point is None:
            return None
        right, down = self.project(u + 1.0, v), self.project(u, v + 1.0)
        if right is None or down is None:
            return None
        jacobian = np.asarray([np.subtract(right, point), np.subtract(down, point)]).T
        local = float(np.linalg.svd(jacobian, compute_uv=False)[0]) * pixel_sigma
        return point, float(math.sqrt(local ** 2 + self.rms ** 2 + self.drift ** 2))


def pitch_zone(point: tuple[float, float], margin: float = 1.0) -> str:
    """'on' the pitch (within margin), 'touchline' area just outside, or 'off'."""
    x, y = point
    if -margin <= x <= PITCH_LENGTH + margin and -margin <= y <= PITCH_WIDTH + margin:
        return "on"
    if -6 <= x <= PITCH_LENGTH + 6 and -6 <= y <= PITCH_WIDTH + 6:
        return "touchline"
    return "off"
