#!/usr/bin/env python3
"""Speed optimization utilities: pitch ROI cropping, tiling+NMS, keyframe interpolation, and HW decode."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class PixelROI:
    """Clamped pixel bounding box [x1, y1, x2, y2) inside a video frame."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def as_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


def parse_roi(spec: str, frame_width: int, frame_height: int) -> PixelROI:
    """Parse 'x1,y1,x2,y2' and validate bounds against frame dimensions."""
    parts = [int(part.strip()) for part in spec.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must have four comma-separated integers: x1,y1,x2,y2")
    x1, y1, x2, y2 = parts
    x1 = max(0, min(frame_width - 1, x1))
    y1 = max(0, min(frame_height - 1, y1))
    x2 = max(x1 + 1, min(frame_width, x2))
    y2 = max(y1 + 1, min(frame_height, y2))
    return PixelROI(x1=x1, y1=y1, x2=x2, y2=y2)


def compute_pitch_roi(
    projector: Callable[[float, float], list[float] | None],
    frame_width: int,
    frame_height: int,
    pitch: tuple[float, float] = (105.0, 68.0),
    margin_px: int = 40,
    grid_step_px: int = 16,
) -> PixelROI:
    """Estimate tight image ROI containing valid in-pitch pixels to skip stands/crowd."""
    min_u, min_v = frame_width, frame_height
    max_u, max_v = -1, -1
    for v in range(0, frame_height, max(1, grid_step_px)):
        for u in range(0, frame_width, max(1, grid_step_px)):
            pt = projector(float(u), float(v))
            if pt is not None and 0.0 <= pt[0] <= pitch[0] and 0.0 <= pt[1] <= pitch[1]:
                if u < min_u:
                    min_u = u
                if u > max_u:
                    max_u = u
                if v < min_v:
                    min_v = v
                if v > max_v:
                    max_v = v
    if max_u < min_u or max_v < min_v:
        return PixelROI(0, 0, frame_width, frame_height)
    # Extra top headroom for players standing on the far touchline.
    top_margin = max(margin_px, int(frame_height * 0.06))
    return PixelROI(
        x1=max(0, min_u - margin_px),
        y1=max(0, min_v - top_margin),
        x2=min(frame_width, max_u + margin_px + grid_step_px),
        y2=min(frame_height, max_v + margin_px + grid_step_px),
    )


def generate_tiles(
    roi: PixelROI,
    rows: int = 1,
    cols: int = 1,
    overlap_fraction: float = 0.15,
) -> list[PixelROI]:
    """Split an ROI into overlapping tiles for small-object / far-side detection."""
    if rows < 1 or cols < 1:
        raise ValueError("Tile rows and cols must be positive integers.")
    if rows == 1 and cols == 1:
        return [roi]
    tile_w = roi.width / cols
    tile_h = roi.height / rows
    pad_x = int(round(tile_w * overlap_fraction))
    pad_y = int(round(tile_h * overlap_fraction))
    tiles: list[PixelROI] = []
    for row in range(rows):
        for col in range(cols):
            x1 = max(roi.x1, int(round(roi.x1 + col * tile_w)) - pad_x)
            y1 = max(roi.y1, int(round(roi.y1 + row * tile_h)) - pad_y)
            x2 = min(roi.x2, int(round(roi.x1 + (col + 1) * tile_w)) + pad_x)
            y2 = min(roi.y2, int(round(roi.y1 + (row + 1) * tile_h)) + pad_y)
            if x2 > x1 and y2 > y1:
                tiles.append(PixelROI(x1, y1, x2, y2))
    return tiles


def box_iou_xyxy(left: list[float], right: list[float]) -> float:
    ix1 = max(left[0], right[0])
    iy1 = max(left[1], right[1])
    ix2 = min(left[2], right[2])
    iy2 = min(left[3], right[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_l = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_r = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    denom = area_l + area_r - inter
    return inter / denom if denom > 0.0 else 0.0


def merge_tile_detections_nms(
    detections: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Class-aware greedy NMS to deduplicate boxes from overlapping tiles."""
    if len(detections) <= 1:
        return list(detections)
    ordered = sorted(detections, key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
    kept: list[dict[str, Any]] = []
    for candidate in ordered:
        cls_id = candidate.get("classId")
        box = candidate["boxXYXY"]
        suppressed = False
        for existing in kept:
            if existing.get("classId") == cls_id and box_iou_xyxy(box, existing["boxXYXY"]) >= iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(candidate)
    return kept


def detection_stride(source_fps: float, target_detect_fps: float | None) -> int:
    """Return integer frame stride (>=1) for keyframe detection (e.g. 25 fps -> 5 fps => stride 5)."""
    if target_detect_fps is None or target_detect_fps <= 0 or target_detect_fps >= source_fps:
        return 1
    return max(1, int(round(source_fps / target_detect_fps)))


def interpolate_frame_observations(
    prev_frame: dict[str, Any],
    next_frame: dict[str, Any],
    target_frame_index: int,
    target_time_seconds: float,
    max_gap_seconds: float = 0.25,
) -> dict[str, Any]:
    """Linearly interpolate matched track boxes and projected pitch points between adjacent keyframes.

    Interpolated observations are explicitly tagged with `trackState='interpolated'`
    so downstream consumers never confuse them with raw detector observations.
    """
    t0 = float(prev_frame["timeSeconds"])
    t1 = float(next_frame["timeSeconds"])
    gap = t1 - t0
    if gap <= 0 or gap > max_gap_seconds or not (t0 < target_time_seconds < t1):
        return {
            "frameIndex": target_frame_index,
            "timeSeconds": target_time_seconds,
            "detectionMode": "skipped-gap",
            "observations": [],
        }
    if prev_frame.get("cameraShotId") != next_frame.get("cameraShotId"):
        return {
            "frameIndex": target_frame_index,
            "timeSeconds": target_time_seconds,
            "detectionMode": "skipped-shot-boundary",
            "cameraShotId": prev_frame.get("cameraShotId"),
            "observations": [],
        }

    alpha = (target_time_seconds - t0) / gap
    prev_by_id = {
        obs["id"]: obs
        for obs in prev_frame.get("observations", [])
        if obs.get("id") is not None
    }
    interpolated_obs: list[dict[str, Any]] = []
    for next_obs in next_frame.get("observations", []):
        track_id = next_obs.get("id")
        if track_id is None or track_id not in prev_by_id:
            continue
        prev_obs = prev_by_id[track_id]
        if prev_obs.get("class") != next_obs.get("class"):
            continue
        b0 = prev_obs["boxXYXY"]
        b1 = next_obs["boxXYXY"]
        box = [int(round(b0[i] + alpha * (b1[i] - b0[i]))) for i in range(4)]
        gp0 = prev_obs.get("imageGroundPoint")
        gp1 = next_obs.get("imageGroundPoint")
        ground_point = (
            [gp0[0] + alpha * (gp1[0] - gp0[0]), gp0[1] + alpha * (gp1[1] - gp0[1])]
            if gp0 is not None and gp1 is not None
            else None
        )
        p0 = prev_obs.get("projection") or {}
        p1 = next_obs.get("projection") or {}
        if (
            p0.get("status") == "projected"
            and p1.get("status") == "projected"
            and p0.get("pitchPointMetres")
            and p1.get("pitchPointMetres")
            and p0.get("calibrationVersion") == p1.get("calibrationVersion")
        ):
            pt0 = p0["pitchPointMetres"]
            pt1 = p1["pitchPointMetres"]
            sens0 = p0.get("sensitivityMetresPerPixel")
            sens1 = p1.get("sensitivityMetresPerPixel")
            projection = {
                "imagePoint": {
                    "u": p0["imagePoint"]["u"] + alpha * (p1["imagePoint"]["u"] - p0["imagePoint"]["u"]),
                    "v": p0["imagePoint"]["v"] + alpha * (p1["imagePoint"]["v"] - p0["imagePoint"]["v"]),
                },
                "cameraModel": p0.get("cameraModel"),
                "calibrationVersion": p0.get("calibrationVersion"),
                "pitchPointMetres": {
                    "x": pt0["x"] + alpha * (pt1["x"] - pt0["x"]),
                    "y": pt0["y"] + alpha * (pt1["y"] - pt0["y"]),
                },
                "jacobianMetresPerPixel": p0.get("jacobianMetresPerPixel"),
                "sensitivityMetresPerPixel": (
                    (sens0 + alpha * (sens1 - sens0))
                    if isinstance(sens0, (int, float)) and isinstance(sens1, (int, float))
                    else None
                ),
                "status": "projected",
                "rejectionReason": None,
                "uncertainty": "unavailable",
                "interpolatedFromFrames": [prev_frame["frameIndex"], next_frame["frameIndex"]],
            }
        else:
            projection = {
                **p0,
                "status": "interpolated-unprojected",
                "pitchPointMetres": None,
                "rejectionReason": "Bounding keyframes were not both validly projected.",
            }
        interpolated_obs.append({
            "id": track_id,
            "class": next_obs["class"],
            "className": next_obs.get("className", next_obs["class"]),
            "trackState": "interpolated",
            "confidence": float(min(prev_obs.get("confidence", 0.0), next_obs.get("confidence", 0.0))),
            "boxXYXY": box,
            "imageGroundPoint": ground_point,
            "projection": projection,
            "teamCluster": next_obs.get("teamCluster") or prev_obs.get("teamCluster"),
        })

    record: dict[str, Any] = {
        "frameIndex": target_frame_index,
        "timeSeconds": target_time_seconds,
        "detectionMode": "interpolated",
        "interpolatedFromFrames": [prev_frame["frameIndex"], next_frame["frameIndex"]],
        "observations": interpolated_obs,
    }
    if prev_frame.get("cameraShotId"):
        record["cameraShotId"] = prev_frame["cameraShotId"]
        record["shotBoundary"] = False
        record["cutDetectedAtBoundary"] = False
    return record


class VideoFrameReader:
    """Video reader supporting optional hardware-accelerated decode with clean OpenCV fallback."""

    def __init__(self, video_path: Path, hwaccel: str = "auto", start_frame: int = 0) -> None:
        self.video_path = Path(video_path)
        self.start_frame = max(0, int(start_frame))
        self.decode_backend = "opencv-cpu"
        self._proc: subprocess.Popen[bytes] | None = None
        self._cap: cv2.VideoCapture | None = None

        probe = cv2.VideoCapture(str(self.video_path))
        if not probe.isOpened():
            raise ValueError(f"OpenCV could not open video: {self.video_path}")
        self.fps = float(probe.get(cv2.CAP_PROP_FPS))
        self.width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        probe.release()
        if not math.isfinite(self.fps) or self.fps <= 0 or self.width <= 0 or self.height <= 0:
            raise ValueError("Video must expose finite frame rate and frame dimensions.")

        if hwaccel != "cpu":
            if self._try_open_ffmpeg_hwaccel(hwaccel):
                return
            if self._try_open_opencv_hwaccel():
                return

        self._cap = cv2.VideoCapture(str(self.video_path))
        if self.start_frame > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        self.decode_backend = "opencv-cpu"

    def _try_open_opencv_hwaccel(self) -> bool:
        try:
            hw_any = getattr(cv2, "VIDEO_ACCELERATION_ANY", None)
            if hw_any is None:
                return False
            cap = cv2.VideoCapture(
                str(self.video_path),
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_HW_ACCELERATION, hw_any],
            )
            if not cap.isOpened():
                cap.release()
                return False
            if self.start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
            accel_active = int(cap.get(cv2.CAP_PROP_HW_ACCELERATION))
            if accel_active > 0:
                self._cap = cap
                self.decode_backend = f"opencv-hwaccel-{accel_active}"
                return True
            cap.release()
        except (cv2.error, TypeError, ValueError):
            pass
        return False

    def _try_open_ffmpeg_hwaccel(self, mode: str) -> bool:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return False
        candidates = ["d3d11va", "dxva2", "qsv"] if mode == "auto" else [mode]
        for accel in candidates:
            cmd = [ffmpeg, "-v", "error", "-hwaccel", accel]
            if self.start_frame > 0:
                seek_sec = self.start_frame / self.fps
                cmd.extend(["-ss", f"{seek_sec:.6f}"])
            cmd.extend([
                "-i", str(self.video_path),
                "-f", "rawvideo",
                "-pix_fmt", "bgr24",
                "pipe:1",
            ])
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                frame_bytes = self.width * self.height * 3
                first = proc.stdout.read(frame_bytes) if proc.stdout else b""
                if len(first) == frame_bytes:
                    self._proc = proc
                    self._buffered_first = np.frombuffer(first, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
                    self.decode_backend = f"ffmpeg-{accel}"
                    return True
                proc.kill()
                proc.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                continue
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if hasattr(self, "_buffered_first") and self._buffered_first is not None:
            frame = self._buffered_first
            self._buffered_first = None
            return True, frame
        if self._proc is not None and self._proc.stdout is not None:
            frame_bytes = self.width * self.height * 3
            raw = self._proc.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                return False, None
            return True, np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
        if self._cap is not None:
            return self._cap.read()
        return False, None

    def release(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                pass
            self._proc = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
