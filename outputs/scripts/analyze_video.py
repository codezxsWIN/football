#!/usr/bin/env python3
"""Local football-video analysis with Ultralytics YOLO, ByteTrack, and TCAP."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as error:
    print(
        "Vision dependencies are missing. Create a virtual environment and install "
        "scripts/requirements-vision.txt. See README.md.",
        file=sys.stderr,
    )
    raise SystemExit(2) from error

torch = None
ultralytics = None
YOLO = None


def _ensure_ultralytics():
    global torch, ultralytics, YOLO
    if YOLO is not None:
        return YOLO
    import torch as _torch
    import ultralytics as _ultralytics
    from ultralytics import YOLO as _YOLO

    torch = _torch
    ultralytics = _ultralytics
    YOLO = _YOLO
    return YOLO


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from broadcast_camera import HybridHomographyTracker
from broadcast_renderer import render_broadcast_frame
from config_loader import load_config
from speed_utils import (
    PixelROI,
    VideoFrameReader,
    compute_pitch_roi,
    detection_stride,
    generate_tiles,
    interpolate_frame_observations,
    merge_tile_detections_nms,
    parse_roi,
)
from tactical_metrics import compute_match_tactical_analytics
from tracking_quality import (
    BallKalmanTracker,
    classify_four_groups,
    extract_stripe_embedding,
    extract_torso_color_feature,
    load_lineup,
    ocr_jersey_number_optional,
    relink_fragmented_tracks,
    resolve_player_identity,
)


PITCH = (105.0, 68.0)
CORNER_PITCH_POINTS = [[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]]
OFFICIAL_NAMED_DETECTION_WEIGHTS = {
    f"yolo{family}{size}.pt"
    for family in ("11", "26")
    for size in ("n", "s", "m", "l", "x")
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_artifact_identity(path: Path) -> tuple[str, int]:
    """Hash and size either a checkpoint file or every file in an exported model directory."""
    if path.is_file():
        return sha256_file(path), path.stat().st_size
    if not path.is_dir():
        raise FileNotFoundError(f"Model artifact does not exist: {path}")
    files = sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise ValueError(f"Model artifact directory is empty: {path}")
    digest = hashlib.sha256()
    total_bytes = 0
    for item in files:
        relative_name = item.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative_name).to_bytes(4, "big"))
        digest.update(relative_name)
        with item.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
                total_bytes += len(block)
    return digest.hexdigest(), total_bytes


def validate_openvino_image_size(model_metadata: object, requested_size: int) -> None:
    exported_size = model_metadata.get("imgsz") if isinstance(model_metadata, dict) else None
    if isinstance(exported_size, list) and len(exported_size) == 2 and exported_size[0] == exported_size[1] and requested_size != exported_size[0]:
        raise ValueError(f"This OpenVINO model has a fixed {exported_size[0]} × {exported_size[1]} input; pass --image-size {exported_size[0]}.")


def resolved_inference_device(model: YOLO) -> str:
    predictor = getattr(model, "predictor", None)
    backend = getattr(predictor, "model", None)
    compiled = getattr(backend, "ov_compiled_model", None)
    if compiled is not None:
        try:
            execution_devices = compiled.get_property("EXECUTION_DEVICES")
            return ", ".join(str(device) for device in np.atleast_1d(execution_devices))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
    device = getattr(predictor, "device", None)
    return str(device) if device is not None else "unreported"


def peak_process_rss_bytes() -> int | None:
    """Return peak host RSS for this process, excluding accelerator memory."""
    if os.name == "nt":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("pageFaultCount", ctypes.c_uint32),
                ("peakWorkingSetSize", ctypes.c_size_t),
                ("workingSetSize", ctypes.c_size_t),
                ("quotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("quotaPagedPoolUsage", ctypes.c_size_t),
                ("quotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("quotaNonPagedPoolUsage", ctypes.c_size_t),
                ("pagefileUsage", ctypes.c_size_t),
                ("peakPagefileUsage", ctypes.c_size_t),
            ]

        try:
            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            process = kernel32.GetCurrentProcess()
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_uint32]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            ok = psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb)
            return int(counters.peakWorkingSetSize) if ok else None
        except (AttributeError, OSError):
            return None
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except (ImportError, AttributeError, OSError, ValueError):
        return None


def edge_fingerprint(path: Path, edge_bytes: int = 65536) -> str:
    size = path.stat().st_size
    with path.open("rb") as handle:
        first = handle.read(edge_bytes)
        handle.seek(max(0, size - edge_bytes))
        last = handle.read(edge_bytes)
    digest = hashlib.sha256()
    digest.update(size.to_bytes(8, "big"))
    digest.update(first)
    digest.update(last)
    return digest.hexdigest()


def load_calibration(path: Path) -> tuple[np.ndarray | None, dict]:
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if calibration.get("schema") == "touchline-video-reference-1.1" and calibration.get("projection", {}).get("type") == "spherical":
        camera = calibration["projection"].get("camera")
        image_size = calibration["projection"].get("imageWh")
        if not isinstance(camera, list) or len(camera) != 10 or not np.isfinite(camera).all() or image_size != [4096, 1080]:
            raise ValueError("The bundled reference calibration does not contain the expected fixed-panorama camera model and frame size.")
        record = {
            "cameraModel": "fixed-spherical-panorama",
            "pitchOrigin": "bottom-left",
            "source": calibration.get("projection", {}).get("calibrationSource", "unknown"),
            "cameraParameters": camera,
            "imageSize": image_size,
            "sourceVideoSha256": calibration.get("provenance", {}).get("videoSha256"),
            "calibrationVersion": "FutTraffic-729c384-118575-frame6000",
            "pitch": calibration.get("pitch", [105, 68]),
        }
        record["version"] = record["calibrationVersion"]
        return None, record
    return fit_planar_calibration(
        calibration.get("imagePoints"),
        calibration.get("pitchPointsMetres"),
        pitch_origin=calibration.get("pitchOrigin", "top-left"),
    )


def fit_planar_calibration(image_points: object, pitch_points: object, source: str = "user-selected local-video pitch correspondences", pitch_origin: str = "top-left") -> tuple[np.ndarray, dict]:
    if pitch_origin not in {"top-left", "bottom-left"}:
        raise ValueError("pitchOrigin must be 'top-left' or 'bottom-left'.")
    source_points = np.asarray(image_points, dtype=np.float64)
    pitch = np.asarray(pitch_points, dtype=np.float64)
    if source_points.ndim != 2 or source_points.shape[1] != 2 or source_points.shape[0] < 4:
        raise ValueError("Calibration needs at least four imagePoints [u,v].")
    if pitch.shape != source_points.shape or not np.isfinite(source_points).all() or not np.isfinite(pitch).all():
        raise ValueError("pitchPointsMetres must provide finite matching [x,y] coordinates.")
    if np.any(pitch[:, 0] < 0) or np.any(pitch[:, 0] > PITCH[0]) or np.any(pitch[:, 1] < 0) or np.any(pitch[:, 1] > PITCH[1]):
        raise ValueError("Every calibration pitch point must lie within the 105 × 68 m field coordinate system.")
    method = cv2.RANSAC if len(source_points) > 4 else 0
    matrix, inliers = cv2.findHomography(source_points, pitch, method, 3.0 if len(source_points) > 4 else 0.0)
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e12:
        raise ValueError("Calibration points do not define a stable planar mapping.")
    projected = cv2.perspectiveTransform(source_points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    residuals = np.linalg.norm(projected - pitch, axis=1)
    inlier_mask = inliers.reshape(-1).astype(bool) if inliers is not None else np.ones(len(source_points), dtype=bool)
    if int(inlier_mask.sum()) < 4:
        raise ValueError("RANSAC rejected too many calibration points; at least four inliers are required.")
    record = {
        "cameraModel": "manual-planar-homography",
        "pitchOrigin": pitch_origin,
        "source": source,
        "imagePoints": source_points.tolist(),
        "pitchPointsMetres": pitch.tolist(),
        "inlierCount": int(inlier_mask.sum()),
        "rmsResidualMetres": float(np.sqrt(np.mean(residuals[inlier_mask] ** 2))),
    }
    record["version"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:16]
    return matrix, record


def load_shot_calibrations(path: Path, source_video_sha256: str, source_frame_count: int, source_fps: float, frame_size: tuple[int, int]) -> tuple[list[dict], dict]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("Shot calibration file must contain a JSON object.")
    if document.get("schema") != "touchline-shot-calibrations-1.0":
        raise ValueError("Shot calibration file must use schema touchline-shot-calibrations-1.0.")
    if document.get("sourceVideoSha256") != source_video_sha256:
        raise ValueError("Shot calibrations must be bound to the exact source video SHA-256.")
    if document.get("frameSize") != [frame_size[0], frame_size[1]]:
        raise ValueError("Shot calibration frame dimensions do not match the source video.")
    configured_frame_count = document.get("sourceFrameCount")
    if isinstance(configured_frame_count, bool) or not isinstance(configured_frame_count, int) or configured_frame_count != source_frame_count or source_frame_count <= 0:
        raise ValueError("Shot calibration frame count does not match the source video.")
    configured_fps = document.get("sourceFps")
    if isinstance(configured_fps, bool) or not isinstance(configured_fps, (int, float)) or not math.isfinite(configured_fps) or abs(float(configured_fps) - source_fps) > max(1e-6, source_fps * 1e-6):
        raise ValueError("Shot calibration frame rate does not match the source video.")

    raw_shots = document.get("shots")
    if not isinstance(raw_shots, list) or not raw_shots:
        raise ValueError("Shot calibration file needs at least one calibrated shot.")
    shots = []
    expected_start = 0
    seen_ids: set[str] = set()
    for index, raw_shot in enumerate(raw_shots):
        if not isinstance(raw_shot, dict):
            raise ValueError(f"Shot {index + 1} must be an object.")
        shot_id = raw_shot.get("id")
        start_frame, end_frame = raw_shot.get("startFrame"), raw_shot.get("endFrame")
        if not isinstance(shot_id, str) or not shot_id or not shot_id.replace("-", "").replace("_", "").isalnum() or shot_id in seen_ids:
            raise ValueError(f"Shot {index + 1} needs a unique alphanumeric id (hyphens and underscores are allowed).")
        if isinstance(start_frame, bool) or isinstance(end_frame, bool) or not isinstance(start_frame, int) or not isinstance(end_frame, int):
            raise ValueError(f"Shot {shot_id} startFrame and endFrame must be integer frame indices.")
        if start_frame != expected_start or end_frame < start_frame or end_frame >= source_frame_count:
            raise ValueError(f"Shot {shot_id} must start at frame {expected_start} and end within the source; ranges cannot overlap or leave gaps.")
        matrix, calibration = fit_planar_calibration(
            raw_shot.get("imagePoints"),
            raw_shot.get("pitchPointsMetres"),
            source=f"manual shot calibration {shot_id}",
            pitch_origin=document.get("pitchOrigin", "top-left"),
        )
        image_points = np.asarray(calibration["imagePoints"], dtype=np.float64)
        if np.any(image_points[:, 0] < 0) or np.any(image_points[:, 0] >= frame_size[0]) or np.any(image_points[:, 1] < 0) or np.any(image_points[:, 1] >= frame_size[1]):
            raise ValueError(f"Shot {shot_id} contains an image point outside the {frame_size[0]} × {frame_size[1]} source frame.")
        calibration.update({"id": shot_id, "startFrame": start_frame, "endFrame": end_frame})
        calibration["version"] = hashlib.sha256(json.dumps({key: value for key, value in calibration.items() if key != "version"}, sort_keys=True).encode()).hexdigest()[:16]
        shots.append({"id": shot_id, "startFrame": start_frame, "endFrame": end_frame, "matrix": matrix, "calibration": calibration})
        seen_ids.add(shot_id)
        expected_start = end_frame + 1
    if expected_start != source_frame_count:
        raise ValueError(f"Shot ranges end at frame {expected_start - 1}; the schedule must cover all {source_frame_count} source frames.")

    public_shots = [{key: value for key, value in shot["calibration"].items()} for shot in shots]
    schedule = {
        "cameraModel": "shot-indexed-manual-planar-homography",
        "pitchOrigin": document.get("pitchOrigin", "top-left"),
        "source": "source-hash-bound manual calibration for each fixed camera shot",
        "sourceVideoSha256": source_video_sha256,
        "sourceFrameCount": source_frame_count,
        "sourceFps": float(configured_fps),
        "shotCount": len(shots),
        "shots": public_shots,
    }
    schedule["version"] = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()[:16]
    return shots, schedule


def declared_shot_boundary(boundaries: dict[int, int], frame_index: int, active_shot_index: int) -> int | None:
    next_shot_index = boundaries.get(frame_index)
    return next_shot_index if next_shot_index is not None and next_shot_index > active_shot_index else None


def choose_four_pitch_corners(video: Path) -> tuple[np.ndarray, dict]:
    if os.environ.get("TOUCHLINE_NONINTERACTIVE") == "1":
        raise ValueError(
            "No calibration was supplied and interactive calibration is disabled (TOUCHLINE_NONINTERACTIVE=1). "
            "Pass --calibration, --shot-calibrations, or --no-calibration (pixel-space analysis without metre values)."
        )
    capture = cv2.VideoCapture(str(video))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError("Could not read the first frame for manual pitch calibration.")
    height, width = frame.shape[:2]
    scale = min(1.0, 1280 / width, 720 / height)
    preview = cv2.resize(frame, (round(width * scale), round(height * scale)))
    points: list[list[float]] = []
    window = "Touchline calibration: click top-left, top-right, bottom-right, bottom-left"

    def paint() -> None:
        view = preview.copy()
        for index, (u, v) in enumerate(points):
            p = (round(u * scale), round(v * scale))
            cv2.circle(view, p, 7, (64, 240, 190), -1)
            cv2.putText(view, str(index + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(window, view)

    def on_click(event: int, x: int, y: int, _flags: int, _parameter: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x / scale, y / scale])
            paint()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_click)
    print("Click pitch corners in order: top-left, top-right, bottom-right, bottom-left. Press Enter to accept or Esc to cancel.")
    paint()
    try:
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                raise ValueError("Manual calibration cancelled.")
            if key in (10, 13) and len(points) == 4:
                break
    finally:
        cv2.destroyWindow(window)
    calibration = {"imagePoints": points, "pitchPointsMetres": CORNER_PITCH_POINTS, "pitchOrigin": "top-left"}
    temporary = video.with_suffix(".touchline-calibration.tmp.json")
    temporary.write_text(json.dumps(calibration), encoding="utf-8")
    try:
        return load_calibration(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def project_point(matrix: np.ndarray, u: float, v: float) -> list[float] | None:
    denominator = matrix[2, 0] * u + matrix[2, 1] * v + matrix[2, 2]
    if not math.isfinite(denominator) or abs(denominator) < 1e-9:
        return None
    x = (matrix[0, 0] * u + matrix[0, 1] * v + matrix[0, 2]) / denominator
    y = (matrix[1, 0] * u + matrix[1, 1] * v + matrix[1, 2]) / denominator
    return [x, y] if math.isfinite(x) and math.isfinite(y) else None


def project_spherical(camera: list[float], u: float, v: float) -> list[float] | None:
    fu, fv, cu, cv, rx, ry, rz, tx, ty, tz = camera
    rotation_vector = np.asarray([rx, ry, rz], dtype=np.float64)
    angle = float(np.linalg.norm(rotation_vector))
    if angle < 1e-12:
        rotation = np.eye(3)
    else:
        axis = rotation_vector / angle
        skew = np.asarray([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
        rotation = np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)
    azimuth = (u - cu) / fu
    elevation = (v - cv) / fv
    local_ray = np.asarray([math.sin(azimuth), math.tan(elevation), math.cos(azimuth)])
    ray = local_ray @ rotation
    centre = -rotation.T @ np.asarray([tx, ty, tz])
    if not math.isfinite(float(ray[2])) or abs(float(ray[2])) < 1e-12:
        return None
    distance = -centre[2] / ray[2]
    if not math.isfinite(float(distance)) or distance <= 0:
        return None
    position = centre[:2] + distance * ray[:2]
    return position.tolist() if np.isfinite(position).all() else None


def tcap_project(projector, point: list[float], frame_size: tuple[int, int], calibration_valid: bool = True, camera_model: str = "manual-planar-homography", calibration_version: str | None = None) -> dict:
    u, v = point
    base = {"imagePoint": {"u": float(u), "v": float(v)}, "cameraModel": camera_model, "calibrationVersion": calibration_version, "pitchPointMetres": None, "jacobianMetresPerPixel": None, "sensitivityMetresPerPixel": None}
    if not calibration_valid:
        return {**base, "status": "stale-calibration", "rejectionReason": "A camera-view change invalidated this calibration."}
    if projector is None:
        return {**base, "status": "missing-calibration", "rejectionReason": "No planar camera calibration is available."}
    width, height = frame_size
    if not all(math.isfinite(value) for value in (u, v)) or not (0 <= u < width and 0 <= v < height):
        return {**base, "status": "invalid-input", "rejectionReason": "The detected image point falls outside the source frame."}
    projected = projector(u, v)
    if projected is None:
        return {**base, "status": "unprojectable", "rejectionReason": "The homography did not produce a finite point."}
    if not (0 <= projected[0] <= PITCH[0] and 0 <= projected[1] <= PITCH[1]):
        return {**base, "status": "outside-pitch", "rejectionReason": "Projected point is outside the configured 105 × 68 m pitch."}

    def derivative(axis: int) -> list[float] | None:
        coordinate, limit = (u, width - 1) if axis == 0 else (v, height - 1)
        low_room, high_room = coordinate, limit - coordinate
        at = lambda offset: projector(u + offset, v) if axis == 0 else projector(u, v + offset)
        if low_room >= 1 and high_room >= 1:
            low, high = at(-1), at(1)
            if low is None or high is None:
                return None
            return [(high[i] - low[i]) / 2 for i in range(2)]
        if high_room > 0:
            high = at(min(1.0, high_room))
            if high is None:
                return None
            step = min(1.0, high_room)
            return [(high[i] - projected[i]) / step for i in range(2)]
        if low_room > 0:
            low = at(-min(1.0, low_room))
            if low is None:
                return None
            step = min(1.0, low_room)
            return [(projected[i] - low[i]) / step for i in range(2)]
        return None

    du, dv = derivative(0), derivative(1)
    if du is None or dv is None:
        return {**base, "status": "unprojectable", "rejectionReason": "A bounded finite-difference neighbour is unprojectable."}
    jacobian = np.asarray([[du[0], dv[0]], [du[1], dv[1]]], dtype=np.float64)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    if not np.isfinite(singular_values).all() or singular_values[-1] <= 1e-12:
        return {**base, "status": "unprojectable", "rejectionReason": "The pixel-to-pitch Jacobian is singular or non-finite."}
    return {
        **base,
        "status": "projected",
        "pitchPointMetres": {"x": projected[0], "y": projected[1]},
        "jacobianMetresPerPixel": jacobian.tolist(),
        "sensitivityMetresPerPixel": float(singular_values[0]),
        "rejectionReason": None,
        "uncertainty": "unavailable",
    }


def torso_feature(frame: np.ndarray, box: list[int]) -> list[float] | None:
    """Kit-colour feature in Lab space from the torso, with grass removed.

    The previous feature discarded every low-saturation pixel, which threw away white kits
    entirely (a white-shirt team produced no feature and never got a team label). Lab keeps
    white, black, and saturated kits on one comparable scale; only grass-green pixels are masked.
    """
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    left, right = max(0, x1 + round(width * 0.2)), min(frame.shape[1], x2 - round(width * 0.2))
    top, bottom = max(0, y1 + round(height * 0.18)), min(frame.shape[0], y1 + round(height * 0.55))
    if right - left < 3 or bottom - top < 3:
        return None
    crop = np.ascontiguousarray(frame[top:bottom, left:right])
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    # OpenCV hue is 0-179; grass is roughly 30-90 with real saturation
    grass = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 45) & (hsv[:, 2] >= 30)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    kit = lab[~grass]
    if len(kit) < 8:
        return None
    lightness = float(np.median(kit[:, 0])) / 255.0
    a_channel = (float(np.median(kit[:, 1])) - 128.0) / 128.0
    b_channel = (float(np.median(kit[:, 2])) - 128.0) / 128.0
    # Lightness is weighted so white vs dark kits separate, chroma separates blue vs red vs yellow
    return [lightness, a_channel * 1.4, b_channel * 1.4]


def cluster_teams(track_features: dict[str, list[list[float]]]) -> dict[str, str]:
    """Split tracks into two teams with k-means; far outliers (referee, goalkeeper) stay unlabelled."""
    usable = [(track_id, np.median(np.asarray(features), axis=0)) for track_id, features in track_features.items() if len(features) >= 2]
    if len(usable) < 4:
        return {}
    values = np.asarray([feature for _, feature in usable], dtype=np.float64)
    first = int(np.argmax(np.linalg.norm(values - np.median(values, axis=0), axis=1)))
    second = int(np.argmax(np.linalg.norm(values - values[first], axis=1)))
    centroids = np.asarray([values[first], values[second]])
    if np.linalg.norm(centroids[0] - centroids[1]) < 0.12:
        return {}
    labels = np.zeros(len(values), dtype=int)
    for _ in range(60):
        distances = np.linalg.norm(values[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = np.argmin(distances, axis=1)
        updated = np.asarray([values[new_labels == group].mean(axis=0) if np.any(new_labels == group) else centroids[group] for group in (0, 1)])
        if np.array_equal(labels, new_labels) and np.allclose(updated, centroids):
            labels = new_labels
            break
        labels, centroids = new_labels, updated
    if np.any(np.bincount(labels, minlength=2) < 2):
        return {}
    # Outlier gate adapts to cluster spread so a tight cluster still rejects referees
    spreads = [float(np.linalg.norm(values[labels == g] - centroids[g], axis=1).std()) for g in (0, 1)]
    gate = max(0.18, 3.0 * max(spreads))
    first_seen_cluster = int(labels[0])
    mapping = {first_seen_cluster: "team-a", 1 - first_seen_cluster: "team-b"}
    result = {}
    for (track_id, feature), label in zip(usable, labels):
        if np.linalg.norm(feature - centroids[label]) <= gate:
            result[track_id] = mapping[int(label)]
    return result


def _names(model: YOLO) -> dict[int, str]:
    raw = model.names
    return {int(key): str(value).lower() for key, value in raw.items()} if isinstance(raw, dict) else {index: str(value).lower() for index, value in enumerate(raw)}


def _find_class(names: dict[int, str], aliases: set[str]) -> set[int]:
    return {class_id for class_id, name in names.items() if name.strip().lower() in aliases}


def load_yolo_model(model_argument: str, device: str | None = None) -> tuple[object, Path]:
    candidate = Path(model_argument).expanduser()
    if candidate.is_file():
        weight_path = candidate.resolve()
        yolo_cls = _ensure_ultralytics()
        return yolo_cls(str(weight_path)), weight_path
    if candidate.is_dir():
        model_path = candidate.resolve()
        if not any(model_path.glob("*.xml")) or not any(model_path.glob("*.bin")):
            raise ValueError("A local model directory must contain an OpenVINO IR .xml graph and .bin weights file.")
        try:
            importlib.metadata.version("openvino")
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError("OpenVINO model selected; install scripts/requirements-openvino.txt in the vision environment first.") from error
        # Prefer Ultralytics wrapper if already patched/loaded; otherwise use native OpenVINO runtime
        # so OpenVINO GPU/CPU works even without PyTorch DLLs.
        if YOLO is not None:
            return YOLO(str(model_path)), model_path
        try:
            yolo_cls = _ensure_ultralytics()
            return yolo_cls(str(model_path)), model_path
        except (ImportError, OSError):
            from openvino_detector import NativeOpenVINOYOLO

            return NativeOpenVINOYOLO(model_path, device=device), model_path
    if candidate.name != model_argument or model_argument not in OFFICIAL_NAMED_DETECTION_WEIGHTS:
        raise FileNotFoundError("Use an existing local detection-weights file or an official Ultralytics YOLO11/YOLO26 detection size: n, s, m, l, or x.")
    cache = Path.home() / ".cache" / "touchline" / "weights"
    cache.mkdir(parents=True, exist_ok=True)
    weight_path = cache / model_argument
    yolo_cls = _ensure_ultralytics()
    if weight_path.is_file():
        return yolo_cls(str(weight_path)), weight_path
    original_directory = Path.cwd()
    try:
        os.chdir(cache)
        model = yolo_cls(model_argument)
    finally:
        os.chdir(original_directory)
    if not weight_path.is_file():
        raise FileNotFoundError(f"Ultralytics did not create the expected model file at {weight_path}.")
    return model, weight_path


def reset_model_tracker(model: object) -> None:
    """Reset Ultralytics trackers explicitly. model.track(persist=False) is ignored once trackers
    are registered on some versions, so tracker state silently carried across camera cuts."""
    predictor = getattr(model, "predictor", None)
    for tracker in list(getattr(predictor, "trackers", None) or []):
        try:
            tracker.reset()
        except Exception:  # noqa: BLE001 - a failed reset must not abort the run
            pass
    standalone = getattr(model, "_tracker", None)
    if standalone is not None and hasattr(standalone, "reset"):
        try:
            standalone.reset()
        except Exception:  # noqa: BLE001
            pass


def _detect_with_tiling_or_roi(
    model: object,
    frame: np.ndarray,
    *,
    roi: PixelROI,
    tile_rows: int,
    tile_cols: int,
    persist: bool,
    tracker: str,
    classes: list[int],
    conf: float,
    imgsz: int,
    device: str | None,
) -> list[tuple[list[float], int, float, int | None]]:
    """Run detection/tracking on full frame, cropped pitch ROI, or tiled ROI with NMS."""
    height, width = frame.shape[:2]
    is_full = roi.x1 == 0 and roi.y1 == 0 and roi.x2 == width and roi.y2 == height
    if tile_rows <= 1 and tile_cols <= 1:
        crop = frame if is_full else frame[roi.y1:roi.y2, roi.x1:roi.x2]
        results = model.track(
            crop,
            persist=persist,
            tracker=tracker,
            classes=classes,
            conf=conf,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        boxes = results[0].boxes
        out: list[tuple[list[float], int, float, int | None]] = []
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            class_ids = boxes.cls.int().cpu().tolist()
            scores = boxes.conf.cpu().numpy().tolist()
            ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
            for coords, cid, sc, tid in zip(xyxy, class_ids, scores, ids):
                mapped = [
                    float(coords[0]) + roi.x1,
                    float(coords[1]) + roi.y1,
                    float(coords[2]) + roi.x1,
                    float(coords[3]) + roi.y1,
                ]
                out.append((mapped, int(cid), float(sc), int(tid) if tid is not None else None))
        return out

    # Multi-tile inference for small/far players + cross-tile NMS + tracker update.
    tiles = generate_tiles(roi, rows=tile_rows, cols=tile_cols, overlap_fraction=0.15)
    raw_dets: list[dict] = []
    for tile in tiles:
        sub = frame[tile.y1:tile.y2, tile.x1:tile.x2]
        if hasattr(model, "detect_raw"):
            xyxy, cids, scs = model.detect_raw(sub, classes=classes, conf=conf)
            for coords, cid, sc in zip(xyxy, cids, scs):
                raw_dets.append({
                    "boxXYXY": [
                        float(coords[0]) + tile.x1,
                        float(coords[1]) + tile.y1,
                        float(coords[2]) + tile.x1,
                        float(coords[3]) + tile.y1,
                    ],
                    "classId": int(cid),
                    "confidence": float(sc),
                })
        else:
            res = model.predict(sub, classes=classes, conf=conf, imgsz=imgsz, device=device, verbose=False)
            boxes = res[0].boxes
            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.cpu().numpy()
                cids = boxes.cls.int().cpu().tolist()
                scs = boxes.conf.cpu().numpy().tolist()
                for coords, cid, sc in zip(xyxy, cids, scs):
                    raw_dets.append({
                        "boxXYXY": [
                            float(coords[0]) + tile.x1,
                            float(coords[1]) + tile.y1,
                            float(coords[2]) + tile.x1,
                            float(coords[3]) + tile.y1,
                        ],
                        "classId": int(cid),
                        "confidence": float(sc),
                    })
    merged = merge_tile_detections_nms(raw_dets, iou_threshold=0.5)
    if not merged:
        return []
    if hasattr(model, "_tracker"):
        if not persist:
            model._tracker.reset()
        arr_boxes = np.asarray([d["boxXYXY"] for d in merged], dtype=np.float64)
        arr_cls = np.asarray([d["classId"] for d in merged], dtype=np.int32)
        arr_sc = np.asarray([d["confidence"] for d in merged], dtype=np.float64)
        tids = model._tracker.update(arr_boxes, arr_cls, arr_sc)
        return [(d["boxXYXY"], d["classId"], d["confidence"], tid) for d, tid in zip(merged, tids)]
    return [(d["boxXYXY"], d["classId"], d["confidence"], None) for d in merged]


def _write_progress(
    progress_path: Path,
    *,
    source_sha256: str,
    start_frame: int,
    processed: int,
    target_frames: int,
    chunks_completed: list[str],
    elapsed_seconds: float,
) -> None:
    spf = (elapsed_seconds / processed) if processed > 0 else None
    remaining = max(0, target_frames - processed)
    eta = (remaining * spf) if spf is not None else None
    payload = {
        "schema": "touchline-run-progress-1.0",
        "sourceSha256": source_sha256,
        "startFrame": start_frame,
        "framesProcessed": processed,
        "targetFrames": target_frames,
        "chunksCompleted": chunks_completed,
        "elapsedSeconds": round(elapsed_seconds, 3),
        "secondsPerFrame": round(spf, 5) if spf is not None else None,
        "framesPerSecond": round(1.0 / spf, 4) if spf and spf > 0 else None,
        "estimatedRemainingSeconds": round(eta, 2) if eta is not None else None,
    }
    progress_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict:
    run_started = time.perf_counter()
    video = Path(args.video).resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    output = Path(args.output).resolve() if args.output else video.parent / f"{video.stem}-touchline"
    output.mkdir(parents=True, exist_ok=True)

    config_path = getattr(args, "config", None)
    config, config_sha256 = load_config(Path(config_path)) if config_path else (
        load_config() if (Path(__file__).resolve().parents[1] / "touchline.config.json").is_file() else ({}, None)
    )

    start_frame = max(0, int(getattr(args, "start_frame", 0) or 0))
    chunk_frames = max(0, int(getattr(args, "chunk_frames", 0) or 0))
    resume = bool(getattr(args, "resume", False))
    hwaccel = getattr(args, "hwaccel", None)
    decode_backend = "opencv-cpu"

    if hwaccel and hwaccel != "cpu":
        reader = VideoFrameReader(video, hwaccel=hwaccel, start_frame=start_frame)
        fps, width, height, source_frame_count = reader.fps, reader.width, reader.height, reader.frame_count
        decode_backend = reader.decode_backend
        capture = reader
    else:
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open video: {video}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if start_frame > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Video must expose finite frame rate and frame dimensions; inspect variable-frame-rate files with ffprobe first.")

    source_sha256 = sha256_file(video)
    shot_plans = None
    pixel_mode = bool(getattr(args, "no_calibration", False))
    if pixel_mode:
        # Headless pixel-space analysis: detection, tracking and teams run; no metre values are produced.
        matrix = None
        calibration = {"cameraModel": "uncalibrated-pixel-space", "version": None, "pitchOrigin": "top-left", "note": "No pitch calibration; projection status is missing-calibration for every observation."}
    elif args.shot_calibrations:
        shot_plans, calibration = load_shot_calibrations(Path(args.shot_calibrations).resolve(), source_sha256, source_frame_count, fps, (width, height))
        matrix = None
    elif args.calibration:
        matrix, calibration = load_calibration(Path(args.calibration).resolve())
    else:
        matrix, calibration = choose_four_pitch_corners(video)
    expected_video_hash = calibration.get("sourceVideoSha256")
    if expected_video_hash and expected_video_hash != source_sha256 and not getattr(args, "allow_calibration_reuse", False):
        raise ValueError("This fixed panorama calibration belongs to a different video file; do not reuse it on another clip.")

    if shot_plans:
        projector = None
        camera_model = "shot-indexed-manual-planar-homography"
    elif calibration.get("cameraModel") == "fixed-spherical-panorama":
        if [width, height] != calibration["imageSize"]:
            raise ValueError(f"This spherical calibration is valid only for {calibration['imageSize'][0]} × {calibration['imageSize'][1]} frames, got {width} × {height}.")
        camera = calibration["cameraParameters"]
        projector = lambda u, v: project_spherical(camera, u, v)
        camera_model = "fixed-spherical-panorama"
    else:
        projector = (lambda u, v: project_point(matrix, u, v)) if matrix is not None else None
        camera_model = calibration.get("cameraModel", "manual-planar-homography")

    # Speed options: pitch ROI crop, tiling, detect-fps stride
    roi_spec = getattr(args, "roi", None)
    crop_pitch_roi = bool(getattr(args, "crop_pitch_roi", False))
    if roi_spec:
        active_roi = parse_roi(roi_spec, width, height)
    elif crop_pitch_roi and projector is not None:
        active_roi = compute_pitch_roi(projector, width, height, PITCH, margin_px=int(config.get("speed", {}).get("pitchRoiMarginPx", 40)))
    else:
        active_roi = PixelROI(0, 0, width, height)
    tile_rows = max(1, int(getattr(args, "tile_rows", 1) or 1))
    tile_cols = max(1, int(getattr(args, "tile_cols", 1) or 1))
    detect_fps = getattr(args, "detect_fps", None)
    frame_stride = detection_stride(fps, detect_fps)

    # Broadcast moving-camera mode + shot classifier
    camera_mode = getattr(args, "camera_mode", "fixed") or "fixed"
    hybrid_tracker = (
        HybridHomographyTracker(
            initial_homography=matrix,
            reanchor_interval=int(getattr(args, "reanchor_interval", None) or config.get("camera", {}).get("reanchorIntervalFrames", 30)),
            shot_classifier_enabled=bool(getattr(args, "shot_classifier", True)),
        )
        if camera_mode == "broadcast" and matrix is not None
        else None
    )

    # Tracking quality options
    use_ball_kalman = bool(getattr(args, "ball_kalman", False))
    use_four_way_teams = bool(getattr(args, "four_way_teams", False))
    use_reid = bool(getattr(args, "reid", False))
    use_jersey_ocr = bool(getattr(args, "jersey_ocr", False))
    lineup = load_lineup(Path(args.lineup).resolve()) if getattr(args, "lineup", None) else load_lineup(None)
    ball_kalman = BallKalmanTracker(max_gap_frames=int(config.get("trackingQuality", {}).get("ballKalmanMaxGapFrames", 8))) if use_ball_kalman else None

    model_load_started = time.perf_counter()
    try:
        model, weights_path = load_yolo_model(args.model, device=args.device)
    except TypeError:
        model, weights_path = load_yolo_model(args.model)
    model_load_wall_seconds = time.perf_counter() - model_load_started
    weights_sha256, weights_bytes = model_artifact_identity(weights_path)
    is_openvino_model = weights_path.is_dir()
    openvino_metadata = None
    if is_openvino_model:
        try:
            import yaml
        except ImportError as error:
            raise RuntimeError("PyYAML is required to read OpenVINO model metadata; reinstall scripts/requirements-vision.txt.") from error
        try:
            openvino_metadata = yaml.safe_load((weights_path / "metadata.yaml").read_text(encoding="utf-8"))
        except (OSError, ValueError, yaml.YAMLError) as error:
            raise ValueError(f"Could not read OpenVINO metadata from {weights_path}: {error}") from error
        validate_openvino_image_size(openvino_metadata, args.image_size)
    names = _names(model)
    person_classes = _find_class(names, {"person", "player", "goalkeeper", "referee"})
    ball_classes = _find_class(names, {"sports ball", "ball", "football"})
    if not person_classes:
        raise ValueError(f"No person/player class found in model names: {names}")

    # Resumable chunks directory
    chunks_dir = output / "chunks"
    progress_path = output / "progress.json"
    completed_chunk_files: list[str] = []
    resumed_frames = 0
    raw_frames_path = output / ".analysis-frames.raw.ndjson"
    enriched_frames_path = output / ".analysis-frames.enriched.ndjson"

    if chunk_frames > 0:
        chunks_dir.mkdir(parents=True, exist_ok=True)
        if resume and progress_path.is_file():
            prev_progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if prev_progress.get("sourceSha256") == source_sha256:
                for name in prev_progress.get("chunksCompleted", []):
                    cp = chunks_dir / name
                    if cp.is_file():
                        completed_chunk_files.append(name)
                        with cp.open("r", encoding="utf-8") as chunk_handle:
                            resumed_frames += sum(1 for _ in chunk_handle)
                if resumed_frames > 0:
                    start_frame += resumed_frames
                    if hasattr(capture, "set"):
                        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                    else:
                        capture.release()
                        capture = VideoFrameReader(video, hwaccel=hwaccel or "auto", start_frame=start_frame)

    track_features_by_shot: dict[str, dict[str, list[list[float]]]] = {}
    track_color_by_shot: dict[str, dict[str, list[dict]]] = {}
    track_pitch_x_by_shot: dict[str, dict[str, list[float]]] = {}
    track_reid_meta: dict[str, dict] = {}
    track_jerseys: dict[str, str] = {}

    previous_signature = None
    stop_reason = None
    total_frames = 0
    processed_frame_count = 0
    person_positions = 0
    projected_positions = 0
    active_shot_index = 0
    pixel_shot_number = 1
    shot_boundaries = {shot["startFrame"]: index for index, shot in enumerate(shot_plans or [])}
    target_total = args.max_frames if args.max_frames else max(1, source_frame_count - start_frame)
    print(f"Model {args.model} · tracker {args.tracker} · {width} × {height} · {fps:g} fps · device {args.device or 'auto'} · decode {decode_backend} · stride {frame_stride}")

    inference_started = time.perf_counter()
    pending_chunk_lines: list[str] = []
    chunk_start_rel = resumed_frames
    last_keyframe_record: dict | None = None
    buffered_between_keyframes: list[tuple[int, float]] = []

    try:
        with raw_frames_path.open("w", encoding="utf-8", newline="\n") as raw_frames:
            # Copy already-completed chunks when resuming
            for cname in completed_chunk_files:
                with (chunks_dir / cname).open("r", encoding="utf-8") as cf:
                    for line in cf:
                        raw_frames.write(line)
                        processed_frame_count += 1

            def emit_frame_record(rec: dict) -> None:
                nonlocal processed_frame_count, chunk_start_rel
                serialized = json.dumps(rec, separators=(",", ":")) + "\n"
                raw_frames.write(serialized)
                processed_frame_count += 1
                if chunk_frames > 0:
                    pending_chunk_lines.append(serialized)
                    if len(pending_chunk_lines) >= chunk_frames:
                        cname = f"chunk_{chunk_start_rel:06d}_{processed_frame_count - 1:06d}.ndjson"
                        (chunks_dir / cname).write_text("".join(pending_chunk_lines), encoding="utf-8")
                        completed_chunk_files.append(cname)
                        pending_chunk_lines.clear()
                        chunk_start_rel = processed_frame_count
                        _write_progress(
                            progress_path,
                            source_sha256=source_sha256,
                            start_frame=start_frame,
                            processed=processed_frame_count,
                            target_frames=target_total,
                            chunks_completed=completed_chunk_files,
                            elapsed_seconds=time.perf_counter() - inference_started,
                        )

            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                frame_index = total_frames
                source_frame_idx = start_frame + frame_index
                if args.max_frames and (resumed_frames + frame_index) >= args.max_frames:
                    break
                total_frames += 1

                # Keyframe skipping for --detect-fps (e.g. 5 fps -> interpolate 25 fps)
                if frame_stride > 1 and (frame_index % frame_stride != 0):
                    buffered_between_keyframes.append((resumed_frames + frame_index, source_frame_idx / fps))
                    continue

                probe = cv2.cvtColor(cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
                cut_detected = False
                if previous_signature is not None:
                    difference = np.abs(probe - previous_signature)
                    if float(difference.mean()) >= 34 and float((difference >= 28).mean()) >= 0.32:
                        cut_detected = True

                next_shot_index = declared_shot_boundary(shot_boundaries, source_frame_idx, active_shot_index)
                shot_boundary = next_shot_index is not None
                if pixel_mode and cut_detected:
                    pixel_shot_number += 1
                if hybrid_tracker is None and not pixel_mode:
                    if cut_detected and shot_plans and not shot_boundary:
                        stop_reason = f"Possible camera cut/view change at frame {source_frame_idx} ({source_frame_idx / fps:.3f} s) has no matching shot-calibration boundary; analysis stopped before this frame."
                        break
                    if cut_detected and not shot_plans:
                        stop_reason = f"Possible camera cut/view change at frame {source_frame_idx} ({source_frame_idx / fps:.3f} s); old calibration invalidated and this shot stopped."
                        break

                reset_tracker = bool(shot_boundary or ((hybrid_tracker is not None or pixel_mode) and cut_detected))
                if reset_tracker:
                    reset_model_tracker(model)
                if shot_boundary:
                    active_shot_index = next_shot_index
                active_shot = shot_plans[active_shot_index] if shot_plans else None
                if active_shot:
                    active_matrix = active_shot["matrix"]
                    active_calibration = active_shot["calibration"]
                    frame_projector = lambda u, v, h=active_matrix: project_point(h, u, v)
                    frame_camera_model = active_calibration["cameraModel"]
                    frame_calibration_version = active_calibration["version"]
                    frame_shot_id = active_shot["id"]
                else:
                    frame_projector = projector
                    frame_camera_model = camera_model
                    frame_calibration_version = calibration.get("version")
                    frame_shot_id = f"shot{pixel_shot_number}" if pixel_mode else None
                previous_signature = probe

                raw_detections = _detect_with_tiling_or_roi(
                    model,
                    frame,
                    roi=active_roi,
                    tile_rows=tile_rows,
                    tile_cols=tile_cols,
                    persist=not reset_tracker,
                    tracker=args.tracker,
                    classes=sorted(person_classes | ball_classes),
                    conf=args.confidence,
                    imgsz=args.image_size,
                    device=args.device or None,
                )

                # Broadcast moving-camera hybrid homography + shot classifier
                cam_state = None
                if hybrid_tracker is not None:
                    all_boxes = [[int(round(c)) for c in d[0]] for d in raw_detections]
                    cam_state = hybrid_tracker.update(frame, all_boxes)
                    if cam_state.projectable and cam_state.homography is not None:
                        h_mat = cam_state.homography
                        frame_projector = lambda u, v, h=h_mat: project_point(h, u, v)
                        frame_camera_model = "hybrid-broadcast-homography"
                        frame_calibration_version = cam_state.calibration_version
                    else:
                        frame_projector = None
                        frame_camera_model = f"broadcast-{cam_state.shot_type}"
                        frame_calibration_version = None

                observations = []
                ball_dets_for_kalman = []
                for coordinates, class_id, score, raw_track_id in raw_detections:
                    class_name = names.get(int(class_id), f"class-{class_id}")
                    is_person = int(class_id) in person_classes
                    is_ball = int(class_id) in ball_classes
                    if not is_person and not is_ball:
                        continue
                    x1, y1, x2, y2 = [max(0, int(round(value))) for value in coordinates]
                    x2, y2 = min(width - 1, x2), min(height - 1, y2)
                    if is_ball and ball_kalman is not None:
                        # Reject spare balls outside the 105 x 68 m pitch so in-play ball tracking is never hijacked
                        if frame_projector is not None:
                            cand_gp = [(x1 + x2) / 2.0, float(y2)]
                            cand_proj = tcap_project(
                                frame_projector, cand_gp, (width, height),
                                camera_model=frame_camera_model, calibration_version=frame_calibration_version,
                            )
                            if cand_proj.get("status") != "projected":
                                continue
                        ball_dets_for_kalman.append({"boxXYXY": [x1, y1, x2, y2], "confidence": float(score)})
                        continue

                    track_id = f"{('P' if is_person else 'B')}{int(raw_track_id):04d}" if raw_track_id is not None else None
                    if track_id and ((shot_plans and len(shot_plans) > 1) or pixel_mode):
                        track_id = f"{frame_shot_id}-{track_id}"
                    ground_point = [(x1 + x2) / 2, float(y2)] if is_person else None
                    projection = tcap_project(
                        frame_projector, ground_point, (width, height),
                        camera_model=frame_camera_model, calibration_version=frame_calibration_version,
                    ) if ground_point else {
                        "imagePoint": {"u": (x1 + x2) / 2, "v": (y1 + y2) / 2},
                        "cameraModel": frame_camera_model,
                        "calibrationVersion": frame_calibration_version,
                        "pitchPointMetres": None,
                        "jacobianMetresPerPixel": None,
                        "sensitivityMetresPerPixel": None,
                        "status": "unavailable-ball-height",
                        "rejectionReason": "A 2D ball detection does not establish its ground contact or height.",
                    }
                    observation = {
                        "id": track_id,
                        "class": "person" if is_person else "ball",
                        "className": class_name,
                        "trackState": "observed" if track_id is not None else "untracked-detection",
                        "confidence": float(score),
                        "boxXYXY": [x1, y1, x2, y2],
                        "imageGroundPoint": ground_point,
                        "projection": projection,
                        "teamCluster": None,
                    }
                    observations.append(observation)
                    if is_person:
                        person_positions += 1
                        projected_positions += int(projection["status"] == "projected")
                    if track_id and is_person:
                        feature_shot = frame_shot_id or "single-shot"
                        feature = torso_feature(frame, [x1, y1, x2, y2])
                        if feature:
                            feature_samples = track_features_by_shot.setdefault(feature_shot, {}).setdefault(track_id, [])
                            if len(feature_samples) < 30:
                                feature_samples.append(feature)
                        if use_four_way_teams:
                            cfeat = extract_torso_color_feature(frame, [x1, y1, x2, y2])
                            if cfeat:
                                csamples = track_color_by_shot.setdefault(feature_shot, {}).setdefault(track_id, [])
                                if len(csamples) < 30:
                                    csamples.append(cfeat)
                            if projection["status"] == "projected" and projection["pitchPointMetres"]:
                                track_pitch_x_by_shot.setdefault(feature_shot, {}).setdefault(track_id, []).append(
                                    float(projection["pitchPointMetres"]["x"])
                                )
                        if use_reid:
                            emb = extract_stripe_embedding(frame, [x1, y1, x2, y2])
                            pt_m = (
                                (float(projection["pitchPointMetres"]["x"]), float(projection["pitchPointMetres"]["y"]))
                                if projection["status"] == "projected" and projection["pitchPointMetres"]
                                else None
                            )
                            rec_t = source_frame_idx / fps
                            meta_t = track_reid_meta.get(track_id)
                            if meta_t is None:
                                track_reid_meta[track_id] = {
                                    "startTime": rec_t, "endTime": rec_t,
                                    "startPitch": pt_m, "endPitch": pt_m,
                                    "embedding": emb, "cameraShotId": frame_shot_id,
                                }
                            else:
                                meta_t["endTime"] = rec_t
                                if pt_m is not None:
                                    meta_t["endPitch"] = pt_m
                                if emb is not None:
                                    if meta_t["embedding"] is None:
                                        meta_t["embedding"] = emb
                                    else:
                                        blended = 0.8 * meta_t["embedding"] + 0.2 * emb
                                        nrm = float(np.linalg.norm(blended))
                                        if nrm > 1e-8:
                                            meta_t["embedding"] = blended / nrm
                        if use_jersey_ocr and track_id not in track_jerseys:
                            num = ocr_jersey_number_optional(frame, [x1, y1, x2, y2])
                            if num:
                                track_jerseys[track_id] = num

                # Ball Kalman tracker update (fills short gaps with explicit kalman-predicted state)
                if ball_kalman is not None:
                    bstate = ball_kalman.update(ball_dets_for_kalman, (height, width))
                    if bstate is not None:
                        bx1, by1, bx2, by2 = bstate.box_xyxy
                        ball_gp = [float(bstate.center[0]), float(by2)]
                        ball_proj = tcap_project(
                            frame_projector, ball_gp, (width, height),
                            camera_model=frame_camera_model, calibration_version=frame_calibration_version,
                        )
                        ball_proj["ballGroundEstimated"] = True
                        observations.append({
                            "id": "B0001",
                            "class": "ball",
                            "className": "sports ball",
                            "trackState": bstate.state,
                            "confidence": float(bstate.confidence),
                            "boxXYXY": bstate.box_xyxy,
                            "imageGroundPoint": ball_gp,
                            "projection": ball_proj,
                            "teamCluster": None,
                        })

                out_frame_index = resumed_frames + frame_index
                frame_record = {
                    "frameIndex": out_frame_index,
                    "sourceFrameIndex": source_frame_idx,
                    "timeSeconds": source_frame_idx / fps,
                    "detectionMode": "observed",
                    "observations": observations,
                }
                if frame_shot_id:
                    frame_record["cameraShotId"] = frame_shot_id
                    frame_record["shotBoundary"] = bool(shot_boundary)
                    frame_record["cutDetectedAtBoundary"] = bool(cut_detected and shot_boundary)
                if cam_state is not None:
                    frame_record["cameraShotType"] = cam_state.shot_type
                    frame_record["homographySource"] = cam_state.homography_source
                    frame_record["flowInliers"] = cam_state.flow_inliers
                    frame_record["estimatedDriftPx"] = cam_state.estimated_drift_px

                # Emit interpolated intermediate frames if --detect-fps skipped them
                if buffered_between_keyframes and last_keyframe_record is not None:
                    max_interp_gap = float(config.get("speed", {}).get("maxInterpolationGapSeconds", 0.25))
                    for mid_idx, mid_t in buffered_between_keyframes:
                        emit_frame_record(
                            interpolate_frame_observations(last_keyframe_record, frame_record, mid_idx, mid_t, max_gap_seconds=max_interp_gap)
                        )
                    buffered_between_keyframes.clear()

                emit_frame_record(frame_record)
                last_keyframe_record = frame_record
                if frame_index % max(1, int(fps * 2)) == 0:
                    print(f"Processed frame {out_frame_index}/{target_total or '?'}")

            # Flush trailing partial chunk
            if chunk_frames > 0 and pending_chunk_lines:
                cname = f"chunk_{chunk_start_rel:06d}_{processed_frame_count - 1:06d}.ndjson"
                (chunks_dir / cname).write_text("".join(pending_chunk_lines), encoding="utf-8")
                completed_chunk_files.append(cname)
                pending_chunk_lines.clear()
                _write_progress(
                    progress_path,
                    source_sha256=source_sha256,
                    start_frame=start_frame,
                    processed=processed_frame_count,
                    target_frames=target_total,
                    chunks_completed=completed_chunk_files,
                    elapsed_seconds=time.perf_counter() - inference_started,
                )
    finally:
        capture.release()

    decode_and_inference_wall_seconds = time.perf_counter() - inference_started
    seconds_per_frame = (decode_and_inference_wall_seconds / processed_frame_count) if processed_frame_count > 0 else None
    resolved_device_name = resolved_inference_device(model)
    accelerator_name = None
    if "GPU" in resolved_device_name.upper() and "CUDA" not in resolved_device_name.upper():
        try:
            import openvino as ov

            core = ov.Core()
            for device in core.available_devices:
                if device in resolved_device_name and device == "GPU":
                    accelerator_name = core.get_property(device, "FULL_DEVICE_NAME")
        except (ImportError, RuntimeError, ValueError):
            pass
    elif torch is not None and "CUDA" in resolved_device_name.upper() and torch.cuda.is_available():
        cuda_index = getattr(getattr(model.predictor, "device", None), "index", None)
        accelerator_name = torch.cuda.get_device_name(cuda_index)

    # Optional OSNet-style Re-ID relinking
    reid_remap = (
        relink_fragmented_tracks(
            track_reid_meta,
            cosine_threshold=float(config.get("trackingQuality", {}).get("reidCosineThreshold", 0.72)),
            max_gap_seconds=float(config.get("trackingQuality", {}).get("reidMaxGapSeconds", 4.0)),
        )
        if use_reid
        else {}
    )

    # Team clustering (4-way when enabled, deterministic 2-cluster otherwise)
    team_by_track: dict[str, str] = {}
    if use_four_way_teams and track_color_by_shot:
        for shot_key, color_map in track_color_by_shot.items():
            team_by_track.update(classify_four_groups(color_map, track_pitch_x_by_shot.get(shot_key)))
    else:
        for shot_features in track_features_by_shot.values():
            team_by_track.update(cluster_teams(shot_features))

    output_format = getattr(args, "format", "auto")
    json_frame_limit = getattr(args, "json_frame_limit", 3000)
    storage_format = "ndjson" if output_format == "ndjson" or (output_format == "auto" and processed_frame_count > json_frame_limit) else "json-array"
    short_frames: list[dict] | None = [] if storage_format == "json-array" else None
    all_enriched_for_metrics: list[dict] = []
    with raw_frames_path.open("r", encoding="utf-8") as raw_frames, enriched_frames_path.open("w", encoding="utf-8", newline="\n") as enriched_frames:
        for line in raw_frames:
            frame_record = json.loads(line)
            for observation in frame_record["observations"]:
                if observation["class"] == "person" and observation["id"]:
                    canonical_id = reid_remap.get(observation["id"], observation["id"])
                    observation["id"] = canonical_id
                    team_label = team_by_track.get(canonical_id, "unknown")
                    observation["teamCluster"] = team_label
                    ident = resolve_player_identity(canonical_id, team_label, track_jerseys.get(canonical_id), lineup)
                    if ident["displayName"]:
                        observation["displayName"] = ident["displayName"]
                    if ident["jerseyNumber"]:
                        observation["jerseyNumber"] = ident["jerseyNumber"]
            enriched_frames.write(json.dumps(frame_record, separators=(",", ":")) + "\n")
            if short_frames is not None:
                short_frames.append(frame_record)
            if processed_frame_count <= 6000:
                all_enriched_for_metrics.append(frame_record)

    tactical_metrics_doc = None
    if all_enriched_for_metrics:
        tactical_metrics_doc = compute_match_tactical_analytics(all_enriched_for_metrics, config=config.get("metrics"))
        (output / "tactical_metrics.json").write_text(json.dumps(tactical_metrics_doc, indent=2) + "\n", encoding="utf-8")

    try:
        ultralytics_ver = ultralytics.__version__ if ultralytics is not None else importlib.metadata.version("ultralytics")
    except importlib.metadata.PackageNotFoundError:
        ultralytics_ver = None

    metadata = {
        "schema": "touchline-video-analysis-1.0",
        "source": {
            "filename": video.name, "sizeBytes": video.stat().st_size, "sha256": source_sha256,
            "edgeFingerprintSha256": edge_fingerprint(video), "width": width, "height": height,
            "fps": fps, "sourceFrameCount": source_frame_count, "startFrame": start_frame,
        },
        "processing": {
            "detector": "OpenVINO Native YOLO" if (is_openvino_model and torch is None) else "Ultralytics YOLO",
            "model": args.model,
            "modelFormat": "OpenVINO IR directory" if is_openvino_model else "Ultralytics checkpoint",
            "inferenceBackend": "OpenVINO" if is_openvino_model else "PyTorch",
            "decodeBackend": decode_backend,
            "ultralyticsVersion": ultralytics_ver,
            "weightsSha256": weights_sha256,
            "weightsBytes": weights_bytes,
            "openvinoVersion": importlib.metadata.version("openvino") if is_openvino_model else None,
            "configSha256": config_sha256,
            "modelLicense": "AGPL-3.0 by default; weights are downloaded locally and not bundled by Touchline",
            "tracker": args.tracker,
            "trackerSource": "Native ByteTrack-style tracker" if (is_openvino_model and torch is None) else "Ultralytics track mode",
            "inferenceImageSize": args.image_size,
            "confidenceThreshold": args.confidence,
            "device": args.device or "auto",
            "deviceResolved": resolved_device_name,
            "pitchRoi": active_roi.as_list(),
            "tileGrid": [tile_rows, tile_cols],
            "detectFps": detect_fps or fps,
            "detectionStride": frame_stride,
            "cameraMode": camera_mode,
            "reidMerges": len(reid_remap),
            "teamClassification": "four-way torso-colour + spatial GK/referee grouping (anonymous clusters)" if use_four_way_teams else "deterministic two-cluster torso-colour grouping; output names Team A / Team B are arbitrary, never official home/away labels",
            "ballProjection": "2D Kalman gap-filling with ground-estimated flag" if use_ball_kalman else "unavailable without a supported ground-contact/height estimate",
            "cameraCutPolicy": "Hybrid optical-flow + pitch re-anchor with shot classifier and luma cut reset." if hybrid_tracker else "No camera-pose estimation. Shot-indexed mode uses an explicit source-bound calibration and resets tracker IDs at every declared boundary; an unconfigured detected cut stops analysis before the new frame.",
            "shotCalibrationSha256": sha256_file(Path(args.shot_calibrations).resolve()) if args.shot_calibrations else None,
            "modelLoadWallSeconds": model_load_wall_seconds,
            "decodeAndInferenceWallSeconds": decode_and_inference_wall_seconds,
            "decodeAndInferenceFramesPerSecond": processed_frame_count / decode_and_inference_wall_seconds if decode_and_inference_wall_seconds > 0 else None,
            "secondsPerFrame": seconds_per_frame,
        },
        "calibration": calibration,
        "pitch": {"lengthMetres": PITCH[0], "widthMetres": PITCH[1], "origin": calibration.get("pitchOrigin", "top-left")},
        "frameCountProcessed": processed_frame_count,
        "durationProcessedSeconds": (processed_frame_count / fps) if fps else 0,
        "frameStorage": storage_format,
        "runManifest": "run-manifest.json",
        "tacticalMetricsFile": "tactical_metrics.json" if tactical_metrics_doc is not None else None,
        "stoppedAtCameraChange": stop_reason,
        "tracks": {
            track_id: {"teamCluster": team_by_track.get(track_id, "unknown"), "colourSamples": len(features)}
            for shot_features in track_features_by_shot.values()
            for track_id, features in shot_features.items()
        },
    }
    export_started = time.perf_counter()
    try:
        skip_annotated = bool(getattr(args, "no_annotated_video", False))
        annotated_path = None if skip_annotated else write_annotated_video(
            video, output, metadata, args, enriched_frames_path, tactical_metrics=tactical_metrics_doc
        )
        metadata["annotatedVideo"] = annotated_path.name if annotated_path else None
        if storage_format == "ndjson":
            result_path = output / "analysis.ndjson"
            metadata["ndjsonRecordFormat"] = "One metadata record, followed by one frame record per processed frame; UTF-8 JSON Lines with a trailing newline."
            with result_path.open("w", encoding="utf-8", newline="\n") as destination:
                destination.write(json.dumps({"recordType": "metadata", "analysis": metadata}, separators=(",", ":")) + "\n")
                with enriched_frames_path.open("r", encoding="utf-8") as frames_file:
                    shutil.copyfileobj(frames_file, destination, length=1024 * 1024)
            (output / "analysis.json").unlink(missing_ok=True)
        else:
            result_path = output / "analysis.json"
            metadata["frames"] = short_frames or []
            result_path.write_text(json.dumps(metadata, separators=(",", ":")), encoding="utf-8")
            (output / "analysis.ndjson").unlink(missing_ok=True)
        export_wall_seconds = time.perf_counter() - export_started
        artifacts = [{"path": result_path.name, "sizeBytes": result_path.stat().st_size}]
        if annotated_path and annotated_path.is_file():
            artifacts.append({"path": annotated_path.name, "sizeBytes": annotated_path.stat().st_size})
        if (output / "tactical_metrics.json").is_file():
            artifacts.append({"path": "tactical_metrics.json", "sizeBytes": (output / "tactical_metrics.json").stat().st_size})
        manifest = {
            "schema": "touchline-video-run-manifest-1.0",
            "sourceSha256": source_sha256,
            "configSha256": config_sha256,
            "configuration": {
                "model": args.model,
                "weightsSha256": metadata["processing"]["weightsSha256"],
                "tracker": args.tracker,
                "device": args.device or "auto",
                "deviceResolved": resolved_device_name,
                "decodeBackend": decode_backend,
                "imageSize": args.image_size,
                "confidence": args.confidence,
                "startFrame": start_frame,
                "sourceFrameCount": source_frame_count,
                "framesProcessed": processed_frame_count,
                "sourceFps": fps,
                "detectFps": detect_fps or fps,
                "pitchRoi": active_roi.as_list(),
                "tileGrid": [tile_rows, tile_cols],
                "cameraMode": camera_mode,
                "chunkFrames": chunk_frames,
                "pitchOrigin": calibration.get("pitchOrigin", "top-left"),
            },
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "cpuModel": platform.processor() or None,
                "torch": torch.__version__ if torch is not None else "not-loaded",
                "cudaAvailable": bool(torch.cuda.is_available()) if torch is not None else False,
                "acceleratorModel": accelerator_name,
                "opencv": cv2.__version__,
                "ultralytics": ultralytics_ver,
                "openvino": importlib.metadata.version("openvino") if is_openvino_model else None,
                "numpy": np.__version__,
            },
            "timing": {
                "modelLoadWallSeconds": model_load_wall_seconds,
                "decodeAndInferenceWallSeconds": decode_and_inference_wall_seconds,
                "decodeAndInferenceFramesPerSecond": processed_frame_count / decode_and_inference_wall_seconds if decode_and_inference_wall_seconds > 0 else None,
                "secondsPerFrame": seconds_per_frame,
                "artifactExportWallSeconds": export_wall_seconds,
                "totalWallSeconds": time.perf_counter() - run_started,
            },
            "memory": {
                "peakProcessRssBytes": peak_process_rss_bytes(),
                "scope": "Peak host-process resident memory; CUDA/other accelerator memory is not included.",
            },
            "artifacts": artifacts,
        }
        (output / "run-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    finally:
        raw_frames_path.unlink(missing_ok=True)
        enriched_frames_path.unlink(missing_ok=True)
    print(f"Wrote {result_path}")
    spf_str = f"{seconds_per_frame:.4f} s/frame" if seconds_per_frame is not None else "n/a"
    print(f"{person_positions} observed person detections · {projected_positions} valid pitch projections · {len(team_by_track)} colour-grouped IDs · {spf_str}")
    if stop_reason:
        print(stop_reason, file=sys.stderr)
    return metadata


def write_annotated_video(
    video: Path,
    output: Path,
    metadata: dict,
    args: argparse.Namespace,
    frames_path: Path,
    tactical_metrics: dict | None = None,
) -> Path | None:
    capture = cv2.VideoCapture(str(video))
    start_frame = int(metadata.get("source", {}).get("startFrame", 0) or 0)
    if start_frame > 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    temporary = output / "annotated-opencv.mp4"
    final_path = output / "annotated.mp4"
    source = metadata["source"]
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), source["fps"], (source["width"], source["height"]))
    if not writer.isOpened():
        capture.release()
        return None
    overlay_style = getattr(args, "overlay_style", "boxes") or "boxes"
    pitch_origin = metadata.get("pitch", {}).get("origin", "top-left")
    metrics_by_frame = {
        fm["frameIndex"]: fm for fm in (tactical_metrics or {}).get("frames", [])
    }
    color_map = {"team-a": (210, 221, 232), "team-b": (91, 119, 237), "goalkeeper": (72, 206, 240), "referee": (180, 180, 185), "unknown": (64, 241, 200)}
    with frames_path.open("r", encoding="utf-8") as frames_file:
        for line in frames_file:
            frame_record = json.loads(line)
            ok, frame = capture.read()
            if not ok:
                break
            if overlay_style == "broadcast":
                frame = render_broadcast_frame(
                    frame,
                    frame_record,
                    metrics_by_frame.get(frame_record["frameIndex"]),
                    pitch_origin=pitch_origin,
                )
            else:
                for item in frame_record["observations"]:
                    x1, y1, x2, y2 = item["boxXYXY"]
                    team = item.get("teamCluster") or "unknown"
                    color = color_map.get(team, color_map["unknown"])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(1, round(source["width"] / 1200)))
                    label = f"{item.get('displayName') or item['id'] or 'untracked'} · {team} · {item['confidence']:.2f}"
                    cv2.putText(frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, max(0.45, source["width"] / 3000), color, 1, cv2.LINE_AA)
                cv2.putText(frame, f"Touchline · {frame_record['timeSeconds']:.2f}s · observed detections", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
    writer.release()
    capture.release()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        completed = subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(temporary), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(final_path)], capture_output=True, text=True)
        if completed.returncode == 0:
            temporary.unlink(missing_ok=True)
            return final_path
    temporary.replace(final_path)
    return final_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="Path to a local, rights-cleared football video")
    parser.add_argument("--config", help="Optional path to touchline.config.json")
    parser.add_argument("--model", default="yolo26s.pt", help="Ultralytics YOLO11/YOLO26 checkpoint (default yolo26s.pt) or a local OpenVINO IR directory")
    parser.add_argument("--tracker", choices=("bytetrack.yaml", "botsort.yaml"), default="bytetrack.yaml", help="ByteTrack baseline or BoT-SORT for ID association on moving-camera footage")
    parser.add_argument("--calibration", help="JSON with matching imagePoints and pitchPointsMetres; at least four pairs, >4 uses OpenCV RANSAC")
    parser.add_argument("--allow-calibration-reuse", action="store_true", help="Allow reusing a matching fixed-panorama camera calibration on a longer clip from the same match")
    parser.add_argument("--no-calibration", action="store_true", help="Headless pixel-space analysis: skip pitch calibration (no metre values), keep tracking across camera cuts by resetting the tracker and numbering shots")
    parser.add_argument("--shot-calibrations", help="Source-hash-bound JSON schedule with one manual planar calibration and frame range per camera shot")
    parser.add_argument("--output", help="Output directory; defaults to <video>-touchline beside the input")
    parser.add_argument("--device", help="Optional device selector: cpu, CUDA index (0), or xpu/GPU for an OpenVINO Intel GPU")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=1600, help="Inference image side length in pixels, default: 1600")
    parser.add_argument("--start-frame", type=int, default=0, help="Source frame index to start processing from")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame cap for a short, reviewed analysis pass")
    parser.add_argument("--chunk-frames", type=int, default=0, help="Write resumable NDJSON chunks every N frames (0 disables chunking)")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted chunked run from output/progress.json")
    parser.add_argument("--crop-pitch-roi", action="store_true", help="Crop panorama/wide frame to valid pitch ROI before detection")
    parser.add_argument("--roi", help="Explicit pixel ROI crop x1,y1,x2,y2 before detection")
    parser.add_argument("--tile-rows", type=int, default=1, help="Number of vertical tiles for small-player detection")
    parser.add_argument("--tile-cols", type=int, default=1, help="Number of horizontal tiles for small-player detection")
    parser.add_argument("--detect-fps", type=float, default=None, help="Run detector at lower FPS (e.g. 5) and interpolate intermediate frames")
    parser.add_argument("--hwaccel", choices=("auto", "cpu", "d3d11va", "dxva2", "qsv"), default="cpu", help="Optional hardware-accelerated video decode")
    parser.add_argument("--camera-mode", choices=("fixed", "broadcast"), default="fixed", help="Fixed camera or hybrid moving-camera broadcast tracker")
    parser.add_argument("--reanchor-interval", type=int, default=30, help="Broadcast mode: re-anchor interval in frames")
    parser.add_argument("--shot-classifier", action="store_true", default=True, help="Broadcast mode: classify wide/tight/replay/graphics and project only wide shots")
    parser.add_argument("--ball-kalman", action="store_true", help="Enable 2D Kalman gap-filling for ball tracks")
    parser.add_argument("--four-way-teams", action="store_true", help="Split detected players into team-a, team-b, goalkeeper, and referee")
    parser.add_argument("--reid", action="store_true", help="Enable OSNet-style stripe appearance Re-ID to relink fragmented tracks")
    parser.add_argument("--jersey-ocr", action="store_true", help="Enable optional jersey OCR if pytesseract is installed")
    parser.add_argument("--lineup", help="Optional lineup JSON mapping track IDs or team:jersey to player names")
    parser.add_argument("--overlay-style", choices=("boxes", "broadcast"), default="broadcast", help="Overlay renderer for annotated.mp4")
    parser.add_argument("--no-annotated-video", action="store_true", help="Skip rendering annotated.mp4 (useful for speed benchmarks)")
    parser.add_argument("--format", choices=("auto", "ndjson"), default="auto", help="Use a JSON array for short outputs and indexed-friendly JSON Lines for long outputs; force ndjson for any length")
    parser.add_argument("--json-frame-limit", type=int, default=3000, help="Auto mode stores short JSON arrays only up to this many frames")
    args = parser.parse_args()
    if not 0 < args.confidence < 1:
        parser.error("--confidence must be between 0 and 1")
    if args.image_size < 320:
        parser.error("--image-size must be at least 320")
    if args.max_frames < 0 or args.json_frame_limit < 1 or args.start_frame < 0 or args.chunk_frames < 0:
        parser.error("--max-frames, --start-frame, --chunk-frames must be nonnegative and --json-frame-limit positive")
    if args.calibration and args.shot_calibrations:
        parser.error("Use either --calibration or --shot-calibrations, not both")
    if args.no_calibration and (args.calibration or args.shot_calibrations):
        parser.error("--no-calibration cannot be combined with --calibration or --shot-calibrations")
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Analysis failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
