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
    import torch
    import ultralytics
    from ultralytics import YOLO
except ImportError as error:
    print(
        "Vision dependencies are missing. Create a virtual environment and install "
        "scripts/requirements-vision.txt. See README.md.",
        file=sys.stderr,
    )
    raise SystemExit(2) from error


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
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    left, right = max(0, x1 + round(width * 0.2)), min(frame.shape[1], x2 - round(width * 0.2))
    top, bottom = max(0, y1 + round(height * 0.2)), min(frame.shape[0], y1 + round(height * 0.6))
    if right - left < 4 or bottom - top < 4:
        return None
    crop = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    valid = hsv[(hsv[:, 1] >= 35) & (hsv[:, 2] >= 35)]
    if len(valid) < 8:
        return None
    hue = float(np.median(valid[:, 0])) * (2 * math.pi / 180)
    saturation = float(np.median(valid[:, 1])) / 255
    value = float(np.median(valid[:, 2])) / 255
    return [saturation * math.cos(hue), saturation * math.sin(hue), value * 0.35]


def cluster_teams(track_features: dict[str, list[list[float]]]) -> dict[str, str]:
    usable = [(track_id, np.median(np.asarray(features), axis=0)) for track_id, features in track_features.items() if len(features) >= 3]
    if len(usable) < 4:
        return {}
    values = np.asarray([feature for _, feature in usable], dtype=np.float64)
    first = 0
    second = int(np.argmax(np.linalg.norm(values - values[first], axis=1)))
    centroids = np.asarray([values[first], values[second]])
    if np.linalg.norm(centroids[0] - centroids[1]) < 0.18:
        return {}
    labels = np.zeros(len(values), dtype=int)
    for _ in range(40):
        distances = np.linalg.norm(values[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = np.argmin(distances, axis=1)
        updated = np.asarray([values[new_labels == group].mean(axis=0) if np.any(new_labels == group) else centroids[group] for group in (0, 1)])
        if np.array_equal(labels, new_labels) and np.allclose(updated, centroids):
            break
        labels, centroids = new_labels, updated
    if np.any(np.bincount(labels, minlength=2) < 2):
        return {}
    first_seen_cluster = int(labels[0])
    mapping = {first_seen_cluster: "team-a", 1 - first_seen_cluster: "team-b"}
    result = {}
    for (track_id, feature), label in zip(usable, labels):
        if np.linalg.norm(feature - centroids[label]) <= 0.42:
            result[track_id] = mapping[int(label)]
    return result


def _names(model: YOLO) -> dict[int, str]:
    raw = model.names
    return {int(key): str(value).lower() for key, value in raw.items()} if isinstance(raw, dict) else {index: str(value).lower() for index, value in enumerate(raw)}


def _find_class(names: dict[int, str], aliases: set[str]) -> set[int]:
    return {class_id for class_id, name in names.items() if name.strip().lower() in aliases}


def load_yolo_model(model_argument: str) -> tuple[YOLO, Path]:
    candidate = Path(model_argument).expanduser()
    if candidate.is_file():
        weight_path = candidate.resolve()
        return YOLO(str(weight_path)), weight_path
    if candidate.is_dir():
        model_path = candidate.resolve()
        if not any(model_path.glob("*.xml")) or not any(model_path.glob("*.bin")):
            raise ValueError("A local model directory must contain an OpenVINO IR .xml graph and .bin weights file.")
        try:
            importlib.metadata.version("openvino")
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError("OpenVINO model selected; install scripts/requirements-openvino.txt in the vision environment first.") from error
        return YOLO(str(model_path)), model_path
    if candidate.name != model_argument or model_argument not in OFFICIAL_NAMED_DETECTION_WEIGHTS:
        raise FileNotFoundError("Use an existing local detection-weights file or an official Ultralytics YOLO11/YOLO26 detection size: n, s, m, l, or x.")
    cache = Path.home() / ".cache" / "touchline" / "weights"
    cache.mkdir(parents=True, exist_ok=True)
    weight_path = cache / model_argument
    if weight_path.is_file():
        return YOLO(str(weight_path)), weight_path
    original_directory = Path.cwd()
    try:
        os.chdir(cache)
        model = YOLO(model_argument)
    finally:
        os.chdir(original_directory)
    if not weight_path.is_file():
        raise FileNotFoundError(f"Ultralytics did not create the expected model file at {weight_path}.")
    return model, weight_path


def run(args: argparse.Namespace) -> dict:
    run_started = time.perf_counter()
    video = Path(args.video).resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    output = Path(args.output).resolve() if args.output else video.parent / f"{video.stem}-touchline"
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open video: {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Video must expose finite frame rate and frame dimensions; inspect variable-frame-rate files with ffprobe first.")
    source_sha256 = sha256_file(video)
    shot_plans = None
    if args.shot_calibrations:
        shot_plans, calibration = load_shot_calibrations(Path(args.shot_calibrations).resolve(), source_sha256, source_frame_count, fps, (width, height))
        matrix = None
    elif args.calibration:
        matrix, calibration = load_calibration(Path(args.calibration).resolve())
    else:
        matrix, calibration = choose_four_pitch_corners(video)
    expected_video_hash = calibration.get("sourceVideoSha256")
    if expected_video_hash and expected_video_hash != source_sha256:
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
    model_load_started = time.perf_counter()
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
    raw_frames_path = output / ".analysis-frames.raw.ndjson"
    enriched_frames_path = output / ".analysis-frames.enriched.ndjson"
    track_features_by_shot: dict[str, dict[str, list[list[float]]]] = {}
    previous_signature = None
    stop_reason = None
    total_frames = 0
    processed_frame_count = 0
    person_positions = 0
    projected_positions = 0
    active_shot_index = 0
    shot_boundaries = {shot["startFrame"]: index for index, shot in enumerate(shot_plans or [])}
    print(f"Model {args.model} · tracker {args.tracker} · {width} × {height} · {fps:g} fps · device {args.device or 'auto'}")

    inference_started = time.perf_counter()
    try:
        with raw_frames_path.open("w", encoding="utf-8", newline="\n") as raw_frames:
          while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index = total_frames
            if args.max_frames and frame_index >= args.max_frames:
                break
            total_frames += 1
            probe = cv2.cvtColor(cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
            cut_detected = False
            if previous_signature is not None:
                difference = np.abs(probe - previous_signature)
                if float(difference.mean()) >= 34 and float((difference >= 28).mean()) >= 0.32:
                    cut_detected = True
            next_shot_index = declared_shot_boundary(shot_boundaries, frame_index, active_shot_index)
            shot_boundary = next_shot_index is not None
            if cut_detected and shot_plans and not shot_boundary:
                stop_reason = f"Possible camera cut/view change at frame {frame_index} ({frame_index / fps:.3f} s) has no matching shot-calibration boundary; analysis stopped before this frame."
                break
            if cut_detected and not shot_plans:
                stop_reason = f"Possible camera cut/view change at frame {frame_index} ({frame_index / fps:.3f} s); old calibration invalidated and this shot stopped."
                break
            reset_tracker = False
            if shot_boundary:
                active_shot_index = next_shot_index
                reset_tracker = True
            active_shot = shot_plans[active_shot_index] if shot_plans else None
            if active_shot:
                active_matrix = active_shot["matrix"]
                active_calibration = active_shot["calibration"]
                projector = lambda u, v, h=active_matrix: project_point(h, u, v)
                frame_camera_model = active_calibration["cameraModel"]
                frame_calibration_version = active_calibration["version"]
                frame_shot_id = active_shot["id"]
            else:
                active_calibration = calibration
                frame_camera_model = camera_model
                frame_calibration_version = calibration.get("version")
                frame_shot_id = None
            previous_signature = probe

            results = model.track(
                frame,
                # A declared shot boundary drops every prior view's tracker
                # state before processing the first frame under its calibration.
                persist=not reset_tracker,
                tracker=args.tracker,
                classes=sorted(person_classes | ball_classes),
                conf=args.confidence,
                imgsz=args.image_size,
                device=args.device or None,
                verbose=False,
            )
            result = results[0]
            observations = []
            boxes = result.boxes
            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.cpu().numpy()
                class_ids = boxes.cls.int().cpu().tolist()
                scores = boxes.conf.cpu().numpy().tolist()
                ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
                for detection_index, (coordinates, class_id, score, raw_track_id) in enumerate(zip(xyxy, class_ids, scores, ids)):
                    class_name = names.get(int(class_id), f"class-{class_id}")
                    is_person = int(class_id) in person_classes
                    is_ball = int(class_id) in ball_classes
                    if not is_person and not is_ball:
                        continue
                    x1, y1, x2, y2 = [max(0, int(round(value))) for value in coordinates]
                    x2, y2 = min(width - 1, x2), min(height - 1, y2)
                    track_id = f"{('P' if is_person else 'B')}{int(raw_track_id):04d}" if raw_track_id is not None else None
                    if track_id and shot_plans and len(shot_plans) > 1:
                        track_id = f"{frame_shot_id}-{track_id}"
                    ground_point = [(x1 + x2) / 2, float(y2)] if is_person else None
                    projection = tcap_project(projector, ground_point, (width, height), camera_model=frame_camera_model, calibration_version=frame_calibration_version) if ground_point else {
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
                        feature = torso_feature(frame, [x1, y1, x2, y2])
                        if feature:
                            feature_shot = frame_shot_id or "single-shot"
                            feature_samples = track_features_by_shot.setdefault(feature_shot, {}).setdefault(track_id, [])
                            if len(feature_samples) < 30:
                                feature_samples.append(feature)
            frame_record = {"frameIndex": frame_index, "timeSeconds": frame_index / fps, "observations": observations}
            if frame_shot_id:
                frame_record["cameraShotId"] = frame_shot_id
                frame_record["shotBoundary"] = bool(shot_boundary)
                frame_record["cutDetectedAtBoundary"] = bool(cut_detected and shot_boundary)
            raw_frames.write(json.dumps(frame_record, separators=(",", ":")) + "\n")
            processed_frame_count += 1
            if frame_index % max(1, int(fps * 2)) == 0:
                print(f"Processed frame {frame_index}/{source_frame_count or '?'}")
    finally:
        capture.release()
    decode_and_inference_wall_seconds = time.perf_counter() - inference_started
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
    elif "CUDA" in resolved_device_name.upper() and torch.cuda.is_available():
        cuda_index = getattr(getattr(model.predictor, "device", None), "index", None)
        accelerator_name = torch.cuda.get_device_name(cuda_index)

    team_by_track = {}
    for shot_features in track_features_by_shot.values():
        team_by_track.update(cluster_teams(shot_features))
    output_format = getattr(args, "format", "auto")
    json_frame_limit = getattr(args, "json_frame_limit", 3000)
    storage_format = "ndjson" if output_format == "ndjson" or (output_format == "auto" and processed_frame_count > json_frame_limit) else "json-array"
    short_frames: list[dict] | None = [] if storage_format == "json-array" else None
    with raw_frames_path.open("r", encoding="utf-8") as raw_frames, enriched_frames_path.open("w", encoding="utf-8", newline="\n") as enriched_frames:
        for line in raw_frames:
            frame_record = json.loads(line)
            for observation in frame_record["observations"]:
                if observation["class"] == "person" and observation["id"]:
                    observation["teamCluster"] = team_by_track.get(observation["id"], "unknown")
            enriched_frames.write(json.dumps(frame_record, separators=(",", ":")) + "\n")
            if short_frames is not None:
                short_frames.append(frame_record)
    metadata = {
        "schema": "touchline-video-analysis-1.0",
        "source": {"filename": video.name, "sizeBytes": video.stat().st_size, "sha256": source_sha256, "edgeFingerprintSha256": edge_fingerprint(video), "width": width, "height": height, "fps": fps, "sourceFrameCount": source_frame_count},
        "processing": {
            "detector": "Ultralytics YOLO",
            "model": args.model,
            "modelFormat": "OpenVINO IR directory" if is_openvino_model else "Ultralytics checkpoint",
            "inferenceBackend": "OpenVINO" if is_openvino_model else "PyTorch",
            "ultralyticsVersion": ultralytics.__version__,
            "weightsSha256": weights_sha256,
            "weightsBytes": weights_bytes,
            "openvinoVersion": importlib.metadata.version("openvino") if is_openvino_model else None,
            "modelLicense": "AGPL-3.0 by default; weights are downloaded by Ultralytics and not bundled by Touchline",
            "tracker": args.tracker,
            "trackerSource": "Ultralytics track mode",
            "inferenceImageSize": args.image_size,
            "confidenceThreshold": args.confidence,
            "device": args.device or "auto",
            "deviceResolved": resolved_device_name,
            "teamClassification": "deterministic two-cluster torso-colour grouping; output names Team A / Team B are arbitrary, never official home/away labels",
            "ballProjection": "unavailable without a supported ground-contact/height estimate",
            "cameraCutPolicy": "No camera-pose estimation. Shot-indexed mode uses an explicit source-bound calibration and resets tracker IDs at every declared boundary; an unconfigured detected cut stops analysis before the new frame.",
            "shotCalibrationSha256": sha256_file(Path(args.shot_calibrations).resolve()) if args.shot_calibrations else None,
            "modelLoadWallSeconds": model_load_wall_seconds,
            "decodeAndInferenceWallSeconds": decode_and_inference_wall_seconds,
            "decodeAndInferenceFramesPerSecond": processed_frame_count / decode_and_inference_wall_seconds if decode_and_inference_wall_seconds > 0 else None,
        },
        "calibration": calibration,
        "pitch": {"lengthMetres": PITCH[0], "widthMetres": PITCH[1], "origin": calibration.get("pitchOrigin", "top-left")},
        "frameCountProcessed": processed_frame_count,
        "durationProcessedSeconds": (processed_frame_count / fps) if fps else 0,
        "frameStorage": storage_format,
        "runManifest": "run-manifest.json",
        "stoppedAtCameraChange": stop_reason,
        "tracks": {track_id: {"teamCluster": team_by_track.get(track_id, "unknown"), "colourSamples": len(features)} for shot_features in track_features_by_shot.values() for track_id, features in shot_features.items()},
    }
    export_started = time.perf_counter()
    try:
        annotated_path = write_annotated_video(video, output, metadata, args, enriched_frames_path)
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
        manifest = {
            "schema": "touchline-video-run-manifest-1.0",
            "sourceSha256": source_sha256,
            "configuration": {
                "model": args.model,
                "weightsSha256": metadata["processing"]["weightsSha256"],
                "tracker": args.tracker,
                "device": args.device or "auto",
                "deviceResolved": resolved_device_name,
                "imageSize": args.image_size,
                "confidence": args.confidence,
                "sourceFrameCount": source_frame_count,
                "framesProcessed": processed_frame_count,
                "sourceFps": fps,
            "pitchOrigin": calibration.get("pitchOrigin", "top-left"),
            },
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "cpuModel": platform.processor() or None,
                "torch": torch.__version__,
                "cudaAvailable": torch.cuda.is_available(),
                "acceleratorModel": accelerator_name,
                "opencv": cv2.__version__,
                "ultralytics": ultralytics.__version__,
                "openvino": importlib.metadata.version("openvino") if is_openvino_model else None,
                "numpy": np.__version__,
            },
            "timing": {
                "modelLoadWallSeconds": model_load_wall_seconds,
                "decodeAndInferenceWallSeconds": decode_and_inference_wall_seconds,
                "decodeAndInferenceFramesPerSecond": processed_frame_count / decode_and_inference_wall_seconds if decode_and_inference_wall_seconds > 0 else None,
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
    print(f"{person_positions} observed person detections · {projected_positions} valid pitch projections · {len(team_by_track)} colour-grouped IDs")
    if stop_reason:
        print(stop_reason, file=sys.stderr)
    return metadata


def write_annotated_video(video: Path, output: Path, metadata: dict, args: argparse.Namespace, frames_path: Path) -> Path | None:
    capture = cv2.VideoCapture(str(video))
    temporary = output / "annotated-opencv.mp4"
    final_path = output / "annotated.mp4"
    source = metadata["source"]
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), source["fps"], (source["width"], source["height"]))
    if not writer.isOpened():
        capture.release()
        return None
    color_map = {"team-a": (210, 221, 232), "team-b": (91, 119, 237), "unknown": (64, 241, 200)}
    with frames_path.open("r", encoding="utf-8") as frames_file:
        for line in frames_file:
            frame_record = json.loads(line)
            ok, frame = capture.read()
            if not ok:
                break
            for item in frame_record["observations"]:
                x1, y1, x2, y2 = item["boxXYXY"]
                team = item.get("teamCluster") or "unknown"
                color = color_map[team]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(1, round(source["width"] / 1200)))
                label = f"{item['id'] or 'untracked'} · {team} · {item['confidence']:.2f}"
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
    parser.add_argument("--model", default="yolo26s.pt", help="Ultralytics YOLO11/YOLO26 checkpoint (default yolo26s.pt) or a local OpenVINO IR directory")
    parser.add_argument("--tracker", choices=("bytetrack.yaml", "botsort.yaml"), default="bytetrack.yaml", help="ByteTrack baseline or BoT-SORT for ID association on moving-camera footage")
    parser.add_argument("--calibration", help="JSON with matching imagePoints and pitchPointsMetres; at least four pairs, >4 uses OpenCV RANSAC")
    parser.add_argument("--shot-calibrations", help="Source-hash-bound JSON schedule with one manual planar calibration and frame range per camera shot")
    parser.add_argument("--output", help="Output directory; defaults to <video>-touchline beside the input")
    parser.add_argument("--device", help="Optional device selector: cpu, CUDA index (0), or xpu for an OpenVINO Intel GPU")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=1600, help="Inference image side length in pixels, default: 1600")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame cap for a short, reviewed analysis pass")
    parser.add_argument("--format", choices=("auto", "ndjson"), default="auto", help="Use a JSON array for short outputs and indexed-friendly JSON Lines for long outputs; force ndjson for any length")
    parser.add_argument("--json-frame-limit", type=int, default=3000, help="Auto mode stores short JSON arrays only up to this many frames")
    args = parser.parse_args()
    if not 0 < args.confidence < 1:
        parser.error("--confidence must be between 0 and 1")
    if args.image_size < 320:
        parser.error("--image-size must be at least 320")
    if args.max_frames < 0 or args.json_frame_limit < 1:
        parser.error("--max-frames must be nonnegative and --json-frame-limit must be positive")
    if args.calibration and args.shot_calibrations:
        parser.error("Use either --calibration or --shot-calibrations, not both")
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Analysis failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
