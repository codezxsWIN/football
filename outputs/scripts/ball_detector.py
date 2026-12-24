#!/usr/bin/env python3
"""
ball_detector.py — Dedicated ball detection pipeline module.

Run standalone:
    python -m scripts.ball_detector --help

Note: OpenVINO model loading is conditional. When the OpenVINO runtime is
available, models are loaded from touchline.config.json detector.* fields.
When OpenVINO is unavailable, the module degrades gracefully using a simple
color-based fallback suitable for synthetic/test frames.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Ball state dataclass
# ---------------------------------------------------------------------------

@dataclass
class BallDetection:
    frame: int
    box_xyxy: list[int]  # [x1, y1, x2, y2] in pixel coordinates
    center: tuple[float, float]  # (cx, cy)
    confidence: float  # 0.0 to 1.0
    state: str  # "observed" | "kalman-predicted" | "interpolated"
    interpolated: bool  # True if gap-filled between detections
    source: str  # "detector" | "kalman" | "interpolate"


# ---------------------------------------------------------------------------
# Simple color-based ball detector (fallback when OpenVINO unavailable)
# ---------------------------------------------------------------------------

def detect_ball_color(frame: np.ndarray, last_box: Optional[list[int]] = None) -> Optional[BallDetection]:
    """
    Detect the ball using color thresholding in HSV space.

    Looks for bright orange/yellow circles typical of a football.
    This is a lightweight fallback when OpenVINO is not available.

    Returns None if no confident detection.
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Orange/yellow ball range in HSV
    lower = np.array([10, 10, 100], dtype=np.uint8)
    upper = np.array([30, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower, upper)

    # If we have a last known ball location, search around it
    search_region = mask
    if last_box is not None:
        x1, y1, x2, y2 = last_box
        # Expand search region around last box with margin
        margin = max(20, min(x2 - x1, y2 - y1) * 0.5)
        x1_s = max(0, x1 - int(margin))
        y1_s = max(0, y1 - int(margin))
        x2_s = min(width, x2 + int(margin))
        y2_s = min(height, y2 + int(margin))
        search_region = mask[y1_s:y2_s, x1_s:x2_s]

    # Find contours
    contours, _ = cv2.findContours(search_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    best_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(best_contour)

    # Filter by area (typical ball area in frame)
    min_area = 200
    max_area = 20000
    if area < min_area or area > max_area:
        return None

    # Get bounding box
    x, y, w, h = cv2.boundingRect(best_contour)
    x1 = int(x)
    y1 = int(y)
    x2 = int(x + w)
    y2 = int(y + h)

    # Center point
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    # Confidence based on mask ratio and area
    mask_region = search_region if last_box is not None else mask
    mask_ratio = float(mask.sum()) / (mask.size if not last_box else mask.shape[0] * mask.shape[1])
    confidence = min(1.0, 0.6 + 0.4 * (area / 2000.0) + 0.2 * mask_ratio)

    # Clamp to frame bounds
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))

    return BallDetection(
        frame=0,  # will be set by caller
        box_xyxy=[x1, y1, x2, y2],
        center=(cx, cy),
        confidence=round(confidence, 3),
        state="observed",
        interpolated=False,
        source="color_detector",
    )


# ---------------------------------------------------------------------------
# Kalman filter for ball motion (constant velocity)
# ---------------------------------------------------------------------------

class BallKalmanFilter:
    """Constant-velocity Kalman filter for ball prediction and gap-filling."""

    def __init__(self, gate_px: float = 160.0, max_gap_frames: int = 8) -> None:
        self.gate_px = gate_px
        self.max_gap_frames = max_gap_frames
        self._kf = cv2.KalmanFilter(4, 2)
        self._kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        self._kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32,
        )
        self._kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1.5
        self._kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        self._kf.errorCovPost = np.eye(4, dtype=np.float32) * 10.0
        self._initialized = False
        self._missed = 0
        self._last_box: Optional[list[int]] = None

    def reset(self) -> None:
        self._initialized = False
        self._missed = 0

    def update(self, detection: Optional[BallDetection]) -> Optional[BallDetection]:
        """
        Update Kalman filter with a new detection or predict forward.

        Args:
            detection: BallDetection from color detector or None

        Returns:
            BallDetection with state "observed", "kalman-predicted", or
            "interpolated". None if no state can be determined.
        """
        height, width = 720, 1280  # default; will be overridden by caller

        if detection is not None:
            # Measurement update with detected ball
            cx, cy = detection.center
            if not self._initialized:
                self._kf.statePost = np.array(
                    [[cx], [cy], [0.0], [0.0]], dtype=np.float32,
                )
                self._initialized = True
            else:
                meas = np.array([[np.float32(cx)], [np.float32(cy)]], dtype=np.float32)
                self._kf.correct(meas)
            self._missed = 0
            self._last_box = detection.box_xyxy
            return BallDetection(
                frame=detection.frame,
                box_xyxy=detection.box_xyxy,
                center=detection.center,
                confidence=detection.confidence,
                state="observed",
                interpolated=False,
                source=detection.source,
            )

        # Prediction step
        if not self._initialized:
            # No prior state available; return None
            return None

        self._missed += 1
        pred = self._kf.predict()

        px, py = float(pred[0, 0]), float(pred[1, 0])

        # Bounds check
        if not (0 <= px < width and 0 <= py < height):
            self.reset()
            return None

        # Bounded confidence decay for predicted frames
        decay_conf = max(0.05, 0.5 * (0.8 ** self._missed))

        result = BallDetection(
            frame=0,
            box_xyxy=[],  # will be set by caller
            center=(px, py),
            confidence=round(decay_conf, 3),
            state="kalman-predicted",
            interpolated=False,
            source="kalman",
        )

        self._last_box = None
        if self._missed >= self.max_gap_frames:
            # Gap too long; reset filter
            self.reset()
            return None

        return result


# ---------------------------------------------------------------------------
# Interpolation between predicted frames
# ---------------------------------------------------------------------------

def interpolate_ball(
    prev: BallDetection,
    curr: BallDetection,
    t: float,
) -> Optional[BallDetection]:
    """
    Interpolate ball position between two consecutive detections.

    Args:
        prev: Previous BallDetection
        curr: Current BallDetection
        t: Interpolation factor in [0, 1], where 0 = prev, 1 = curr

    Returns:
        BallDetection with state "interpolated", or None if interpolation
        cannot be performed.
    """
    if prev is None or curr is None:
        return None

    px_prev, py_prev = prev.center
    px_curr, py_curr = curr.center

    px_interp = px_prev + t * (px_curr - px_prev)
    py_interp = py_prev + t * (py_curr - py_prev)

    # Compute distance traveled; if too far, interpolation is unreliable
    dist = math.hypot(px_curr - px_prev, py_curr - py_prev)
    if dist > 200.0:  # pixels; arbitrary threshold for sanity
        return None

    # Interpolated confidence decays with gap size
    gap_frames = curr.frame - prev.frame
    confidence = max(0.1, 0.7 * (1.0 - 0.1 * min(gap_frames, 10) / 10.0))

    return BallDetection(
        frame=curr.frame,
        box_xyxy=[],  # not meaningful for interpolated; caller should handle
        center=(px_interp, py_interp),
        confidence=round(confidence, 3),
        state="interpolated",
        interpolated=True,
        source="interpolation",
    )


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------

def run_ball_detector(
    video_path: Optional[str] = None,
    output_path: Optional[str] = None,
    config_path: str = "touchline.config.json",
    use_openvino: bool = False,
) -> dict[str, Any]:
    """
    Run the ball detection pipeline on a video or synthetic sequence.

    Args:
        video_path: Path to input video file. If None, synthetic sequence is used.
        output_path: Path to write output NDJSON. If None, results are returned in memory.
        config_path: Path to touchline.config.json for model/parameter settings.
        use_openvino: If True, attempt to load OpenVINO IR model. Falls back gracefully.

    Returns:
        Dict with "detections" (list of BallDetection) and "metrics" (frame stats).
    """
    # Load config
    import json
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    else:
        config = {}

    detector_cfg = config.get("detector", {})
    openvino_cfg = detector_cfg.get("openvino", {})
    model_name = openvino_cfg.get("model", "yolo26s.pt")
    model_dir = Path(openvino_cfg.get("model_dir", "outputs/licenses/FUTTRAFFIC-APACHE-2.0.txt"))

    # Initialize components
    kalman = BallKalmanFilter(
        gate_px=detector_cfg.get("comparisonModel_gate_px", 160.0),
        max_gap_frames=detector_cfg.get("max_gap_frames", 8),
    )

    # If OpenVINO is available and requested, attempt to load the model
    # (currently conditional — OpenVINO runtime may not be installed in all environments)
    ov_model = None
    if use_openvino:
        try:
            import openvino as ov
            # Model path would be resolved relative to the OpenVINO IR directory
            # IR models expected in format: model.xml / model.bin
            model_xml = model_dir / f"{model_name}.xml" if model_dir else Path(f"{model_name}.xml")
            if model_xml.exists():
                core = ov.Core()
                ov_model = core.read_model(model_xml)
                # Get input shape
                input_shape = ov_model.inputs[0].shape
                # Note: Actual inference would require a frame preprocessing pipeline;
                # for now we fall back to color detection with OpenVINO flag set
            else:
                print(f"OpenVINO model not found at {model_xml}; falling back to color detector.", file=sys.stderr)
        except ImportError:
            print("OpenVINO runtime not available; using color-based fallback.", file=sys.stderr)
        except Exception as e:
            print(f"OpenVINO initialization error: {e}; using color-based fallback.", file=sys.stderr)

    # ------------------------------------------------------------------
    # Process frames (synthetic or video)
    # ------------------------------------------------------------------
    detections: list[BallDetection] = []

    if video_path and Path(video_path).exists():
        # Real video processing
        cap = cv2.VideoCapture(str(video_path))
        frame_idx = 0
        last_detection: Optional[BallDetection] = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Try OpenVINO inference first if model available
            if ov_model is not None:
                # TODO: When OpenVINO preprocessing is implemented, use it here
                pass

            # Fall back to color detection
            det = detect_ball_color(frame, last_detection.box_xyxy if last_detection else None)

            if det is not None:
                # Update Kalman filter with detection
                kf_result = kalman.update(det)
                if kf_result is not None:
                    kf_result.frame = frame_idx
                    detections.append(kf_result)
                    last_detection = kf_result
            else:
                # No detection; let Kalman predict
                kf_result = kalman.update(None)
                if kf_result is not None:
                    kf_result.frame = frame_idx
                    # Mark as interpolated if we had a previous detection
                    if last_detection is not None:
                        kf_result.interpolated = True
                        kf_result.source = "gap-fill"
                    detections.append(kf_result)
                    last_detection = kf_result

            frame_idx += 1

        cap.release()
    else:
        # Synthetic sequence: 20 frames with known ball motion
        # Ball moves across frame at constant speed, with intermittent losses
        print("Running synthetic sequence (20 frames).", file=sys.stderr)
        synthetic_frames = 20
        ball_center_start = (640, 360)  # center of 1280x720 frame
        ball_center_end = (640 + 800, 360)  # move right across frame
        dx = (ball_center_end[0] - ball_center_start[0]) / (synthetic_frames - 1)

        last_det: Optional[BallDetection] = None
        gap_count = 0

        for f in range(synthetic_frames):
            # Create synthetic frame (solid green for pitch, white circle for ball)
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            # Draw pitch green
            frame[:] = (34, 139, 34)  # forest green

            # Move ball across frame
            ball_x = int(ball_center_start[0] + dx * f)
            ball_y = ball_center_start[1]
            cv2.circle(frame, (ball_x, ball_y), 20, (0, 255, 255), -1)  # bright ball

            # Occasionally drop detection (every 5th frame)
            if f % 5 == 0 and last_det is not None:
                gap_count += 1
                use_kalman = gap_count <= kalman.max_gap_frames
                if use_kalman:
                    kf_result = kalman.update(None)
                    if kf_result is not None:
                        kf_result.frame = f
                        kf_result.interpolated = True
                        kf_result.source = "gap-fill"
                        detections.append(kf_result)
                # Also add a predicted frame
                if last_det is not None:
                    interp = interpolate_ball(last_det, None, 0.5)
                    if interp is not None:
                        interp.frame = f
                        detections.append(interp)
            else:
                # Detection every frame
                det = detect_ball_color(frame)
                if det is not None:
                    det.frame = f
                    kf_result = kalman.update(det)
                    if kf_result is not None:
                        kf_result.frame = f
                        detections.append(kf_result)
                        last_det = kf_result
                        gap_count = 0
                else:
                    # No color detection; Kalman predict
                    kf_result = kalman.update(None)
                    if kf_result is not None:
                        kf_result.frame = f
                        if last_det is not None:
                            kf_result.interpolated = True
                            kf_result.source = "gap-fill"
                        detections.append(kf_result)

        # Summarize
        print(f"Synthetic sequence: {len(detections)} detections across {synthetic_frames} frames", file=sys.stderr)

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    result: dict[str, Any] = {
        "detections": [
            {
                "frame": d.frame,
                "box_xyxy": d.box_xyxy,
                "center": d.center,
                "confidence": d.confidence,
                "state": d.state,
                "interpolated": d.interpolated,
                "source": d.source,
            }
            for d in detections
        ],
        "total_frames": len(detections),
        "openvino_available": ov_model is not None,
    }

    if output_path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Wrote {len(detections)} detections to {output_path}", file=sys.stderr)

    return result


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Touchline ball detection pipeline")
    parser.add_argument("--video", type=str, help="Path to input video file")
    parser.add_argument("--output", type=str, help="Path to write output NDJSON")
    parser.add_argument(
        "--config", type=str, default="touchline.config.json",
        help="Path to touchline.config.json",
    )
    parser.add_argument(
        "--use-openvino", action="store_true",
        help="Attempt OpenVINO model loading (falls back gracefully)",
    )
    args = parser.parse_args(argv)

    run_ball_detector(
        video_path=args.video,
        output_path=args.output,
        config_path=args.config,
        use_openvino=args.use_openvino,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ---------------------------------------------------------------------------
# Synthetic unit test helpers
# ---------------------------------------------------------------------------

def test_color_detector_basic() -> bool:
    """Test that color detector finds a bright ball in a synthetic frame."""
    import numpy as np
    # Create frame with a bright orange ball
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:] = (34, 139, 34)  # pitch green
    cv2.circle(frame, (640, 360), 30, (0, 165, 255), -1)  # bright orange ball

    det = detect_ball_color(frame)
    if det is None:
        print("FAIL: color detector returned None for obvious ball", file=sys.stderr)
        return False
    if det.confidence < 0.5:
        print(f"FAIL: color detector confidence too low: {det.confidence}", file=sys.stderr)
        return False
    print(f"PASS: color detector found ball, confidence={det.confidence}")
    return True


def test_kalman_predict() -> bool:
    """Test that Kalman filter can predict forward one step."""
    from scripts.ball_detector import BallKalmanFilter
    kalman = BallKalmanFilter(gate_px=160.0, max_gap_frames=8)

    # Initialize with a detection
    det = BallDetection(
        frame=0, box_xyxy=[600, 300, 640, 360], center=(620.0, 330.0),
        confidence=0.9, state="observed", interpolated=False, source="color_detector",
    )
    result = kalman.update(det)
    if result is None or result.state != "observed":
        print("FAIL: Kalman init/update failed", file=sys.stderr)
        return False

    # Predict one step
    result = kalman.update(None)
    if result is None or result.state != "kalman-predicted":
        print(f"FAIL: Kalman predict failed, state={result.state if result else None}", file=sys.stderr)
        return False

    print(f"PASS: Kalman predict works, confidence={result.confidence}, state={result.state}")
    return True


def test_interpolation() -> bool:
    """Test ball interpolation between two detections."""
    from scripts.ball_detector import interpolate_ball

    prev = BallDetection(
        frame=0, box_xyxy=[600, 300, 640, 360], center=(620.0, 330.0),
        confidence=0.9, state="observed", interpolated=False, source="color_detector",
    )
    curr = BallDetection(
        frame=10, box_xyxy=[650, 350, 690, 410], center=(670.0, 380.0),
        confidence=0.8, state="observed", interpolated=False, source="color_detector",
    )

    interped = interpolate_ball(prev, curr, t=0.5)
    if interped is None:
        print("FAIL: interpolation returned None", file=sys.stderr)
        return False
    if interped.state != "interpolated":
        print(f"FAIL: interpolation state wrong: {interped.state}", file=sys.stderr)
        return False
    # Center should be approximately at (645, 355) = 0.5 way from (620,330) to (670,380)
    cx, cy = interped.center
    if not (635 <= cx <= 655 and 345 <= cy <= 365):
        print(f"FAIL: interpolated center unexpected: ({cx}, {cy})", file=sys.stderr)
        return False

    print(f"PASS: interpolation works, center=({cx:.1f}, {cy:.1f}), state={interped.state}")
    return True


if __name__ == "__main__":
    # Run basic tests when called directly
    results = []
    results.append(("color_detector_basic", test_color_detector_basic()))
    results.append(("kalman_predict", test_kalman_predict()))
    results.append(("interpolation", test_interpolation()))

    print("\n" + "=" * 40)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {status}: {name}")
    all_passed = all(p for _, p in results)
    print(f"\nOverall: {'ALL PASSED' if all_passed else 'SOME FAILED'}")
    sys.exit(0 if all_passed else 1)