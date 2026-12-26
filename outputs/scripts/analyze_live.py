#!/usr/bin/env python3
"""Live player marking for the Touchline page: OpenVINO detection, tracking and kit colours.

Results are written frame by frame, so the page can draw boxes while the run continues.

Files in --output:
  meta.json        analysis header, written before the first frame
  frames.ndjson    one record per processed frame, append-only
  teams.json       current {trackId: team} map
  progress.json    frame counts, speed and ETA
  analysis.ndjson  final result: header plus every frame with settled team labels
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import sys
import threading
import time
import urllib.request
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_video import edge_fingerprint
from audio_events import crowd_roars, loudness
from ball_finder import BallFinder
from play_by_play import PlayByPlay
from touchline.calibration import Calibration, pitch_zone
from touchline.identity import split_team_changes
from touchline.schema import PITCH_LENGTH, PITCH_WIDTH, TRACKABLE_SHOTS
from touchline.shots import classify_frame_scored
from touchline.tracker import PlayerTracker

PERSON, BALL = 0, 32
CACHE = Path(os.environ.get("TOUCHLINE_CACHE") or Path.home() / ".cache" / "touchline")
OFFICIAL_WEIGHTS = {f"yolo{family}{size}.pt" for family in ("11", "26") for size in "nsmlx"}
# Ready-made ONNX copies, used when PyTorch cannot convert the official weights (pinned by hash).
# Same AGPL-3.0 Ultralytics models; DETR-style outputs with a fixed 640x640 input.
_HF = "https://huggingface.co/onnx-community/{0}-ONNX/resolve/{1}/onnx/model.onnx"
PINNED_ONNX = {
    "yolo26n.pt": (_HF.format("yolo26n", "a8dc7e14743e1cea8ccd493bd99b4c2827de1acf"), "cda08d9440217e243e075ee839f40383c59b3f973e493f9f6c7452922a69436e"),
    "yolo26s.pt": (_HF.format("yolo26s", "37669b009f416cb1df28751257d6ec5f8e4b4e20"), "c72bc5ad4e7f7c87666a051d0f01fc02d084688c1ca78e825031827a0590efb1"),
}


def download_onnx(name: str) -> Path:
    url, digest = PINNED_ONNX[name]
    target = CACHE / "live" / "onnx" / f"{Path(name).stem}.onnx"
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading a ready-made ONNX copy of {name} (first run only)...", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"The downloaded {name} ONNX file does not match its expected hash; not using it.")
    part = target.with_suffix(".part")
    part.write_bytes(data)
    part.replace(target)
    return target


def detr_model(model_path: Path) -> bool:
    """True for the DETR-style ONNX fallback (separate logits and boxes)."""
    if not (model_path.is_file() and model_path.suffix.lower() == ".onnx"):
        return False
    import openvino as ov

    return {o.get_any_name() for o in ov.Core().read_model(str(model_path)).outputs} == {"logits", "pred_boxes"}


def resolve_model(model: str) -> Path:
    """An OpenVINO directory or ONNX file. Official weight names are converted once (that step needs PyTorch)."""
    candidate = Path(model).expanduser()
    if candidate.is_dir() or (candidate.is_file() and candidate.suffix.lower() == ".onnx"):
        return candidate
    if model in OFFICIAL_WEIGHTS:
        weights = CACHE / "live" / model
    elif candidate.is_file():
        weights = candidate.resolve()
    else:
        raise FileNotFoundError(f"Model not found: {model}")
    exported = weights.with_name(f"{weights.stem}_openvino_model")
    if not any(exported.glob("*.xml")):
        print(f"Preparing {model} for OpenVINO (first run only)...", flush=True)
        try:
            from ultralytics import YOLO
        except (ImportError, OSError) as error:  # PyTorch missing or blocked by Application Control
            if model in PINNED_ONNX:
                return download_onnx(model)
            raise RuntimeError(
                f"No OpenVINO copy of {model} at {exported} and PyTorch is unavailable to create one. "
                "Copy that folder from a machine that has PyTorch, or pass --model path\\to\\model.onnx."
            ) from error
        weights.parent.mkdir(parents=True, exist_ok=True)
        exported = Path(YOLO(str(weights)).export(format="openvino", dynamic=True))
    return exported


class Detector:
    """OpenVINO YOLO with the input shaped to the video, so no compute is spent on letterbox bars."""

    def __init__(self, model_path: Path, frame_size: tuple[int, int], image_size: int, device: str | None):
        import openvino as ov

        width, height = frame_size
        self.detr = detr_model(model_path)
        if self.detr:
            self.scale = 640 / max(width, height)
            self.resized = (round(width * self.scale), round(height * self.scale))
            self.input_w = self.input_h = 640
        else:
            self.scale = image_size / max(width, height)
            self.resized = (round(width * self.scale), round(height * self.scale))
            self.input_w, self.input_h = (math.ceil(side / 32) * 32 for side in self.resized)

        core = ov.Core()
        core.set_property({"CACHE_DIR": str(CACHE / "ov-cache")})
        wanted = (device or "auto").upper().removeprefix("INTEL:")
        if wanted in ("AUTO", "XPU", "0"):
            wanted = "GPU" if any(name.startswith("GPU") for name in core.available_devices) else "CPU"
        model = core.read_model(str(model_path if model_path.is_file() else next(model_path.glob("*.xml"))))
        model.reshape([1, 3, self.input_h, self.input_w])
        prep = ov.preprocess.PrePostProcessor(model)
        prep.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(ov.preprocess.ColorFormat.BGR)
        prep.input().model().set_layout(ov.Layout("NCHW"))
        prep.input().preprocess().convert_element_type(ov.Type.f32).convert_color(ov.preprocess.ColorFormat.RGB).scale(255.0)
        # Not THROUGHPUT: on GPU that enables auto-batching, which stalls ~1 s waiting for a batch to fill.
        self.compiled = core.compile_model(prep.build(), wanted, {"PERFORMANCE_HINT": "LATENCY"})
        self.device = wanted

    def prepare(self, frame: np.ndarray) -> np.ndarray:
        canvas = np.full((self.input_h, self.input_w, 3), 114, np.uint8)
        canvas[: self.resized[1], : self.resized[0]] = cv2.resize(frame, self.resized, interpolation=cv2.INTER_LINEAR)
        return canvas[None]

    def output(self, request) -> np.ndarray:
        """The model output for `decode`; DETR-style outputs are turned into end-to-end rows."""
        if not self.detr:
            return request.get_output_tensor(0).data
        tensors = {self.compiled.output(i).get_any_name(): request.get_output_tensor(i).data for i in range(2)}
        return detr_rows(tensors["logits"][0], tensors["pred_boxes"][0], self.input_w, self.input_h)

    def decode(self, raw: np.ndarray, person_conf: float, ball_conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        out = raw[0]
        end_to_end = out.shape[-1] == 6
        if end_to_end:  # rows of x1, y1, x2, y2, score, class
            boxes, scores, classes = out[:, :4], out[:, 4], out[:, 5].astype(np.int32)
        else:  # (4 + classes, anchors): cx, cy, w, h, class scores
            out = out.T
            scores_by_class = out[:, [4 + PERSON, 4 + BALL]]
            best = scores_by_class.argmax(axis=1)
            scores = scores_by_class[np.arange(len(out)), best]
            classes = np.where(best == 0, PERSON, BALL).astype(np.int32)
            half = out[:, 2:4] / 2
            boxes = np.concatenate([out[:, :2] - half, out[:, :2] + half], axis=1)
        keep = ((classes == PERSON) & (scores >= person_conf)) | ((classes == BALL) & (scores >= ball_conf))
        boxes, scores, classes = boxes[keep] / self.scale, scores[keep], classes[keep]
        if not end_to_end and len(boxes):
            xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
            kept = np.asarray(cv2.dnn.NMSBoxesBatched(xywh.tolist(), scores.tolist(), classes.tolist(), 0.0, 0.5), dtype=int).reshape(-1)
            boxes, scores, classes = boxes[kept], scores[kept], classes[kept]
        return boxes.astype(np.float64), classes, scores.astype(np.float64)


def detr_rows(logits: np.ndarray, boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """[1 x n x 6] rows (x1, y1, x2, y2, score, class) for the person and ball classes."""
    scores = 1 / (1 + np.exp(-logits[:, [PERSON, BALL]].astype(np.float32)))
    best = scores.argmax(axis=1)
    centre, size = boxes[:, :2] * [width, height], boxes[:, 2:] * [width, height]
    return np.column_stack([centre - size / 2, centre + size / 2, scores[np.arange(len(best)), best],
                            np.where(best == 0, PERSON, BALL)])[None]


class PlayerDetector:
    """Whole-frame detection, or overlapping side-by-side tiles for very wide panoramas."""

    def __init__(self, model_path: Path, frame_size: tuple[int, int], image_size: int, device: str | None, tiles: int = 0):
        width, height = frame_size
        if detr_model(model_path):  # square tiles keep the fixed 640x640 input close to the same scale
            count = tiles or (1 if width <= 1.2 * height else math.ceil(width / height))
            overlap = round(0.02 * width) if count > 1 else 0
            side = width if count == 1 else min(width, max(height, (width + overlap * (count - 1)) // count + 1))
        else:
            count = tiles or (3 if width / height >= 2.5 else 1)
            overlap = round(0.06 * width) if count > 1 else 0
            side = width if count == 1 else min(width, (width + overlap * (count - 1)) // count + 1)
        self.offsets = [round(i * (width - side) / max(1, count - 1)) for i in range(count)]
        self.side, self.width = side, width
        self.detector = Detector(model_path, (side, height), image_size, device)
        self.requests = [[self.detector.compiled.create_infer_request() for _ in self.offsets] for _ in range(2)]
        self.slot = 0
        self.device = self.detector.device
        self.input_w, self.input_h = self.detector.input_w, self.detector.input_h

    def start(self, frame: np.ndarray) -> list:
        requests = self.requests[self.slot]
        self.slot = 1 - self.slot
        for request, x in zip(requests, self.offsets):
            request.start_async({0: self.detector.prepare(frame[:, x:x + self.side])})
        return requests

    def finish(self, requests: list, person_conf: float, ball_conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        parts = []
        for request, x in zip(requests, self.offsets):
            request.wait()
            boxes, classes, scores = self.detector.decode(self.detector.output(request), person_conf, ball_conf)
            if len(self.offsets) > 1 and len(boxes):
                # A box cut by an inner tile edge is seen whole by the neighbouring tile.
                cut = ((boxes[:, 0] <= 2) & (x > 0)) | ((boxes[:, 2] >= self.side - 3) & (x + self.side < self.width))
                boxes, classes, scores = boxes[~cut], classes[~cut], scores[~cut]
            parts.append((boxes + [x, 0, x, 0], classes, scores))
        boxes, classes, scores = (np.concatenate([p[i] for p in parts]) for i in range(3))
        keep = suppress_duplicates(boxes, classes, scores)
        return boxes[keep], classes[keep], scores[keep]


def suppress_duplicates(boxes: np.ndarray, classes: np.ndarray, scores: np.ndarray, iou_limit: float = 0.45, inside_limit: float = 0.8) -> np.ndarray:
    """Indices to keep: a weaker box that mostly repeats (or sits inside) a stronger one of its class is dropped."""
    keep: list[int] = []
    for i in np.argsort(-scores):
        same = [j for j in keep if classes[j] == classes[i]]
        if same:
            top = np.maximum(boxes[i, :2], boxes[same, :2])
            bottom = np.minimum(boxes[i, 2:], boxes[same, 2:])
            inter = np.prod(np.clip(bottom - top, 0, None), axis=1)
            own = np.prod(boxes[i, 2:] - boxes[i, :2])
            others = np.prod(boxes[same, 2:] - boxes[same, :2], axis=1)
            if np.any(inter / np.maximum(own + others - inter, 1e-9) > iou_limit) or np.any(inter / np.maximum(np.minimum(own, others), 1e-9) > inside_limit):
                continue
        keep.append(int(i))
    return np.asarray(sorted(keep), int)


def pitch_mask(small: np.ndarray) -> np.ndarray | None:
    """Grass pixels, or None when the shot is not a pitch view (close-up, studio, graphics)."""
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255))
    return grass if cv2.countNonZero(grass) >= 0.2 * grass.size else None


def largest_patch(grass: np.ndarray, scale: float) -> tuple[int, int, int, int] | None:
    """Full-resolution box around the pitch itself, ignoring stray green in the crowd."""
    solid = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(solid)
    if count < 2:
        return None
    x, y, w, h = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), :4]
    return int(x / scale), int(y / scale), int((x + w) / scale), int((y + h) / scale)


def stands_on_grass(grass: np.ndarray, box: np.ndarray, scale: float) -> bool:
    """True when the ground around the feet is grass; rejects crowd, bench and photographers."""
    x1, y1, x2, y2 = box * scale
    w, h = x2 - x1, y2 - y1
    around_feet = grass[max(0, int(y2 - 0.08 * h)) : int(y2 + 0.12 * h) + 1, max(0, int(x1 - 0.35 * w)) : int(x2 + 0.35 * w) + 1]
    return around_feet.size > 0 and cv2.countNonZero(around_feet) >= 0.4 * around_feet.size


def shirt_feature(frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Median Lab colour (L unscaled) of the non-grass pixels on the upper body."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = frame[max(0, int(y1 + 0.18 * h)) : max(0, int(y1 + 0.48 * h)), max(0, int(x1 + 0.25 * w)) : max(0, int(x2 - 0.25 * w))]
    if crop.size < 36:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    not_grass = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255)) == 0
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    if not_grass.sum() >= 8:  # a green kit would be masked away entirely, so fall back to all pixels
        lab = lab[not_grass.reshape(-1)]
    return np.median(lab, axis=0).astype(np.float32)


def weighted(features: np.ndarray, lightness_weight: float = 0.35) -> np.ndarray:
    """Down-weight lightness: sun and shadow move it far more than a kit change does."""
    return np.asarray(features, np.float32) * np.array([lightness_weight, 1.0, 1.0], np.float32)


class TeamClassifier:
    """Two kit colours found from the footage itself; colours far from both (referee, keeper) are 'unknown'."""

    def __init__(self, fit_at: tuple[int, ...] = (300, 2000), per_track: int = 40, fixed: dict | None = None):
        self.fit_at = list(fit_at)
        self.per_track = per_track
        self.samples: dict[str, list[np.ndarray]] = {}
        self.total = 0
        self.centres: np.ndarray | None = None  # in weighted space
        self.limit = 0.0
        self.weight = 0.35
        self.version = 0
        self.shares: dict[str, tuple] = {}
        if fixed:  # later chunks of a long match reuse the first chunk's kits, so A/B never swap
            self.centres = np.asarray(fixed["centres"], np.float32)
            self.limit = float(fixed["limit"])
            self.weight = float(fixed.get("lightnessWeight", 0.35))
            self.fit_at = []

    def export(self) -> dict | None:
        return None if self.centres is None else {"centres": self.centres.tolist(), "limit": self.limit, "lightnessWeight": self.weight}

    def colour(self, track_id: str) -> list[float] | None:
        features = self.samples.get(track_id)
        return [round(float(v), 1) for v in weighted(np.median(features, axis=0))] if features else None

    def wants(self, track_id: str, frame_index: int) -> bool:
        count = len(self.samples.get(track_id, ()))
        return count < 8 or (count < self.per_track and frame_index % 5 == 0)

    def add(self, track_id: str, feature: np.ndarray) -> None:
        self.samples.setdefault(track_id, []).append(feature)
        self.total += 1

    def fit(self, force: bool = False) -> None:
        due = bool(self.fit_at) and self.total >= self.fit_at[0]
        if not due and not (force and self.centres is None and self.total >= 4):
            return
        if due:
            self.fit_at.pop(0)
        raw = np.asarray([f for features in self.samples.values() for f in features], np.float32)
        # Try several lightness weights and keep the one that separates two kits most cleanly.
        best = None
        for weight in (0.1, 0.25, 0.5):
            data = weighted(raw, weight)
            centres, core, labels = self._two_means(data)
            spread = float(np.percentile(np.linalg.norm(core - centres[labels], axis=1), 75))
            apart = float(np.linalg.norm(centres[0] - centres[1]))
            balance = min(np.bincount(labels, minlength=2)) / len(labels)
            score = apart / max(spread, 4.0) * min(1.0, balance / 0.3)  # two teams are about equally visible
            if best is None or score > best[0]:
                best = (score, weight, centres, spread, apart)
        _, weight, centres, spread, apart = best
        centres = centres[np.argsort(-centres[:, 1])]  # redder kit is team-a, matching the overlay colours
        if self.centres is not None:  # a refit must not swap teams mid-match
            previous = weighted(self.centres / weighted(np.ones(3), self.weight), weight)
            if np.linalg.norm(centres - previous[::-1], axis=1).sum() < np.linalg.norm(centres - previous, axis=1).sum():
                centres = centres[::-1]
        self.weight = weight
        self.limit = float(np.clip(3.0 * spread, 16.0, max(16.0, 0.55 * apart)))
        self.centres = centres.copy()
        self.version += 1

    @staticmethod
    def _two_means(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        cv2.setRNGSeed(0)
        _, labels, centres = cv2.kmeans(data, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        distance = np.linalg.norm(data - centres[labels.ravel()], axis=1)
        core = data[distance <= np.percentile(distance, 80)]  # referees and keepers must not drag the centres
        _, labels, centres = cv2.kmeans(core, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        return centres, core, labels.ravel()

    def team(self, track_id: str) -> str:
        features = self.samples.get(track_id)
        if not features:
            return "unknown"
        return self.classify(np.median(features, axis=0))

    def confidence(self, track_id: str, team: str) -> float:
        """Share of this track's shirt samples that match `team`; 0 for no team."""
        features = self.samples.get(track_id)
        if team == "unknown" or not features or self.centres is None:
            return 0.0
        key = (len(features), self.version, team)
        cached = self.shares.get(track_id)
        if cached is None or cached[0] != key:
            share = sum(self.classify(f) == team for f in features) / len(features)
            # A vote from very few samples says little.
            cached = self.shares[track_id] = (key, round(share * min(1.0, 0.5 + len(features) / 16), 2))
        return cached[1]

    def classify(self, feature: np.ndarray | None) -> str:
        if self.centres is None or feature is None:
            return "unknown"
        distance = np.linalg.norm(self.centres - weighted(feature, self.weight), axis=1)
        nearest = int(distance.argmin())
        return ("team-a", "team-b")[nearest] if distance[nearest] <= self.limit else "unknown"

    def mapping(self) -> dict[str, str]:
        return {track_id: self.team(track_id) for track_id in self.samples}

    def kits(self) -> dict[str, str]:
        """A commentary name for each kit, from its colour."""
        if self.centres is None:
            return {}
        teams = ("team-a", "team-b")
        lightness = self.centres[:, 0] / self.weight
        muted = np.hypot(*(self.centres[:, 1:] - 128).T) < 25  # grass bleeding into small shirts tints them a little
        if muted.all() and abs(lightness[0] - lightness[1]) > 40:  # dark against light: name them relative to each other
            light = int(lightness.argmax())
            return {teams[light]: "Whites" if lightness[light] > 170 else "Light shirts", teams[1 - light]: "Dark shirts"}
        return {team: kit_name(np.array([l, c[1], c[2]])) for team, l, c in zip(teams, lightness, self.centres)}


def kit_name(centre: np.ndarray) -> str:
    """Name an [L, a, b] colour (OpenCV 8-bit Lab, L unscaled)."""
    lightness, a, b = centre[0], centre[1] - 128, centre[2] - 128
    if math.hypot(a, b) < 18:  # no real colour: name it by brightness
        return "Whites" if lightness > 150 else "Dark shirts" if lightness < 100 else "Greys"
    if lightness < 45:
        return "Dark shirts"
    lab = np.clip([lightness, centre[1], centre[2]], 0, 255).astype(np.uint8)
    hue = int(cv2.cvtColor(cv2.cvtColor(lab.reshape(1, 1, 3), cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2HSV)[0, 0, 0])
    for limit, name in ((8, "Reds"), (20, "Oranges"), (35, "Yellows"), (85, "Greens"), (100, "Sky Blues"), (135, "Blues"), (170, "Purples")):
        if hue < limit:
            return name
    return "Reds"


class FrameMarker:
    """Turns one frame's detections into tracked, team-labelled observations and play-by-play events."""

    def __init__(self, fps: float, confidence: float, ball_finder: BallFinder | None = None, calibration: Calibration | None = None, team_colours: dict | None = None):
        self.confidence = confidence
        self.ball_finder = ball_finder
        self.calibration = calibration
        self.play = PlayByPlay(fps)
        self.events: list[dict] = []
        self.pitch_box: tuple[int, int, int, int] | None = None
        self.tracker = PlayerTracker(fps, high_score=max(0.25, confidence), new_score=max(0.5, confidence))
        self.teams = TeamClassifier(fixed=team_colours)
        self.recent_shirts: dict[str, deque] = defaultdict(lambda: deque(maxlen=15))
        self.shot = 1
        self.shot_type = "unknown"
        self.shot_confidence = 0.0
        self.pan = np.zeros(2)
        self.duplicate = False
        self.recent_motion: deque = deque(maxlen=50)
        self.previous_gray: np.ndarray | None = None
        self.previous_hist: np.ndarray | None = None

    def camera_change(self, small: np.ndarray) -> tuple[bool, tuple[float, float]]:
        """(cut?, pan in `small` pixels) relative to the previous frame."""
        tiny = cv2.resize(small, (320, small.shape[0] * 320 // small.shape[1]), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hist = cv2.calcHist([cv2.cvtColor(tiny, cv2.COLOR_BGR2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        cut, shift = False, (0.0, 0.0)
        self.duplicate = False
        if self.previous_gray is not None:
            motion = float(np.mean(np.abs(gray - self.previous_gray)))
            # Slow motion repeats frames: almost no change next to the video's usual change. A still
            # wide camera changes little on every frame, so an absolute threshold would flag all of it.
            usual = float(np.percentile(self.recent_motion, 80)) if len(self.recent_motion) >= 10 else 0.0
            self.duplicate = usual > 0.3 and motion < 0.15 * usual
            self.recent_motion.append(motion)
            cut = cv2.compareHist(self.previous_hist, hist, cv2.HISTCMP_CORREL) < 0.6
            if not cut:
                (dx, dy), response = cv2.phaseCorrelate(self.previous_gray, gray)
                if response > 0.05 and abs(dx) < 0.15 * gray.shape[1] and abs(dy) < 0.15 * gray.shape[0]:
                    ratio = small.shape[1] / tiny.shape[1]
                    shift = (dx * ratio, dy * ratio)
        self.previous_gray, self.previous_hist = gray, hist
        return cut, shift

    def process(self, frame: np.ndarray, frame_index: int, boxes: np.ndarray, classes: np.ndarray, scores: np.ndarray, ball_candidates: list | None = None) -> list[dict]:
        height, width = frame.shape[:2]
        scale = 640 / width
        small = cv2.resize(frame, (640, max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        cut, (dx, dy) = self.camera_change(small)
        shift = (dx / scale, dy / scale)
        if cut:
            self.shot += 1
            self.tracker.drop_tracks()
            self.play.cut()
            if self.ball_finder:
                self.ball_finder.reset()
            if self.calibration:
                self.calibration.cut()
        self.play.camera_moved(shift)
        self.pan = self.pan + shift
        grass = pitch_mask(small)
        if grass is not None:
            self.pitch_box = largest_patch(grass, scale)

        people = classes == PERSON
        heights = [float(b[3] - b[1]) for b in boxes[people] if grass is None or stands_on_grass(grass, b, scale)]
        grass_share = 0.0 if grass is None else cv2.countNonZero(grass) / grass.size
        edges = cv2.Canny(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 80, 180)
        self.shot_type, self.shot_confidence = classify_frame_scored(grass_share, heights, (width, height), float((edges > 0).mean()))
        if self.shot_type not in TRACKABLE_SHOTS:  # close-ups and graphics are not tracked
            self.tracker.drop_tracks()
            if self.ball_finder:
                self.ball_finder.reset()
            self.events = []
            return []

        if grass is not None:
            for index in np.flatnonzero(people):
                people[index] = stands_on_grass(grass, boxes[index], scale)
        located = {}
        if self.calibration:
            self.calibration.follow(frame, boxes[people])
            for index in np.flatnonzero(people):
                x1, y1, x2, y2 = boxes[index]
                found = self.calibration.locate((x1 + x2) / 2, y2, max(2.0, 0.04 * (y2 - y1) + 1))
                if found and pitch_zone(found[0]) == "off":
                    people[index] = False  # spectators and signage well away from the pitch
                elif found:
                    located[tuple(np.round(boxes[index], 1))] = found
        person_boxes, person_scores = boxes[people], scores[people]
        colours = [shirt_feature(frame, box) for box in person_boxes]
        if width >= 2.2 * height:  # a fixed panorama sees many people beside the pitch: no weak starts
            self.tracker.weak_score = self.tracker.new_score
        ids = self.tracker.update(person_boxes, person_scores, shift=shift, colours=[None if c is None else weighted(c) for c in colours])

        observations = []
        for box, score, raw_id, colour in zip(person_boxes, person_scores, ids, colours):
            if raw_id is None:
                continue
            track_id = f"P{raw_id:04d}"
            if colour is not None:
                self.recent_shirts[track_id].append(colour)
                if self.teams.wants(track_id, frame_index):
                    self.teams.add(track_id, colour)
            observation = self._observation(track_id, "person", box, score, width, height)
            if colour is not None:
                observation["kitColour"] = [round(float(v), 1) for v in weighted(colour)]
            self._place(observation, located.get(tuple(np.round(box, 1))))
            observations.append(observation)
        self.teams.fit()
        for observation in observations:
            observation["teamCluster"] = self.teams.team(observation["id"])
            observation["teamConfidence"] = self.teams.confidence(observation["id"], observation["teamCluster"])

        balls = [(boxes[i], float(scores[i])) for i in np.flatnonzero(classes == BALL)]
        ball = None
        if self.ball_finder:
            on_pitch = None if grass is None else lambda box: stands_on_grass(grass, box, scale)
            tracked = np.asarray([o["boxXYXY"] for o in observations], np.float64).reshape(-1, 4)  # faint non-people are left out
            ball = self.ball_finder.choose(balls + (ball_candidates or []), tracked, shift, on_pitch, self._off_pitch if self.calibration else None, frame)
        elif balls:
            ball = max(balls, key=lambda item: item[1])
        if ball:
            observation = self._observation("B0001", "ball", ball[0], ball[1], width, height)
            if self.calibration:
                x1, y1, x2, y2 = ball[0]
                self._place(observation, self.calibration.locate((x1 + x2) / 2, y2, 4.0))
                observation["projection"]["ballGroundEstimated"] = True
            observations.append(observation)

        self.events = []
        if grass is not None:
            # A short colour vote: steady against noise, yet quick to notice a track that jumped to another player.
            players = [
                (o["id"], self.teams.classify(np.median(self.recent_shirts[o["id"]], axis=0) if self.recent_shirts[o["id"]] else None), o["boxXYXY"])
                for o in observations if o["class"] == "person"
            ]
            self.events = self.play.update(frame_index, ball[0] if ball else None, players)
        return observations

    def _off_pitch(self, box: np.ndarray, margin: float) -> bool:
        point = self.calibration.project(float(box[0] + box[2]) / 2, float(box[3]))
        return point is not None and not (-margin <= point[0] <= PITCH_LENGTH + margin and -margin <= point[1] <= PITCH_WIDTH + margin)

    def _place(self, observation: dict, found: tuple | None) -> None:
        if not self.calibration:
            return
        if not found:
            observation["projection"] = {"status": "unprojectable", "pitchPointMetres": None}
            return
        (x, y), sigma = found
        inside = 0 <= x <= 105 and 0 <= y <= 68
        observation["projection"] = {
            "status": "projected" if inside else "outside-pitch",
            "pitchPointMetres": {"x": round(x, 3), "y": round(y, 3)}, "sigmaMetres": round(sigma, 3),
            "cameraModel": self.calibration.source,
        }

    @staticmethod
    def _observation(track_id: str, kind: str, box: np.ndarray, score: float, width: int, height: int) -> dict:
        x1, y1 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
        x2, y2 = min(width - 1, int(round(box[2]))), min(height - 1, int(round(box[3])))
        return {
            "id": track_id,
            "class": kind,
            "className": "person" if kind == "person" else "sports ball",
            "trackState": "observed",
            "confidence": round(float(score), 3),
            "boxXYXY": [x1, y1, x2, y2],
            "imageGroundPoint": [(x1 + x2) / 2, float(y2)] if kind == "person" else None,
            "projection": {"status": "missing-calibration", "pitchPointMetres": None, "cameraModel": "uncalibrated-pixel-space"},
            "teamCluster": None,
        }


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:  # Windows: the server is reading the old file right now
            time.sleep(0.01)


def decode_video(capture: cv2.VideoCapture, limit: float, frames: queue.Queue) -> None:
    count = 0
    while count < limit:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        frames.put(frame)
        count += 1
    frames.put(None)


def run(args: argparse.Namespace) -> int:
    video = Path(args.video).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open video: {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("Video must expose a finite frame rate and frame size.")
    start = max(0, args.start_frame)
    if start:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    limit = args.max_frames or math.inf
    target = int(min(limit, max(1, total - start))) if total > 0 else int(args.max_frames)

    load_started = time.perf_counter()
    detector = PlayerDetector(resolve_model(args.model), (width, height), args.image_size, args.device, args.tiles)
    ball_finder = None
    if args.ball_model != "none":
        import openvino as ov

        ball_device = "NPU" if not args.device and "NPU" in ov.Core().available_devices else detector.device
        ball_finder = BallFinder(resolve_model(args.ball_model), (width, height), fps, ball_device, Detector)
    calibration = Calibration.from_file(Path(args.calibration)) if args.calibration else None
    colours = json.loads(Path(args.team_colours).read_text(encoding="utf-8")) if args.team_colours and Path(args.team_colours).is_file() else None
    marker = FrameMarker(fps, args.confidence, ball_finder, calibration, colours)
    ball_note = f" · ball {args.ball_model} on {ball_finder.detector.device}" if ball_finder else ""
    tile_note = f" × {len(detector.offsets)} tiles" if len(detector.offsets) > 1 else ""
    print(f"{args.model} on {detector.device} · {detector.input_w}×{detector.input_h}{tile_note}{ball_note} · video {width}×{height} {fps:g} fps · loaded in {time.perf_counter() - load_started:.1f}s", flush=True)

    roars: list[dict] = []
    listener = threading.Thread(target=lambda: roars.extend(crowd_roars(loudness(video))), daemon=True)
    listener.start()

    metadata = {
        "schema": "touchline-video-analysis-1.0",
        "source": {
            "filename": video.name, "sizeBytes": video.stat().st_size, "edgeFingerprintSha256": edge_fingerprint(video),
            "width": width, "height": height, "fps": fps, "sourceFrameCount": total, "startFrame": start,
        },
        "processing": {
            "detector": "OpenVINO YOLO", "model": args.model, "inferenceBackend": "OpenVINO", "deviceResolved": detector.device,
            "inferenceImageSize": args.image_size, "confidenceThreshold": args.confidence,
            "tracker": "ByteTrack-style with camera-pan compensation",
            "teamClassification": "two kit colours found in the footage; Team A / Team B are not home/away labels",
            "modelLicense": "AGPL-3.0 (Ultralytics YOLO)",
        },
        "calibration": {"cameraModel": "uncalibrated-pixel-space", "note": "No pitch calibration, so no metre or km/h values."} if not calibration else calibration.describe(),
        "pitch": {"lengthMetres": 105.0, "widthMetres": 68.0, "origin": "bottom-left"},
        "period": args.period,
        "targetFrames": target,
        "frameCountProcessed": 0,
        "frameStorage": "ndjson",
        "stoppedAtCameraChange": None,
    }
    write_json(output / "meta.json", metadata)

    frames: queue.Queue = queue.Queue(maxsize=8)
    threading.Thread(target=decode_video, args=(capture, limit, frames), daemon=True).start()
    pending: deque = deque()
    processed = 0
    started = time.perf_counter()
    stream_path = output / "frames.ndjson"

    def report() -> None:
        spf = (time.perf_counter() - started) / max(1, processed)
        write_json(output / "teams.json", marker.teams.mapping())
        write_json(output / "kits.json", marker.teams.kits())
        write_json(output / "progress.json", {
            "schema": "touchline-run-progress-1.0", "framesProcessed": processed, "targetFrames": target,
            "secondsPerFrame": round(spf, 5), "framesPerSecond": round(1 / spf, 2),
            "estimatedRemainingSeconds": round(max(0, target - processed) * spf, 1),
        })

    with stream_path.open("w", encoding="utf-8", newline="\n") as stream:
        def finish() -> None:
            nonlocal processed
            frame, requests, ball_jobs = pending.popleft()
            boxes, classes, scores = detector.finish(requests, args.confidence, min(0.15, args.confidence))
            observations = marker.process(frame, processed, boxes, classes, scores, ball_finder.collect(ball_jobs) if ball_finder else None)
            seconds = (start + processed) / fps
            events = marker.events
            while roars and roars[0]["time"] <= seconds:
                roar = roars.pop(0)
                if roar["end"] >= start / fps:
                    events.append({**roar, "frame": max(0, round(roar["time"] * fps) - start),
                                   "confidence": round(min(0.6, 0.3 + roar.get("rise", 6) / 40), 2)})
            record = {
                "frameIndex": processed, "sourceFrameIndex": start + processed, "timeSeconds": seconds, "period": args.period,
                "detectionMode": "observed", "cameraShotId": f"shot-{marker.shot}", "shotType": marker.shot_type,
                "shotConfidence": marker.shot_confidence,
                "pan": [round(float(v), 1) for v in marker.pan], "observations": observations,
                "possession": marker.play.possession, "events": events,
            }
            if marker.duplicate:
                record["duplicateFrame"] = True
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            stream.flush()
            processed += 1
            if processed % 10 == 0:
                report()
            if processed % 100 == 0:
                print(f"Processed frame {processed}/{target}", flush=True)

        index = 0
        while (frame := frames.get()) is not None:
            if len(pending) == 2:
                finish()
            requests = detector.start(frame)
            if index == 0:
                listener.join(timeout=60)  # so crowd moments land on the right frames
            pending.append((frame, requests, ball_finder.submit(frame, marker.pitch_box) if ball_finder else None))
            index += 1
        while pending:
            finish()
    capture.release()
    if not processed:
        print("No frames could be decoded from the video.", file=sys.stderr)
        return 1

    marker.teams.fit(force=True)
    target = processed
    report()
    elapsed = time.perf_counter() - started
    metadata["processing"]["decodeAndInferenceFramesPerSecond"] = processed / elapsed
    with stream_path.open("r", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    tracks = relabel_teams(records, marker.teams, fps)
    metadata.update(
        frameCountProcessed=processed, targetFrames=processed, durationProcessedSeconds=processed / fps,
        tracks=tracks, kits=marker.teams.kits(), teamColours=marker.teams.export(),
    )
    write_json(output / "teams.json", {track_id: track["teamCluster"] for track_id, track in tracks.items()})
    with (output / "analysis.ndjson").open("w", encoding="utf-8", newline="\n") as result:
        result.write(json.dumps({"recordType": "metadata", "analysis": metadata}, separators=(",", ":")) + "\n")
        for record in records:
            result.write(json.dumps(record, separators=(",", ":")) + "\n")
    print(f"Processed {processed} frames in {elapsed:.1f}s ({processed / elapsed:.1f} fps, video is {fps:g} fps)")
    return 0


def relabel_teams(records: list[dict], teams: TeamClassifier, fps: float) -> dict[str, dict]:
    """Final kit labels, splitting tracks that jumped between teams. Returns per-track metadata."""
    scale = weighted(np.ones(3, np.float32))

    def shirt(observation: dict) -> str:
        colour = observation.get("kitColour")
        return teams.classify(None if colour is None else np.asarray(colour, np.float32) / scale)

    labels, created = split_team_changes(records, shirt, fps)
    colours: dict[str, list] = defaultdict(list)
    for record in records:
        for observation in record["observations"]:
            if observation["class"] == "person" and observation.get("kitColour"):
                colours[observation["id"]].append(observation["kitColour"])
    overall = teams.mapping()
    tracks = {}
    for track_id, team in labels.items():
        colour = [round(float(v), 1) for v in np.median(colours[track_id], axis=0)] if colours[track_id] else None
        if track_id not in created and track_id not in created.values():
            team = overall.get(track_id, team)
        matching = [teams.classify(np.asarray(c, np.float32) / scale) == team for c in colours[track_id]]
        confidence = 0.0 if team == "unknown" or not matching else round(float(np.mean(matching)) * min(1.0, 0.5 + len(matching) / 16), 2)
        tracks[track_id] = {"teamCluster": team, "colour": colour, "teamConfidence": confidence}
    for record in records:
        for observation in record["observations"]:
            if observation["class"] == "person":
                observation["teamCluster"] = tracks[observation["id"]]["teamCluster"]
                observation["teamConfidence"] = tracks[observation["id"]]["teamConfidence"]
    return tracks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="yolo26n.pt", help="official YOLO11/YOLO26 name, .pt path or OpenVINO directory")
    parser.add_argument("--image-size", type=int, default=1280, help="long side of the model input")
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--ball-model", default="yolo26s.pt", help="model for the ball tracker, or 'none'")
    parser.add_argument("--device", help="GPU (default when present), CPU or NPU")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--calibration", help="JSON with imagePoints + pitchPointsMetres (or landmarks), or the panorama model")
    parser.add_argument("--team-colours", help="JSON teamColours from an earlier chunk, so team A/B stay the same")
    parser.add_argument("--period", type=int, default=1, help="1 first half, 2 second half")
    parser.add_argument("--tiles", type=int, default=0, help="side-by-side detection tiles (0 = 3 for very wide panoramas)")
    # The job server also passes options that only the offline analyzer uses.
    return parser.parse_known_args(argv)[0]


if __name__ == "__main__":
    sys.exit(run(parse_args()))
