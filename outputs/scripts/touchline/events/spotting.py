"""Optional model-based spotting of goals, shots, corners, throw-ins and similar.

No model ships with the product. Without one (or if it cannot be loaded or run) the spotter reports
`available = False` / a `reason` and returns no events; it never raises.

ONNX model contract
  input   one float32 tensor [N, 3, H, W]: a clip of N frames as an NCHW batch, oldest first,
          RGB, scaled to 0..1 then (x - mean) / std
  output  first output, class scores of shape [C], [1, C] or [N, C] (rows are max-pooled)
Settings come from "<model>.json" beside the model (all optional except labels):
  {"labels": [...C names...], "clip_fps": 2.0, "frames": 16, "size": [224, 224],
   "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
   "activation": "auto" | "softmax" | "sigmoid" | "none", "threshold": 0.5, "nms_s": 10.0}
Labels may instead be passed to the constructor or stored in the model metadata key "labels"
(newline or comma separated). "frames" and "size" are only used where the model's shape is dynamic.
"auto" keeps outputs already inside 0..1 and otherwise applies a sigmoid, so a model that emits
softmax logits must say "softmax". A label "background"/"none" is ignored.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Iterable

import numpy as np

from ..schema import make_event

log = logging.getLogger(__name__)

SOURCE = "action_model"
MAX_CONFIDENCE = 0.95
BACKGROUND = {"background", "none", "no_action", "__background__"}
ALIASES = {
    "shots_on_target": "shot", "shots_off_target": "shot", "shot_on_target": "shot", "shot_off_target": "shot",
    "corner_kick": "corner", "throwin": "throw_in", "penalty_kick": "penalty", "direct_free_kick": "free_kick",
    "indirect_free_kick": "free_kick", "foul": "foul_suggestion", "offside": "offside_flag",
    "yellow_card": "card", "red_card": "card",
}
DEFAULTS = {"clip_fps": 2.0, "frames": 16, "size": [224, 224], "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225], "activation": "auto", "threshold": 0.5, "nms_s": 10.0}


def event_type(label: str) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return ALIASES.get(name, name)


class ActionSpotter:
    def __init__(self, model_path: Path | None, *, labels: list[str] | None = None, config: dict | None = None,
                 session=None):
        self.available = False
        self.reason: str | None = None
        self.model_path = Path(model_path) if model_path is not None else None
        try:
            self._load(labels, config or {}, session)
        except Exception as error:
            self.reason = f"model could not be loaded: {type(error).__name__}: {error}"
            log.info("action spotting disabled: %s", self.reason)

    def _load(self, labels, overrides, session) -> None:
        sidecar = {}
        if session is None:
            if self.model_path is None:
                self.reason = "no model configured"
                return
            if not self.model_path.is_file():
                self.reason = f"model file not found: {self.model_path.name}"
                return
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.log_severity_level = 4
            session = onnxruntime.InferenceSession(str(self.model_path), sess_options=options,
                                                   providers=["CPUExecutionProvider"])
        if self.model_path is not None and self.model_path.with_suffix(".json").is_file():
            sidecar = json.loads(self.model_path.with_suffix(".json").read_text(encoding="utf-8"))
        self.config = {**DEFAULTS, **sidecar, **overrides}
        inputs = session.get_inputs()
        shape = list(inputs[0].shape) if len(inputs) == 1 else []
        if len(shape) != 4 or (isinstance(shape[1], int) and shape[1] != 3):
            self.reason = f"model input does not follow the [N, 3, H, W] contract (got {shape or len(inputs)})"
            return
        if not labels:
            labels = self.config.get("labels")
        if not labels:
            text = session.get_modelmeta().custom_metadata_map.get("labels", "")
            labels = [part.strip() for part in re.split(r"[\n,]", text) if part.strip()]
        if not labels:
            self.reason = "model has no class labels (add a sidecar .json or 'labels' metadata)"
            return
        self.labels = [str(label) for label in labels]
        self.clip_frames = shape[0] if isinstance(shape[0], int) else int(self.config["frames"])
        height, width = (shape[i] if isinstance(shape[i], int) else int(self.config["size"][i - 2]) for i in (2, 3))
        self.size = (height, width)
        self.input_name = inputs[0].name
        self.session = session
        self.available = True

    def _clip_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        import cv2

        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (self.size[1], self.size[0])), cv2.COLOR_BGR2RGB)
        values = (rgb.astype(np.float32) / 255 - np.float32(self.config["mean"])) / np.float32(self.config["std"])
        return values.transpose(2, 0, 1)

    def _scores(self, clip: list[np.ndarray]) -> np.ndarray:
        output = np.asarray(self.session.run(None, {self.input_name: np.stack(clip).astype(np.float32)})[0],
                            dtype=np.float64)
        if output.ndim == 0 or output.shape[-1] != len(self.labels):
            raise ValueError(f"model output shape {output.shape} does not match {len(self.labels)} labels")
        rows = output.reshape(-1, len(self.labels))
        activation = self.config["activation"]
        if activation == "auto":
            activation = "none" if rows.min() >= 0 and rows.max() <= 1 else "sigmoid"
        if activation == "softmax":
            rows = np.exp(rows - rows.max(axis=1, keepdims=True))
            rows /= rows.sum(axis=1, keepdims=True)
        elif activation == "sigmoid":
            rows = 1 / (1 + np.exp(-np.clip(rows, -60, 60)))
        return rows.max(axis=0)

    def spot_frames(self, frames: Iterable[tuple[float, np.ndarray]], fps: float, start_frame: int = 0) -> list[dict]:
        """Run on (t_video, bgr) pairs already sampled at `config["clip_fps"]`."""
        if not self.available:
            return []
        try:
            return self._spot(frames, fps, start_frame)
        except Exception as error:
            self.reason = f"inference failed: {type(error).__name__}: {error}"
            log.warning("action spotting: %s", self.reason)
            return []

    def _spot(self, frames, fps, start_frame) -> list[dict]:
        clip, times, hits = [], [], []
        length, stride = self.clip_frames, max(1, self.clip_frames // 2)
        fresh = 0

        def run():
            for label, score in zip(self.labels, self._scores(clip[-length:])):
                if label.lower() not in BACKGROUND and score >= self.config["threshold"]:
                    hits.append((float(score), label, times[-length:][0], times[-1]))

        first_window = True
        for t, image in frames:
            clip.append(self._clip_frame(image))
            times.append(float(t))
            fresh += 1
            if len(clip) >= length and (first_window or fresh >= stride):
                run()
                fresh, first_window = 0, False
                del clip[:-length], times[:-length]
        if clip and fresh:  # tail, padding very short videos by repeating the last frame
            while len(clip) < length:
                clip.append(clip[-1])
                times.append(times[-1])
            run()

        kept: list[tuple] = []
        for hit in sorted(hits, key=lambda h: -h[0]):
            middle = (hit[2] + hit[3]) / 2
            if not any(event_type(hit[1]) == event_type(k[1]) and abs(middle - (k[2] + k[3]) / 2) <= self.config["nms_s"]
                       for k in kept):
                kept.append(hit)
        events = []
        for score, label, start, end in sorted(kept, key=lambda h: h[2]):
            t_video = start_frame / fps + (start + end) / 2
            evidence = {"modelLabel": label, "score": round(score, 3), "windowStartS": round(start, 2),
                        "windowEndS": round(end, 2),
                        "model": self.model_path.name if self.model_path else "in-memory"}
            if label.lower().replace(" ", "_") in ("yellow_card", "red_card"):
                evidence["colour"] = label.lower().replace("_", " ").split()[0]
            events.append(make_event(event_type(label), int(round(t_video * fps)), t_video,
                                     confidence=min(MAX_CONFIDENCE, score), evidence=evidence, sources=[SOURCE]))
        return events

    def spot(self, video_path, *, fps: float | None = None, start_frame: int = 0,
             max_seconds: float | None = None) -> list[dict]:
        """Events for a video file; [] when unavailable or the video cannot be read."""
        if not self.available:
            return []
        try:
            import av

            with av.open(str(video_path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                fps = fps or float(stream.average_rate or stream.guessed_rate)
                origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
                step = 1.0 / float(self.config["clip_fps"])

                def sampled():
                    due = 0.0
                    for frame in container.decode(stream):
                        if frame.time is None:
                            continue
                        t = float(frame.time) - origin
                        if max_seconds is not None and t > max_seconds:
                            return
                        if t + 1e-3 >= due:
                            yield t, frame.to_ndarray(format="bgr24")
                            while due <= t + 1e-3:
                                due += step

                return self._spot(sampled(), fps, start_frame)
        except Exception as error:
            self.reason = f"spotting failed: {type(error).__name__}: {error}"
            log.warning("action spotting: %s", self.reason)
            return []
