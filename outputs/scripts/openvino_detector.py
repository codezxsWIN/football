#!/usr/bin/env python3
"""Native OpenVINO YOLO detector + lightweight ByteTrack-style Kalman/IoU tracker.

Runs OpenVINO IR (.xml/.bin) FP16 and INT8 models directly on Intel GPU (Iris Xe / Arc)
or CPU via `openvino.Core` without importing `torch._C`, so OpenVINO acceleration works
even on hosts where PyTorch native DLLs are unavailable or blocked by Application Control.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import lap
import numpy as np
import openvino as ov
import yaml


def letterbox(
    img: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = img.shape[:2]
    target_h, target_w = new_shape
    scale = min(target_w / w, target_h / h)
    unpad_w, unpad_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    dw = (target_w - unpad_w) // 2
    dh = (target_h - unpad_h) // 2
    canvas = np.full((target_h, target_w, 3), color, dtype=np.uint8)
    canvas[dh:dh + unpad_h, dw:dw + unpad_w] = resized
    return canvas, scale, (dw, dh)


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    denom = area_a[:, None] + area_b[None, :] - inter
    return np.where(denom > 0, inter / denom, 0.0)


@dataclass
class _Track:
    track_id: int
    class_id: int
    box: np.ndarray  # xyxy
    vx: float
    vy: float
    score: float
    missed: int
    colour: np.ndarray | None = None


class LightweightByteTracker:
    """Two-stage (high/low conf) ByteTrack-style IoU+motion Hungarian tracker using `lap`."""

    def __init__(self, high_thresh: float = 0.4, match_iou: float = 0.25, max_missed: int = 25, new_thresh: float = 0.0, buffer: float = 0.0, reach: float = 0.0, colour_gap: float = 30.0) -> None:
        self.high_thresh = high_thresh
        self.match_iou = match_iou
        self.max_missed = max_missed
        self.new_thresh = new_thresh  # weaker unmatched detections never start a track
        self.buffer = buffer  # grow boxes before IoU so small, fast players still overlap
        self.reach = reach  # then match leftovers by centre distance, in box heights
        self.colour_gap = colour_gap  # never join detections whose colour differs more than this
        self.reset()

    def reset(self) -> None:
        self._tracks: list[_Track] = []
        self._next_id = 1

    def drop_tracks(self) -> None:
        """Forget every track without reusing IDs (used at camera cuts)."""
        self._tracks = []

    def _grow(self, boxes: np.ndarray) -> np.ndarray:
        if not self.buffer or len(boxes) == 0:
            return boxes
        pad = (boxes[:, 2:4] - boxes[:, 0:2]) * self.buffer
        return np.concatenate([boxes[:, 0:2] - pad, boxes[:, 2:4] + pad], axis=1)

    def _closeness(self, tracks: np.ndarray, detections: np.ndarray) -> np.ndarray:
        """1 at the same centre, 0 at `reach` track-heights away; -1 when the sizes are unalike."""
        centres_t, centres_d = (tracks[:, :2] + tracks[:, 2:4]) / 2, (detections[:, :2] + detections[:, 2:4]) / 2
        heights_t = np.maximum(tracks[:, 3] - tracks[:, 1], 1.0)[:, None]
        ratio = (detections[:, 3] - detections[:, 1])[None, :] / heights_t
        closeness = 1.0 - np.linalg.norm(centres_t[:, None] - centres_d[None, :], axis=2) / (self.reach * heights_t)
        return np.where((ratio > 0.65) & (ratio < 1.55), closeness, -1.0)

    def update(self, boxes_xyxy: np.ndarray, class_ids: np.ndarray, scores: np.ndarray, shift: tuple[float, float] = (0.0, 0.0), colours: list[np.ndarray | None] | None = None) -> list[int | None]:
        """Return track ID per input detection (same order as inputs). `shift` is the camera motion in pixels."""
        n = len(boxes_xyxy)
        colours = colours if colours is not None else [None] * n
        assigned_ids: list[int | None] = [None] * n
        for tr in self._tracks:
            tr.box = tr.box + np.array([shift[0], shift[1], shift[0], shift[1]], dtype=np.float64)
        if n == 0:
            for tr in self._tracks:
                tr.missed += 1
            self._tracks = [tr for tr in self._tracks if tr.missed <= self.max_missed]
            return assigned_ids

        # Predict track box positions with damped velocity
        pred_boxes = []
        for tr in self._tracks:
            dx = tr.vx * min(tr.missed + 1, 3) * 0.6
            dy = tr.vy * min(tr.missed + 1, 3) * 0.6
            pred_boxes.append(tr.box + np.array([dx, dy, dx, dy], dtype=np.float64))
        pred_arr = np.asarray(pred_boxes, dtype=np.float64) if pred_boxes else np.zeros((0, 4), dtype=np.float64)

        high_idx = [i for i in range(n) if scores[i] >= self.high_thresh]
        low_idx = [i for i in range(n) if scores[i] < self.high_thresh]
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        def associate(det_indices: list[int], track_indices: list[int], iou_gate: float, by_distance: bool = False) -> None:
            if not det_indices or not track_indices:
                return
            d_boxes = boxes_xyxy[det_indices]
            t_boxes = pred_arr[track_indices]
            ious = self._closeness(t_boxes, d_boxes) if by_distance else _iou_matrix(self._grow(t_boxes), self._grow(d_boxes))
            cost = np.full((len(track_indices), len(det_indices)), 1e6, dtype=np.float64)
            for ti_pos, ti in enumerate(track_indices):
                for di_pos, di in enumerate(det_indices):
                    track = self._tracks[ti]
                    if by_distance and track.colour is not None and colours[di] is not None and np.linalg.norm(track.colour - colours[di]) > self.colour_gap:
                        continue
                    if track.class_id == int(class_ids[di]) and ious[ti_pos, di_pos] >= iou_gate:
                        cost[ti_pos, di_pos] = 1.0 - ious[ti_pos, di_pos]
            _, row_assign, _ = lap.lapjv(cost, extend_cost=True, cost_limit=1.0 - iou_gate + 1e-6)
            for ti_pos, di_pos in enumerate(row_assign):
                if di_pos < 0:
                    continue
                if cost[ti_pos, di_pos] >= 1.0:
                    continue
                ti = track_indices[ti_pos]
                di = det_indices[int(di_pos)]
                tr = self._tracks[ti]
                old_cx, old_cy = 0.5 * (tr.box[0] + tr.box[2]), 0.5 * (tr.box[1] + tr.box[3])
                new_box = boxes_xyxy[di].astype(np.float64)
                new_cx, new_cy = 0.5 * (new_box[0] + new_box[2]), 0.5 * (new_box[1] + new_box[3])
                dt = max(1, tr.missed + 1)
                tr.vx = 0.5 * tr.vx + 0.5 * ((new_cx - old_cx) / dt)
                tr.vy = 0.5 * tr.vy + 0.5 * ((new_cy - old_cy) / dt)
                tr.box = new_box
                tr.score = float(scores[di])
                tr.missed = 0
                if colours[di] is not None:
                    tr.colour = colours[di] if tr.colour is None else 0.9 * tr.colour + 0.1 * colours[di]
                assigned_ids[di] = tr.track_id
                matched_tracks.add(ti)
                matched_dets.add(di)

        all_tracks = list(range(len(self._tracks)))
        associate(high_idx, all_tracks, self.match_iou)
        remaining_tracks = [ti for ti in all_tracks if ti not in matched_tracks]
        associate(low_idx, remaining_tracks, max(0.15, self.match_iou - 0.1))
        if self.reach:
            associate([i for i in range(n) if i not in matched_dets], [ti for ti in all_tracks if ti not in matched_tracks], 1e-3, by_distance=True)

        # Age unmatched tracks
        for ti in range(len(self._tracks)):
            if ti not in matched_tracks:
                self._tracks[ti].missed += 1
        self._tracks = [tr for tr in self._tracks if tr.missed <= self.max_missed]

        # Spawn new tracks for unmatched high-confidence detections (and any unmatched detections if few)
        for di in range(n):
            if di in matched_dets or scores[di] < self.new_thresh:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks.append(_Track(
                track_id=tid,
                class_id=int(class_ids[di]),
                box=boxes_xyxy[di].astype(np.float64),
                vx=0.0,
                vy=0.0,
                score=float(scores[di]),
                missed=0,
                colour=colours[di],
            ))
            assigned_ids[di] = tid
        return assigned_ids


class _ArrayWrapper:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def cpu(self) -> "_ArrayWrapper":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def int(self) -> "_ArrayWrapper":
        return _ArrayWrapper(self._arr.astype(int))

    def tolist(self) -> list[Any]:
        return self._arr.tolist()


class _BoxesResult:
    def __init__(self, xyxy: np.ndarray, cls_ids: np.ndarray, confs: np.ndarray, track_ids: list[int | None]) -> None:
        self.xyxy = _ArrayWrapper(xyxy)
        self.cls = _ArrayWrapper(cls_ids)
        self.conf = _ArrayWrapper(confs)
        self.id = _ArrayWrapper(np.asarray(track_ids, dtype=np.int64)) if all(t is not None for t in track_ids) else None
        self._len = len(xyxy)

    def __len__(self) -> int:
        return self._len


class _SingleResult:
    def __init__(self, boxes: _BoxesResult | None) -> None:
        self.boxes = boxes


class NativeOpenVINOYOLO:
    """Drop-in Ultralytics-compatible wrapper running OpenVINO IR directly on Intel GPU or CPU."""

    def __init__(self, model_dir: Path, device: str | None = None) -> None:
        self.model_dir = Path(model_dir).resolve()
        xml_files = sorted(self.model_dir.glob("*.xml"))
        if not xml_files:
            raise FileNotFoundError(f"No .xml OpenVINO graph found in {self.model_dir}")
        self.xml_path = xml_files[0]
        meta_path = self.model_dir / "metadata.yaml"
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        self.metadata = meta if isinstance(meta, dict) else {}
        raw_names = self.metadata.get("names") or {0: "person", 32: "sports ball"}
        self.names = {int(k): str(v) for k, v in raw_names.items()} if isinstance(raw_names, dict) else {i: str(v) for i, v in enumerate(raw_names)}

        self._core = ov.Core()
        self._model = self._core.read_model(str(self.xml_path))
        input_shape = self._model.inputs[0].partial_shape
        self.input_h = int(input_shape[2].get_length()) if input_shape[2].is_static else 640
        self.input_w = int(input_shape[3].get_length()) if input_shape[3].is_static else 640

        target_device = self._resolve_ov_device(device)
        self._compiled = self._core.compile_model(self._model, target_device)
        self._infer_req = self._compiled.create_infer_request()
        self._output_layer = self._compiled.output(0)
        self._tracker = LightweightByteTracker()

        # Expose predictor.model.ov_compiled_model so resolved_inference_device() reports exact device!
        class _Backend:
            pass
        class _Predictor:
            pass
        backend = _Backend()
        backend.ov_compiled_model = self._compiled
        predictor = _Predictor()
        predictor.model = backend
        predictor.device = target_device
        self.predictor = predictor

    def _resolve_ov_device(self, requested: str | None) -> str:
        avail = set(self._core.available_devices)
        if not requested or requested.lower() == "auto":
            return "GPU" if "GPU" in avail else "CPU"
        req = requested.lower()
        if req in {"xpu", "gpu", "intel", "gpu.0"} and "GPU" in avail:
            return "GPU"
        if req == "cpu":
            return "CPU"
        if requested.upper() in avail:
            return requested.upper()
        return "CPU"

    def detect_raw(
        self,
        frame: np.ndarray,
        *,
        classes: list[int] | None = None,
        conf: float = 0.25,
        iou_threshold: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run OpenVINO forward pass + NMS; returns (xyxy, cls_ids, scores) in frame pixel coordinates."""
        orig_h, orig_w = frame.shape[:2]
        padded, scale, (dw, dh) = letterbox(frame, (self.input_h, self.input_w))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32) / 255.0

        self._infer_req.infer({0: blob})
        raw = self._infer_req.get_tensor(self._output_layer).data
        # Standard YOLOv8/11 output: (1, 4 + nc, num_boxes) -> transpose to (num_boxes, 4 + nc)
        out = np.squeeze(raw, axis=0)
        if out.ndim == 2 and out.shape[0] < out.shape[1]:
            out = out.T
        if out.ndim != 2 or out.shape[1] < 5:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)

        # Handle both standard (cx, cy, w, h, class_scores...) and end-to-end (x1,y1,x2,y2,conf,cls)
        if out.shape[1] == 6:
            scores = out[:, 4]
            cls_ids = out[:, 5].astype(np.int32)
            keep = scores >= conf
            if classes is not None:
                keep &= np.isin(cls_ids, list(classes))
            if not np.any(keep):
                return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)
            xyxy = out[keep, :4].copy()
            xyxy[:, [0, 2]] = np.clip((xyxy[:, [0, 2]] - dw) / scale, 0, orig_w - 1)
            xyxy[:, [1, 3]] = np.clip((xyxy[:, [1, 3]] - dh) / scale, 0, orig_h - 1)
            return xyxy.astype(np.float32), cls_ids[keep], scores[keep].astype(np.float32)

        class_scores = out[:, 4:]
        if classes is not None:
            cls_list = [c for c in classes if 0 <= c < class_scores.shape[1]]
            if not cls_list:
                return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)
            sub = class_scores[:, cls_list]
            best_sub_idx = np.argmax(sub, axis=1)
            scores = sub[np.arange(len(sub)), best_sub_idx]
            cls_ids = np.asarray([cls_list[i] for i in best_sub_idx], dtype=np.int32)
        else:
            cls_ids = np.argmax(class_scores, axis=1).astype(np.int32)
            scores = class_scores[np.arange(len(class_scores)), cls_ids]

        ball_conf = min(float(conf), 0.08)
        per_box_thresh = np.where(cls_ids == 32, ball_conf, float(conf))
        keep = scores >= per_box_thresh
        if not np.any(keep):
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)

        boxes_cxcywh = out[keep, :4]
        scores = scores[keep]
        cls_ids = cls_ids[keep]

        x1 = (boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5 - dw) / scale
        y1 = (boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5 - dh) / scale
        x2 = (boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] * 0.5 - dw) / scale
        y2 = (boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] * 0.5 - dh) / scale
        x1 = np.clip(x1, 0, orig_w - 1)
        y1 = np.clip(y1, 0, orig_h - 1)
        x2 = np.clip(x2, 0, orig_w - 1)
        y2 = np.clip(y2, 0, orig_h - 1)

        xywh_for_nms = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
        kept_indices: list[int] = []
        for cls in np.unique(cls_ids):
            cls_pos = np.where(cls_ids == cls)[0]
            cls_boxes = [xywh_for_nms[i] for i in cls_pos]
            cls_scores = [float(scores[i]) for i in cls_pos]
            cls_thresh = ball_conf if int(cls) == 32 else float(conf)
            idxs = cv2.dnn.NMSBoxes(cls_boxes, cls_scores, cls_thresh, float(iou_threshold))
            if len(idxs) > 0:
                for idx in np.asarray(idxs).reshape(-1):
                    kept_indices.append(int(cls_pos[int(idx)]))

        if not kept_indices:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)
        xyxy = np.stack([x1[kept_indices], y1[kept_indices], x2[kept_indices], y2[kept_indices]], axis=1).astype(np.float32)
        return xyxy, cls_ids[kept_indices], scores[kept_indices].astype(np.float32)

    def track(
        self,
        frame: np.ndarray,
        *,
        persist: bool = True,
        tracker: str = "bytetrack.yaml",
        classes: list[int] | None = None,
        conf: float = 0.25,
        imgsz: int | None = None,
        device: str | None = None,
        verbose: bool = False,
    ) -> list[_SingleResult]:
        if not persist:
            self._tracker.reset()
        xyxy, cls_ids, scores = self.detect_raw(frame, classes=classes, conf=conf)
        if len(xyxy) == 0:
            return [_SingleResult(None)]
        track_ids = self._tracker.update(xyxy, cls_ids, scores)
        return [_SingleResult(_BoxesResult(xyxy, cls_ids, scores, track_ids))]
