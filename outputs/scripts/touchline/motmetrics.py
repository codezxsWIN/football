"""Detection and identity metrics against labelled boxes: recall, precision, ID switches, IDF1."""
from __future__ import annotations

from collections import Counter, defaultdict

import lap
import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix of two [N,4] xyxy arrays."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda m: (m[:, 2] - m[:, 0]) * (m[:, 3] - m[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def match_frame(truth: dict, predicted: dict, threshold: float = 0.5) -> list[tuple]:
    """One-to-one (truth id, predicted id, IoU) matches in one frame."""
    truth_ids, predicted_ids = list(truth), list(predicted)
    if not truth_ids or not predicted_ids:
        return []
    overlap = iou(np.asarray([truth[i] for i in truth_ids], float), np.asarray([predicted[i] for i in predicted_ids], float))
    _, assigned, _ = lap.lapjv(1 - overlap, extend_cost=True, cost_limit=1 - threshold)
    return [(truth_ids[i], predicted_ids[j], float(overlap[i, j])) for i, j in enumerate(assigned) if j >= 0 and overlap[i, j] >= threshold]


def evaluate(truth: list[dict], predicted: list[dict], threshold: float = 0.5) -> dict:
    """`truth[f]` and `predicted[f]` map id -> xyxy box for frame f."""
    tp = fp = fn = switches = 0
    last: dict = {}
    pairs: Counter = Counter()
    truth_total: Counter = Counter()
    predicted_total: Counter = Counter()
    fragments = defaultdict(set)
    for t, p in zip(truth, predicted):
        matches = match_frame(t, p, threshold)
        tp += len(matches)
        fp += len(p) - len(matches)
        fn += len(t) - len(matches)
        truth_total.update(t.keys())
        predicted_total.update(p.keys())
        for truth_id, predicted_id, _ in matches:
            if truth_id in last and last[truth_id] != predicted_id:
                switches += 1
            last[truth_id] = predicted_id
            pairs[truth_id, predicted_id] += 1
            fragments[truth_id].add(predicted_id)
    truth_ids, predicted_ids = sorted(truth_total, key=str), sorted(predicted_total, key=str)
    idtp = 0
    if truth_ids and predicted_ids:
        gain = np.asarray([[pairs[i, j] for j in predicted_ids] for i in truth_ids], float)
        _, assigned, _ = lap.lapjv(-gain, extend_cost=True)
        idtp = int(sum(gain[i, j] for i, j in enumerate(assigned) if j >= 0))
    truth_boxes, predicted_boxes = sum(truth_total.values()), sum(predicted_total.values())
    return {
        "frames": len(truth), "truthBoxes": truth_boxes, "predictedBoxes": predicted_boxes,
        "recall": tp / max(1, tp + fn), "precision": tp / max(1, tp + fp), "idSwitches": switches,
        "idf1": 2 * idtp / max(1, truth_boxes + predicted_boxes), "mota": 1 - (fn + fp + switches) / max(1, truth_boxes),
        "idsPerTruthTrack": sum(len(v) for v in fragments.values()) / max(1, len(fragments)),
        "trackIds": len(predicted_ids),
    }
