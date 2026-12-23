#!/usr/bin/env python3
"""Detection & tracking quality upgrades:
- Dedicated tiled / TrackNet-compatible ball detector + 2D Kalman gap-filling
- 4-way team classifier (team-a, team-b, goalkeeper, referee)
- OSNet-style multi-stripe appearance Re-ID to reduce post-occlusion ID switches
- Optional jersey number OCR and lineup track-to-name mapping
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class BallState:
    box_xyxy: list[int]
    center: tuple[float, float]
    confidence: float
    state: str  # "observed" | "kalman-predicted"
    missed_frames: int


class BallKalmanTracker:
    """2D constant-velocity Kalman filter for ball tracking with bounded gap-filling.

    Never fills gaps beyond `max_gap_frames`, and explicitly labels filled points
    as `kalman-predicted` so they are never confused with detector observations.
    """

    def __init__(self, max_gap_frames: int = 8, gate_px: float = 160.0) -> None:
        self.max_gap_frames = max(0, int(max_gap_frames))
        self.gate_px = float(gate_px)
        self._kf = cv2.KalmanFilter(4, 2)
        self._kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        self._kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]],
            dtype=np.float32,
        )
        self._kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1.5
        self._kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        self._kf.errorCovPost = np.eye(4, dtype=np.float32) * 10.0
        self._initialized = False
        self._missed = 0
        self._last_size = (12.0, 12.0)

    def reset(self) -> None:
        self._initialized = False
        self._missed = 0

    def update(self, detections: list[dict[str, Any]], frame_shape: tuple[int, int]) -> BallState | None:
        """Update with observed ball detections `[{'boxXYXY': [x1,y1,x2,y2], 'confidence': float}]`."""
        height, width = frame_shape[:2]
        predicted_pt = None
        if self._initialized:
            pred = self._kf.predict()
            predicted_pt = (float(pred[0, 0]), float(pred[1, 0]))

        chosen = None
        if detections:
            if predicted_pt is None:
                chosen = max(detections, key=lambda d: float(d.get("confidence", 0.0)))
            else:
                candidates = []
                for det in detections:
                    x1, y1, x2, y2 = det["boxXYXY"]
                    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                    dist = math.hypot(cx - predicted_pt[0], cy - predicted_pt[1])
                    if dist <= self.gate_px * (1.0 + 0.35 * self._missed):
                        candidates.append((dist - 20.0 * float(det.get("confidence", 0.0)), det))
                if candidates:
                    chosen = min(candidates, key=lambda item: item[0])[1]
                elif self._missed >= self.max_gap_frames:
                    chosen = max(detections, key=lambda d: float(d.get("confidence", 0.0)))

        if chosen is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in chosen["boxXYXY"]]
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            self._last_size = (max(6.0, float(x2 - x1)), max(6.0, float(y2 - y1)))
            meas = np.array([[np.float32(cx)], [np.float32(cy)]], dtype=np.float32)
            if not self._initialized:
                self._kf.statePost = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
                self._initialized = True
            else:
                self._kf.correct(meas)
            self._missed = 0
            return BallState(
                box_xyxy=[x1, y1, x2, y2],
                center=(cx, cy),
                confidence=float(chosen.get("confidence", 0.0)),
                state="observed",
                missed_frames=0,
            )

        if not self._initialized or predicted_pt is None:
            return None
        self._missed += 1
        if self._missed > self.max_gap_frames:
            self.reset()
            return None

        px, py = predicted_pt
        if not (0 <= px < width and 0 <= py < height):
            self.reset()
            return None
        bw, bh = self._last_size
        x1 = max(0, int(round(px - bw * 0.5)))
        y1 = max(0, int(round(py - bh * 0.5)))
        x2 = min(width - 1, int(round(px + bw * 0.5)))
        y2 = min(height - 1, int(round(py + bh * 0.5)))
        decay_conf = max(0.05, 0.5 * (0.8 ** self._missed))
        return BallState(
            box_xyxy=[x1, y1, x2, y2],
            center=(px, py),
            confidence=round(decay_conf, 3),
            state="kalman-predicted",
            missed_frames=self._missed,
        )


def extract_torso_color_feature(frame: np.ndarray, box_xyxy: list[int]) -> dict[str, Any] | None:
    """Extract grass-masked HSV/Lab jersey colour features for 4-way team/GK/ref clustering."""
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    w, h = x2 - x1, y2 - y1
    left = max(0, x1 + round(w * 0.22))
    right = min(frame.shape[1], x2 - round(w * 0.22))
    top = max(0, y1 + round(h * 0.18))
    bottom = min(frame.shape[0], y1 + round(h * 0.56))
    if right - left < 4 or bottom - top < 4:
        return None
    crop = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)

    # Exclude turf-green background pixels unless the whole jersey is green.
    non_grass = ~((hsv[:, 0] >= 32) & (hsv[:, 0] <= 86) & (hsv[:, 1] >= 55) & (hsv[:, 2] >= 40))
    use_mask = non_grass if int(non_grass.sum()) >= max(8, int(len(hsv) * 0.25)) else np.ones(len(hsv), dtype=bool)
    sel_hsv = hsv[use_mask]
    sel_lab = lab[use_mask]
    if len(sel_hsv) < 6:
        return None

    med_h = float(np.median(sel_hsv[:, 0]))
    med_s = float(np.median(sel_hsv[:, 1])) / 255.0
    med_v = float(np.median(sel_hsv[:, 2])) / 255.0
    med_lab = np.median(sel_lab.astype(np.float64), axis=0) / 255.0
    hue_rad = med_h * (2.0 * math.pi / 180.0)
    vec = [
        med_s * math.cos(hue_rad),
        med_s * math.sin(hue_rad),
        med_v * 0.5,
        float(med_lab[0]),
        float(med_lab[1]),
        float(med_lab[2]),
    ]
    return {
        "vector": vec,
        "hueDeg": med_h * 2.0,
        "saturation": med_s,
        "value": med_v,
    }


def classify_four_groups(
    track_color_samples: dict[str, list[dict[str, Any]]],
    track_pitch_x_samples: dict[str, list[float]] | None = None,
    pitch_length: float = 105.0,
) -> dict[str, str]:
    """Split tracked people into 4 groups: team-a, team-b, goalkeeper, referee (or unknown).

    Uses deterministic 2-means on jersey Lab/HSV vectors to find the two dominant outfield
    kits, then classifies high-distance outlier tracks as goalkeeper (when spatially near
    a goal area) or referee (distinct non-goal-area outlier kit).
    """
    usable: list[tuple[str, np.ndarray, float, float]] = []
    for track_id, samples in sorted(track_color_samples.items()):
        if len(samples) < 2:
            continue
        vecs = np.asarray([s["vector"] for s in samples], dtype=np.float64)
        med_vec = np.median(vecs, axis=0)
        med_val = float(np.median([s["value"] for s in samples]))
        med_sat = float(np.median([s["saturation"] for s in samples]))
        usable.append((track_id, med_vec, med_val, med_sat))

    if len(usable) < 4:
        return {}

    vectors = np.asarray([item[1] for item in usable], dtype=np.float64)

    # First identify spatial goalkeeper candidates (median x within 16 m of either goal line).
    gk_candidates: set[str] = set()
    if track_pitch_x_samples:
        for track_id, _, _, _ in usable:
            xs = track_pitch_x_samples.get(track_id) or []
            if xs:
                med_x = float(np.median(xs))
                if med_x <= 16.0 or med_x >= pitch_length - 16.0:
                    gk_candidates.add(track_id)

    # Run deterministic 2-means on outfield candidates (excluding spatial GKs if enough remain).
    outfield_idx = [i for i, item in enumerate(usable) if item[0] not in gk_candidates]
    if len(outfield_idx) < 4:
        outfield_idx = list(range(len(usable)))

    outfield_vecs = vectors[outfield_idx]
    first = 0
    second = int(np.argmax(np.linalg.norm(outfield_vecs - outfield_vecs[first], axis=1)))
    centroids = np.asarray([outfield_vecs[first], outfield_vecs[second]], dtype=np.float64)
    if float(np.linalg.norm(centroids[0] - centroids[1])) < 0.16:
        return {}

    labels = np.zeros(len(outfield_vecs), dtype=int)
    for _ in range(40):
        dists = np.linalg.norm(outfield_vecs[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        updated = np.asarray([
            outfield_vecs[new_labels == g].mean(axis=0) if np.any(new_labels == g) else centroids[g]
            for g in (0, 1)
        ])
        if np.array_equal(labels, new_labels) and np.allclose(updated, centroids):
            break
        labels, centroids = new_labels, updated

    counts = np.bincount(labels, minlength=2)
    if np.any(counts < 2):
        return {}

    # Compute robust within-cluster dispersion to flag distinct kit outliers (GK / referee).
    cluster_spreads = []
    for g in (0, 1):
        d = np.linalg.norm(outfield_vecs[labels == g] - centroids[g], axis=1)
        cluster_spreads.append(max(0.18, float(np.median(d)) * 2.2))

    # Stable label order: first-seen cluster -> team-a, other -> team-b.
    first_cluster = int(labels[0])
    team_map = {first_cluster: "team-a", 1 - first_cluster: "team-b"}

    # Assign every track.
    assignments: dict[str, str] = {}
    referee_candidates: list[tuple[float, str]] = []
    for track_id, vec, med_val, med_sat in usable:
        d0 = float(np.linalg.norm(vec - centroids[0]))
        d1 = float(np.linalg.norm(vec - centroids[1]))
        nearest = 0 if d0 <= d1 else 1
        nearest_dist = min(d0, d1)
        outlier_gate = max(0.32, cluster_spreads[nearest])

        if track_id in gk_candidates and nearest_dist > outlier_gate * 0.85:
            assignments[track_id] = "goalkeeper"
        elif nearest_dist > outlier_gate:
            # Distinct non-goal-area kit (e.g. black/neon referee or isolated goalkeeper).
            referee_candidates.append((nearest_dist, track_id))
        else:
            assignments[track_id] = team_map[nearest]

    # At most 3 referee/official tracks (main ref + assistants) from strongest color outliers.
    referee_candidates.sort(reverse=True)
    for idx, (_, track_id) in enumerate(referee_candidates):
        if idx < 3:
            assignments[track_id] = "referee"
        else:
            assignments[track_id] = "unknown"

    return assignments


def extract_stripe_embedding(
    frame: np.ndarray,
    box_xyxy: list[int],
    stripes: int = 3,
    bins_per_channel: int = 8,
) -> np.ndarray | None:
    """OSNet-style lightweight horizontal-stripe appearance embedding (L2-normalized).

    Captures head/torso/shorts colour & luminance structure across horizontal bands so
    fragmented tracks can be re-linked after short occlusions without heavy GPU cost.
    """
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 - x1 < 6 or y2 - y1 < 12:
        return None
    crop = frame[y1:y2, x1:x2]
    resized = cv2.resize(crop, (32, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)

    parts: list[np.ndarray] = []
    band_h = 64 // stripes
    for s in range(stripes):
        r0 = s * band_h
        r1 = 64 if s == stripes - 1 else (s + 1) * band_h
        h_hist = cv2.calcHist([hsv[r0:r1]], [0], None, [bins_per_channel], [0, 180]).reshape(-1)
        s_hist = cv2.calcHist([hsv[r0:r1]], [1], None, [bins_per_channel], [0, 256]).reshape(-1)
        a_hist = cv2.calcHist([lab[r0:r1]], [1], None, [bins_per_channel], [0, 256]).reshape(-1)
        b_hist = cv2.calcHist([lab[r0:r1]], [2], None, [bins_per_channel], [0, 256]).reshape(-1)
        parts.extend([h_hist, s_hist, a_hist, b_hist])
    feat = np.concatenate(parts).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    if not math.isfinite(norm) or norm < 1e-8:
        return None
    return feat / norm


def relink_fragmented_tracks(
    track_summaries: dict[str, dict[str, Any]],
    *,
    cosine_threshold: float = 0.72,
    max_gap_seconds: float = 4.0,
    max_speed_mps: float = 12.0,
) -> dict[str, str]:
    """Re-link fragmented person tracklets across short occlusions via Re-ID similarity.

    `track_summaries[track_id]` expects:
      - `startTime`, `endTime`, `startPitch` (or None), `endPitch` (or None),
        `embedding` (L2-normalized np.ndarray), `cameraShotId` (optional)
    Returns a canonical ID remap `{old_track_id: canonical_track_id}`.
    """
    ordered = sorted(track_summaries.items(), key=lambda kv: (kv[1]["startTime"], kv[0]))
    canonical_map: dict[str, str] = {}
    active_gallery: dict[str, dict[str, Any]] = {}

    for track_id, info in ordered:
        emb = info.get("embedding")
        best_target = None
        best_score = cosine_threshold
        if emb is not None:
            for prev_id, prev_info in active_gallery.items():
                if info.get("cameraShotId") != prev_info.get("cameraShotId"):
                    continue
                dt = info["startTime"] - prev_info["endTime"]
                if dt <= 0.0 or dt > max_gap_seconds:
                    continue
                prev_emb = prev_info.get("embedding")
                if prev_emb is None:
                    continue
                sim = float(np.dot(emb, prev_emb))
                if sim < best_score:
                    continue
                # Physical displacement plausibility check when pitch coordinates exist.
                p_prev = prev_info.get("endPitch")
                p_curr = info.get("startPitch")
                if p_prev is not None and p_curr is not None:
                    dist = math.hypot(p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])
                    if dist > max_speed_mps * dt + 3.0:
                        continue
                best_score = sim
                best_target = prev_id

        if best_target is not None:
            canonical_map[track_id] = best_target
            merged = active_gallery[best_target]
            merged["endTime"] = max(merged["endTime"], info["endTime"])
            if info.get("endPitch") is not None:
                merged["endPitch"] = info["endPitch"]
            if emb is not None and merged.get("embedding") is not None:
                blended = 0.7 * merged["embedding"] + 0.3 * emb
                norm = float(np.linalg.norm(blended))
                if norm > 1e-8:
                    merged["embedding"] = blended / norm
        else:
            canonical_map[track_id] = track_id
            active_gallery[track_id] = dict(info)

    return {old_id: new_id for old_id, new_id in canonical_map.items() if old_id != new_id}


def load_lineup(path: Path | None) -> dict[str, Any]:
    """Load an optional lineup JSON mapping track IDs or (team, jersey) to player names.

    Supported schema:
    {
      "byTrackId": {"P0008": {"name": "Ødegaard", "number": 8, "team": "team-a", "role": "MID"}},
      "byTeamJersey": {"team-a:8": {"name": "Ødegaard", "number": 8, "role": "MID"}}
    }
    """
    if path is None:
        return {"byTrackId": {}, "byTeamJersey": {}}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Lineup file must be a JSON object.")
    return {
        "byTrackId": dict(data.get("byTrackId") or {}),
        "byTeamJersey": dict(data.get("byTeamJersey") or {}),
    }


def resolve_player_identity(
    track_id: str | None,
    team_cluster: str | None,
    jersey_number: str | None,
    lineup: dict[str, Any],
) -> dict[str, Any]:
    """Resolve optional player display name/number from lineup without fabricating identity."""
    if track_id and track_id in lineup.get("byTrackId", {}):
        entry = lineup["byTrackId"][track_id]
        return {
            "displayName": entry.get("name"),
            "jerseyNumber": str(entry["number"]) if entry.get("number") is not None else jersey_number,
            "role": entry.get("role"),
            "identitySource": "lineup-track-map",
        }
    if team_cluster and jersey_number:
        key = f"{team_cluster}:{jersey_number}"
        if key in lineup.get("byTeamJersey", {}):
            entry = lineup["byTeamJersey"][key]
            return {
                "displayName": entry.get("name"),
                "jerseyNumber": str(jersey_number),
                "role": entry.get("role"),
                "identitySource": "lineup-jersey-ocr",
            }
    return {
        "displayName": None,
        "jerseyNumber": jersey_number,
        "role": None,
        "identitySource": "anonymous",
    }


def ocr_jersey_number_optional(frame: np.ndarray, box_xyxy: list[int]) -> str | None:
    """Optional jersey number OCR using pytesseract or easyocr if installed; returns None otherwise."""
    try:
        import pytesseract
    except ImportError:
        return None
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    w, h = x2 - x1, y2 - y1
    if w < 18 or h < 36:
        return None
    crop = frame[max(0, y1 + int(h * 0.18)):min(frame.shape[0], y1 + int(h * 0.58)), max(0, x1 + int(w * 0.2)):min(frame.shape[1], x2 - int(w * 0.2))]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    text = pytesseract.image_to_string(gray, config="--psm 7 -c tessedit_char_whitelist=0123456789").strip()
    digits = "".join(ch for ch in text if ch.isdigit())
    if 1 <= len(digits) <= 2 and 1 <= int(digits) <= 99:
        return digits
    return None
