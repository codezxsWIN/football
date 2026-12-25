"""Continuous ball track: reject jumps, smooth lightly, and fill short gaps with flagged estimates."""
from __future__ import annotations

import numpy as np


def _ball(record: dict) -> dict | None:
    return next((o for o in record.get("observations", []) if o.get("class") == "ball"), None)


def _centre(observation: dict, record: dict) -> np.ndarray:
    x1, y1, x2, y2 = observation["boxXYXY"]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float64) - np.asarray(record.get("pan", (0.0, 0.0)))


def _scale(record: dict) -> float:
    heights = [o["boxXYXY"][3] - o["boxXYXY"][1] for o in record.get("observations", []) if o.get("class") == "person"]
    return float(np.median(heights)) if heights else 60.0


def smooth_and_fill(records: list[dict], fps: float, max_gap_seconds: float = 1.0) -> dict:
    """Edit records in place. Interpolated balls are marked trackState='interpolated' with lower confidence."""
    seen = [(i, _ball(r)) for i, r in enumerate(records)]
    seen = [(i, b) for i, b in seen if b]
    rejected = 0
    # A lone point far from both neighbours is a false detection.
    previous = seen[0] if seen else None
    for k in range(1, len(seen) - 1):
        (i0, a), (i1, b), (i2, c) = previous, seen[k], seen[k + 1]
        previous = seen[k]
        if i2 - i0 > fps or records[i0].get("cameraShotId") != records[i2].get("cameraShotId"):
            continue
        pa, pb, pc = _centre(a, records[i0]), _centre(b, records[i1]), _centre(c, records[i2])
        limit = _scale(records[i1]) * 2.5
        if np.linalg.norm(pb - pa) > limit and np.linalg.norm(pb - pc) > limit and np.linalg.norm(pc - pa) < limit:
            records[i1]["observations"].remove(b)
            previous, seen[k] = (i0, a), (i1, None)
            rejected += 1
    seen = [(i, b) for i, b in seen if b]

    original = [_centre(b, records[i]) for i, b in seen]
    for k in range(1, len(seen) - 1):
        (i0, _), (i1, b), (i2, _) = seen[k - 1], seen[k], seen[k + 1]
        if i1 - i0 == 1 and i2 - i1 == 1:
            shift = 0.25 * original[k - 1] + 0.5 * original[k] + 0.25 * original[k + 1] - original[k]
            b["boxXYXY"] = [round(float(v + shift[n % 2]), 1) for n, v in enumerate(b["boxXYXY"])]

    filled = 0
    for (i0, a), (i1, b) in zip(seen, seen[1:]):
        gap = i1 - i0
        if not 1 < gap <= max_gap_seconds * fps or records[i0].get("cameraShotId") != records[i1].get("cameraShotId"):
            continue
        pa, pb = _centre(a, records[i0]), _centre(b, records[i1])
        if np.linalg.norm(pb - pa) / (gap / fps) > _scale(records[i0]) * 25:  # implausibly fast: leave it unknown
            continue
        size = np.subtract(a["boxXYXY"][2:], a["boxXYXY"][:2])
        metres = [(o.get("projection") or {}).get("pitchPointMetres") if (o.get("projection") or {}).get("status") == "projected" else None for o in (a, b)]
        for index in range(i0 + 1, i1):
            t = (index - i0) / gap
            centre = pa + (pb - pa) * t + np.asarray(records[index].get("pan", (0.0, 0.0)))
            confidence = min(a["confidence"], b["confidence"]) * (0.6 - 0.3 * min(t, 1 - t) * 2 * gap / (max_gap_seconds * fps))
            projection = {"status": "missing-calibration", "pitchPointMetres": None}
            if all(metres):
                sigma = max((o["projection"].get("sigmaMetres") or 1.0) for o in (a, b))
                projection = {"status": "projected", "pitchPointMetres": {k: metres[0][k] + (metres[1][k] - metres[0][k]) * t for k in ("x", "y")},
                              "sigmaMetres": round(sigma * (1 + gap / fps), 2)}
            records[index]["observations"].append({
                "id": "B0001", "class": "ball", "className": "sports ball", "trackState": "interpolated",
                "confidence": round(float(max(0.02, confidence)), 3),
                "boxXYXY": [round(float(v), 1) for v in (*(centre - size / 2), *(centre + size / 2))],
                "imageGroundPoint": None, "projection": projection, "teamCluster": None,
            })
            filled += 1
    observed = len(seen)
    total = max(1, len(records))
    window, still = int(fps), 0
    positions = {i: _centre(b, records[i]) for i, b in seen}
    for i, _ in seen:
        near = [positions[j] for j in range(i - window, i + window + 1) if j in positions]
        still += len(near) >= window and float(np.ptp(near, axis=0).max()) < 0.5 * _scale(records[i])
    return {"observedFrames": observed, "interpolatedFrames": filled, "rejectedDetections": rejected,
            "observedShare": round(observed / total, 3), "coveredShare": round((observed + filled) / total, 3),
            "motionlessShare": round(still / max(1, observed), 3)}
