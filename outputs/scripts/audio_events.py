#!/usr/bin/env python3
"""Find the moments the crowd gets loud, from the video's own soundtrack."""
from __future__ import annotations

from pathlib import Path

import numpy as np

HOP = 0.5  # seconds per loudness sample


def loudness(video: Path) -> np.ndarray:
    """RMS level in dB for every half second; empty when there is no usable audio."""
    import av

    levels: list[float] = []
    try:
        with av.open(str(video)) as container:
            if not container.streams.audio:
                return np.zeros(0)
            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            pending = np.zeros(0, np.float32)
            for frame in container.decode(container.streams.audio[0]):
                for converted in resampler.resample(frame):
                    pending = np.concatenate([pending, converted.to_ndarray().reshape(-1)])
                while len(pending) >= 8000:
                    levels.append(20 * np.log10(np.sqrt(np.mean(pending[:8000] ** 2)) + 1e-6))
                    pending = pending[8000:]
    except (OSError, ValueError, av.FFmpegError):
        pass  # a damaged soundtrack only costs the crowd events
    return np.asarray(levels)


def crowd_roars(levels: np.ndarray, *, min_rise_db: float = 6.0, min_seconds: float = 1.5, merge_seconds: float = 8.0) -> list[dict]:
    """Sustained jumps above the clip's usual level. `time` is seconds from the start of the video."""
    if len(levels) < 20:
        return []
    smooth = np.median(np.stack([np.roll(levels, 1), levels, np.roll(levels, -1)]), axis=0)  # drops one-off bangs
    usual = float(np.median(smooth))
    spread = float(np.median(np.abs(smooth - usual)))
    loud = smooth >= usual + max(min_rise_db, 3 * spread)
    roars: list[dict] = []
    start = None
    for index, is_loud in enumerate(np.append(loud, False)):
        if is_loud and start is None:
            start = index
        elif not is_loud and start is not None:
            if (index - start) * HOP >= min_seconds:
                rise = float(smooth[start:index].max() - usual)
                if roars and start * HOP - roars[-1]["end"] <= merge_seconds:
                    roars[-1].update(end=index * HOP, rise=max(rise, roars[-1]["rise"]))
                else:
                    roars.append({"type": "roar", "time": start * HOP, "end": index * HOP, "rise": rise})
            start = None
    return [{**roar, "rise": round(roar["rise"], 1)} for roar in roars]
