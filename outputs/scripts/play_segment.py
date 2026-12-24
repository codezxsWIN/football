#!/usr/bin/env python3
"""Find where live play starts in a broadcast video (skips title cards, intros, studio and ads).

A sample counts as "pitch view" when a large share of the frame is grass-green and the picture has
real texture (a flat title card or black frame does not). Play starts at the first run of consecutive
pitch-view samples. The result carries the evidence so the UI can show how the start was chosen.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def grass_ratio(frame: np.ndarray) -> float:
    small = cv2.resize(frame, (160, int(frame.shape[0] * 160 / frame.shape[1])), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    grass = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 45) & (hsv[..., 2] >= 40)
    return float(grass.mean())


def texture(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(gray.std())


def find_play_start(video: Path, *, sample_every_seconds: float = 4.0, search_limit_seconds: float = 1500.0,
                    min_run: int = 3, min_grass: float = 0.30, min_texture: float = 18.0) -> dict:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open video: {video}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if frame_count > 0 else search_limit_seconds
        end = min(duration, search_limit_seconds)
        samples: list[dict] = []
        run_start: float | None = None
        run_length = 0
        t = 0.0
        while t < end:
            capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            ratio, tex = grass_ratio(frame), texture(frame)
            is_pitch = ratio >= min_grass and tex >= min_texture
            samples.append({"t": round(t, 2), "grass": round(ratio, 3), "texture": round(tex, 1), "pitchView": is_pitch})
            if is_pitch:
                run_start = t if run_length == 0 else run_start
                run_length += 1
                if run_length >= min_run:
                    start_frame = int(round(run_start * fps))
                    return {
                        "startFrame": start_frame, "startSeconds": round(run_start, 2), "fps": fps, "auto": True,
                        "reason": f"first {min_run} consecutive samples (every {sample_every_seconds:g}s) with grass >= {min_grass:.0%} and texture >= {min_texture:g}, starting at {run_start:.1f}s",
                        "samples": samples,
                    }
            else:
                run_length, run_start = 0, None
            t += sample_every_seconds
        return {
            "startFrame": 0, "startSeconds": 0.0, "fps": fps, "auto": False,
            "reason": f"no sustained pitch view found in the first {end:.0f}s; starting at frame 0",
            "samples": samples,
        }
    finally:
        capture.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--every", type=float, default=4.0)
    parser.add_argument("--limit", type=float, default=1500.0)
    parser.add_argument("--full", action="store_true", help="print every sample")
    args = parser.parse_args()
    result = find_play_start(args.video, sample_every_seconds=args.every, search_limit_seconds=args.limit)
    if not args.full:
        result = {**result, "samples": result["samples"][-8:]}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
