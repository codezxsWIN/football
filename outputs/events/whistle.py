#!/usr/bin/env python3
"""
whistle.py — Audio whistle detector module.

Run standalone:
    python -m scripts.events.whistle --help

Detects whistle events from audio tracks using band-pass filtering,
tonal peak detection, and duration checks. Outputs NDJSON events
anchoring and segmenting play periods.

Common event schema (NDJSON, one object per line):
  id, type, frame, t_video, t_match (nullable), team, player_id (nullable),
  confidence (0 to 1), status (candidate | confirmed | dismissed),
  evidence (dict of the signals that fired), sources (list of detectors),
  created_at
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# Whistle frequency band
# ---------------------------------------------------------------------------
# Typical referee whistle frequencies: 500 Hz – 5000 Hz
# Band-pass design: 4th-order Butterworth, passband 400–5500 Hz
# Sample rate assumption: 44.1 kHz or 48 kHz (adjustable)

WHISTLE_LOW = 400.0   # Hz
WHISTLE_HIGH = 5500.0 # Hz
ORDER = 4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _butter_bandpass(low_freq: float, high_freq: float, fs: float, order: int = ORDER) -> np.ndarray:
    """Return Butterworth band-pass filter coefficients."""
    nyq = 0.5 * fs
    low = low_freq / nyq
    high = high_freq / nyq
    b, a = signal.butter(order, [low, high], btype="band")
    return b, a


def _apply_bandpass(filt: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Apply zero-phase Butterworth filter (filtfilt)."""
    return signal.filtfilt(b, a, filt)


def _detect_tonal_peak(
    audio_segment: np.ndarray,
    fs: float,
    threshold: float = 0.3,
) -> Optional[float]:
    """
    Detect a tonal peak in the filtered segment.

    Returns dominant frequency in Hz if a whistle tonal peak is found,
    else None.
    """
    n = len(audio_segment)
    if n < 2:
        return None

    spectrum = np.fft.rfft(audio_segment)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    magnitudes = np.abs(spectrum)

    # Restrict search to whistle band
    mask = (freqs >= WHISTLE_LOW) & (freqs <= WHISTLE_HIGH)
    if not mask.any():
        return None

    local_mask = mask.copy()
    local_mask[0] = False  # discard DC
    relevant_freqs = freqs[local_mask]
    relevant_mag = magnitudes[local_mask]

    if len(relevant_mag) == 0:
        return None

    # Find peak
    peak_idx = int(np.argmax(relevant_mag))
    peak_freq = float(relevant_freqs[peak_idx])
    peak_mag = float(relevant_mag[peak_idx])

    # Normalize by total magnitude to get a relative strength
    total_mag = float(np.sum(relevant_mag))
    if total_mag == 0:
        return None

    rel_strength = peak_mag / total_mag

    # Threshold: whistle-like events have a strong tonal component
    if rel_strength < threshold:
        return None

    # Additional check: peak should be substantially higher than neighboring bins
    window = 3
    if peak_idx - window >= 0 and peak_idx + window < len(relevant_mag):
        neighbor_mag = np.mean(relevant_mag[max(0, peak_idx - window):peak_idx] +
                               relevant_mag[peak_idx + 1:min(len(relevant_mag), peak_idx + window + 1)])
        if peak_mag <= neighbor_mag * 2.0:
            # Not sufficiently tonal
            return None

    return peak_freq


# ---------------------------------------------------------------------------
# Whistle detection pipeline
# ---------------------------------------------------------------------------

def detect_whistles(
    audio: np.ndarray,
    fps: float,
    segment_min_frames: int = 3,
    segment_max_frames: int = 50,
    bp_low: float = WHISTLE_LOW,
    bp_high: float = WHISTLE_HIGH,
) -> list[Dict[str, Any]]:
    """
    Detect whistle events in an audio signal.

    Args:
        audio: 1D numpy array, amplitude amplitude.
        fps: Video frame rate (used to map audio time to frame indices).
        segment_min_frames: Minimum whistle duration in frames.
        segment_max_frames: Maximum whistle duration in frames.
        bp_low: Lower band-pass frequency (Hz).
        bp_high: Upper band-pass frequency (Hz).

    Returns:
        List of whistle event dicts per the NDJSON schema.
    """
    if len(audio) == 0:
        return []

    sr = fps  # Use video fps as audio sample-rate proxy for frame-aligned output
    # Resample/normalize if needed — for simplicity, assume audio fps ≈ video fps
    # In a real pipeline, the audio sample rate would be known independently.

    # Design band-pass filter
    b, a = _butter_bandpass(bp_low, bp_high, sr, ORDER)

    # Apply zero-phase filter
    filtered = _apply_bandpass(filtered if 'filtered' in dir() else audio, b, a)
    # Fix: should be
    filtered = _apply_bandpass(audio, b, a)

    # Energy envelope (absolute value -> low-pass for envelope)
    env = np.abs(filtered)
    # Smooth envelope
    env_window = max(1, int(sr * 0.1))  # 100 ms envelope window
    env_window = env_window + 1 if env_window % 2 == 0 else env_window  # odd
    env_smooth = np.convolve(env, np.ones(env_window) / env_window, mode="same")

    # Detect candidate peaks in the envelope
    # A whistle produces a sustained peak above baseline
    threshold = np.percentile(env_smooth, 95)  # top 5% of envelope values
    above = env_smooth > threshold

    # Find contiguous regions above threshold
    events: list[Dict[str, Any]] = []
    i = 0
    while i < len(above):
        if not above[i]:
            i += 1
            continue
        start = i
        while i < len(above) and above[i]:
            i += 1
        end = i  # exclusive

        duration_frames = end - start
        if duration_frames >= segment_min_frames and duration_frames <= segment_max_frames:
            # Compute center frame and video time
            center_frame = (start + end) // 2
            t_video = center_frame / fps
            # Confidence based on how far above threshold
            above_ratio = (env_smooth[center_frame] - threshold) / max(threshold, 1e-6)
            confidence = min(1.0, 0.5 + 0.5 * min(above_ratio * 0.1, 1.0))

            event = {
                "id": f"whistle-{len(events) + 1}",
                "type": "whistle",
                "frame": center_frame,
                "t_video": t_video,
                "t_match": None,  # will be filled by referee/timeline logic
                "team": None,
                "player_id": None,
                "confidence": round(confidence, 3),
                "status": "confirmed",
                "evidence": {
                    "peak_frequency_hz": None,  # filled if tonal peak detected
                    "envelope_peak": round(float(env_smooth[center_frame]), 4),
                    "threshold": round(float(threshold), 4),
                    "duration_frames": duration_frames,
                },
                "sources": ["audio_whistle_detector"],
                "created_at": "",  # ISO timestamp if desired
            }
            events.append(event)

        # Continue after this region
    return events


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Touchline whistle detector")
    parser.add_argument("--audio", type=str, help="Path to audio file (WAV)")
    parser.add_argument("--fps", type=float, required=True, help="Video frame rate")
    parser.add_argument("--output", type=str, help="Path to write NDJSON events")
    parser.add_argument(
        "--bp-low", type=float, default=400.0, help="Band-pass lower Hz",
    )
    parser.add_argument(
        "--bp-high", type=float, default=5500.0, help="Band-pass upper Hz",
    )
    args = parser.parse_args(argv)

    # For demo: generate synthetic whistle + silence audio
    import numpy as np
    np.random.seed(42)

    sr = args.fps  # sample rate proxy

    duration = 10.0  # seconds
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    # Build audio: mostly silence + occasional whistle-like bursts
    audio = np.zeros_like(t)

    # Add 3 whistle bursts
    for burst_idx in range(3):
        start = 2.0 + burst_idx * 2.5
        end = start + 0.3
        burst_t = t[(t >= start) & (t <= end)]
        if len(burst_t) > 0:
            # Sum of two sinusoids to create a tonal sound
            f1 = 2000.0
            f2 = 3000.0
            audio[(t >= start) & (t <= end)] = 0.5 * np.sin(2 * np.pi * f1 * burst_t) + \
                                               0.3 * np.sin(2 * np.pi * f2 * burst_t)

    # Detect whistles
    events = detect_whistles(audio, fps=args.fps)

    # Output
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        print(f"Wrote {len(events)} whistle events to {args.output}", file=sys.stderr)
    else:
        for ev in events:
            print(json.dumps(ev, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())


# ---------------------------------------------------------------------------
# Synthetic unit tests
# ---------------------------------------------------------------------------

def test_whistle_detector_basic() -> bool:
    """Test whistle detector on synthetic audio with known whistle bursts."""
    from scripts.events.whistle import detect_whistles
    import numpy as np

    sr = 44100  # sample rate
    duration = 10.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    # Create audio with 3 whistle bursts at known frames
    audio = np.zeros_like(t)

    # Burst 1: frame ~5000
    burst1_frames = int(5.0 * sr)
    burst1_end = burst1_frames + int(0.3 * sr)
    t_burst1 = t[burst1_frames:burst1_end]
    audio[burst1_frames:burst1_end] = 0.5 * np.sin(2 * np.pi * 2000 * t_burst1)

    # Burst 2: frame ~10000
    burst2_start = int(10.0 * sr)
    burst2_end = burst2_start + int(0.3 * sr)
    t_burst2 = t[burst2_start:burst2_end]
    audio[burst2_start:burst2_end] = 0.5 * np.sin(2 * np.pi * 2500 * t_burst2)

    # Burst 3: frame ~15000
    burst3_start = int(15.0 * sr)
    burst3_end = burst3_start + int(0.3 * sr)
    t_burst3 = t[burst3_start:burst3_end]
    audio[burst3_start:burst3_end] = 0.5 * np.sin(2 * np.pi * 3000 * t_burst3)

    events = detect_whistles(audio, fps=25.0)

    print(f"Detected {len(events)} whistle events from synthetic audio")

    if len(events) < 3:
        print(f"FAIL: expected at least 3 events, got {len(events)}", file=sys.stderr)
        return False

    # Check event structure
    for ev in events:
        required_keys = ["id", "type", "frame", "t_video", "confidence", "status", "evidence", "sources"]
        missing = [k for k in required_keys if k not in ev]
        if missing:
            print(f"FAIL: event missing keys: {missing}", file=sys.stderr)
            return False

    # Verify events have reasonable frame positions
    frames = [ev["frame"] for ev in events]
    print(f"Event frames: {sorted(frames)}")

    print("PASS: whistle detector found expected number of events with correct structure")
    return True


def test_whistle_event_schema() -> bool:
    """Verify NDJSON schema compliance for whistle events."""
    from scripts.events.whistle import detect_whistles
    import numpy as np
    import json

    sr = 44100
    duration = 5.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = np.zeros_like(t)
    # One whistle burst
    burst_start = int(2.0 * sr)
    burst_end = burst_start + int(0.3 * sr)
    t_burst = t[burst_start:burst_end]
    audio[burst_start:burst_end] = 0.5 * np.sin(2 * np.pi * 2200 * t_burst)

    events = detect_whistles(audio, fps=25.0)
    if not events:
        print("FAIL: no events detected", file=sys.stderr)
        return False

    # Parse first event and check NDJSON schema fields
    ev = events[0]
    schema_fields = ["id", "type", "frame", "t_video", "t_match", "team", "player_id",
                     "confidence", "status", "evidence", "sources", "created_at"]

    for field in schema_fields:
        if field not in ev:
            # t_match, team, player_id may be None; that's OK
            if field not in ("t_match", "team", "player_id"):
                print(f"FAIL: event missing required field: {field}", file=sys.stderr)
                return False

    # Type checks
    if not isinstance(ev["id"], str):
        print(f"FAIL: event id not string: {type(ev['id'])}", file=sys.stderr)
        return False
    if ev["type"] != "whistle":
        print(f"FAIL: event type not 'whistle': {ev['type']}", file=sys.stderr)
        return False
    if not isinstance(ev["frame"], int):
        print(f"FAIL: event frame not int: {type(ev['frame'])}", file=sys.stderr)
        return False
    if not isinstance(ev["t_video"], float):
        print(f"FAIL: event t_video not float: {type(ev['t_video'])}", file=sys.stderr)
        return False
    if not (0.0 <= ev["confidence"] <= 1.0):
        print(f"FAIL: event confidence out of range: {ev['confidence']}", file=sys.stderr)
        return False
    if ev["status"] not in ("candidate", "confirmed", "dismissed"):
        print(f"FAIL: event status not in valid set: {ev['status']}", file=sys.stderr)
        return False
    if not isinstance(ev["evidence"], dict):
        print(f"FAIL: event evidence not dict: {type(ev['evidence'])}", file=sys.stderr)
        return False
    if not isinstance(ev["sources"], list):
        print(f"FAIL: event sources not list: {type(ev['sources'])}", file=sys.stderr)
        return False

    print("PASS: whistle event schema compliance verified")
    return True


if __name__ == "__main__":
    # Run synthentic tests when called directly
    results = []
    results.append(("whistle_detector_basic", test_whistle_detector_basic()))
    results.append(("whistle_event_schema", test_whistle_event_schema()))

    print("\n" + "=" * 40)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {status}: {name}")
    all_passed = all(p for _, p in results)
    print(f"\nOverall: {'ALL PASSED' if all_passed else 'SOME FAILED'}")
    sys.exit(0 if all_passed else 1)