"""Referee whistle detection from a video's audio track.

A whistle is a strong, steady, narrow-band tone between roughly 2 and 4.6 kHz that lasts
about 0.15 to 2 seconds. Three tests keep crowd noise and speech out: the peak must stand well above
its spectral neighbourhood (tonality), must hold a large share of the energy around the whistle band,
and must keep a nearly constant frequency. Confidences are heuristic scores, not calibrated
probabilities.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..schema import make_event

log = logging.getLogger(__name__)

SOURCE = "audio_whistle"
SAMPLE_RATE = 16000
BAND_HZ = (2000.0, 4600.0)  # where the whistle's fundamental is searched
REFERENCE_HZ = (1500.0, 5500.0)  # energy the whistle must dominate
MIN_DURATION_S = 0.15
MAX_DURATION_S = 2.5
WINDOW_S = 0.064
MIN_TONALITY_DB = 15.0  # peak over median of the neighbouring bins
MIN_BAND_FRACTION = 0.30  # share of reference-band energy within +/-125 Hz of the peak
MIN_LEVEL_DBFS = -55.0
MAX_GAP_S = 0.07  # short dropouts inside one blast (pea trill)
MAX_STEP_HZ = 250.0
MAX_FREQ_STD_HZ = 150.0
MAX_DRIFT_HZ_PER_S = 900.0


def _stream_start(stream) -> float:
    if stream.start_time is None or stream.time_base is None:
        return 0.0
    return float(stream.start_time * stream.time_base)


def load_audio(video_path, rate: int = SAMPLE_RATE) -> np.ndarray:
    """Mono float32 audio at `rate` Hz, aligned so that sample 0 is the start of the video.

    Returns an empty array when the file has no audio stream or cannot be read.
    """
    empty = np.zeros(0, dtype=np.float32)
    try:
        import av

        with av.open(str(video_path)) as container:
            if not container.streams.audio:
                return empty
            stream = container.streams.audio[0]
            video_start = _stream_start(container.streams.video[0]) if container.streams.video else None
            resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
            chunks: list[np.ndarray] = []
            total = 0
            first_time = None

            def emit(frames):
                nonlocal total
                for out in frames:
                    data = out.to_ndarray().reshape(-1).astype(np.float32)
                    chunks.append(data)
                    total += data.size

            for packet in container.demux(stream):
                try:
                    frames = packet.decode()
                except av.error.FFmpegError:  # skip corrupt packets, keep what decodes
                    continue
                for frame in frames:
                    if frame.time is not None:
                        if first_time is None:
                            first_time = float(frame.time)
                        gap = float(frame.time) - first_time - total / rate
                        if 0.1 < gap < 3600:  # keep later audio in sync across dropouts
                            silence = np.zeros(int(gap * rate), dtype=np.float32)
                            chunks.append(silence)
                            total += silence.size
                    emit(resampler.resample(frame))
            emit(resampler.resample(None))
    except Exception as error:  # unreadable or unsupported file
        log.warning("could not read audio from %s: %s", Path(str(video_path)).name, error)
        return empty
    if not chunks:
        return empty
    samples = np.concatenate(chunks)
    offset = 0.0 if first_time is None or video_start is None else first_time - video_start
    if 0.005 < offset < 30:
        samples = np.concatenate([np.zeros(int(round(offset * rate)), dtype=np.float32), samples])
    elif -30 < offset < -0.005:
        samples = samples[int(round(-offset * rate)):]
    return np.nan_to_num(samples)


def _frame_features(samples: np.ndarray, rate: int, win: int, hop: int):
    """Per STFT frame: peak frequency, tonality (dB), band energy fraction, tone level (dBFS) and
    whether the peak is only an overtone of a stronger, lower tone (horns, sirens, music)."""
    count = 1 + (samples.size - win) // hop
    window = np.hanning(win).astype(np.float32)
    bins = win // 2 + 1
    df = rate / win
    lo, hi = int(np.ceil(BAND_HZ[0] / df)), min(int(BAND_HZ[1] / df), bins - 2)
    ref_lo, ref_hi = int(REFERENCE_HZ[0] / df), min(int(np.ceil(REFERENCE_HZ[1] / df)), bins - 1)
    core_half = max(2, int(round(125 / df)))
    guard, side = int(round(250 / df)), int(round(900 / df))
    offsets = np.concatenate([np.arange(-side, -guard + 1), np.arange(guard, side + 1)])
    frequency, tonality, fraction, level = (np.zeros(count) for _ in range(4))
    overtone = np.zeros(count, dtype=bool)
    view = sliding_window_view(samples, win)
    for start in range(0, count, 4096):
        rows = np.arange(start, min(count, start + 4096))
        power = np.abs(np.fft.rfft(view[rows * hop] * window, axis=1)) ** 2
        k = lo + np.argmax(power[:, lo:hi + 1], axis=1)
        r = np.arange(rows.size)
        neighbours = np.take_along_axis(power, np.clip(k[:, None] + offsets, 0, bins - 1), axis=1)
        peak = power[r, k]
        tonality[rows] = 10 * np.log10((peak + 1e-20) / (np.median(neighbours, axis=1) + 1e-20))
        cumulative = np.concatenate([np.zeros((rows.size, 1)), np.cumsum(power, axis=1)], axis=1)
        core = cumulative[r, np.minimum(k + core_half + 1, bins)] - cumulative[r, np.maximum(k - core_half, 0)]
        reference = cumulative[:, ref_hi + 1] - cumulative[:, ref_lo]
        fraction[rows] = core / (reference + 1e-20)
        level[rows] = 10 * np.log10(2 * core / (win * np.sum(window ** 2)) + 1e-20)
        a, b, c = (np.log(power[r, k + d] + 1e-20) for d in (-1, 0, 1))
        denominator = a - 2 * b + c
        safe = np.where(np.abs(denominator) > 1e-9, denominator, 1.0)
        shift = np.where(np.abs(denominator) > 1e-9, np.clip(0.5 * (a - c) / safe, -0.5, 0.5), 0.0)
        frequency[rows] = (k + shift) * df
        for divisor in (2, 3, 4):
            sub = np.round((k + shift) / divisor).astype(int)
            low = np.take_along_axis(power, sub[:, None] + np.arange(-1, 2), axis=1).max(axis=1)
            around = np.take_along_axis(power, np.clip(sub[:, None] + offsets, 0, bins - 1), axis=1)
            overtone[rows] |= (low > peak) & (low > 10 ** (MIN_TONALITY_DB / 10) * np.median(around, axis=1))
    return frequency, tonality, fraction, level, overtone


def detect_whistles(samples: np.ndarray, rate: int = SAMPLE_RATE) -> list[dict]:
    """[{"start", "end", "frequency", "confidence", ...}] for whistle-like tones; times in seconds."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if rate < 2 * BAND_HZ[1]:
        raise ValueError(f"sample rate {rate} Hz is too low to hear a whistle; use {SAMPLE_RATE}")
    win = 2 ** int(round(np.log2(WINDOW_S * rate)))
    hop = win // 4
    if samples.size < win:
        return []
    frequency, tonality, fraction, level, overtone = _frame_features(samples, rate, win, hop)
    candidates = np.flatnonzero((tonality >= MIN_TONALITY_DB) & (fraction >= MIN_BAND_FRACTION)
                                & (level >= MIN_LEVEL_DBFS) & ~overtone)
    max_gap = max(1, int(round(MAX_GAP_S * rate / hop))) + 1
    segments: list[list[int]] = []
    for index in candidates:
        current = segments[-1] if segments else None
        if (current and index - current[-1] <= max_gap
                and abs(frequency[index] - np.median(frequency[current[-8:]])) <= MAX_STEP_HZ):
            current.append(index)
        else:
            segments.append([index])

    detections = []
    for segment in segments:
        frames = np.asarray(segment)
        span = frames[-1] - frames[0] + 1
        duration = span * hop / rate
        if not MIN_DURATION_S <= duration <= MAX_DURATION_S or frames.size < 0.6 * span:
            continue
        freqs = frequency[frames]
        std = float(np.std(freqs))
        drift = float(np.polyfit(frames * hop / rate, freqs, 1)[0]) if frames.size > 2 else 0.0
        if std > MAX_FREQ_STD_HZ or abs(drift) > MAX_DRIFT_HZ_PER_S:
            continue
        tone = float(np.median(tonality[frames]))
        share = float(np.median(fraction[frames]))
        confidence = (0.35 + 0.25 * np.clip((tone - MIN_TONALITY_DB) / 20, 0, 1)
                      + 0.2 * np.clip((share - MIN_BAND_FRACTION) / 0.5, 0, 1)
                      + 0.1 * np.clip(1 - std / MAX_FREQ_STD_HZ, 0, 1)
                      + 0.05 * (1.0 if 0.2 <= duration <= 2.0 else 0.5))
        start = float((frames[0] * hop + win / 2 - hop / 2) / rate)
        detections.append({
            "start": round(max(0.0, start), 3), "end": round(start + float(duration), 3),
            "frequency": round(float(np.median(freqs)), 1), "confidence": round(float(confidence), 3),
            "tonality_db": round(tone, 1), "band_fraction": round(share, 3),
        })
    return detections


def whistle_events(video_path, fps: float, start_frame: int = 0) -> list[dict]:
    """Whistle candidates as events. `start_frame` is the match frame index of this file's first frame."""
    if not fps or fps <= 0:
        return []
    events = []
    for found in detect_whistles(load_audio(video_path, SAMPLE_RATE), SAMPLE_RATE):
        t_video = start_frame / fps + found["start"]
        events.append(make_event(
            "whistle", int(round(t_video * fps)), t_video, confidence=found["confidence"],
            evidence={"frequencyHz": found["frequency"], "durationS": round(found["end"] - found["start"], 3),
                      "tonalityDb": found["tonality_db"], "bandEnergyFraction": found["band_fraction"]},
            sources=[SOURCE]))
    return events
