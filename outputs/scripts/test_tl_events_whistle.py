"""Whistle detector on synthetic audio. Run with -v (or directly) to see the measured precision/recall."""
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from scipy.signal import butter, sosfilt

from touchline.events.whistle import detect_whistles, load_audio, whistle_events

RATE = 16000
CLIPS = 40
CLIP_S = 6.0
NOISE_RMS = 0.05


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def white(n, rng):
    x = rng.standard_normal(n)
    return (x / rms(x) * NOISE_RMS).astype(np.float32)


def pink(n, rng):
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum /= np.sqrt(np.maximum(np.fft.rfftfreq(n, 1 / RATE), 20))
    x = np.fft.irfft(spectrum, n)
    return (x / rms(x) * NOISE_RMS).astype(np.float32)


def whistle(duration, frequency, rng, trill=False):
    t = np.arange(int(duration * RATE)) / RATE
    phase = 2 * np.pi * frequency * t
    amplitude = np.ones_like(t)
    if trill:  # pea whistle: +/-60 Hz frequency and 30 % amplitude modulation at 35 Hz
        phase += 60 / 35 * np.sin(2 * np.pi * 35 * t)
        amplitude = 1 + 0.3 * np.sin(2 * np.pi * 35 * t + 1)
    x = amplitude * np.sin(phase + rng.uniform(0, 6.28))
    ramp = np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
    return (x * ramp).astype(np.float32)


def crowd(n, rng):
    low = sosfilt(butter(4, [200, 1500], "bandpass", fs=RATE, output="sos"), rng.standard_normal(n))
    x = low / rms(low) + 0.25 * rng.standard_normal(n) + pink(n, rng) / NOISE_RMS
    swell = 1 + 2 * np.exp(-((np.arange(n) / RATE - rng.uniform(1, 5)) ** 2) / 0.8)
    x = x * swell
    return (x / np.abs(x).max() * 0.8).astype(np.float32)


def speech_like(n, rng):
    """Harmonics with a gliding pitch (100-260 Hz), moving formants and syllable bursts."""
    t = np.arange(n) / RATE
    f0 = 170 + 70 * np.sin(2 * np.pi * rng.uniform(0.4, 1.2) * t + rng.uniform(0, 6))
    phase = 2 * np.pi * np.cumsum(f0) / RATE
    formants = [(500, 250, 1.0), (1500, 500, 0.7), (2700, 350, 0.6), (3500, 300, 0.3)]
    wobble = np.sin(2 * np.pi * rng.uniform(1, 3) * t)
    x = np.zeros(n)
    for k in range(1, 40):
        frequency = k * f0
        gain = sum(level * np.exp(-((frequency - centre - 0.2 * centre * wobble) / width) ** 2)
                   for centre, width, level in formants)
        x += (gain + 0.02) * np.sin(k * phase) * (frequency < RATE / 2)
    x *= np.clip(np.sin(2 * np.pi * rng.uniform(2.5, 4.5) * t), 0, None)
    return (x / np.abs(x).max() * 0.6).astype(np.float32) + white(n, rng) * 0.1


def sweeps(n, rng):
    x = white(n, rng) * 0.5
    start = 0
    while start < n - RATE:
        duration = rng.uniform(0.2, 0.9)
        t = np.arange(int(duration * RATE)) / RATE
        f0, f1 = rng.uniform(1000, 2200), rng.uniform(3800, 6000)
        if rng.random() < 0.5:
            f0, f1 = f1, f0
        x[start:start + t.size] += (0.4 * np.sin(2 * np.pi * (f0 * t + (f1 - f0) * t ** 2 / (2 * duration)))).astype(np.float32)
        start += t.size + int(0.2 * RATE)
    return x


def evaluate(snr_db, noise, seed):
    """(true positives, false positives, false negatives, onset errors) over CLIPS clips."""
    rng = np.random.default_rng(seed)
    tp = fp = fn = 0
    onset = []
    for number in range(CLIPS):
        n = int(CLIP_S * RATE)
        audio = noise(n, rng)
        duration, frequency = rng.uniform(0.2, 1.5), rng.uniform(2100, 4400)
        start = rng.uniform(0.5, CLIP_S - duration - 0.5)
        tone = whistle(duration, frequency, rng, trill=number % 2 == 1)
        tone *= rms(audio) * 10 ** (snr_db / 20) / rms(tone)
        audio[int(start * RATE):int(start * RATE) + tone.size] += tone
        found = detect_whistles(audio, RATE)
        matches = [d for d in found
                   if min(d["end"], start + duration) - max(d["start"], start) >= 0.5 * duration
                   and abs(d["frequency"] - frequency) <= 100]
        tp += bool(matches)
        fn += not matches
        fp += len(found) - bool(matches)
        if matches:
            onset.append(abs(matches[0]["start"] - start))
    return tp, fp, fn, onset


class WhistleBenchmark(unittest.TestCase):
    def test_tones_in_noise(self):
        floors = {10: (0.97, 0.97), 0: (0.97, 0.95), -5: (0.9, 0.7)}
        stress = {-10: (0.0, 0.0), -15: (0.0, 0.0)}  # measured only, to show where recall collapses
        print(f"\nwhistle benchmark: {CLIPS} clips x {CLIP_S:.0f}s per row, 1 whistle each (0.2-1.5s, 2.1-4.4kHz, "
              f"half with 35Hz trill), SNR = tone RMS / full-band (0-8kHz) noise RMS")
        for noise in (white, pink, crowd):
            for snr, (min_precision, min_recall) in {**floors, **stress}.items():
                tp, fp, fn, onset = evaluate(snr, noise, seed=100 + snr)
                precision, recall = tp / max(1, tp + fp), tp / (tp + fn)
                print(f"  {noise.__name__:5s} SNR {snr:+3d} dB: TP={tp} FP={fp} FN={fn} "
                      f"precision={f'{precision:.3f}' if tp + fp else 'n/a'} recall={recall:.3f} "
                      f"median onset error={f'{np.median(onset) * 1000:.0f} ms' if onset else 'n/a'}")
                with self.subTest(noise=noise.__name__, snr=snr):
                    self.assertGreaterEqual(precision, min_precision)
                    self.assertGreaterEqual(recall, min_recall)

    def test_no_whistle_in_crowd_speech_or_sweeps(self):
        rng = np.random.default_rng(7)
        for generate in (crowd, speech_like, sweeps, white, pink):
            false = sum(len(detect_whistles(generate(int(CLIP_S * RATE), rng), RATE)) for _ in range(CLIPS))
            print(f"\n  negatives {generate.__name__:11s}: {false} false detections in {CLIPS * CLIP_S:.0f}s", end="")
            with self.subTest(kind=generate.__name__):
                self.assertEqual(false, 0)

    def test_overtone_of_a_low_horn_is_not_a_whistle(self):
        t = np.arange(int(0.6 * RATE)) / RATE
        horn = sum(a * np.sin(2 * np.pi * 700 * k * t) for k, a in enumerate((1.0, 0.4, 0.2), 1))
        audio = pink(3 * RATE, np.random.default_rng(2))
        audio[RATE:RATE + t.size] += (0.2 * horn / np.abs(horn).max()).astype(np.float32)
        self.assertEqual(detect_whistles(audio, RATE), [])

    def test_duration_limits_and_event_shape(self):
        rng = np.random.default_rng(1)
        audio = white(8 * RATE, rng) * 0.1
        for start, duration in ((0.5, 0.06), (1.5, 4.0), (6.5, 0.5)):
            tone = 0.3 * whistle(duration, 3000, rng)
            audio[int(start * RATE):int(start * RATE) + tone.size] += tone
        found = detect_whistles(audio, RATE)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["start"], 6.5, delta=0.05)
        self.assertAlmostEqual(found[0]["end"], 7.0, delta=0.05)
        self.assertAlmostEqual(found[0]["frequency"], 3000, delta=10)
        self.assertTrue(0 < found[0]["confidence"] <= 1)

    def test_silence_and_empty(self):
        self.assertEqual(detect_whistles(np.zeros(0), RATE), [])
        self.assertEqual(detect_whistles(np.zeros(RATE), RATE), [])


def write_media(path, audio, video_seconds=0.0, fps=25):
    with av.open(str(path), "w") as container:
        video = None
        if video_seconds:
            video = container.add_stream("mpeg4", rate=fps)
            video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        stream = None
        if audio is not None:
            codec = "pcm_s16le" if str(path).endswith(".wav") else "aac"
            stream = container.add_stream(codec, rate=RATE, layout="mono")
        if video:
            image = np.zeros((48, 64, 3), np.uint8)
            for _ in range(int(video_seconds * fps)):
                container.mux(video.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
            container.mux(video.encode())
        if stream:
            if str(path).endswith(".wav"):
                data, form = (np.clip(audio, -1, 1) * 32767).astype(np.int16)[None], "s16"
            else:
                data, form = audio[None].astype(np.float32), "fltp"
            for offset in range(0, data.shape[1], 1024):
                frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(data[:, offset:offset + 1024]),
                                                   format=form, layout="mono")
                frame.sample_rate, frame.pts, frame.time_base = RATE, offset, Fraction(1, RATE)
                container.mux(stream.encode(frame))
            container.mux(stream.encode())


class WhistleFiles(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="_tl_events_tmp_")
        self.addCleanup(self.folder.cleanup)
        rng = np.random.default_rng(3)
        self.audio = white(4 * RATE, rng) * 0.1
        tone = 0.4 * whistle(0.5, 3200, rng)
        self.audio[2 * RATE:2 * RATE + tone.size] += tone

    def path(self, name):
        return Path(self.folder.name) / name

    def test_wav_is_resampled_to_requested_rate(self):
        write_media(self.path("a.wav"), self.audio)
        for rate in (16000, 22050):
            samples = load_audio(self.path("a.wav"), rate)
            self.assertAlmostEqual(samples.size / rate, 4.0, delta=0.05)
            self.assertAlmostEqual(detect_whistles(samples, rate)[0]["start"], 2.0, delta=0.05)

    def test_events_use_video_fps_not_sample_rate(self):
        write_media(self.path("v.mp4"), self.audio, video_seconds=4)
        events = whistle_events(self.path("v.mp4"), fps=25)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "whistle")
        self.assertEqual(events[0]["status"], "candidate")
        self.assertAlmostEqual(events[0]["frame"], 50, delta=2)
        self.assertAlmostEqual(events[0]["t_video"], 2.0, delta=0.08)
        shifted = whistle_events(self.path("v.mp4"), fps=25, start_frame=1000)
        self.assertEqual(shifted[0]["frame"], events[0]["frame"] + 1000)

    def test_missing_audio_and_bad_files_are_quiet(self):
        write_media(self.path("mute.mp4"), None, video_seconds=1)
        self.path("broken.mp4").write_bytes(b"not a video")
        for name in ("mute.mp4", "broken.mp4", "absent.mp4"):
            with self.subTest(name=name):
                self.assertEqual(load_audio(self.path(name)).size, 0)
                self.assertEqual(whistle_events(self.path(name), fps=25), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
