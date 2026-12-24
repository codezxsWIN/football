"""Headless pixel-space analysis: runs past camera cuts, never opens a GUI, labels white vs blue kits."""
import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import analyze_video
from analyze_video import cluster_teams, torso_feature


class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def cpu(self):
        return self

    def numpy(self):
        return self.array

    def int(self):
        return FakeTensor(self.array.astype(int))

    def tolist(self):
        return self.array.tolist()


class FakeBoxes:
    def __init__(self, xyxy, cls, conf, ids):
        self.xyxy, self.cls, self.conf, self.id = FakeTensor(xyxy), FakeTensor(cls), FakeTensor(conf), FakeTensor(ids)
        self._n = len(xyxy)

    def __len__(self):
        return self._n


class FakeTracker:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


class FakeModel:
    """Returns the same 6 players every frame with stable ids until the tracker is reset."""

    names = {0: "person", 32: "sports ball"}

    def __init__(self):
        self.predictor = type("P", (), {"trackers": [FakeTracker()], "device": "cpu"})()
        self.calls = 0

    def track(self, frame, **_kwargs):
        self.calls += 1
        boxes = [[20 + 40 * i, 60, 40 + 40 * i, 110] for i in range(6)]
        result = type("R", (), {})()
        result.boxes = FakeBoxes(boxes, [0] * 6, [0.9] * 6, list(range(1, 7)))
        return [result]


def write_clip(path: Path, frames: int = 40, cut_at: int = 20, size=(320, 180)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, size)
    for index in range(frames):
        frame = np.zeros((size[1], size[0], 3), np.uint8)
        frame[:] = (40, 120, 40) if index < cut_at else (230, 230, 230)
        # moving block so consecutive frames are not identical
        x = 10 + (index % cut_at) * 3
        frame[60:110, x:x + 20] = (200, 60, 60)
        writer.write(frame)
    writer.release()


def args_for(video: Path, output: Path, **extra) -> Namespace:
    base = dict(
        video=str(video), config=None, model="fake.pt", tracker="bytetrack.yaml", calibration=None, allow_calibration_reuse=False,
        shot_calibrations=None, no_calibration=True, output=str(output), device="cpu", confidence=0.25, image_size=640, start_frame=0,
        max_frames=0, chunk_frames=0, resume=False, crop_pitch_roi=False, roi=None, tile_rows=1, tile_cols=1, detect_fps=None,
        hwaccel="cpu", camera_mode="broadcast", reanchor_interval=30, shot_classifier=True, ball_kalman=False, four_way_teams=False,
        reid=False, jersey_ocr=False, lineup=None, overlay_style="boxes", no_annotated_video=True, format="ndjson", json_frame_limit=3000,
    )
    base.update(extra)
    return Namespace(**base)


class PixelModeRunTests(unittest.TestCase):
    def run_clip(self, **extra):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        video, weights, output = root / "clip.avi", root / "fake.pt", root / "out"
        write_clip(video)
        weights.write_bytes(b"weights")
        model = FakeModel()
        with patch.object(analyze_video, "load_yolo_model", return_value=(model, weights)), patch.dict(os.environ, {"TOUCHLINE_NONINTERACTIVE": "1"}):
            analyze_video.run(args_for(video, output, **extra))
        records = [json.loads(line) for line in (output / "analysis.ndjson").read_text(encoding="utf-8").splitlines() if line.strip()]
        frames = [record for record in records if "observations" in record]  # first NDJSON line is the run header
        return frames, model, output

    def test_analysis_continues_past_camera_cut_and_resets_tracker(self):
        frames, model, _ = self.run_clip()
        self.assertEqual(len(frames), 40, "the old fixed mode stopped at the first cut")
        self.assertGreaterEqual(model.predictor.trackers[0].resets, 1)
        shots = {frame.get("cameraShotId") for frame in frames}
        self.assertEqual(shots, {"shot1", "shot2"})

    def test_track_ids_stay_unique_across_shots(self):
        frames, _, _ = self.run_clip()
        first = {o["id"] for o in frames[0]["observations"]}
        last = {o["id"] for o in frames[-1]["observations"]}
        self.assertEqual(len(first), 6)
        self.assertEqual(len(last), 6)
        self.assertTrue(first.isdisjoint(last))

    def test_no_metre_values_without_calibration(self):
        frames, _, _ = self.run_clip()
        for observation in frames[5]["observations"]:
            self.assertIsNone(observation["projection"]["pitchPointMetres"])
            self.assertEqual(observation["projection"]["status"], "missing-calibration")

    def test_start_frame_and_max_frames_are_honoured(self):
        frames, _, _ = self.run_clip(start_frame=10, max_frames=12)
        self.assertEqual(len(frames), 12)
        self.assertEqual(frames[0]["sourceFrameIndex"], 10)

    def test_no_calibration_never_opens_a_gui(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write_clip(video)
            with patch.dict(os.environ, {"TOUCHLINE_NONINTERACTIVE": "1"}):
                with self.assertRaisesRegex(ValueError, "--no-calibration"):
                    analyze_video.choose_four_pitch_corners(video)


def kit_frame(colour_bgr, size=(60, 120)):
    frame = np.zeros((size[1] + 40, size[0] + 40, 3), np.uint8)
    frame[:] = (40, 140, 40)  # grass
    frame[20:20 + size[1], 20:20 + size[0]] = colour_bgr
    return frame, [20, 20, 20 + size[0], 20 + size[1]]


class TeamColourTests(unittest.TestCase):
    def feature(self, colour):
        frame, box = kit_frame(colour)
        return torso_feature(frame, box)

    def test_white_kit_now_produces_a_feature(self):
        self.assertIsNotNone(self.feature((235, 235, 235)), "white kits were discarded by the old saturation filter")

    def test_white_and_blue_kits_separate_into_two_teams(self):
        rng = np.random.default_rng(3)
        features = {}
        for index in range(10):
            noise = rng.integers(-8, 8, 3)
            features[f"w{index}"] = [self.feature(tuple(int(v) for v in np.clip(np.array((235, 235, 235)) + noise, 0, 255)))] * 3
            features[f"b{index}"] = [self.feature(tuple(int(v) for v in np.clip(np.array((170, 70, 30)) + noise, 0, 255)))] * 3
        teams = cluster_teams(features)
        self.assertEqual(len(teams), 20)
        white = {teams[f"w{i}"] for i in range(10)}
        blue = {teams[f"b{i}"] for i in range(10)}
        self.assertEqual(len(white), 1)
        self.assertEqual(len(blue), 1)
        self.assertNotEqual(white, blue)

    def test_outlier_referee_kit_is_left_unlabelled(self):
        features = {}
        for index in range(8):
            features[f"w{index}"] = [self.feature((235, 235, 235))] * 3
            features[f"b{index}"] = [self.feature((170, 70, 30))] * 3
        features["ref"] = [self.feature((20, 20, 20))] * 3
        teams = cluster_teams(features)
        self.assertNotIn("ref", teams)
        self.assertEqual(len(teams), 16)


if __name__ == "__main__":
    unittest.main()
