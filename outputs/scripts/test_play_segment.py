import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from play_segment import find_play_start


def write(path: Path, plan, fps=25.0, size=(320, 180)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    rng = np.random.default_rng(1)
    for seconds, kind in plan:
        for _ in range(int(seconds * fps)):
            frame = np.zeros((size[1], size[0], 3), np.uint8)
            if kind == "grass":
                frame[:] = (40, 150, 45)
                frame += rng.integers(0, 40, frame.shape, dtype=np.uint8)
                frame[80:100, 100:220] = (230, 230, 230)  # pitch markings so texture is real
                frame[30:50, 40:60] = (200, 60, 60)
            elif kind == "title":
                frame[:] = (30, 30, 30)
            elif kind == "crowd":
                frame[:] = rng.integers(0, 255, frame.shape, dtype=np.uint8)
                frame[..., 1] = frame[..., 1] // 8  # no green
            writer.write(frame)
    writer.release()


class PlaySegmentTests(unittest.TestCase):
    def find(self, plan, **kw):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            write(video, plan)
            return find_play_start(video, sample_every_seconds=1.0, **kw)

    def test_skips_title_card_and_crowd_and_finds_pitch(self):
        result = self.find([(6, "title"), (4, "crowd"), (12, "grass")])
        self.assertTrue(result["auto"])
        self.assertAlmostEqual(result["startSeconds"], 10.0, delta=1.0)
        self.assertEqual(result["startFrame"], round(result["startSeconds"] * 25))

    def test_a_single_green_flash_is_not_play(self):
        result = self.find([(5, "title"), (1.5, "grass"), (5, "title"), (10, "grass")])
        self.assertGreaterEqual(result["startSeconds"], 11.0)

    def test_falls_back_to_zero_with_reason_when_no_pitch(self):
        result = self.find([(10, "title")])
        self.assertFalse(result["auto"])
        self.assertEqual(result["startFrame"], 0)
        self.assertIn("no sustained pitch view", result["reason"])


if __name__ == "__main__":
    unittest.main()
