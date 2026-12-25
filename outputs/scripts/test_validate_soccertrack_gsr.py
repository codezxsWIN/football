import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from validate_soccertrack_gsr import validate


def write_clip(path: Path, frames: int = 20) -> Path:
    """A blank 25 fps clip: these checks only need a frame count and rate, and no video is stored in the repository."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 36))
    for _ in range(frames):
        writer.write(np.zeros((36, 64, 3), np.uint8))
    writer.release()
    return path


def setUpModule():
    global VIDEO, _FOLDER
    _FOLDER = tempfile.TemporaryDirectory()
    VIDEO = write_clip(Path(_FOLDER.name) / "clip.avi")


def tearDownModule():
    _FOLDER.cleanup()


def write_gsr(path: Path, image_count: int = 20, bad_frame: bool = False) -> None:
    first_id = 3_000_001
    document = {
        "info": {"version": "1.3", "seq_length": image_count, "frame_rate": 25, "clip_start": "0", "clip_stop": "30000"},
        "images": [
            {"image_id": str(first_id + frame), "file_name": f"{frame:06d}.jpg", "width": 4096, "height": 1080}
            for frame in range(image_count)
        ],
        "annotations": [
            {
                "id": str(frame + 1),
                "image_id": str(first_id + (image_count + 1 if bad_frame and frame == 0 else frame)),
                "track_id": 17,
                "supercategory": "object",
                "attributes": {"role": "player", "jersey": "12", "team": "left", "player_id": 170959},
                "bbox_pitch": {"x_bottom_left": 0.0, "y_bottom_left": 0.0, "x_bottom_middle": 0.5, "y_bottom_middle": -1.25, "x_bottom_right": 1.0, "y_bottom_right": -2.5},
            }
            for frame in range(image_count)
        ] + [{"id": "pitch-1", "image_id": str(first_id), "supercategory": "pitch", "bbox_pitch": {}}],
        "categories": [],
    }
    path.write_text(json.dumps(document), encoding="utf-8")


class SoccerTrackGsrValidationTests(unittest.TestCase):
    def test_stream_validates_shipped_schema_and_exact_video_frame_count(self):
        with tempfile.TemporaryDirectory() as directory:
            gsr = Path(directory) / "small.gsr.json"
            write_gsr(gsr)
            report = validate(VIDEO, gsr)

        self.assertEqual(report["video"]["frameCount"], 20)
        self.assertEqual(report["gsr"]["releaseVersion"], "1.3")
        self.assertEqual(report["gsr"]["imageCount"], 20)
        self.assertEqual(report["gsr"]["objectAnnotationCount"], 20)
        self.assertEqual(report["gsr"]["uniquePlayerIds"], 1)
        self.assertEqual(report["gsr"]["ignoredAnnotationKinds"], {"pitch": 1})
        self.assertTrue(report["validation"]["videoFrameCountMatchesGsrImages"])
        self.assertIn("Not applied", report["gsr"]["touchlineCoordinateTransform"])

    def test_rejects_video_gsr_frame_count_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            gsr = Path(directory) / "wrong-count.gsr.json"
            write_gsr(gsr, image_count=19)
            with self.assertRaisesRegex(ValueError, "GSR has 19 images but the source video has 20 frames"):
                validate(VIDEO, gsr)

    def test_rejects_object_annotation_outside_video_frame_range(self):
        with tempfile.TemporaryDirectory() as directory:
            gsr = Path(directory) / "out-of-range.gsr.json"
            write_gsr(gsr, bad_frame=True)
            with self.assertRaisesRegex(ValueError, "outside the contiguous image range"):
                validate(VIDEO, gsr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
