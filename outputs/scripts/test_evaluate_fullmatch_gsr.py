import json
import tempfile
import unittest
from pathlib import Path

from evaluate_fullmatch_gsr import evaluate, match_frame, sha256_file
from test_validate_soccertrack_gsr import write_clip
from validate_soccertrack_gsr import validate


FRAME_COUNT = 20
FIRST_IMAGE_ID = 3_000_001


def setUpModule():
    global VIDEO, _FOLDER
    _FOLDER = tempfile.TemporaryDirectory()
    VIDEO = write_clip(Path(_FOLDER.name) / "clip.avi", FRAME_COUNT)


def tearDownModule():
    _FOLDER.cleanup()


def write_gsr(path: Path) -> None:
    document = {
        "info": {"version": "1.3", "seq_length": FRAME_COUNT, "frame_rate": 25},
        "images": [{"image_id": str(FIRST_IMAGE_ID + frame)} for frame in range(FRAME_COUNT)],
        "annotations": [
            {
                "id": str(frame + 1),
                "image_id": str(FIRST_IMAGE_ID + frame),
                "track_id": 4,
                "supercategory": "object",
                "attributes": {"role": "player", "jersey": "8", "team": "left", "player_id": 24},
                "bbox_pitch": {"x_bottom_middle": 0.0, "y_bottom_middle": 0.0},
            }
            for frame in range(FRAME_COUNT)
        ] + [{
            "id": "referee-1", "image_id": str(FIRST_IMAGE_ID), "track_id": 99,
            "supercategory": "object", "attributes": {"role": "referee", "team": None},
            "bbox_pitch": {"x_bottom_middle": 5.0, "y_bottom_middle": 2.0},
        }],
        "categories": [],
    }
    path.write_text(json.dumps(document), encoding="utf-8")


def write_analysis(path: Path, processed_frames: int) -> None:
    metadata = {
        "schema": "touchline-video-analysis-1.0",
        "frameStorage": "ndjson",
        "source": {"sha256": sha256_file(VIDEO), "sourceFrameCount": FRAME_COUNT, "fps": 25.0},
        "frameCountProcessed": processed_frames,
        "pitch": {"origin": "bottom-left"},
        "processing": {"model": "yolo26s.pt", "weightsSha256": "a" * 64, "tracker": "bytetrack.yaml"},
    }
    lines = [json.dumps({"recordType": "metadata", "analysis": metadata})]
    for frame in range(processed_frames):
        lines.append(json.dumps({
            "frameIndex": frame,
            "timeSeconds": frame / 25,
            "observations": [{
                "id": "P0001",
                "class": "person",
                "projection": {"status": "projected", "pitchPointMetres": {"x": 52.5, "y": 34.0}},
            }],
        }))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class FullMatchGsrEvaluationTests(unittest.TestCase):
    def test_streams_full_sequence_and_reports_exact_position_denominators(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gsr = root / "match.gsr.json"
            analysis = root / "analysis.ndjson"
            validation_report = root / "validation.json"
            write_gsr(gsr)
            write_analysis(analysis, FRAME_COUNT)
            validation_report.write_text(json.dumps(validate(VIDEO, gsr)), encoding="utf-8")

            report = evaluate(VIDEO, analysis, gsr, validation_report)

        self.assertEqual(report["evaluation"]["frames"], FRAME_COUNT)
        self.assertEqual(report["counts"]["groundTruthPlayerAndGoalkeeperPositions"], FRAME_COUNT)
        self.assertEqual(report["counts"]["allGroundTruthObjectAnnotations"], FRAME_COUNT + 1)
        self.assertEqual(report["counts"]["groundTruthRoles"]["referee"], 1)
        self.assertEqual(report["counts"]["validProjectedPersonPositions"], FRAME_COUNT)
        self.assertEqual(report["counts"]["matchedPositionsWithinThreshold"], FRAME_COUNT)
        self.assertEqual(report["precision"], 1.0)
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["matchedPositionErrorMetres"]["median"], 0.0)

    def test_full_sequence_mode_rejects_partial_video_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gsr = root / "match.gsr.json"
            analysis = root / "partial.ndjson"
            validation_report = root / "validation.json"
            write_gsr(gsr)
            write_analysis(analysis, FRAME_COUNT - 1)
            validation_report.write_text(json.dumps(validate(VIDEO, gsr)), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Full-sequence scoring requires all 20 video frames"):
                evaluate(VIDEO, analysis, gsr, validation_report)

    def test_assignment_prefers_maximum_valid_matches_and_leaves_outside_pairs_unmatched(self):
        ground_truth = [("a", 0.0, 0.0), ("b", 10.0, 0.0)]
        predictions = [("p1", 0.1, 0.0), ("p2", 10.1, 0.0), ("p3", 50.0, 0.0)]
        matches = match_frame(predictions, ground_truth, 1.0)
        self.assertEqual(len(matches), 2)
        self.assertEqual({(ground_index, prediction_index) for ground_index, prediction_index, _ in matches}, {(0, 0), (1, 1)})


if __name__ == "__main__":
    unittest.main(verbosity=2)
