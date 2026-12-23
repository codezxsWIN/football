import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import analyze_video
from analyze_video import declared_shot_boundary, load_calibration, load_shot_calibrations, load_yolo_model, model_artifact_identity, project_point, project_spherical, resolved_inference_device, tcap_project, validate_openvino_image_size


ROOT = Path(__file__).resolve().parents[1]


class AnalysisGeometryTests(unittest.TestCase):
    def test_loads_hashable_local_openvino_ir_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory) / "yolo26s_openvino_model"
            model_dir.mkdir()
            (model_dir / "yolo26s.xml").write_text("graph", encoding="utf-8")
            (model_dir / "yolo26s.bin").write_bytes(b"weights")
            (model_dir / "metadata.yaml").write_text("task: detect\n", encoding="utf-8")
            with patch.object(analyze_video.importlib.metadata, "version", return_value="2026.5.1"), patch.object(analyze_video, "YOLO", return_value="loaded-model") as constructor:
                model, artifact_path = load_yolo_model(str(model_dir))
            digest, total_bytes = model_artifact_identity(artifact_path)

        self.assertEqual(model, "loaded-model")
        constructor.assert_called_once_with(str(artifact_path.resolve()))
        self.assertEqual(len(digest), 64)
        self.assertGreater(total_bytes, 7)

    def test_rejects_directory_without_openvino_graph_and_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "OpenVINO IR"):
                load_yolo_model(directory)

    def test_openvino_metadata_binds_fixed_input_size(self):
        validate_openvino_image_size({"imgsz": [1280, 1280]}, 1280)
        with self.assertRaisesRegex(ValueError, "pass --image-size 1280"):
            validate_openvino_image_size({"imgsz": [1280, 1280]}, 1600)

    def test_resolved_openvino_device_uses_compiled_execution_devices(self):
        compiled = SimpleNamespace(get_property=lambda name: ["GPU.0"] if name == "EXECUTION_DEVICES" else None)
        model = SimpleNamespace(predictor=SimpleNamespace(model=SimpleNamespace(ov_compiled_model=compiled), device="cpu"))
        self.assertEqual(resolved_inference_device(model), "GPU.0")

    def test_projected_point_from_real_panorama_reference(self):
        sample_path = ROOT / "data" / "video-demo" / "reference-sample.json"
        sample = json.loads(sample_path.read_text(encoding="utf-8"))
        box = sample["frames"]["0"][0]["box"]
        calibration_matrix, calibration = load_calibration(sample_path)
        self.assertIsNone(calibration_matrix)
        self.assertEqual(calibration["cameraModel"], "fixed-spherical-panorama")
        self.assertEqual(calibration["pitchOrigin"], "bottom-left")
        point = project_spherical(calibration["cameraParameters"], box[0] + box[2] / 2, box[1] + box[3])
        self.assertAlmostEqual(point[0], 23.31947, places=3)
        self.assertAlmostEqual(point[1], 30.08948, places=3)
        result = tcap_project(lambda u, v: project_spherical(calibration["cameraParameters"], u, v), [box[0] + box[2] / 2, box[1] + box[3]], (4096, 1080))
        self.assertEqual(result["status"], "projected")
        self.assertIn("jacobianMetresPerPixel", result)

    def test_planar_known_points_axis_scale_and_boundary_gate(self):
        image = np.asarray([[0, 0], [100, 0], [100, 80], [0, 80]], dtype=np.float32)
        field = np.asarray([[0, 0], [105, 0], [105, 68], [0, 68]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(image, field)
        centre = project_point(matrix, 50, 40)
        self.assertAlmostEqual(centre[0], 52.5, places=6)
        self.assertAlmostEqual(centre[1], 34.0, places=6)
        result = tcap_project(lambda u, v: project_point(matrix, u, v), [50, 40], (101, 81))
        self.assertEqual(result["status"], "projected")
        wrong_scale = np.asarray([[1.1, 0, 0], [0, 0.85, 0], [0, 0, 1]], dtype=np.float64)
        outside = tcap_project(lambda u, v: project_point(wrong_scale, u, v), [100, 40], (101, 81))
        self.assertEqual(outside["status"], "outside-pitch")
        self.assertIsNone(outside["pitchPointMetres"])

    def test_invalid_calibration_and_out_of_frame_points_are_rejected(self):
        self.assertEqual(tcap_project(None, [20, 20], (100, 100))["status"], "missing-calibration")
        identity = np.eye(3)
        result = tcap_project(lambda u, v: project_point(identity, u, v), [-1, 20], (100, 100))
        self.assertEqual(result["status"], "invalid-input")

    def test_source_bound_shot_schedule_loads_distinct_mappings(self):
        source_hash = "a" * 64
        image = [[0, 0], [100, 0], [100, 80], [0, 80]]
        normal = [[0, 0], [105, 0], [105, 68], [0, 68]]
        reversed_x = [[105, 0], [0, 0], [0, 68], [105, 68]]
        document = {
            "schema": "touchline-shot-calibrations-1.0",
            "sourceVideoSha256": source_hash,
            "sourceFrameCount": 10,
            "sourceFps": 25.0,
            "frameSize": [101, 81],
            "shots": [
                {"id": "wide-a", "startFrame": 0, "endFrame": 4, "imagePoints": image, "pitchPointsMetres": normal},
                {"id": "wide-b", "startFrame": 5, "endFrame": 9, "imagePoints": image, "pitchPointsMetres": reversed_x},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shots.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            shots, schedule = load_shot_calibrations(path, source_hash, 10, 25.0, (101, 81))
        self.assertEqual(schedule["cameraModel"], "shot-indexed-manual-planar-homography")
        self.assertEqual(schedule["pitchOrigin"], "top-left")
        self.assertEqual(shots[0]["calibration"]["pitchOrigin"], "top-left")
        self.assertEqual(schedule["shotCount"], 2)
        self.assertEqual([shot["id"] for shot in shots], ["wide-a", "wide-b"])
        left_to_right = project_point(shots[0]["matrix"], 25, 40)
        right_to_left = project_point(shots[1]["matrix"], 25, 40)
        self.assertGreater(left_to_right[0], 0)
        self.assertGreater(right_to_left[0], left_to_right[0])
        self.assertNotEqual(shots[0]["calibration"]["version"], shots[1]["calibration"]["version"])

    def test_shot_schedule_rejects_gaps_mismatched_sources_and_invalid_landmarks(self):
        source_hash = "b" * 64
        image = [[0, 0], [100, 0], [100, 80], [0, 80]]
        field = [[0, 0], [105, 0], [105, 68], [0, 68]]
        base = {
            "schema": "touchline-shot-calibrations-1.0",
            "sourceVideoSha256": source_hash,
            "sourceFrameCount": 10,
            "sourceFps": 25.0,
            "frameSize": [101, 81],
            "shots": [{"id": "one", "startFrame": 0, "endFrame": 9, "imagePoints": image, "pitchPointsMetres": field}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shots.json"

            def write_and_load(document, expected_hash=source_hash, fps=25.0):
                path.write_text(json.dumps(document), encoding="utf-8")
                return load_shot_calibrations(path, expected_hash, 10, fps, (101, 81))

            gap = {**base, "shots": [
                {"id": "one", "startFrame": 0, "endFrame": 3, "imagePoints": image, "pitchPointsMetres": field},
                {"id": "two", "startFrame": 5, "endFrame": 9, "imagePoints": image, "pitchPointsMetres": field},
            ]}
            with self.assertRaisesRegex(ValueError, "cannot overlap or leave gaps"):
                write_and_load(gap)
            with self.assertRaisesRegex(ValueError, "exact source video SHA-256"):
                write_and_load(base, "c" * 64)
            with self.assertRaisesRegex(ValueError, "frame rate"):
                write_and_load(base, fps=30.0)
            outside = {**base, "shots": [{**base["shots"][0], "imagePoints": [[-1, 0], *image[1:]]}]}
            with self.assertRaisesRegex(ValueError, "outside the 101 × 81"):
                write_and_load(outside)
            bad_pitch = {**base, "shots": [{**base["shots"][0], "pitchPointsMetres": [[-1, 0], *field[1:]]}]}
            with self.assertRaisesRegex(ValueError, "within the 105 × 68"):
                write_and_load(bad_pitch)

    def test_tracker_reset_only_occurs_at_a_new_declared_shot_start(self):
        starts = {0: 0, 150: 1, 320: 2}
        self.assertIsNone(declared_shot_boundary(starts, 0, 0))
        self.assertIsNone(declared_shot_boundary(starts, 149, 0))
        self.assertEqual(declared_shot_boundary(starts, 150, 0), 1)
        self.assertIsNone(declared_shot_boundary(starts, 151, 1))
        self.assertEqual(declared_shot_boundary(starts, 320, 1), 2)

    def test_real_analysis_loop_switches_projection_and_resets_ids_at_scheduled_cut(self):
        class FakeValues:
            def __init__(self, value):
                self.value = np.asarray(value)

            def cpu(self):
                return self

            def numpy(self):
                return self.value

            def int(self):
                self.value = self.value.astype(int)
                return self

            def tolist(self):
                return self.value.tolist()

        class FakeBoxes:
            def __init__(self):
                self.xyxy = FakeValues([[10, 10, 20, 30]])
                self.cls = FakeValues([0])
                self.conf = FakeValues([0.9])
                self.id = FakeValues([1])

            def __len__(self):
                return 1

        class FakeModel:
            names = {0: "person"}

            def __init__(self):
                self.persist_values = []

            def track(self, _frame, **kwargs):
                self.persist_values.append(kwargs["persist"])
                return [SimpleNamespace(boxes=FakeBoxes())]

        class FakeCapture:
            def __init__(self, frames, fps):
                self.frames = frames
                self.fps = fps
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return {
                    cv2.CAP_PROP_FPS: self.fps,
                    cv2.CAP_PROP_FRAME_WIDTH: self.frames[0].shape[1],
                    cv2.CAP_PROP_FRAME_HEIGHT: self.frames[0].shape[0],
                    cv2.CAP_PROP_FRAME_COUNT: len(self.frames),
                }.get(prop, 0)

            def read(self):
                if self.index >= len(self.frames):
                    return False, None
                frame = self.frames[self.index]
                self.index += 1
                return True, frame.copy()

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "two-shots.mp4"
            video.write_bytes(b"rights-cleared-test-fixture")
            weights = root / "fake-weights.pt"
            weights.write_bytes(b"test-only-weights")
            calibration = root / "shots.json"
            image_points = [[0, 0], [63, 0], [63, 63], [0, 63]]
            first_pitch = [[0, 0], [105, 0], [105, 68], [0, 68]]
            second_pitch = [[105, 0], [0, 0], [0, 68], [105, 68]]
            calibration.write_text(json.dumps({
                "schema": "touchline-shot-calibrations-1.0",
                "sourceVideoSha256": analyze_video.sha256_file(video),
                "sourceFrameCount": 10,
                "sourceFps": 25.0,
                "frameSize": [64, 64],
                "shots": [
                    {"id": "shot-a", "startFrame": 0, "endFrame": 4, "imagePoints": image_points, "pitchPointsMetres": first_pitch},
                    {"id": "shot-b", "startFrame": 5, "endFrame": 9, "imagePoints": image_points, "pitchPointsMetres": second_pitch},
                ],
            }), encoding="utf-8")
            frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(5)] + [np.full((64, 64, 3), 255, dtype=np.uint8) for _ in range(5)]
            fake_model = FakeModel()
            args = Namespace(video=str(video), output=str(root / "out"), calibration=None, shot_calibrations=str(calibration), model="fake-model.pt", tracker="bytetrack.yaml", device=None, confidence=0.25, image_size=320, max_frames=0, format="auto", json_frame_limit=3000)
            with patch.object(analyze_video.cv2, "VideoCapture", return_value=FakeCapture(frames, 25.0)), \
                    patch.object(analyze_video, "load_yolo_model", return_value=(fake_model, weights)), \
                    patch.object(analyze_video, "write_annotated_video", return_value=None):
                result = analyze_video.run(args)

            args.output = str(root / "ndjson-out")
            args.format = "ndjson"
            fake_model = FakeModel()
            with patch.object(analyze_video.cv2, "VideoCapture", return_value=FakeCapture(frames, 25.0)), \
                    patch.object(analyze_video, "load_yolo_model", return_value=(fake_model, weights)), \
                    patch.object(analyze_video, "write_annotated_video", return_value=None):
                ndjson_result = analyze_video.run(args)
            ndjson_lines = (root / "ndjson-out" / "analysis.ndjson").read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(result["frames"]), 10)
        self.assertEqual(fake_model.persist_values, [True, True, True, True, True, False, True, True, True, True])
        first_observation = result["frames"][0]["observations"][0]
        second_observation = result["frames"][5]["observations"][0]
        self.assertEqual(first_observation["id"], "shot-a-P0001")
        self.assertEqual(second_observation["id"], "shot-b-P0001")
        self.assertEqual(result["frames"][0]["cameraShotId"], "shot-a")
        self.assertTrue(result["frames"][5]["shotBoundary"])
        self.assertTrue(result["frames"][5]["cutDetectedAtBoundary"])
        self.assertEqual(first_observation["projection"]["cameraModel"], "manual-planar-homography")
        self.assertNotEqual(first_observation["projection"]["pitchPointMetres"]["x"], second_observation["projection"]["pitchPointMetres"]["x"])
        self.assertEqual(first_observation["projection"]["calibrationVersion"], result["calibration"]["shots"][0]["version"])
        self.assertEqual(second_observation["projection"]["calibrationVersion"], result["calibration"]["shots"][1]["version"])
        self.assertNotIn("frames", ndjson_result)
        header = json.loads(ndjson_lines[0])
        streamed_frame = json.loads(ndjson_lines[6])
        self.assertEqual(header["recordType"], "metadata")
        self.assertEqual(header["analysis"]["frameStorage"], "ndjson")
        self.assertEqual(header["analysis"]["frameCountProcessed"], 10)
        self.assertEqual(len(ndjson_lines), 11)
        self.assertEqual(streamed_frame["frameIndex"], 5)
        self.assertEqual(streamed_frame["cameraShotId"], "shot-b")

    def test_resumable_chunked_output_writes_chunks_and_progress_manifest(self):
        class FakeValues:
            def __init__(self, value):
                self.value = np.asarray(value)
            def cpu(self): return self
            def numpy(self): return self.value
            def int(self):
                self.value = self.value.astype(int)
                return self
            def tolist(self): return self.value.tolist()

        class FakeBoxes:
            def __init__(self):
                self.xyxy = FakeValues([[10, 10, 20, 30]])
                self.cls = FakeValues([0])
                self.conf = FakeValues([0.9])
                self.id = FakeValues([1])
            def __len__(self): return 1

        class FakeModel:
            names = {0: "person"}
            def track(self, _frame, **_kwargs):
                return [SimpleNamespace(boxes=FakeBoxes())]

        class FakeCapture:
            def __init__(self, frames, fps):
                self.frames = frames
                self.fps = fps
                self.index = 0
            def isOpened(self): return True
            def set(self, prop, val):
                if prop == cv2.CAP_PROP_POS_FRAMES:
                    self.index = int(val)
            def get(self, prop):
                return {
                    cv2.CAP_PROP_FPS: self.fps,
                    cv2.CAP_PROP_FRAME_WIDTH: self.frames[0].shape[1],
                    cv2.CAP_PROP_FRAME_HEIGHT: self.frames[0].shape[0],
                    cv2.CAP_PROP_FRAME_COUNT: len(self.frames),
                }.get(prop, 0)
            def read(self):
                if self.index >= len(self.frames):
                    return False, None
                f = self.frames[self.index]
                self.index += 1
                return True, f.copy()
            def release(self): pass

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip.mp4"
            video.write_bytes(b"chunk-test-video")
            weights = root / "w.pt"
            weights.write_bytes(b"weights")
            cal = root / "cal.json"
            cal.write_text(json.dumps({
                "imagePoints": [[0, 0], [63, 0], [63, 63], [0, 63]],
                "pitchPointsMetres": [[0, 0], [105, 0], [105, 68], [0, 68]],
            }), encoding="utf-8")
            frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(10)]
            out_dir = root / "chunked-out"
            args = Namespace(
                video=str(video), output=str(out_dir), calibration=str(cal), shot_calibrations=None,
                model="w.pt", tracker="bytetrack.yaml", device=None, confidence=0.25, image_size=320,
                max_frames=6, chunk_frames=3, resume=False, format="ndjson", json_frame_limit=3000,
                no_annotated_video=True,
            )
            with patch.object(analyze_video.cv2, "VideoCapture", return_value=FakeCapture(frames, 25.0)), \
                    patch.object(analyze_video, "load_yolo_model", return_value=(FakeModel(), weights)):
                first = analyze_video.run(args)
            self.assertEqual(first["frameCountProcessed"], 6)
            progress = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))
            self.assertEqual(len(progress["chunksCompleted"]), 2)
            self.assertIsNotNone(progress["secondsPerFrame"])

            # Resume from frame 6 to complete all 10 frames without re-processing chunks 0..5
            args.max_frames = 10
            args.resume = True
            with patch.object(analyze_video.cv2, "VideoCapture", return_value=FakeCapture(frames, 25.0)), \
                    patch.object(analyze_video, "load_yolo_model", return_value=(FakeModel(), weights)):
                resumed = analyze_video.run(args)
            self.assertEqual(resumed["frameCountProcessed"], 10)
            manifest = json.loads((out_dir / "run-manifest.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(manifest["timing"]["secondsPerFrame"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
