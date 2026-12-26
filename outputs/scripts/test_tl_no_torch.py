"""The runtime must work where Windows blocks PyTorch: nothing in the analysis path may import it."""
import hashlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent

PROBE = """
import importlib, sys


class Blocked:  # behaves like a DLL blocked by Windows: importing fails
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "ultralytics"):
            raise ImportError(f"{name} is blocked")


sys.meta_path.insert(0, Blocked())
sys.path.insert(0, sys.argv[1])
for name in ("analyze_live", "ball_finder", "touchline.report", "touchline.longmatch", "touchline.export",
             "touchline.events.graphics", "touchline.events.whistle", "touchline.events.spotting"):
    importlib.import_module(name)
"""


class NoTorchTests(unittest.TestCase):
    def test_missing_openvino_models_fall_back_to_the_pinned_onnx(self):
        try:
            import analyze_live
        except ImportError:
            self.skipTest("runtime libraries are not installed")
        payload = b"onnx model bytes"
        with tempfile.TemporaryDirectory() as folder:
            pinned = {"yolo26n.pt": ("https://example.invalid/model.onnx", hashlib.sha256(payload).hexdigest())}
            with mock.patch.object(analyze_live, "CACHE", Path(folder)), mock.patch.object(analyze_live, "PINNED_ONNX", pinned), \
                    mock.patch.dict(sys.modules, {"ultralytics": None}), \
                    mock.patch.object(analyze_live.urllib.request, "urlopen", return_value=io.BytesIO(payload)):
                path = analyze_live.resolve_model("yolo26n.pt")
                self.assertEqual((path.name, path.read_bytes()), ("yolo26n.onnx", payload))
            path.unlink()
            with mock.patch.object(analyze_live, "CACHE", Path(folder)), mock.patch.object(analyze_live, "PINNED_ONNX", pinned), \
                    mock.patch.object(analyze_live.urllib.request, "urlopen", return_value=io.BytesIO(b"tampered")):
                with self.assertRaisesRegex(RuntimeError, "hash"):
                    analyze_live.download_onnx("yolo26n.pt")
                self.assertFalse(path.exists())

    def test_detr_outputs_become_boxes_for_people_and_balls(self):
        try:
            import numpy as np
            from analyze_live import detr_rows
        except ImportError:
            self.skipTest("runtime libraries are not installed")
        logits = np.full((2, 80), -10.0, np.float32)
        logits[0, 0], logits[1, 32] = 3.0, 1.0
        rows = detr_rows(logits, np.array([[0.5, 0.5, 0.1, 0.2], [0.25, 0.25, 0.02, 0.02]]), 640, 640)[0]
        self.assertEqual([int(c) for c in rows[:, 5]], [0, 32])
        np.testing.assert_allclose(rows[0, :4], [288, 256, 352, 384], atol=1e-3)
        self.assertGreater(rows[0, 4], 0.9)

    def test_runtime_modules_import_with_torch_blocked(self):
        try:
            import cv2, lap, openvino  # noqa: F401
        except ImportError:
            self.skipTest("runtime libraries are not installed")
        result = subprocess.run([sys.executable, "-c", PROBE, str(SCRIPTS)], capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
