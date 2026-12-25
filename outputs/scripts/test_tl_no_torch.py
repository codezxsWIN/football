"""The runtime must work where Windows blocks PyTorch: nothing in the analysis path may import it."""
import subprocess
import sys
import unittest
from pathlib import Path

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
    def test_runtime_modules_import_with_torch_blocked(self):
        try:
            import cv2, lap, openvino  # noqa: F401
        except ImportError:
            self.skipTest("runtime libraries are not installed")
        result = subprocess.run([sys.executable, "-c", PROBE, str(SCRIPTS)], capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
