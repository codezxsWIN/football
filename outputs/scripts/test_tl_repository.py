"""No video, raw datasets or Alfheim data may be committed."""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VIDEO = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")


class RepositoryTests(unittest.TestCase):
    def test_no_video_or_raw_data_is_tracked(self):
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True)
        if listed.returncode:
            self.skipTest("not a git checkout")
        bad = [f for f in listed.stdout.split("\0") if f and (
            f.lower().endswith(VIDEO) or f.startswith("outputs/data/raw/")
            or ("alfheim" in f.lower() and not f.endswith((".py", ".md", ".js"))))]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
