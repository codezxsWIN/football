import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import cv2
    import numpy as np
    import lap  # noqa: F401
    import pyarrow  # noqa: F401
    import reportlab  # noqa: F401

    from touchline import report
    from touchline.review import ReviewStore
except ImportError:
    report = None


def records(frames=250, calibrated=True):
    """Two four-a-side teams jogging, a ball carried then passed, at 25 fps."""
    result = []
    for i in range(frames):
        observations = []
        for k in range(8):
            team = "team-a" if k < 4 else "team-b"
            x, y = 20 + (k % 4) * 8 + i * 0.08 + (30 if k >= 4 else 0), 10 + (k % 4) * 15
            projection = {"status": "projected", "pitchPointMetres": {"x": x, "y": y}, "sigmaMetres": 0.3} if calibrated else {"status": "missing-calibration", "pitchPointMetres": None}
            observations.append({"id": f"P{k:04d}", "class": "person", "boxXYXY": [x * 10, y * 10 - 60, x * 10 + 25, y * 10], "confidence": 0.9, "teamCluster": team, "projection": projection})
        holder = 0 if i < 100 else 1
        bx, by = 20 + holder * 8 + i * 0.08 + 0.8, 10 + holder * 15
        if 100 <= i < 110:
            by = 10 + (i - 100) * 1.5
        observations.append({"id": "B0001", "class": "ball", "boxXYXY": [bx * 10, by * 10 - 8, bx * 10 + 8, by * 10], "confidence": 0.5, "trackState": "observed",
                             "projection": {"status": "projected", "pitchPointMetres": {"x": bx, "y": by}, "sigmaMetres": 0.5} if calibrated else {"status": "missing-calibration", "pitchPointMetres": None}})
        result.append({"frameIndex": i, "sourceFrameIndex": i, "timeSeconds": i / 25, "period": 1, "cameraShotId": "shot-1", "shotType": "wide", "observations": observations, "events": []})
    return result


@unittest.skipIf(report is None, "report dependencies are not installed")
class ReportTests(unittest.TestCase):
    def build(self, calibrated):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        metadata = {"source": {"fps": 25, "width": 1920, "height": 1080}, "kits": {"team-a": "Reds", "team-b": "Whites"}}
        with (folder / "analysis.ndjson").open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"recordType": "metadata", "analysis": metadata}) + "\n")
            for record in records(calibrated=calibrated):
                handle.write(json.dumps(record) + "\n")
        with contextlib.redirect_stdout(io.StringIO()):
            result = report.finalize(folder / "analysis.ndjson", graphics=False)
        return folder, result

    def test_a_calibrated_run_gives_pace_tactics_candidates_and_exports(self):
        folder, result = self.build(calibrated=True)
        self.assertTrue(result["match"]["calibrated"])
        self.assertEqual(len(result["pace"]["players"]), 8)
        self.assertAlmostEqual(result["pace"]["players"][0]["overall"]["topSpeedKmh"], 7.2, delta=1.0)  # 0.08 m a frame
        self.assertTrue(result["events"] and all(e["status"] == "candidate" and 0 < e["confidence"] < 1 for e in result["events"]))
        self.assertIn("pass", {e["type"] for e in result["events"]})
        self.assertEqual(len({e["id"] for e in result["events"]}), len(result["events"]))
        self.assertIn("match_report.pdf", result["exports"]["files"])
        self.assertTrue(all("\\" not in f and "/" not in f for f in result["exports"]["files"]))

        event = result["events"][0]
        ReviewStore(folder / "reviews.jsonl").decide(event["id"], "dismiss", None, "me", None)
        report.export_reviewed(folder)
        self.assertIn('"dismissed"', (folder / "exports" / "events.csv").read_text(encoding="utf-8"))

    def test_footage_without_a_scoreboard_is_probed_not_read(self):
        from touchline.events import graphics

        calls = []

        class NoBoard:
            def __init__(self, names):
                pass

            def ensure_engine(self):
                return True

            def overlay_present(self, frame):
                calls.append("probe")
                return graphics.OverlayPresence(False, 0.7)

            def read(self, frame, t):
                calls.append("read")

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        video = Path(tmp.name) / "clip.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 180))
        for _ in range(100):
            writer.write(np.zeros((180, 320, 3), np.uint8))
        writer.release()
        with patch.object(graphics, "BroadcastGraphicsReader", NoBoard):
            overlay, events, reader, note = report._read_graphics(video, records(100), 25.0, {}, 2.0)
        self.assertEqual((events, reader, set(overlay)), ([], None, {None}))
        self.assertIn("No scoreboard", note)
        self.assertEqual(calls, ["probe"] * len(calls))
        self.assertLessEqual(len(calls), report.GRAPHICS_PROBES)

    def test_without_calibration_metres_are_withheld_and_said_so(self):
        _, result = self.build(calibrated=False)
        self.assertFalse(result["pace"]["available"])
        self.assertTrue(any("No pitch calibration" in note for note in result["uncertainty"]))
        self.assertTrue(any("no fouls are suggested" in note for note in result["uncertainty"]))


if __name__ == "__main__":
    unittest.main()
