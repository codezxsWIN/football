"""Long matches: resume after a crash, continuous timeline and track ids across chunk boundaries."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import cv2
    import numpy as np

    from touchline import longmatch
except ImportError as error:
    raise unittest.SkipTest(f"needs OpenCV: {error}") from error

FPS = 10


def fake_analyzer(fail_at: int | None = None):
    """Stands in for the analyzer: two players moving right; ids restart in every chunk like the real one."""

    def analyze(chunk, directory, extra, colours, log):
        if fail_at is not None and chunk["index"] == fail_at:
            raise RuntimeError("power cut")
        directory.mkdir(parents=True, exist_ok=True)
        metadata = {"source": {"fps": FPS}, "tracks": {"P0001": {"teamCluster": "team-a"}}, "teamColours": {"centres": [[1, 2, 3], [4, 5, 6]], "limit": 20}}
        lines = [json.dumps({"recordType": "metadata", "analysis": metadata})]
        for i in range(chunk["frames"]):
            source = chunk["start"] + i
            observations = [{"class": "person", "id": f"P000{n + 1}", "boxXYXY": [100 * n + source, 50, 100 * n + source + 20, 100]} for n in range(2)]
            lines.append(json.dumps({"frameIndex": i, "sourceFrameIndex": source, "timeSeconds": source / FPS, "cameraShotId": "shot-1",
                                     "observations": observations, "events": [{"type": "pass", "frame": i, "players": ["P0001", "P0002"]}] if source % 25 == 3 else []}))
        (directory / "analysis.ndjson").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return analyze


def write_video(path: Path, frames: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (64, 48))
    for _ in range(frames):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()


class LongMatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = self.root / "half.avi"
        write_video(self.video, 100)

    def tearDown(self):
        self.temp.cleanup()

    def read(self, output):
        lines = (output / "analysis.ndjson").read_text(encoding="utf-8").splitlines()
        return json.loads(lines[0])["analysis"], [json.loads(line) for line in lines[1:]]

    def test_resumes_after_a_crash_without_redoing_finished_chunks(self):
        output = self.root / "run"
        with self.assertRaises(RuntimeError):
            longmatch.run([self.video], output, chunk_seconds=3, analyze=fake_analyzer(fail_at=2), progress=lambda _: None)
        state = json.loads((output / "state.json").read_text())
        self.assertEqual(state["done"], [0, 1])
        ran = []
        ok = fake_analyzer()

        def recording(chunk, *args):
            ran.append(chunk["index"])
            ok(chunk, *args)

        result = longmatch.run([self.video], output, chunk_seconds=3, analyze=recording, progress=lambda _: None)
        self.assertEqual(ran, [2, 3])
        self.assertEqual(result["frames"], 100)

    def test_merged_timeline_is_continuous_and_tracks_carry_over(self):
        output = self.root / "run"
        longmatch.run([self.video, self.video], output, chunk_seconds=3, analyze=fake_analyzer(), progress=lambda _: None)
        metadata, records = self.read(output)
        self.assertEqual([r["frameIndex"] for r in records], list(range(200)))
        self.assertTrue(all(b["timeSeconds"] > a["timeSeconds"] for a, b in zip(records, records[1:])))
        first_half = [r for r in records if r["period"] == 1]
        self.assertEqual({tuple(o["id"] for o in r["observations"]) for r in first_half}, {("P00001", "P00002")})
        self.assertEqual({o["id"] for r in records if r["period"] == 2 for o in r["observations"]}, {"P00003", "P00004"})
        self.assertEqual({r["cameraShotId"] for r in first_half}, {"shot-1"})
        events = [e for r in records for e in r["events"]]
        self.assertEqual([e["frame"] % 25 for e in events], [3] * len(events))
        self.assertEqual(events[0]["players"], ["P00001", "P00002"])

    def test_later_chunks_warm_up_on_the_previous_one(self):
        chunks = longmatch.plan([self.video], chunk_seconds=3)
        self.assertEqual([(c["start"], c["warmup"], c["keep"]) for c in chunks], [(0, 0, 30), (0, 30, 30), (30, 30, 30), (60, 30, 10)])
        long_chunks = longmatch.plan([self.video], chunk_seconds=6)
        self.assertEqual([(c["start"], c["warmup"], c["keep"]) for c in long_chunks], [(0, 0, 60), (20, 40, 40)])


if __name__ == "__main__":
    unittest.main()
