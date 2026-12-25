"""Broadcast graphics: parsing, consistency rules (scripted OCR) and real OCR on rendered scoreboards."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from touchline.events.graphics import (BroadcastGraphicsReader, TextBox, parse_clock, parse_score, read_video,
                                       team_matches)

NAMES = {"team-a": "Barcelona", "team-b": "Real Madrid"}


class Parsing(unittest.TestCase):
    def test_clock_formats(self):
        self.assertEqual(parse_clock("12:34")["seconds"], 754)
        self.assertEqual(parse_clock("12.34")["seconds"], 754)
        self.assertEqual(parse_clock("1O:O5")["seconds"], 605)
        self.assertEqual(parse_clock("45+2")["display"], "45+2")
        self.assertEqual(parse_clock("45:00 +02:13")["display"], "47:13")
        self.assertEqual(parse_clock("46:10 +3")["display"], "46:10")  # added-time board beside the clock
        for text in ("BAR 2 - 1 RMA", "12:75", "2-1", "1080"):
            self.assertIsNone(parse_clock(text), text)

    def test_score_formats(self):
        self.assertEqual(parse_score("BAR 2 - 1 RMA"), ((2, 1), ("BAR", "RMA")))
        self.assertEqual(parse_score("45:12 BAR 0 0 RMA"), ((0, 0), ("BAR", "RMA")))
        self.assertEqual(parse_score("BAR2-1RMA"), ((2, 1), ("BAR", "RMA")))
        self.assertEqual(parse_score("2-1")[0], (2, 1))
        for text in ("12:34", "45+2", "12-10-2020", "BAR RMA", "BAR 21 RMA"):
            self.assertIsNone(parse_score(text), text)

    def test_team_labels(self):
        self.assertTrue(team_matches("BAR", "Barcelona"))
        self.assertTrue(team_matches("RMA", "Real Madrid"))
        self.assertTrue(team_matches("MUN", "Manchester United"))
        self.assertFalse(team_matches("MCI", "Manchester United"))
        self.assertFalse(team_matches("BAR", "Team A"))


def box(text, x, y, score=0.99):
    return TextBox(text, score, (x, y, x + 14 * len(text), y + 30))


class ScriptedOcr:
    """Returns prepared boxes: one (top, lower) pair per frame read."""

    def __init__(self, frames):
        self.queue = [part for top, lower in frames for part in (top, lower)]

    def __call__(self, image):
        return self.queue.pop(0)


def scripted_reader(frames, times=None, **kwargs):
    reader = BroadcastGraphicsReader(NAMES, ocr=ScriptedOcr(frames), **kwargs)
    image = np.zeros((720, 1280, 3), np.uint8)
    for t in times or range(len(frames)):
        reader.read(image, float(t))
    return reader


def board(clock, score="0 - 0", banner=None):
    top = [box(f"BAR {score} RMA", 40, 40)] if score else []
    if clock:
        top.append(box(clock, 420, 40))
    return top, [box(banner, 300, 100)] if banner else []


class Consistency(unittest.TestCase):
    def test_single_reads_are_not_accepted(self):
        reader = scripted_reader([board("10:00", "0 - 0", "VAR CHECK")])
        self.assertIsNone(reader.clock_at(0))
        self.assertEqual(reader.events(25), [])

    def test_clock_rejects_misreads_and_never_runs_backwards(self):
        values = ["10:00", "10:01", "70:02", "10:03", "10:04", "03:05", "03:06", "10:07"]
        reader = scripted_reader([board(v) for v in values])
        self.assertEqual([reader.clock_at(t) for t in (0, 2, 5, 7)], ["10:00", "10:02", "10:05", "10:07"])
        self.assertEqual(reader.clock_at(27), "10:27")
        self.assertIsNone(reader.clock_at(100))

    def test_wrong_first_lock_is_replaced(self):
        values = ["80:00", "80:01"] + [f"10:{s:02d}" for s in range(2, 12)]
        reader = scripted_reader([board(v) for v in values])
        self.assertEqual(reader.clock_at(11), "10:11")

    def test_second_half_restart_and_stopped_clock(self):
        frames = [board("46:58"), board("46:59"), board("45:00"), board("45:01")]
        reader = scripted_reader(frames, times=[0, 1, 900, 901])
        self.assertEqual(reader.clock_at(902), "45:02")
        stopped = scripted_reader([board("44:59"), board("45:00"), board("45:00"), board("45:00"), board("45:00")])
        self.assertEqual(stopped.clock_at(20), "45:00")

    def test_score_change_goal_and_team_mapping(self):
        scores = ["1 - 0"] * 3 + ["1 - 7"] + ["1 - 0"] + ["1 - 1"] * 4
        reader = scripted_reader([board(f"20:{i:02d}", s) for i, s in enumerate(scores)])
        events = {e["type"]: e for e in reader.events(25)}
        self.assertEqual(set(events), {"score_change", "goal"})
        self.assertEqual(events["goal"]["team"], "team-b")
        self.assertEqual(events["goal"]["frame"], 125)
        self.assertEqual(events["goal"]["t_match"], "20:05")
        self.assertEqual(events["score_change"]["evidence"]["to"], "1-1")
        self.assertEqual(events["goal"]["status"], "candidate")

    def test_score_decrease_is_not_a_goal(self):
        scores = ["1 - 0"] * 3 + ["0 - 0"] * 3
        events = scripted_reader([board(None, s) for s in scores]).events(25)
        self.assertEqual([e["type"] for e in events], ["score_change"])
        self.assertEqual(events[0]["evidence"]["direction"], "decrease")

    def test_banners_become_one_event_each(self):
        banners = ["VAR CHECK"] * 3 + [None] * 2 + ["SUBSTITUTION"] * 2 + [None] * 9 + \
                  ["YELLOW CARD 5 PUYOL BARCELONA"] * 3 + ["GOAL KICK"] * 2
        reader = scripted_reader([board(f"30:{i:02d}", banner=b) for i, b in enumerate(banners)])
        events = reader.events(25)
        self.assertEqual([e["type"] for e in events], ["var_check", "substitution", "card"])
        card = events[2]
        self.assertEqual((card["evidence"]["colour"], card["evidence"]["jerseyNumber"], card["team"]),
                         ("yellow", 5, "team-a"))

    def test_unavailable_engine_is_quiet(self):
        def broken(image):
            raise RuntimeError("no models")

        reader = BroadcastGraphicsReader(ocr=broken)
        self.assertIsNone(reader.read(np.zeros((720, 1280, 3), np.uint8), 0.0))
        self.assertEqual((reader.events(25), reader.clock_at(0), reader.failed_reads), ([], None, 1))
        unavailable = BroadcastGraphicsReader()
        unavailable.available, unavailable.reason = False, "OCR unavailable"
        self.assertIsNone(unavailable.read(np.zeros((720, 1280, 3), np.uint8), 0.0))
        present = unavailable.overlay_present(np.zeros((720, 1280, 3), np.uint8))
        self.assertIsNone(present.present)
        self.assertFalse(present)


def render(clock=None, score=None, banner=None, seed=0, codes=("BAR", "RMA")):
    """720p 'broadcast' frame: noisy moving pitch, scoreboard top-left, banner in the lower third."""
    rng = np.random.default_rng(seed)
    frame = np.full((720, 1280, 3), (45, 120, 50), np.uint8)
    for x in range(int(rng.integers(0, 80)), 1280, 160):
        cv2.rectangle(frame, (x, 0), (x + 80, 720), (40, 105, 45), -1)
    for _ in range(30):
        cv2.circle(frame, (int(rng.integers(0, 1280)), int(rng.integers(0, 720))), 7,
                   [int(v) for v in rng.integers(0, 255, 3)], -1)
    frame = cv2.add(frame, rng.integers(0, 12, frame.shape, np.uint8))
    font = cv2.FONT_HERSHEY_SIMPLEX
    if score:
        cv2.rectangle(frame, (40, 30), (360, 80), (35, 25, 25), -1)
        cv2.putText(frame, f"{codes[0]} {score[0]} - {score[1]} {codes[1]}", (52, 66), font, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
    if clock:
        cv2.rectangle(frame, (368, 30), (500, 80), (230, 230, 230), -1)
        cv2.putText(frame, clock, (380, 66), font, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    if banner:
        cv2.rectangle(frame, (260, 590), (1020, 660), (120, 40, 20), -1)
        cv2.putText(frame, banner, (290, 638), font, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


class RealOcr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        probe = BroadcastGraphicsReader()
        if not probe.ensure_engine():
            raise unittest.SkipTest(probe.reason)
        cls.engine = probe._ocr

    def reader(self):
        return BroadcastGraphicsReader(NAMES, ocr=self.engine)

    def test_measured_read_accuracy(self):
        banners = {"var": "VAR CHECK", "substitution": "SUBSTITUTION", "yellow_card": "YELLOW CARD",
                   "red_card": "RED CARD", "offside": "OFFSIDE"}
        print("\nOCR accuracy, rendered frames (OpenCV Hershey simplex scale 1.0-1.2 at 720p, solid boxes, 1 read each):")
        for name, count, size, quality in (("1280x720 clean", 30, None, None), ("480x270 JPEG q30", 10, (480, 270), 30)):
            rng = np.random.default_rng(11)
            clock_ok = score_ok = banner_ok = 0
            for i in range(count):
                minutes, seconds = int(rng.integers(0, 95)), int(rng.integers(0, 60))
                score = (int(rng.integers(0, 8)), int(rng.integers(0, 8)))
                kind = list(banners)[i % len(banners)]
                image = render(f"{minutes:02d}:{seconds:02d}", score, banners[kind], seed=i)
                if size:
                    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                    image = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1)
                record = self.reader().read(image, 0.0)
                clock_ok += bool(record["clock"]) and record["clock"]["seconds"] == minutes * 60 + seconds
                score_ok += record["score"] == score
                banner_ok += kind in record["banners"]
            print(f"  {name}: clock {clock_ok}/{count}, score {score_ok}/{count}, banner keyword {banner_ok}/{count}")
            with self.subTest(condition=name):
                self.assertGreaterEqual(min(clock_ok, score_ok, banner_ok), 0.9 * count)

    def test_sequence_clock_score_banners_and_overlay(self):
        reader = self.reader()
        for t in range(16):
            score = (1, 0) if t < 7 else (2, 0)
            banner = "VAR CHECK" if 2 <= t <= 4 else "RED CARD" if 11 <= t <= 13 else None
            reader.read(render(f"12:{t:02d}", score, banner, seed=t), float(t))
        self.assertEqual(reader.clock_at(5.0), "12:05")
        self.assertEqual(reader.clock_at(9.4), "12:09")
        events = reader.events(25)
        self.assertEqual([e["type"] for e in events], ["var_check", "score_change", "goal", "card"])
        self.assertEqual(events[2]["team"], "team-a")
        self.assertEqual(events[2]["t_video"], 7.0)
        self.assertEqual(events[3]["evidence"]["colour"], "red")
        for seed in (50, 51, 52):
            shown = reader.overlay_present(render("13:40", (2, 0), seed=seed))
            hidden = reader.overlay_present(render(seed=seed))
            self.assertTrue(shown.present, shown)
            self.assertIs(hidden.present, False, hidden)
            self.assertGreater(min(shown.confidence, hidden.confidence), 0.5)

    def test_read_video(self):
        import av

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="_tl_events_tmp_") as folder:
            path = Path(folder) / "clip.mp4"
            with av.open(str(path), "w") as container:
                stream = container.add_stream("mpeg4", rate=5)
                stream.width, stream.height, stream.pix_fmt = 1280, 720, "yuv420p"
                stream.bit_rate = 6_000_000
                for i in range(25):
                    image = render(f"33:{i // 5:02d}", (0, 0), seed=1)
                    container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
                container.mux(stream.encode())
            reader = read_video(path, fps_sample=1.0, reader=self.reader())
        self.assertEqual(reader.fps, 5.0)
        self.assertEqual(reader.clock_at(3.0), "33:03")
        self.assertEqual(reader.events(), [])

    def test_read_video_bad_file_is_quiet(self):
        reader = read_video(Path(__file__).parent / "does-not-exist.mp4", reader=self.reader())
        self.assertIn("could not read video", reader.reason)
        self.assertEqual(reader.events(25), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
