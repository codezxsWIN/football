import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import pandas as pd
    import pyarrow.parquet as pq
    from kloppy import metrica

    from touchline.export import export_all, export_pdf, export_tracking
except ImportError as error:
    raise unittest.SkipTest(f"export test dependencies are not installed: {error}")

from touchline.schema import Ball, Frame, Match, Player, make_event


def make_match(count=40, fps=25.0, calibrated=True):
    frames = []
    for i in range(count):
        t = i / fps
        players = []
        for team, base in (("team-a", 20.0), ("team-b", 70.0)):
            for n in range(3):
                xy = (base + n * 3 + t, 10.0 + n * 20 + t / 2) if calibrated else None
                if team == "team-a" and n == 2 and 5 <= i < 10:
                    xy = None
                players.append(Player(f"{team}-{n}", team=team, role="goalkeeper" if n == 0 else "player",
                                      xy=xy, sigma=0.5 if xy else None, confidence=0.9,
                                      observed=not (n == 1 and i == 3)))
        players.append(Player("ref", role="referee", xy=(50.0, 30.0) if calibrated else None))
        ball = Ball(xy=(52.5 + t, 34.0 - t) if calibrated else None, confidence=0.7) if i != 7 else None
        frames.append(Frame(i, t, players, ball, period=1 if i < count // 2 else 2, shot="wide", live=True))
    return Match(fps, frames, calibrated, {"team-a": "Reds & Co", "team-b": "Blues"},
                 {"source": {"filename": "clip.mp4", "fps": fps}})


def make_report(match):
    stats = {"minutes": 1.5, "distanceM": 180.5, "distanceSigmaM": 9.0, "topSpeedKmh": 27.3, "meanSpeedKmh": 7.0,
             "sprints": 2, "coverage": 0.8, "confidence": 0.6, "speedBandsSeconds": {"walk": 12.0},
             "zoneDistanceM": {"defensive": 100.0, "middle": 80.5, "attacking": 0.0}}
    per_team = {"team-a": {"value": 9.5, "confidence": 0.4}, "team-b": {"value": None, "confidence": 0.0}}
    events = [make_event("pass", 2, 0.08, team="team-a", player_id="team-a-1", confidence=0.62, sources=["ball"],
                         evidence={"gap": float("nan")}),
              make_event("shot", 20, 0.8, team="team-b", confidence=0.4)]
    return {
        "schema": "touchline-report-1.0",
        "match": {"fps": match.fps, "durationSeconds": match.duration, "calibrated": match.calibrated,
                  "teams": match.team_names, "source": match.meta["source"]},
        "pace": {"available": True, "players": [{"id": "team-a-1", "team": "team-a", "role": "player",
                                                 "overall": stats, "fatigue": {"confidence": 0.2}}],
                 "teams": {"team-a": stats}, "notes": []},
        "tactics": {"available": True, "possession": {"value": {"team-a": 0.55, "team-b": 0.45}, "confidence": 0.5},
                    "passes": [{"team": "team-a", "confidence": 0.6}], "turnovers": [], "ppda": per_team,
                    "formation": {"team-a": {"value": "4-3-3", "confidence": 0.3}}, "notes": ["Ball often hidden."]},
        "events": events,
        "uncertainty": ["Camera calibration covers part of the clip."],
    }


class ExportTests(unittest.TestCase):
    def setUp(self):
        # Inside the project rather than the system temp directory; removed afterwards.
        folder = tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="_tl_export_")
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def load_kloppy(self):
        dataset = metrica.load_tracking_csv(home_data=str(self.out / "kloppy_metrica_home.csv"),
                                            away_data=str(self.out / "kloppy_metrica_away.csv"))
        info = json.loads((self.out / "kloppy_metrica_info.json").read_text(encoding="utf-8"))
        return dataset, {p["kloppyId"]: p["playerId"] for p in info["players"]}

    def assert_kloppy_matches(self, record, ids, frame):
        loaded = {ids[player.player_id]: data.coordinates for player, data in record.players_data.items()}
        expected = {p.id: p.xy for p in frame.players if p.team != "unknown" and p.xy is not None}
        self.assertEqual(set(loaded), set(expected))
        for player_id, point in loaded.items():
            self.assertAlmostEqual(point.x * 105, expected[player_id][0], delta=0.01)
            self.assertAlmostEqual(point.y * 68, expected[player_id][1], delta=0.01)
        if frame.ball is None:
            self.assertIsNone(record.ball_coordinates)
        else:
            self.assertAlmostEqual(record.ball_coordinates.x * 105, frame.ball.xy[0], delta=0.01)
            self.assertAlmostEqual(record.ball_coordinates.y * 68, frame.ball.xy[1], delta=0.01)

    def test_tables_json_and_players(self):
        match = make_match()
        result = export_all(match, make_report(match), self.out)
        self.assertEqual(result["skipped"], {})
        self.assertTrue(all(Path(f).stat().st_size > 0 for f in result["files"]))
        report = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertIsNone(report["events"][0]["evidence"]["gap"])

        expected_rows = sum(len(f.players) + (f.ball is not None) for f in match.frames)
        table = pq.read_table(self.out / "tracking.parquet").to_pandas()
        text = pd.read_csv(self.out / "tracking.csv")
        self.assertEqual((len(table), len(text)), (expected_rows, expected_rows))
        for data in (table, text):
            row = data[(data.frame == 3) & (data.id == "team-a-1")].iloc[0]
            self.assertAlmostEqual(row.x, 23 + 3 / 25)
            self.assertAlmostEqual(row.y, 30 + 3 / 50)
            self.assertFalse(row.observed)
            self.assertEqual((row.confidence, row.shot, row.period), (0.9, "wide", 1))
            self.assertTrue(np.isnan(data[(data.frame == 5) & (data.id == "team-a-2")].iloc[0].x))

        events = pd.read_csv(self.out / "events.csv")
        self.assertEqual(list(events.type), ["pass", "shot"])
        self.assertEqual(list(events.confidence), [0.62, 0.4])
        self.assertEqual(pq.read_table(self.out / "events.parquet").num_rows, 2)
        players = pd.read_csv(self.out / "players.csv")
        self.assertEqual(players.loc[0, "distanceM"], 180.5)
        self.assertEqual(players.loc[0, "speedBandSeconds_walk"], 12.0)
        self.assertEqual(players.loc[0, "zoneDistanceM_middle"], 80.5)

    def test_chunked_tracking_keeps_every_row(self):
        match = make_match()
        export_tracking(match, self.out / "t.csv", self.out / "t.parquet", chunk_rows=17)
        expected = sum(len(f.players) + (f.ball is not None) for f in match.frames)
        self.assertEqual(len(pd.read_csv(self.out / "t.csv")), expected)
        self.assertEqual(pq.read_table(self.out / "t.parquet").num_rows, expected)

    def test_kloppy_round_trip(self):
        match = make_match()
        export_all(match, make_report(match), self.out)
        dataset, ids = self.load_kloppy()
        self.assertEqual(len(dataset.records), len(match.frames))
        self.assertEqual([p.id for p in dataset.metadata.periods], [1, 2])
        for record, frame in zip(dataset.records, match.frames):
            self.assertEqual(record.period.id, frame.period)
            self.assert_kloppy_matches(record, ids, frame)

    def test_kloppy_is_resampled_to_25_hz_and_skips_gaps(self):
        match = make_match(count=100, fps=50.0)
        del match.frames[20:40]  # 0.4 s with no frames
        export_all(match, make_report(match), self.out)
        dataset, ids = self.load_kloppy()
        by_time = {round(f.time, 2): f for f in match.frames}
        self.assertEqual(len(dataset.records), 40)
        for record in dataset.records:
            self.assert_kloppy_matches(record, ids, by_time[round((record.frame_id - 1) / 25, 2)])

    def test_floodlight_arrays(self):
        match = make_match()
        export_all(match, make_report(match), self.out)
        data = np.load(self.out / "floodlight_xy.npz")
        meta = json.loads((self.out / "floodlight_meta.json").read_text(encoding="utf-8"))
        order = [p["playerId"] for p in meta["teamsheet"]["team-a"]["players"]]
        self.assertEqual(order, ["team-a-0", "team-a-1", "team-a-2"])
        self.assertEqual(data["team-a_p1"].shape, (20, 6))
        self.assertEqual(data["ball_p2"].shape, (20, 2))
        np.testing.assert_allclose(data["team-a_p1"][3, 2:4], [23 + 3 / 25, 30 + 3 / 50], rtol=1e-6)
        self.assertTrue(np.isnan(data["team-a_p1"][5, 4:6]).all())
        self.assertTrue(np.isnan(data["ball_p1"][7]).all())
        self.assertAlmostEqual(float(data["team-a_p1_confidence"][0, 0]), 0.9, places=6)
        self.assertEqual(meta["framerate"], 25.0)
        self.assertEqual(meta["verifiedWithFloodlight"], "1.2.0")
        self.assertIn("floodlight 1.2.0", (self.out / "floodlight_README.md").read_text(encoding="utf-8"))

    def test_uncalibrated_and_missing_sections(self):
        match = make_match(calibrated=False)
        report = {"schema": "touchline-report-1.0", "pace": {"available": False, "reason": "no calibration"}}
        result = export_all(match, report, self.out)
        self.assertEqual(set(result["skipped"]), {"events", "players", "kloppy", "floodlight"})
        self.assertIn("not calibrated", result["skipped"]["kloppy"])
        self.assertEqual(result["skipped"]["players"], "no calibration")
        self.assertFalse((self.out / "kloppy_metrica_home.csv").exists())
        self.assertTrue(pd.read_csv(self.out / "tracking.csv").x.isna().all())

        pdf = export_pdf(match, report, self.out / "plain.pdf", compress=False).read_bytes()
        self.assertTrue(pdf.startswith(b"%PDF"))
        for text in (b"Pace metrics unavailable: no calibration", b"Tactical summary unavailable",
                     b"Event timeline unavailable", b"Not calibrated", b"Not validated"):
            self.assertIn(text, pdf)

    def test_pdf_shows_intensity_blocks_and_heatmap(self):
        match = make_match()
        report = make_report(match)
        report["pace"]["players"][0]["heatmap"] = {"cellMetres": 5, "seconds": [[0.0, 3.0], [1.0, 0.0]]}
        report["pace"]["teamBlocks"] = {"team-a": [{"period": 1, "startMinute": 0, "stats": {"distanceM": 180.0}}]}
        pdf = export_pdf(match, report, self.out / "pace.pdf", compress=False).read_bytes()
        for text in (b"Sprint s", b"heatmap", b"Team totals per 15 minutes"):
            self.assertIn(text, pdf)

    def test_pdf_caps_long_timeline(self):
        match = make_match()
        report = make_report(match)
        report["events"] = [make_event("pass", i, i * 2.0, team="team-a", confidence=0.5) for i in range(3000)]
        pdf = export_pdf(match, report, self.out / "long.pdf", compress=False).read_bytes()
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertIn(b"Showing 150 of 3000 events", pdf)


if __name__ == "__main__":
    unittest.main()
