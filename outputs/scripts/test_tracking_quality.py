import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tracking_quality import (
    BallKalmanTracker,
    classify_four_groups,
    extract_stripe_embedding,
    extract_torso_color_feature,
    load_lineup,
    relink_fragmented_tracks,
    resolve_player_identity,
)


class TrackingQualityTests(unittest.TestCase):
    def test_ball_kalman_fills_short_gap_and_expires_after_limit(self):
        tracker = BallKalmanTracker(max_gap_frames=3)
        s0 = tracker.update([{"boxXYXY": [100, 100, 112, 112], "confidence": 0.8}], (300, 400))
        s1 = tracker.update([{"boxXYXY": [110, 100, 122, 112], "confidence": 0.8}], (300, 400))
        self.assertEqual(s0.state, "observed")
        self.assertEqual(s1.state, "observed")

        # 3 missed frames -> kalman-predicted moving right
        g1 = tracker.update([], (300, 400))
        g2 = tracker.update([], (300, 400))
        g3 = tracker.update([], (300, 400))
        self.assertEqual(g1.state, "kalman-predicted")
        self.assertGreater(g2.center[0], g1.center[0])
        self.assertEqual(g3.missed_frames, 3)

        # 4th missed frame exceeds max_gap_frames -> returns None
        g4 = tracker.update([], (300, 400))
        self.assertIsNone(g4)

    def test_four_way_team_split_separates_teams_goalkeeper_and_referee(self):
        def make_samples(bgr):
            patch = np.full((60, 40, 3), bgr, dtype=np.uint8)
            feat = extract_torso_color_feature(patch, [0, 0, 40, 60])
            return [feat, feat, feat]

        samples = {
            # Team A: red jerseys (BGR 30, 30, 220)
            "P1": make_samples((30, 30, 220)),
            "P2": make_samples((35, 32, 215)),
            "P3": make_samples((28, 35, 225)),
            "P4": make_samples((32, 30, 218)),
            # Team B: blue jerseys (BGR 220, 60, 30)
            "P5": make_samples((220, 60, 30)),
            "P6": make_samples((215, 65, 32)),
            "P7": make_samples((225, 58, 28)),
            "P8": make_samples((218, 62, 35)),
            # Goalkeeper: bright yellow near goal line (BGR 20, 235, 240)
            "GK1": make_samples((20, 235, 240)),
            # Referee: dark black in midfield (BGR 18, 18, 18)
            "REF1": make_samples((18, 18, 18)),
        }
        pitch_x = {
            "P1": [45.0], "P2": [50.0], "P3": [55.0], "P4": [60.0],
            "P5": [48.0], "P6": [52.0], "P7": [58.0], "P8": [62.0],
            "GK1": [5.0],
            "REF1": [52.0],
        }
        groups = classify_four_groups(samples, pitch_x)
        self.assertEqual(groups["P1"], groups["P2"])
        self.assertEqual(groups["P5"], groups["P6"])
        self.assertNotEqual(groups["P1"], groups["P5"])
        self.assertEqual(groups["GK1"], "goalkeeper")
        self.assertEqual(groups["REF1"], "referee")

    def test_reid_relinks_fragmented_tracks_and_respects_speed_gate(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[10:40, 20:50] = (40, 40, 220)   # red shirt
        img[40:75, 20:50] = (230, 230, 230) # white shorts
        emb_same = extract_stripe_embedding(img, [20, 10, 50, 75])
        self.assertIsNotNone(emb_same)

        img_diff = np.zeros((100, 100, 3), dtype=np.uint8)
        img_diff[10:75, 20:50] = (220, 180, 20)
        emb_diff = extract_stripe_embedding(img_diff, [20, 10, 50, 75])

        remap = relink_fragmented_tracks({
            "P0001": {"startTime": 0.0, "endTime": 1.0, "startPitch": (20.0, 30.0), "endPitch": (22.0, 30.0), "embedding": emb_same},
            "P0002": {"startTime": 2.0, "endTime": 3.0, "startPitch": (25.0, 30.0), "endPitch": (27.0, 30.0), "embedding": emb_same},
            "P0003": {"startTime": 2.0, "endTime": 3.0, "startPitch": (95.0, 60.0), "endPitch": (96.0, 60.0), "embedding": emb_same},
            "P0004": {"startTime": 2.0, "endTime": 3.0, "startPitch": (24.0, 30.0), "endPitch": (25.0, 30.0), "embedding": emb_diff},
        })
        self.assertEqual(remap.get("P0002"), "P0001")
        self.assertNotIn("P0003", remap)  # physically impossible teleportation rejected
        self.assertNotIn("P0004", remap)  # different kit appearance rejected

    def test_lineup_mapping_resolves_names_without_fabricating_unknowns(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lineup.json"
            p.write_text(json.dumps({
                "byTrackId": {"P0008": {"name": "Ødegaard", "number": 8, "role": "MID"}},
                "byTeamJersey": {"team-b:14": {"name": "Isak", "number": 14, "role": "FWD"}},
            }), encoding="utf-8")
            lineup = load_lineup(p)

        r1 = resolve_player_identity("P0008", "team-a", None, lineup)
        self.assertEqual(r1["displayName"], "Ødegaard")
        self.assertEqual(r1["jerseyNumber"], "8")
        r2 = resolve_player_identity("P0099", "team-b", "14", lineup)
        self.assertEqual(r2["displayName"], "Isak")
        r3 = resolve_player_identity("P0077", "team-a", None, lineup)
        self.assertIsNone(r3["displayName"])
        self.assertEqual(r3["identitySource"], "anonymous")


if __name__ == "__main__":
    unittest.main(verbosity=2)
