"""Shirt-number voting, sampling and roster handling."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from touchline import jersey


def record(index, *observations):
    return {"frameIndex": index, "sourceFrameIndex": index, "shotType": "wide", "observations": list(observations)}


def person(track_id, height, team="team-a", role="player"):
    return {"class": "person", "id": track_id, "role": role, "teamCluster": team, "boxXYXY": [10, 10, 50, 10 + height]}


class JerseyTests(unittest.TestCase):
    def test_vote_needs_agreement_or_one_very_sure_read(self):
        self.assertEqual(jersey.vote([("10", 0.9), ("10", 0.8), ("16", 0.6)])["number"], "10")
        self.assertIsNone(jersey.vote([("10", 0.9), ("16", 0.9)]))
        single = jersey.vote([("7", 0.99)])
        self.assertLess(single["confidence"], 0.4)
        self.assertIsNone(jersey.vote([("7", 0.8)]))
        self.assertIsNone(jersey.vote([]))

    def test_samples_are_large_boxes_at_least_a_second_apart(self):
        records = [record(i, person("a", 80 + i % 3), person("small", 40), person("ref", 100, role="referee")) for i in range(100)]
        samples = jersey.pick_samples(records, fps=25.0, max_per_track=3)
        self.assertEqual({t for _, t, _ in samples}, {"a"})
        indices = sorted(i for i, _, _ in samples)
        self.assertEqual(len(indices), 3)
        self.assertTrue(all(b - a >= 25 for a, b in zip(indices, indices[1:])))

    def test_team_mates_on_screen_together_cannot_share_a_number(self):
        records = [record(0, person("a", 90), person("b", 90), person("c", 90, team="team-b"))]
        numbers = {"a": {"number": "9", "confidence": 0.8}, "b": {"number": "9", "confidence": 0.5}, "c": {"number": "9", "confidence": 0.4}}
        self.assertEqual(set(jersey.resolve_conflicts(numbers, records)), {"a", "c"})

    def test_reads_crops_from_the_video(self):
        import cv2

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="_tl_jersey_") as folder:
            video = Path(folder) / "clip.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 240))
            for _ in range(60):
                writer.write(np.full((240, 320, 3), 90, np.uint8))
            writer.release()
            records = [record(i, {**person("a", 100), "boxXYXY": [100, 50, 160, 150]}) for i in range(60)]
            seen = []
            found = jersey.read_numbers(video, records, 25.0, reader=lambda crop: seen.append(crop.shape) or ("23", 0.9))
        self.assertEqual(found["a"]["number"], "23")
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[0][0], 64)

    def test_roster_names_players_by_team_and_number(self):
        report = {"detection": {"jerseys": {"a": {"number": "10", "confidence": 0.6}}},
                  "pace": {"players": [{"id": "a", "team": "team-a"}, {"id": "b", "team": "team-a"}]}}
        jersey.apply_roster(report, jersey.validate_roster({"team-a": {"010": " Messi "}}))
        first, second = report["pace"]["players"]
        self.assertEqual((first["jerseyNumber"], first["name"]), ("10", "Messi"))
        self.assertNotIn("jerseyNumber", second)
        for bad in ({"team-c": {}}, {"team-a": {"0": "x"}}, {"team-a": {"5": 3}}, []):
            with self.assertRaises(ValueError):
                jersey.validate_roster(bad)


if __name__ == "__main__":
    unittest.main()
