import csv
import tempfile
import unittest
from pathlib import Path

from metrics_eval import evaluate_tracking_sequences, load_alfheim_zxy_ground_truth


class MetricsEvalTests(unittest.TestCase):
    def test_hota_idf1_mota_exact_match_and_id_switch_penalty(self):
        gt = {
            0: [("G1", 10.0, 20.0), ("G2", 40.0, 50.0)],
            1: [("G1", 10.5, 20.0), ("G2", 40.5, 50.0)],
            2: [("G1", 11.0, 20.0), ("G2", 41.0, 50.0)],
        }
        perfect = evaluate_tracking_sequences(gt, gt)
        self.assertAlmostEqual(perfect["HOTA"], 1.0, places=6)
        self.assertAlmostEqual(perfect["IDF1"], 1.0, places=6)
        self.assertAlmostEqual(perfect["MOTA"], 1.0, places=6)
        self.assertAlmostEqual(perfect["positionErrorMetres"]["median"], 0.0, places=6)

        switched_preds = {
            0: [("P1", 10.2, 20.0), ("P2", 40.2, 50.0)],
            1: [("P2", 10.7, 20.0), ("P1", 40.7, 50.0)],
            2: [("P2", 11.2, 20.0), ("P1", 41.2, 50.0)],
        }
        switched = evaluate_tracking_sequences(gt, switched_preds)
        self.assertEqual(switched["counts"]["idSwitches"], 2)
        self.assertLess(switched["HOTA"], 1.0)
        self.assertLess(switched["IDF1"], 1.0)
        self.assertAlmostEqual(switched["positionErrorMetres"]["median"], 0.2, places=3)

    def test_alfheim_zxy_loader_aligns_sensor_timestamps_to_video_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            zxy = Path(tmp) / "alfheim.csv"
            with zxy.open("w", encoding="ascii", newline="") as handle:
                w = csv.writer(handle)
                w.writerow(["2013-11-07 21:05:16.400000", "101", "25.0", "30.0", "0", "0", "1", "0", "0"])
                w.writerow(["2013-11-07 21:05:16.440000", "101", "25.4", "30.2", "0", "0", "1", "0", "0"])
                w.writerow(["2013-11-07 21:05:16.440000", "202", "110.0", "30.0", "0", "0", "1", "0", "0"])  # out of pitch
            aligned = load_alfheim_zxy_ground_truth(zxy, "2013-11-07 21:05:16.400000", 25.0, [0, 1])

        self.assertIn(0, aligned)
        self.assertIn(1, aligned)
        self.assertEqual(len(aligned[0]), 1)
        self.assertEqual(aligned[1][0][0], "101")
        self.assertAlmostEqual(aligned[1][0][1], 25.4, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
