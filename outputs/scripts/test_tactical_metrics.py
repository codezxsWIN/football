import unittest

from tactical_metrics import (
    compute_match_tactical_analytics,
    compute_pitch_control_grid,
    compute_team_tactical_shape,
    smooth_trajectory_and_speed,
)


class TacticalMetricsTests(unittest.TestCase):
    def test_savgol_speed_smoothing_and_physical_cap(self):
        # 25 Hz constant 5 m/s motion + one huge coordinate spike at frame 10
        times = [i * 0.04 for i in range(25)]
        xs = [10.0 + 5.0 * t for t in times]
        ys = [34.0 for _ in times]
        xs[12] += 15.0  # impossible 375 m/s teleportation outlier

        res = smooth_trajectory_and_speed(times, xs, ys, window=7, poly_order=2, max_speed_mps=12.0)
        self.assertEqual(len(res["speedMps"]), 25)
        self.assertTrue(all(s <= 12.0 + 1e-9 for s in res["speedMps"]))
        self.assertGreaterEqual(res["outlierCount"], 1)
        # Clean region near start should stay close to 5.0 m/s
        self.assertAlmostEqual(res["speedMps"][2], 5.0, delta=0.5)

    def test_team_shape_computes_line_height_back_line_width_offside_and_connectors(self):
        players = [
            {"id": "GK", "x": 5.0, "y": 34.0, "pixel": [50, 300]},
            {"id": "D1", "x": 20.0, "y": 15.0, "pixel": [200, 150]},
            {"id": "D2", "x": 22.0, "y": 28.0, "pixel": [220, 280]},
            {"id": "D3", "x": 21.0, "y": 40.0, "pixel": [210, 400]},
            {"id": "D4", "x": 21.0, "y": 53.0, "pixel": [210, 530]},
            {"id": "M1", "x": 45.0, "y": 34.0, "pixel": [450, 340]},
        ]
        shape = compute_team_tactical_shape(players, defending_goal_x=0.0, back_line_count=4)
        self.assertAlmostEqual(shape["lineHeightMetres"], 21.0, places=2)
        self.assertAlmostEqual(shape["backLineWidthMetres"], 38.0, places=2)
        self.assertAlmostEqual(shape["offsideLineXMetres"], 20.0, places=2)  # 2nd last defender
        self.assertEqual(len(shape["backLineConnectors"]), 3)
        self.assertGreater(shape["compactnessHullAreaSqMetres"], 500.0)

    def test_match_analytics_detects_sprint_pass_possession_pitch_control_and_low_confidence(self):
        # 50 frames (2.0s at 25Hz): P1 sprints at 8 m/s for 1.4s, ball passes 15m from P1 to P2
        frames = []
        for f in range(50):
            t = f / 25.0
            p1_x = 20.0 + 8.0 * t
            p2_x = 46.0
            if f < 20:
                ball_x = p1_x + 0.5
            elif f < 32:
                frac = (f - 20) / 12.0
                start_b = 20.0 + 8.0 * (20 / 25.0) + 0.5
                ball_x = start_b * (1 - frac) + (p2_x - 0.5) * frac
            else:
                ball_x = p2_x - 0.5
            frames.append({
                "frameIndex": f,
                "timeSeconds": t,
                "observations": [
                    {
                        "id": "P1", "class": "person", "teamCluster": "team-a", "displayName": "Ødegaard",
                        "imageGroundPoint": [100.0, 200.0],
                        "projection": {"status": "projected", "pitchPointMetres": {"x": p1_x, "y": 30.0}, "sensitivityMetresPerPixel": 0.25},
                    },
                    {
                        "id": "P2", "class": "person", "teamCluster": "team-a",
                        "imageGroundPoint": [200.0, 200.0],
                        "projection": {"status": "projected", "pitchPointMetres": {"x": p2_x, "y": 30.0}, "sensitivityMetresPerPixel": 0.25},
                    },
                    {
                        "id": "P3", "class": "person", "teamCluster": "team-b",
                        "imageGroundPoint": [120.0, 210.0],
                        "projection": {"status": "projected", "pitchPointMetres": {"x": p1_x + 1.0, "y": 33.6}, "sensitivityMetresPerPixel": 0.25},
                    },
                    {
                        "id": "B1", "class": "ball",
                        "projection": {"status": "projected", "pitchPointMetres": {"x": ball_x, "y": 30.0}},
                    },
                ],
            })
        result = compute_match_tactical_analytics(frames)
        p1 = next(p for p in result["players"] if p["id"] == "P1")
        self.assertGreaterEqual(p1["sprintCount"], 1)
        self.assertGreater(p1["distanceMetres"], 12.0)
        self.assertEqual(result["summary"]["passCount"], 1)
        self.assertEqual(result["summary"]["possessionShare"]["teamA"], 1.0)
        self.assertGreater(result["summary"]["avgPressingOpponentsNearBall"], 0.0)
        # Only 3 projected players (< 6) -> confidence must be flagged low
        self.assertEqual(result["frames"][0]["confidence"], "low")
        self.assertTrue(len(result["frames"][0]["lowConfidenceReasons"]) >= 1)

    def test_pitch_control_splits_symmetric_pitch_50_50(self):
        pc = compute_pitch_control_grid([
            {"team": "team-a", "x": 30.0, "y": 34.0, "vx": 0.0, "vy": 0.0},
            {"team": "team-b", "x": 75.0, "y": 34.0, "vx": 0.0, "vy": 0.0},
        ])
        self.assertAlmostEqual(pc["teamAControl"], 0.5, delta=0.05)
        self.assertAlmostEqual(pc["teamAControl"] + pc["teamBControl"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
