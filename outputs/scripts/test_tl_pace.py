import math
import unittest

import numpy as np

from touchline import pace
from touchline.schema import Frame, Match, Player

FPS = 25


def track(x, y=34.0, *, noise=0.0, sigma=None, seed=1, missing=(), interpolated=(), player_id="p1",
          team="team-a", calibrated=True):
    """A one-player match from a per-frame x (and y) series."""
    x = np.asarray(x, dtype=float)
    y = np.broadcast_to(np.asarray(y, dtype=float), x.shape)
    if noise:
        rng = np.random.default_rng(seed)
        x = x + rng.normal(0, noise, len(x))
        y = y + rng.normal(0, noise, len(y))
    frames = []
    for i in range(len(x)):
        players = [] if i in missing else [Player(player_id, team=team, xy=(float(x[i]), float(y[i])), sigma=sigma,
                                                  observed=i not in interpolated)]
        frames.append(Frame(index=i, time=i / FPS, players=players, shot="wide"))
    return Match(fps=FPS, frames=frames, calibrated=calibrated)


def path(*phases, start=10.0):
    """x positions from (seconds, speed) or (seconds, speed, end_speed) phases."""
    speeds = []
    for seconds, first, *last in phases:
        speeds.extend(np.linspace(first, last[0] if last else first, int(round(seconds * FPS))))
    return start + np.concatenate(([0.0], np.cumsum(speeds) / FPS))


def overall(match, **kwargs):
    return pace.analyse(match, **kwargs)["players"][0]["overall"]


class KnownSpeedTests(unittest.TestCase):
    def test_five_metres_per_second_reads_18_kmh(self):
        stats = overall(track(path((10, 5.0))))
        self.assertAlmostEqual(stats["topSpeedKmh"], 18.0, delta=0.2)
        self.assertAlmostEqual(stats["meanSpeedKmh"], 18.0, delta=0.2)
        self.assertAlmostEqual(stats["distanceM"], 50.0, delta=0.05)
        self.assertAlmostEqual(stats["speedBandsSeconds"]["running"], 10.0, delta=0.05)
        self.assertEqual((stats["sprints"], stats["accelerations"], stats["decelerations"]), (0, 0, 0))
        self.assertGreater(stats["coverage"], 0.99)

    def test_half_metre_jitter_does_not_inflate_distance(self):
        x = path((60, 4.0), start=0.0)
        errors, tops = [], []
        for seed in range(5):
            stats = overall(track(x, noise=0.5, sigma=0.5, seed=seed))
            errors.append(stats["distanceM"] / 240.0 - 1)
            tops.append(stats["topSpeedKmh"])
            self.assertEqual((stats["accelerations"], stats["decelerations"], stats["sprints"]), (0, 0, 0))
        self.assertLess(max(abs(e) for e in errors), 0.015)
        self.assertLess(max(tops), 14.4 + 3.0)

    def test_jitter_on_a_stationary_player_is_bounded(self):
        stats = overall(track(np.full(60 * FPS + 1, 50.0), noise=0.5, sigma=0.5))
        self.assertLess(stats["distanceM"], 10.0)

    def test_drifting_noise_is_flagged_and_widens_uncertainty(self):
        rng = np.random.default_rng(3)
        noise = np.zeros(60 * FPS + 1)
        for i, step in enumerate(rng.normal(0, 0.5 * math.sqrt(1 - 0.9 ** 2), len(noise))):
            noise[i] = 0.9 * noise[i - 1] + step
        result = pace.analyse(track(50 + noise, sigma=0.5))
        player = result["players"][0]
        self.assertTrue(player["smoothing"]["correlatedJitter"])
        self.assertGreater(player["overall"]["distanceSigmaM"], 0.3 * player["overall"]["distanceM"])
        self.assertLess(player["overall"]["confidence"], 0.6)
        clean = pace.analyse(track(path((60, 4.0), start=0), noise=0.5, sigma=0.5))["players"][0]
        self.assertFalse(clean["smoothing"]["correlatedJitter"])

    def test_boxes_cut_short_by_hidden_feet_are_not_used(self):
        match = track(path((10, 5.0)))
        for i, frame in enumerate(match.frames):
            height = 25 if 100 <= i < 112 else 40
            frame.players[0].box = (0, 100, 15, 100 + height)
            if height == 25:  # the far-side foot point jumps metres when the feet are hidden
                frame.players[0].xy = (frame.players[0].xy[0], 34.0 - 7)
        stats = overall(match)
        self.assertLess(stats["topSpeedKmh"], 19)
        self.assertAlmostEqual(stats["distanceM"], 50.0, delta=3)

    def test_uncertainty_widens_sigma_and_lowers_confidence(self):
        x = path((20, 4.0))
        precise, rough = overall(track(x, sigma=0.1)), overall(track(x, sigma=1.5))
        self.assertGreater(rough["distanceSigmaM"], precise["distanceSigmaM"])
        self.assertLess(rough["confidence"], precise["confidence"])
        self.assertTrue(0 <= rough["confidence"] <= 1)


class SprintAndAccelerationTests(unittest.TestCase):
    def test_sprint_speed_threshold(self):
        self.assertEqual(overall(track(path((5, 6.9))))["sprints"], 0)
        fast = overall(track(path((5, 7.1))))
        self.assertEqual(fast["sprints"], 1)
        self.assertAlmostEqual(fast["sprintDistanceM"], 35.5, delta=0.2)
        self.assertAlmostEqual(fast["hsrDistanceM"], 35.5, delta=0.2)

    def test_sprint_needs_one_second(self):
        def profile(seconds):
            return path((3, 4.0), (0.6, 4.0, 8.0), (seconds, 8.0), (0.6, 8.0, 4.0), (3, 4.0))

        self.assertEqual(overall(track(profile(0.2)))["sprints"], 0)
        self.assertEqual(overall(track(profile(2.0)))["sprints"], 1)

    def test_high_speed_running_is_not_a_sprint(self):
        stats = overall(track(path((5, 6.0))))
        self.assertEqual(stats["sprints"], 0)
        self.assertAlmostEqual(stats["hsrDistanceM"], 30.0, delta=0.1)

    def test_acceleration_and_deceleration_events(self):
        x = path((3, 0.0), (1.5, 0.0, 6.0), (3, 6.0), (1.5, 6.0, 0.0), (3, 0.0))
        for noise in (0.0, 0.3):
            stats = overall(track(x, noise=noise, sigma=0.3))
            self.assertEqual((stats["accelerations"], stats["decelerations"]), (1, 1), noise)
        gentle = overall(track(path((2, 0.0), (3, 0.0, 6.0), (2, 6.0))))
        self.assertEqual((gentle["accelerations"], gentle["decelerations"]), (0, 0))


class InvalidAndMissingDataTests(unittest.TestCase):
    def test_teleport_is_excluded(self):
        x = path((10, 5.0))
        x[125:] += 30.0
        stats = overall(track(x))
        self.assertAlmostEqual(stats["distanceM"], 50.0, delta=0.5)
        self.assertAlmostEqual(stats["topSpeedKmh"], 18.0, delta=0.2)
        self.assertEqual(stats["invalidSamples"], 1)

    def test_single_wild_sample_is_dropped(self):
        x = path((10, 5.0))
        x[100] += 25.0
        stats = overall(track(x))
        self.assertAlmostEqual(stats["distanceM"], 50.0, delta=0.05)
        self.assertEqual(stats["invalidSamples"], 1)

    def test_sustained_speed_above_37_kmh_is_not_counted(self):
        stats = overall(track(path((5, 12.0))))
        self.assertIsNone(stats["distanceM"])
        self.assertIsNone(stats["topSpeedKmh"])
        self.assertGreater(stats["invalidSamples"], 0)

    def test_gap_is_not_bridged(self):
        x = path((10, 5.0))
        for kwargs in ({"missing": range(100, 150)}, {"interpolated": range(100, 150)}):
            stats = overall(track(x, **kwargs))
            self.assertAlmostEqual(stats["distanceM"], 39.8, delta=0.05)  # 50 m less the 10.2 m gap
            self.assertAlmostEqual(stats["gapSeconds"], 2.08, delta=0.05)
            self.assertLess(stats["coverage"], 0.81)

    def test_short_dropout_keeps_the_trajectory(self):
        stats = overall(track(path((10, 5.0)), missing={100, 101, 102}))
        self.assertAlmostEqual(stats["distanceM"], 50.0, delta=0.05)

    def test_uncalibrated_match_reports_unavailable(self):
        result = pace.analyse(track(path((5, 5.0)), calibrated=False))
        self.assertFalse(result["available"])
        self.assertEqual(result["players"], [])
        self.assertIsNone(result["teams"]["team-a"])
        self.assertTrue(result["reason"])


class AggregationTests(unittest.TestCase):
    def test_blocks_periods_fatigue_heatmap_and_teams(self):
        minutes = [path((fast, 6.0), (60 - fast, 1.0))[1:] for fast in (8, 6, 4, 2)]
        frames = []
        for minute, x in enumerate(minutes):
            period = 1 if minute < 2 else 2
            for i, value in enumerate(x):
                index = minute * 60 * FPS + i
                frames.append(Frame(index=index, time=index / FPS, period=period, shot="wide", players=[
                    Player("p1", team="team-a", xy=(float(value), 34.0)),
                    Player("ref", team="unknown", role="referee", xy=(50.0, 30.0)),
                    Player("gk", team="team-a", role="goalkeeper", xy=(3.0, 34.0))]))
        result = pace.analyse(Match(fps=FPS, frames=frames, calibrated=True), block_minutes=1)
        self.assertEqual([p["id"] for p in result["players"]], ["gk", "p1"])
        player = result["players"][1]
        self.assertEqual([(b["period"], b["startMinute"]) for b in player["blocks"]],
                         [(1, 0), (1, 1), (2, 0), (2, 1)])
        self.assertEqual(sorted(player["periods"]), ["1", "2"])
        self.assertLess(player["fatigue"]["trendPercentPer15Min"], 0)
        self.assertEqual((len(player["heatmap"]["seconds"]), len(player["heatmap"]["seconds"][0])), (14, 21))
        self.assertAlmostEqual(sum(map(sum, player["heatmap"]["seconds"])), 240.0, delta=1.0)
        team = result["teams"]["team-a"]
        self.assertAlmostEqual(team["distanceM"], sum(p["overall"]["distanceM"] for p in result["players"]),
                               delta=0.05)
        self.assertAlmostEqual(team["coverage"], 2 / 11, delta=0.01)

    def test_zones_follow_the_attack_direction(self):
        frames = [Frame(index=i, time=i / FPS, shot="wide", players=[
            Player("k", team="team-b", role="goalkeeper", xy=(102.0, 34.0)),
            Player("p", team="team-b", xy=(80.0 + 4 * i / FPS, 34.0))]) for i in range(5 * FPS + 1)]
        result = pace.analyse(Match(fps=FPS, frames=frames, calibrated=True))
        zones = next(p for p in result["players"] if p["id"] == "p")["overall"]["zoneDistanceM"]
        self.assertAlmostEqual(zones["defensive"], 20.0, delta=0.1)
        self.assertTrue(math.isclose(zones["attacking"], 0.0))


if __name__ == "__main__":
    unittest.main()
