import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import numpy as np

    from audio_events import crowd_roars
    from ball_finder import BallFinder
    from play_by_play import PlayByPlay
except ImportError as error:  # openvino is only present in the vision environment
    raise unittest.SkipTest(f"live analysis dependencies missing: {error}") from error

# Two team-a players and one team-b player, 100 px tall, feet at y=500.
PLAYERS = [("P1", "team-a", [100, 400, 140, 500]), ("P2", "team-a", [600, 400, 640, 500]), ("P3", "team-b", [1500, 400, 1540, 500])]


def ball_at(x, y=495):
    return np.array([x - 5, y - 5, x + 5, y + 5], np.float64)


def play(script, fps=25):
    """script: {frame: ball x}. Returns (PlayByPlay, events)."""
    match, events = PlayByPlay(fps), []
    for frame in range(max(script) + 1):
        events += match.update(frame, ball_at(script[frame]) if frame in script else None, PLAYERS)
    return match, events


class PlayByPlayTests(unittest.TestCase):
    def test_pass_then_turnover(self):
        match, events = play({0: 120, 2: 120, 20: 620, 22: 620, 80: 1520, 82: 1520})
        self.assertEqual([(e["type"], e["team"], e["players"]) for e in events], [("pass", "team-a", ["P1", "P2"]), ("turnover", "team-b", ["P2", "P3"])])
        self.assertFalse(events[0]["long"])
        self.assertEqual(match.possession, "team-b")

    def test_a_single_brush_past_an_opponent_is_not_a_turnover(self):
        match, events = play({0: 120, 2: 120, 40: 1520, 60: 120})
        self.assertEqual(events, [])
        self.assertEqual(match.possession, "team-a")

    def test_possession_lapses_when_the_ball_is_lost_or_the_camera_cuts(self):
        match, _ = play({0: 120, 2: 120})
        match.update(3 + 3 * 25, None, PLAYERS)
        self.assertIsNone(match.possession)
        match, _ = play({0: 120, 2: 120})
        match.cut()
        self.assertIsNone(match.possession)


class _StubDetector:
    def __init__(self, *_args):
        self.compiled = self

    def create_infer_request(self):
        return None


class BallFinderTests(unittest.TestCase):
    def setUp(self):
        self.finder = BallFinder(Path("."), (1920, 1080), 25, "CPU", _StubDetector)
        self.people = np.array([[500, 400, 540, 500]], np.float64)

    def choose(self, *positions):
        return self.finder.choose([(ball_at(x, y), 0.3) for x, y in positions], self.people)

    def test_needs_two_nearby_sightings_before_reporting_a_ball(self):
        self.assertIsNone(self.choose((900, 500)))
        self.assertIsNotNone(self.choose((910, 500)))

    def test_one_off_false_hit_elsewhere_does_not_steal_the_track(self):
        self.choose((900, 500)), self.choose((905, 500))
        self.assertIsNone(self.choose((200, 700)))
        box, _ = self.choose((915, 500))
        self.assertEqual(box[0], 910)

    def test_a_ball_in_the_stands_never_starts_a_track(self):
        self.choose((900, 500)), self.choose((905, 500))
        for _ in range(3):
            self.assertIsNone(self.finder.choose([(ball_at(300, 100), 0.6)], self.people, on_pitch=lambda box: box[1] > 300))

    def test_spare_balls_beside_the_pitch_are_not_the_match_ball(self):
        off = lambda box, margin: box[1] > 900
        for _ in range(3):  # never starts a track
            self.assertIsNone(self.finder.choose([(ball_at(300, 950), 0.6)], self.people, off_pitch=off))
        self.choose((900, 500)), self.choose((905, 500))  # a ball in play that comes to rest off the pitch
        beside = lambda box, margin: True
        results = [self.finder.choose([(ball_at(905, 500), 0.6)], self.people, off_pitch=beside) for _ in range(30)]
        self.assertIsNone(results[-1])

    def test_a_ball_motionless_beside_a_person_is_dropped_after_fifteen_seconds(self):
        self.choose((550, 495)), self.choose((550, 495))
        results = [self.choose((550, 495)) for _ in range(16 * 25)]
        self.assertIsNotNone(results[10 * 25])
        self.assertIsNone(results[-1])

    def test_ignores_things_held_at_body_height(self):
        for _ in range(3):
            self.assertIsNone(self.choose((550, 430)))  # a flag beside the official's hip
        self.choose((550, 495))
        self.assertIsNotNone(self.choose((552, 495)))  # at his feet it can be the ball


class CrowdTests(unittest.TestCase):
    def test_only_a_sustained_rise_is_a_roar(self):
        levels = np.full(120, -30.0)
        levels[20] = -10  # a single bang
        levels[60:70] = -18
        roars = crowd_roars(levels)
        self.assertEqual(len(roars), 1)
        self.assertAlmostEqual(roars[0]["time"], 30.0, delta=1.0)
        self.assertEqual(crowd_roars(np.full(120, -30.0)), [])


if __name__ == "__main__":
    unittest.main()
