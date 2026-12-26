"""Restart and shot candidates from a synthetic ball path on a calibrated pitch."""
from __future__ import annotations

import unittest

from touchline.events.restarts import detect_restarts
from touchline.schema import Ball, Frame, Match, Player

FPS = 25.0


def path(*legs) -> list:
    """legs: (seconds, start, end) with None positions meaning the ball is not seen."""
    points = []
    for seconds, start, end in legs:
        n = int(round(seconds * FPS))
        for i in range(n):
            if start is None:
                points.append(None)
            else:
                k = i / max(1, n - 1)
                points.append((start[0] + (end[0] - start[0]) * k, start[1] + (end[1] - start[1]) * k))
    return points


def match(points, players=(), calibrated=True) -> Match:
    frames = [
        Frame(index=i, time=i / FPS, shot="wide", ball=None if p is None else Ball(xy=p),
              players=[Player(id=pid, team=team, xy=xy) for pid, team, xy in players])
        for i, p in enumerate(points)
    ]
    return Match(fps=FPS, frames=frames, calibrated=calibrated)


def kinds(events) -> list:
    return [e["type"] for e in events]


class RestartTests(unittest.TestCase):
    def test_corner_from_the_arc_after_the_ball_was_out_of_view(self):
        points = path((3, None, None), (1, (104.6, 67.6), (104.6, 67.6)), (1, (104.6, 67.6), (95.0, 40.0)))
        found = detect_restarts(match(points, [("a", "team-a", (104.0, 67.0))]))
        corners = [e for e in found if e["type"] == "corner"]
        self.assertEqual(len(corners), 1)
        self.assertEqual((corners[0]["team"], corners[0]["status"]), ("team-a", "candidate"))
        self.assertLess(corners[0]["confidence"], 0.7)

    def test_ball_dribbled_into_the_corner_is_not_a_corner(self):
        points = path((2, (80.0, 50.0), (104.5, 67.5)), (1, (104.5, 67.5), (95.0, 40.0)))
        self.assertNotIn("corner", kinds(detect_restarts(match(points))))

    def test_throw_in_needs_the_ball_to_come_back_from_the_line(self):
        thrown = path((3, None, None), (0.6, (40.0, -0.5), (40.0, -0.5)), (1, (40.0, -0.5), (44.0, 9.0)))
        self.assertEqual(kinds(detect_restarts(match(thrown, [("b", "team-b", (40.0, 0.2))]))), ["throw_in"])
        along = path((2, (40.0, 0.5), (55.0, 0.5)))
        self.assertNotIn("throw_in", kinds(detect_restarts(match(along))))

    def test_shot_towards_goal_but_not_a_back_pass(self):
        attacker = [("a", "team-a", (84.0, 34.0)), ("ka", "team-a", (3.0, 34.0))]
        strike = path((1, (84.0, 34.0), (84.0, 34.0)), (0.6, (84.0, 34.0), (104.0, 35.0)))
        world = match(strike, attacker)
        for frame in world.frames:
            frame.players[1].role = "goalkeeper"
        shots = [e for e in detect_restarts(world) if e["type"] == "shot"]
        self.assertEqual(len(shots), 1)
        self.assertTrue(shots[0]["evidence"]["onTarget"])
        back = path((1, (21.0, 34.0), (21.0, 34.0)), (0.6, (21.0, 34.0), (2.0, 34.0)))
        world = match(back, [("a", "team-a", (21.0, 34.0)), ("ka", "team-a", (3.0, 34.0))])
        for frame in world.frames:
            frame.players[1].role = "goalkeeper"
        self.assertNotIn("shot", kinds(detect_restarts(world)))

    def test_goal_is_a_kick_off_after_the_ball_vanished_at_the_mouth(self):
        points = path((1, (90.0, 34.0), (104.0, 35.0)), (20, None, None), (1, (52.5, 34.0), (52.5, 34.0)), (1, (52.5, 34.0), (45.0, 30.0)))
        goals = [e for e in detect_restarts(match(points)) if e["type"] == "goal"]
        self.assertEqual(len(goals), 1)
        self.assertLess(goals[0]["t_video"], 2.0)
        missed = path((1, (90.0, 10.0), (104.0, 5.0)), (20, None, None), (1, (52.5, 34.0), (52.5, 34.0)), (1, (52.5, 34.0), (45.0, 30.0)))
        self.assertNotIn("goal", kinds(detect_restarts(match(missed))))

    def test_nothing_without_calibration_or_ball(self):
        self.assertEqual(detect_restarts(match(path((2, (40.0, 0.0), (50.0, 30.0))), calibrated=False)), [])
        self.assertEqual(detect_restarts(match(path((2, None, None)))), [])


if __name__ == "__main__":
    unittest.main()
