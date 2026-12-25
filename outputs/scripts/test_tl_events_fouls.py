"""Foul suggestions on a scripted incident: two players meet at t = 4 s."""
import unittest

from touchline.events.fouls import suggest_fouls
from touchline.schema import Ball, Frame, Match, Player, make_event

FPS = 25.0
PX = 10.0  # pixels per metre; an upright player is 18 px tall
WHISTLE = [make_event("whistle", 110, 4.4, confidence=0.9, sources=["audio_whistle"])]


def make_box(x, y, down):
    cx, foot = x * PX, y * PX
    return (cx - 16, foot - 7, cx + 16, foot) if down else (cx - 4, foot - 18, cx + 4, foot)


def incident(*, contact=True, slows=True, falls=True, stops=True, teammates=False, calibrated=True):
    frames = []
    for index in range(int(10 * FPS)):
        t = index / FPS
        # "a" runs at 6 m/s and reaches x = 50 at t = 4; "b" closes from ahead at 1 m/s
        ax = 50 - 6 * (4 - t) if t <= 4 else 50 + (0.0 if slows else 6 * (t - 4))
        lane = 30.0 if contact else 40.0
        bx = 50.5 + max(0.0, 4 - t) if (slows or t <= 4) else 50.5 + 6 * (t - 4)
        people = [("a", "team-a", ax, 30.0, falls and 4.1 <= t <= 5.5),
                  ("b", "team-a" if teammates else "team-b", bx, lane, False),
                  ("c", "team-a", 20.0, 10.0, False), ("d", "team-b", 70.0, 50.0, False),
                  ("e", "team-b", 30.0, 60.0, False)]
        players = [Player(id=pid, team=team, xy=(x, y) if calibrated else None, sigma=0.3,
                          box=make_box(x, y, down)) for pid, team, x, y, down in people]
        ball_x = ax + 0.5 if t <= 4 else 50.5 if stops else 50.5 + 8 * (t - 4)
        ball = Ball(xy=(ball_x, 30.0) if calibrated else None,
                    box=(ball_x * PX - 2, 298, ball_x * PX + 2, 302))
        frames.append(Frame(index=index, time=t, players=players, ball=ball, shot="wide"))
    return Match(fps=FPS, frames=frames, calibrated=calibrated)


class Fouls(unittest.TestCase):
    def test_all_signals(self):
        for calibrated in (True, False):
            [event] = suggest_fouls(incident(calibrated=calibrated), WHISTLE)
            self.assertEqual(event["type"], "foul_suggestion")
            self.assertEqual(event["evidence"]["signals"],
                             ["contact", "deceleration", "fall", "stoppage", "whistle"])
            self.assertEqual(event["evidence"]["players"], ["a", "b"])
            self.assertTrue(3.5 <= event["t_video"] <= 4.1)
            self.assertLessEqual(event["confidence"], 0.8)
            self.assertIn("audio_whistle", event["sources"])
            self.assertEqual((event["status"], event["team"]), ("candidate", None))

    def test_confidence_grows_with_signals(self):
        full = suggest_fouls(incident(), WHISTLE)[0]["confidence"]
        no_whistle = suggest_fouls(incident())[0]["confidence"]
        no_fall = suggest_fouls(incident(falls=False))[0]["confidence"]
        self.assertGreater(full, no_whistle)
        self.assertGreater(no_whistle, no_fall)

    def test_single_or_partial_signals_give_nothing(self):
        cases = {
            "contact only": incident(slows=False, falls=False, stops=False),
            "contact and stoppage": incident(slows=False, falls=False),
            "reaction without stoppage or whistle": incident(stops=False),
            "no contact": incident(contact=False),
            "team-mates": incident(teammates=True),
        }
        for name, match in cases.items():
            with self.subTest(name):
                self.assertEqual(suggest_fouls(match), [])
        self.assertEqual(suggest_fouls(incident(slows=False, falls=False, stops=False), WHISTLE), [])
        self.assertEqual(suggest_fouls(incident(contact=False), WHISTLE), [])

    def test_whistle_can_replace_stoppage(self):
        [event] = suggest_fouls(incident(stops=False), WHISTLE)
        self.assertNotIn("stoppage", event["evidence"]["signals"])
        late = [{"start": 30.0, "confidence": 0.9}]
        self.assertEqual(suggest_fouls(incident(stops=False), late), [])

    def test_replays_are_ignored(self):
        match = incident()
        for frame in match.frames:
            frame.shot = "replay"
        self.assertEqual(suggest_fouls(match, WHISTLE), [])


if __name__ == "__main__":
    unittest.main()
