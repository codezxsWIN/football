import unittest

from touchline.events.offside import detect_offside, involved_only
from touchline.schema import Ball, Frame, Match, Player

PASS = {"team": "team-a", "from": "p", "to": "a", "startFrame": 0}


def player(pid, team, x, y=30.0, role="player", sigma=0.2):
    return Player(id=pid, team=team, role=role, xy=(x, y), sigma=sigma)


def scene(attacker=90.0, keeper=103.0, defenders=(85.0, 70.0), ball=60.0, mirror=False, sigma=0.2,
          extra=(), with_keeper=True):
    """team-a attacks towards x = 105 (or x = 0 when mirrored)."""
    players = [player("p", "team-a", ball, sigma=sigma), player("a", "team-a", attacker, sigma=sigma),
               player("ka", "team-a", 4.0, role="goalkeeper", sigma=sigma), *extra]
    if with_keeper:
        players.append(player("k", "team-b", keeper, role="goalkeeper", sigma=sigma))
    players += [player(f"d{i}", "team-b", x, sigma=sigma) for i, x in enumerate(defenders)]
    ball_x = ball
    if mirror:
        for p in players:
            p.xy = (105 - p.xy[0], p.xy[1])
        ball_x = 105 - ball
    frame = Frame(index=0, time=0.0, players=players, ball=Ball(xy=(ball_x, 30.0), sigma=sigma), shot="wide")
    return Match(fps=25.0, frames=[frame], calibrated=True)


def flagged(match, passes=(PASS,), **kwargs):
    return {e["player_id"]: e for e in detect_offside(match, list(passes), **kwargs)}


class Geometry(unittest.TestCase):
    def test_clear_offside_both_directions(self):
        for mirror in (False, True):
            event = flagged(scene(mirror=mirror))["a"]
            self.assertEqual(event["type"], "possible_offside")
            self.assertEqual(event["evidence"]["label"], "possible offside")
            self.assertAlmostEqual(event["evidence"]["marginMetres"], 5.0)
            self.assertEqual(event["evidence"]["attackDirection"], -1 if mirror else 1)
            self.assertEqual(event["evidence"]["lineDefender"], "d0")
            self.assertTrue(event["evidence"]["isReceiver"])
            self.assertIn("human", event["evidence"]["note"])
            self.assertTrue(0.8 < event["confidence"] <= 1)
            self.assertEqual((event["status"], event["team"]), ("candidate", "team-a"))

    def test_level_and_onside_are_not_flagged(self):
        for x in (85.0, 84.0):
            self.assertEqual(flagged(scene(attacker=x), min_confidence=0.0), {})
            self.assertEqual(flagged(scene(attacker=x, mirror=True), min_confidence=0.0), {})

    def test_own_half_is_onside(self):
        match = scene(attacker=50.0, defenders=(40.0, 30.0), ball=20.0)
        self.assertEqual(flagged(match, min_confidence=0.0), {})

    def test_goalkeeper_counts(self):
        # With the keeper level with the play, the deepest outfield player is the second-last opponent.
        self.assertIn("a", flagged(scene(attacker=90, keeper=103, defenders=(85, 70))))
        # Keeper has come out: the defender on the line is last and the keeper is second-last.
        match = scene(attacker=90, keeper=85, defenders=(100, 70))
        event = flagged(match)["a"]
        self.assertEqual(event["evidence"]["lineDefender"], "k")
        self.assertEqual(flagged(scene(attacker=90, keeper=95, defenders=(100, 70))), {})

    def test_keeper_out_of_shot_is_assumed_last(self):
        event = flagged(scene(with_keeper=False))["a"]
        self.assertEqual(event["evidence"]["lineDefender"], "d0")
        self.assertEqual(flagged(scene(with_keeper=False, attacker=80.0), min_confidence=0.0), {})

    def test_attacker_must_be_ahead_of_ball(self):
        self.assertEqual(flagged(scene(attacker=90, ball=92), min_confidence=0.0), {})
        event = flagged(scene(attacker=90, ball=88))["a"]
        self.assertAlmostEqual(event["evidence"]["marginMetres"], 2.0)

    def test_non_receiver_beyond_both_is_also_reported(self):
        match = scene(extra=[player("b", "team-a", 92.0, y=10.0), player("c", "team-a", 80.0, y=50.0)])
        events = flagged(match)
        self.assertEqual(set(events), {"a", "b"})
        self.assertFalse(events["b"]["evidence"]["isReceiver"])

    def test_only_the_receiver_is_reported_but_others_are_listed(self):
        match = scene(extra=[player("b", "team-a", 92.0, y=10.0)])
        kept, unplayed = involved_only(detect_offside(match, [PASS]))
        self.assertEqual([e["player_id"] for e in kept], ["a"])
        self.assertEqual(kept[0]["evidence"]["otherPlayersInOffsidePosition"], ["b"])
        self.assertEqual(unplayed, 0)
        kept, unplayed = involved_only(detect_offside(match, [{**PASS, "to": "d0"}]))
        self.assertEqual((kept, unplayed), ([], 1))


class Uncertainty(unittest.TestCase):
    def test_position_uncertainty_lowers_confidence_and_hides_marginal_cases(self):
        sharp = flagged(scene(attacker=86.0, sigma=0.2))["a"]["confidence"]
        vague = flagged(scene(attacker=86.0, sigma=0.9))["a"]["confidence"]
        self.assertGreater(sharp, vague)
        self.assertIn("a", flagged(scene(attacker=85.1, sigma=0.05)))
        self.assertEqual(flagged(scene(attacker=85.1, sigma=2.0)), {})

    def test_timing_error_and_relative_speed_lower_confidence(self):
        def running(attacker_speed, defender_speed):
            match = scene(attacker=86.0)
            template = match.frames[0]
            frames = []
            for index in range(-10, 11):
                players = []
                for p in template.players:
                    speed = attacker_speed if p.id == "a" else defender_speed if p.id == "d0" else 0.0
                    players.append(player(p.id, p.team, p.xy[0] + speed * index / 25, p.xy[1], p.role, p.sigma))
                frames.append(Frame(index=index, time=index / 25, players=players, ball=template.ball, shot="wide"))
            return Match(fps=25.0, frames=frames, calibrated=True)

        still = flagged(running(0, 0), timing_error_s=0.2)["a"]
        moving = flagged(running(4, -2), timing_error_s=0.2)["a"]
        self.assertAlmostEqual(moving["evidence"]["relativeSpeedMps"], 6.0, places=1)
        self.assertTrue(moving["evidence"]["relativeSpeedMeasured"])
        self.assertGreater(still["confidence"], moving["confidence"])
        self.assertGreater(flagged(running(4, -2), timing_error_s=0.0)["a"]["confidence"], moving["confidence"])

    def test_reported_confidence_is_never_below_half(self):
        for x in (85.01, 85.2, 85.5, 86.0, 88.0):
            for event in flagged(scene(attacker=x, sigma=1.0)).values():
                self.assertGreaterEqual(event["confidence"], 0.5)


class Skips(unittest.TestCase):
    def reason(self, match, item=PASS):
        skipped = []
        self.assertEqual(detect_offside(match, [item], skipped=skipped), [])
        return skipped[0]["reason"]

    def test_reasons_are_given(self):
        uncalibrated = scene()
        uncalibrated.calibrated = False
        self.assertIn("not calibrated", self.reason(uncalibrated))
        self.assertIn("1 defender", self.reason(scene(defenders=(85.0,), with_keeper=False)))
        self.assertIn("restart", self.reason(scene(), {**PASS, "restart": "throw_in"}))
        self.assertIn("not in the analysis", self.reason(scene(), {**PASS, "startFrame": 99}))
        replay = scene()
        replay.frames[0].shot = "replay"
        self.assertIn("shot type", self.reason(replay))


if __name__ == "__main__":
    unittest.main()
