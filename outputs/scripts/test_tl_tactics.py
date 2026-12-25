import math
import unittest

from touchline import tactics
from touchline.schema import Ball, Frame, Match, Player

FPS = 25

PASSING_PLAYERS = {
    "ka": ("team-a", "goalkeeper", (3.0, 34.0)),
    "a1": ("team-a", "player", (20.0, 34.0)),
    "a2": ("team-a", "player", (35.0, 34.0)),
    "a3": ("team-a", "player", (50.0, 40.0)),
    "kb": ("team-b", "goalkeeper", (102.0, 34.0)),
    "b1": ("team-b", "player", (60.0, 30.0)),
    "b2": ("team-b", "player", (75.0, 50.0)),
}


def ball_script(*steps):
    """Ball positions per frame from ("hold", player, s) and ("move", from, to, s) steps."""
    positions = []
    for kind, *args in steps:
        if kind == "hold":
            player, seconds = args
            x, y = PASSING_PLAYERS[player][2]
            positions += [(x + 0.5, y)] * int(seconds * FPS)
        else:
            a, b, seconds = args
            (x1, y1), (x2, y2) = PASSING_PLAYERS[a][2], PASSING_PLAYERS[b][2]
            n = int(seconds * FPS)
            positions += [(x1 + (x2 - x1) * i / n, y1 + (y2 - y1) * i / n) for i in range(n)]
    return positions


SEQUENCE = (("hold", "a1", 1), ("move", "a1", "a2", 0.6), ("hold", "a2", 1), ("move", "a2", "a3", 0.6),
            ("hold", "a3", 1), ("move", "a3", "b1", 0.6), ("hold", "b1", 1))


def passing_match(steps=SEQUENCE, *, state="observed", dead=(), calibrated=True):
    frames = []
    for i, xy in enumerate(ball_script(*steps)):
        players = [Player(pid, team=team, role=role, xy=pos) for pid, (team, role, pos) in PASSING_PLAYERS.items()]
        frames.append(Frame(index=i, time=i / FPS, players=players, ball=Ball(xy=xy, state=state), shot="wide",
                            live=i not in dead))
    return Match(fps=FPS, frames=frames, calibrated=calibrated)


FOUR_FOUR_TWO = [(18, 10), (20, 25), (21, 43), (22, 58), (40, 10), (40, 26), (40, 42), (40, 58), (56, 27), (56, 41)]
FOUR_THREE_THREE = [(25, 12), (25, 27), (25, 41), (25, 56), (42, 20), (42, 34), (42, 48), (60, 12), (60, 34), (60, 56)]


def shape_match(layout_a, layout_b, seconds=4):
    """Static layouts given as if each team attacks +x; team-b is rotated to attack -x."""
    players = [Player("ka", team="team-a", role="goalkeeper", xy=(4.0, 34.0)),
               Player("kb", team="team-b", role="goalkeeper", xy=(101.0, 34.0))]
    players += [Player(f"a{i}", team="team-a", xy=(float(x), float(y))) for i, (x, y) in enumerate(layout_a)]
    players += [Player(f"b{i}", team="team-b", xy=(105.0 - x, 68.0 - y)) for i, (x, y) in enumerate(layout_b)]
    frames = [Frame(index=i, time=i / FPS, players=players, shot="wide") for i in range(seconds * FPS)]
    return Match(fps=FPS, frames=frames, calibrated=True)


class PossessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = tactics.analyse(passing_match())

    def test_passes_and_turnover(self):
        self.assertEqual([(p["from"], p["to"], p["team"]) for p in self.result["passes"]],
                         [("a1", "a2", "team-a"), ("a2", "a3", "team-a")])
        self.assertAlmostEqual(self.result["passes"][0]["lengthM"], 15.0, delta=0.01)
        self.assertEqual([t["team"] for t in self.result["turnovers"]], ["team-b"])
        for item in self.result["passes"] + self.result["turnovers"]:
            self.assertTrue(0 < item["confidence"] <= 1)

    def test_possession_chains_and_network(self):
        value = self.result["possession"]["value"]
        self.assertAlmostEqual(value["team-a"] + value["team-b"], 100.0)
        self.assertGreater(value["team-a"], 75)
        self.assertEqual([(c["team"], c["passes"]) for c in self.result["chains"]], [("team-a", 2), ("team-b", 0)])
        network = self.result["passNetwork"]["team-a"]
        self.assertEqual({(e["from"], e["to"], e["count"]) for e in network["edges"]},
                         {("a1", "a2", 1), ("a2", "a3", 1)})
        self.assertEqual({n["id"]: n["passes"] for n in network["nodes"]}, {"a1": 1, "a2": 1, "a3": 0})

    def test_events_are_candidates(self):
        events = self.result["events"]
        self.assertEqual([e["type"] for e in events], ["pass", "pass", "turnover"])
        self.assertTrue(all(e["status"] == "candidate" and e["sources"] == ["tactics"] for e in events))

    def test_ppda_counts_passes_per_turnover_won(self):
        ppda = self.result["ppda"]["team-b"]
        self.assertEqual(ppda["value"], 2.0)
        self.assertLess(ppda["confidence"], 0.2)
        self.assertIn("turnovers", ppda["note"])
        self.assertIsNone(self.result["ppda"]["team-a"]["value"])

    def test_interpolated_ball_lowers_confidence(self):
        result = tactics.analyse(passing_match(state="interpolated"))
        self.assertEqual(len(result["passes"]), 2)
        self.assertLess(result["passes"][0]["confidence"], self.result["passes"][0]["confidence"])

    def test_brief_touch_is_not_possession(self):
        steps = (("hold", "a1", 1), ("move", "a1", "b1", 0.6), ("hold", "b1", 0.12), ("move", "b1", "a2", 0.6),
                 ("hold", "a2", 1))
        result = tactics.analyse(passing_match(steps))
        self.assertEqual(result["turnovers"], [])
        self.assertEqual([(p["from"], p["to"]) for p in result["passes"]], [("a1", "a2")])

    def test_nothing_is_inferred_across_a_stoppage(self):
        steps = (("hold", "a1", 1), ("move", "a1", "b1", 2), ("hold", "b1", 1))
        result = tactics.analyse(passing_match(steps, dead=range(30, 70)))
        self.assertEqual(result["turnovers"], [])
        self.assertEqual(len(result["chains"]), 2)

    def test_uncalibrated_match_reports_unavailable(self):
        result = tactics.analyse(passing_match(calibrated=False))
        self.assertFalse(result["available"])
        self.assertIsNone(result["possession"]["value"])
        self.assertIsNone(result["pitchControl"]["value"])
        self.assertEqual(result["events"], [])


class ShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = tactics.analyse(shape_match(FOUR_FOUR_TWO, FOUR_THREE_THREE))

    def test_line_height_width_and_compactness_without_ball(self):
        self.assertTrue(self.result["available"])
        self.assertIsNone(self.result["possession"]["value"])
        self.assertEqual(self.result["lineHeight"]["team-a"]["value"], 20.0)
        self.assertEqual(self.result["lineHeight"]["team-b"]["value"], 25.0)
        self.assertEqual(self.result["backLineWidth"]["team-a"]["value"], 48.0)
        self.assertEqual(self.result["backLineWidth"]["team-b"]["value"], 44.0)
        cx = sum(x for x, _ in FOUR_FOUR_TWO) / 10
        cy = sum(y for _, y in FOUR_FOUR_TWO) / 10
        expected = sum(math.hypot(x - cx, y - cy) for x, y in FOUR_FOUR_TWO) / 10
        self.assertAlmostEqual(self.result["compactness"]["team-a"]["value"], expected, delta=0.01)
        self.assertEqual(self.result["series"]["time"], [0, 1, 2, 3])
        self.assertEqual(self.result["series"]["team-a"]["lineHeight"], [20.0] * 4)

    def test_formation(self):
        self.assertEqual(self.result["formation"]["team-a"]["value"], "4-4-2")
        self.assertEqual(self.result["formation"]["team-b"]["value"], "4-3-3")

    def test_too_few_players_gives_no_formation_or_shape(self):
        result = tactics.analyse(shape_match(FOUR_FOUR_TWO[:6], FOUR_THREE_THREE))
        self.assertIsNone(result["formation"]["team-a"]["value"])
        self.assertIsNone(result["lineHeight"]["team-a"]["value"])
        self.assertEqual(result["formation"]["team-a"]["confidence"], 0.0)

    def test_pitch_control_is_symmetric_for_mirrored_teams(self):
        control = tactics.analyse(shape_match(FOUR_FOUR_TWO, FOUR_FOUR_TWO))["pitchControl"]
        self.assertAlmostEqual(control["value"]["team-a"], 0.5, delta=0.02)
        self.assertEqual((len(control["grid"]), len(control["grid"][0])), (14, 21))
        self.assertGreater(control["grid"][7][2], 0.9)  # team-a own half
        self.assertLess(control["grid"][7][18], 0.1)
        self.assertLessEqual(control["confidence"], 0.6)


if __name__ == "__main__":
    unittest.main()
