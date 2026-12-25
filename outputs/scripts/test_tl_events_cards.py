import unittest

import numpy as np

from touchline.events.cards import apply_second_yellow, detect_card_colour, detect_raised_cards, raised_card_events
from touchline.schema import make_event


def yellow(t, *, team="team-a", player=None, jersey=None, confidence=0.8):
    evidence = {"colour": "yellow"}
    if jersey is not None:
        evidence["jerseyNumber"] = jersey
    return make_event("card", int(t * 25), t, team=team, player_id=player, confidence=confidence,
                      evidence=evidence, sources=["broadcast_graphics"])


def reds(events):
    return [e for e in apply_second_yellow(events) if e["type"] == "red_card"]


class Ledger(unittest.TestCase):
    def test_second_yellow_by_player_id(self):
        events = [yellow(100, player="7"), yellow(2000, player="7", confidence=0.5)]
        [red] = reds(events)
        self.assertTrue(red["evidence"]["secondYellow"])
        self.assertEqual((red["team"], red["player_id"], red["status"]), ("team-a", "7", "candidate"))
        self.assertAlmostEqual(red["confidence"], 0.4)
        self.assertEqual(len(apply_second_yellow(events)), 3)

    def test_second_yellow_by_jersey_number_needs_same_team(self):
        self.assertEqual(len(reds([yellow(100, jersey=5), yellow(900, jersey=5)])), 1)
        self.assertEqual(reds([yellow(100, jersey=5), yellow(900, team="team-b", jersey=5)]), [])
        self.assertEqual(reds([yellow(100, team=None, jersey=5), yellow(900, team=None, jersey=5)]), [])

    def test_repeats_of_one_booking_and_other_players_do_not_count(self):
        self.assertEqual(reds([yellow(100, player="7"), yellow(130, player="7")]), [])
        self.assertEqual(reds([yellow(100, player="7"), yellow(900, player="8")]), [])
        self.assertEqual(reds([yellow(100, team=None), yellow(900, team=None)]), [])

    def test_existing_red_is_not_duplicated(self):
        red = make_event("card", 22500, 900, team="team-a", player_id="7", confidence=0.9,
                         evidence={"colour": "red"}, sources=["broadcast_graphics"])
        self.assertEqual(reds([yellow(100, player="7"), yellow(900, player="7"), red]), [])


class Colour(unittest.TestCase):
    def patch(self, bgr):
        return np.full((30, 20, 3), bgr, np.uint8)

    def test_card_colour(self):
        for bgr, expected in (((0, 220, 250), "yellow"), ((20, 20, 215), "red"), ((60, 140, 60), None),
                              ((200, 200, 200), None), ((0, 130, 255), None)):
            colour, confidence = detect_card_colour(self.patch(bgr))
            self.assertEqual(colour, expected, bgr)
            self.assertEqual(confidence > 0, expected is not None)
        self.assertEqual(detect_card_colour(np.zeros((0, 0, 3), np.uint8)), (None, 0.0))

    def scene(self, card=None, kit=(30, 30, 30)):
        frame = np.full((400, 400, 3), (50, 120, 50), np.uint8)
        frame[120:300, 170:230] = kit  # referee box 60 x 180
        if card is not None:
            frame[100:117, 215:227] = card
        return frame, [(170, 120, 230, 300)]

    def test_raised_card(self):
        for bgr, expected in (((0, 225, 250), "yellow"), ((15, 15, 220), "red")):
            [hit] = detect_raised_cards(*self.scene(bgr))
            self.assertEqual(hit["colour"], expected)
            self.assertLessEqual(hit["confidence"], 0.4)
        frame, boxes = self.scene((15, 15, 220))
        [event] = raised_card_events(frame, boxes, 50, 2.0)
        self.assertEqual((event["type"], event["evidence"]["colour"], event["status"]), ("card", "red", "candidate"))

    def test_no_card_or_referee_wearing_the_colour(self):
        self.assertEqual(detect_raised_cards(*self.scene()), [])
        self.assertEqual(detect_raised_cards(*self.scene((0, 225, 250), kit=(0, 225, 250))), [])
        self.assertEqual(detect_raised_cards(self.scene((0, 225, 250))[0], []), [])


if __name__ == "__main__":
    unittest.main()
