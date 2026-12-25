import unittest

try:
    import numpy as np

    from touchline.tracker import PlayerTracker
except ImportError:
    PlayerTracker = None


def box(x, y=200, height=80):
    return [x, y, x + 30, y + height]


@unittest.skipIf(PlayerTracker is None, "numpy and lap are not installed")
class PlayerTrackerTests(unittest.TestCase):
    RED, WHITE = (40, 200, 160), (80, 128, 128)

    def run_frames(self, tracker, frames, score=0.8, colours=None):
        ids = []
        for index, boxes in enumerate(frames):
            kit = None if colours is None else [np.array(c, float) for c in colours[index]]
            ids.append(tracker.update(np.array(boxes, float).reshape(-1, 4), np.full(len(boxes), score), colours=kit))
        return ids

    def test_players_crossing_in_different_kits_keep_their_ids(self):
        frames = [[box(200 + 6 * i), box(440 - 6 * i)] for i in range(40)]
        ids = self.run_frames(PlayerTracker(25), frames, colours=[[self.RED, self.WHITE]] * 40)
        self.assertEqual(set(map(tuple, ids)), {(1, 2)})

    def test_a_player_hidden_for_a_second_returns_with_the_same_id(self):
        frames = [[box(200 + 3 * i)] if not 30 <= i < 55 else [] for i in range(80)]
        ids = self.run_frames(PlayerTracker(25), frames)
        self.assertEqual({i[0] for i in ids if i}, {1})

    def test_a_player_elsewhere_after_a_gap_is_somebody_else(self):
        frames = [[box(200)]] * 30 + [[]] * 10 + [[box(600)]] * 10
        ids = self.run_frames(PlayerTracker(25), frames)
        self.assertEqual(ids[-1], [2])

    def test_weak_detections_earn_an_id_only_by_persisting(self):
        tracker = PlayerTracker(25, weak_hits=10)
        ids = self.run_frames(tracker, [[box(200)]] * 12, score=0.35)
        self.assertEqual(ids[:9], [[None]] * 9)
        self.assertEqual(ids[9:], [[1]] * 3)
        flicker = self.run_frames(PlayerTracker(25, weak_hits=10), [[box(200)]] * 3 + [[]] * 5 + [[box(200)]] * 3, score=0.35)
        self.assertTrue(all(i in ([None], []) for i in flicker))
        self.assertEqual(self.run_frames(PlayerTracker(25), [[box(200)]] * 3, score=0.15), [[None]] * 3)

    def test_camera_motion_is_followed_and_ids_are_not_reused_after_a_cut(self):
        tracker = PlayerTracker(25)
        ids = [tracker.update(np.array([box(600 - 60 * i)], float), np.array([0.8]), shift=(-60.0, 0.0) if i else (0.0, 0.0)) for i in range(6)]
        self.assertEqual(ids, [[1]] * 6)
        tracker.drop_tracks()
        self.assertEqual(tracker.update(np.array([box(300)], float), np.array([0.8])), [2])


if __name__ == "__main__":
    unittest.main()
