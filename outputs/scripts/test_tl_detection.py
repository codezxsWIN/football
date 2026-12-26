import copy
import unittest

import numpy as np

try:
    import cv2
    import lap

    from touchline import ball, identity, motmetrics, roles, shots
    from touchline.calibration import LANDMARKS, Calibration, pitch_zone
except ImportError:
    cv2 = None


def person(track, box, team=None, xy=None):
    observation = {"id": track, "class": "person", "boxXYXY": list(box), "confidence": 0.8, "teamCluster": team}
    if xy:
        observation["projection"] = {"status": "projected", "pitchPointMetres": {"x": xy[0], "y": xy[1]}, "sigmaMetres": 0.5}
    return observation


def ball_box(x, y=300, confidence=0.6):
    return {"id": "B0001", "class": "ball", "boxXYXY": [x - 5, y - 5, x + 5, y + 5], "confidence": confidence, "trackState": "observed"}


def frame(index, observations, fps=25, **extra):
    return {"frameIndex": index, "timeSeconds": index / fps, "cameraShotId": "shot-1", "observations": observations, "events": [], **extra}


@unittest.skipIf(cv2 is None, "OpenCV and lap are not installed")
class CalibrationTests(unittest.TestCase):
    # A camera looking straight down: 10 px per metre, image y grows towards the near touchline.
    IMAGE = [(100, 780), (1150, 780), (1150, 100), (100, 100)]
    PITCH = [(0, 0), (105, 0), (105, 68), (0, 68)]

    def test_clicked_landmarks_give_metres_with_an_uncertainty(self):
        calibration = Calibration.from_points(self.IMAGE, self.PITCH)
        (x, y), sigma = calibration.locate(625, 440, pixel_sigma=4)
        self.assertAlmostEqual(x, 52.5, places=3)
        self.assertAlmostEqual(y, 34.0, places=3)
        self.assertGreaterEqual(sigma, 0.5)  # four points cannot prove less than the assumed error
        with self.assertRaises(ValueError):
            Calibration.from_points([(0, 0), (1, 1), (2, 2), (3, 3)], self.PITCH)
        self.assertEqual(LANDMARKS["centre-spot"], (52.5, 34.0))
        self.assertEqual([pitch_zone(p) for p in ((50, 30), (50, -3), (50, -20))], ["on", "touchline", "off"])

    def test_a_moving_camera_follows_the_pan_and_stops_at_a_cut(self):
        calibration = Calibration.from_points(self.IMAGE, self.PITCH, moving=True)
        rng = np.random.default_rng(3)
        texture = cv2.GaussianBlur(rng.integers(0, 255, (900, 1700, 3), dtype=np.uint8), (5, 5), 0)
        for step in range(4):
            calibration.follow(texture[:900, step * 20 : step * 20 + 1280], np.zeros((0, 4)))
        x, y = calibration.project(625 - 60, 440)  # the centre spot has moved 60 px left
        self.assertAlmostEqual(x, 52.5, delta=0.3)
        self.assertGreater(calibration.drift, 0)
        calibration.cut()
        self.assertIsNone(calibration.project(625, 440))


@unittest.skipIf(cv2 is None, "OpenCV and lap are not installed")
class IdentityTests(unittest.TestCase):
    def test_a_broken_track_is_relinked_but_not_across_kits(self):
        def run(second_team):
            records = [frame(i, [person("P1", (100 + 2 * i, 200, 130 + 2 * i, 280), "team-a")]) for i in range(30)]
            records += [frame(30 + i, []) for i in range(10)]
            records += [frame(40 + i, [person("P2", (180 + 2 * i, 200, 210 + 2 * i, 280), second_team)]) for i in range(30)]
            id_map, links = identity.relink(records, {}, 25)
            identity.apply_id_map(records, id_map)
            return id_map, links, records

        id_map, links, records = run("team-a")
        self.assertEqual(id_map, {"P2": "P1"})
        self.assertTrue(0 < links[0]["confidence"] < 1)
        self.assertEqual(records[-1]["observations"][0]["originalId"], "P2")
        self.assertEqual(run("team-b")[0], {})

    def test_a_track_that_changes_shirt_is_split_and_events_follow(self):
        shirts = ["team-a"] * 60 + ["team-b"] * 60
        records = [frame(i, [person("P0007", (100, 200, 130, 280)) | {"shirt": shirt}]) for i, shirt in enumerate(shirts)]
        records[100]["events"] = [{"type": "pass", "players": ["P0007", "P0007"]}]
        records[20]["observations"][0]["shirt"] = "team-b"  # one odd frame must not split anything
        teams, created = identity.split_team_changes(records, lambda o: o["shirt"], 25)
        self.assertEqual(created, {"P0008": "P0007"})
        self.assertEqual(teams, {"P0007": "team-a", "P0008": "team-b"})
        self.assertEqual({r["observations"][0]["id"] for r in records[:55]}, {"P0007"})
        self.assertEqual({r["observations"][0]["id"] for r in records[65:]}, {"P0008"})
        self.assertEqual(records[100]["events"][0]["players"], ["P0008", "P0008"])


@unittest.skipIf(cv2 is None, "OpenCV and lap are not installed")
class BallTests(unittest.TestCase):
    def test_outliers_are_dropped_and_short_gaps_are_filled_and_flagged(self):
        records = [frame(i, [person("P1", (0, 0, 20, 60)), ball_box(100 + 10 * i)]) for i in range(20)]
        records[5]["observations"][1] = ball_box(900, 700)  # one wild detection
        for i in (10, 11, 12):
            records[i]["observations"].pop(1)
        records += [frame(20 + i, [person("P1", (0, 0, 20, 60))]) for i in range(60)]
        records.append(frame(80, [ball_box(400)]))  # too long a gap to fill
        stats = ball.smooth_and_fill(records, 25)
        self.assertEqual(stats["rejectedDetections"], 1)
        filled = next(o for o in records[11]["observations"] if o["class"] == "ball")
        self.assertEqual(filled["trackState"], "interpolated")
        self.assertLess(filled["confidence"], 0.6)
        self.assertAlmostEqual((filled["boxXYXY"][0] + filled["boxXYXY"][2]) / 2, 210, delta=2)
        self.assertFalse(any(o["class"] == "ball" for r in records[20:80] for o in r["observations"]))
        parked = [frame(i, [person("P1", (0, 0, 20, 60)), ball_box(400)]) for i in range(100)]
        self.assertGreater(ball.smooth_and_fill(parked, 25)["motionlessShare"], 0.9)
        self.assertLess(stats["motionlessShare"], 0.1)


@unittest.skipIf(cv2 is None, "OpenCV and lap are not installed")
class RoleTests(unittest.TestCase):
    def test_positions_and_kit_separate_players_keeper_referee_and_staff(self):
        records = []
        for i in range(100):
            records.append(frame(i, [
                person("player", (0, 0, 10, 30), "team-a", (40 + i * 0.1, 30)),
                person("keeper", (0, 0, 10, 30), "unknown", (3, 34)),
                person("referee", (0, 0, 10, 30), "unknown", (45 + i * 0.1, 40)),
                person("coach", (0, 0, 10, 30), "unknown", (50, -3)),
                person("fan", (0, 0, 10, 30), "unknown", (80, -15)),
            ]))
        result = roles.classify(records, {}, 25)
        self.assertEqual({k: v["role"] for k, v in result.items()},
                         {"player": "player", "keeper": "goalkeeper", "referee": "referee", "coach": "staff", "fan": "other"})
        self.assertTrue(all(0 < v["confidence"] <= 0.95 for v in result.values()))
        roles.apply_roles(records, result)
        self.assertEqual(records[0]["observations"][1]["role"], "goalkeeper")


@unittest.skipIf(cv2 is None, "OpenCV and lap are not installed")
class ShotAndLiveTests(unittest.TestCase):
    def test_shot_types(self):
        self.assertEqual(shots.classify_frame(0.6, [40] * 20, (1920, 1080)), "wide")
        self.assertEqual(shots.classify_frame(0.6, [20] * 20, (4096, 1080)), "panorama")
        self.assertEqual(shots.classify_frame(0.1, [500], (1920, 1080)), "tight")
        self.assertEqual(shots.classify_frame(0.05, [], (1920, 1080), edge_share=0.2), "graphics")

    def test_hidden_scoreboard_and_repeated_frames_mark_replays(self):
        records = [frame(i, [], cameraShotId="a" if i < 100 else "b" if i < 150 else "c", shotType="wide") for i in range(250)]
        overlay = [not 100 <= i < 150 for i in range(250)]
        self.assertEqual([(r["startFrame"], r["endFrame"]) for r in shots.mark_replays(records, overlay, 25)], [(100, 149)])
        self.assertEqual(records[120]["shotType"], "replay")
        slow = [frame(i, [], shotType="wide", duplicateFrame=bool(i % 2)) for i in range(50)]
        self.assertEqual(len(shots.mark_replays(slow, None, 25)), 1)
        # No camera cut: a long enough scoreboard gap still counts, a single missed read or a graphic does not.
        uncut = [frame(i, [], cameraShotId="a", shotType="graphics" if i >= 900 else "wide") for i in range(1000)]
        overlay = [not (100 <= i < 200 or 220 <= i < 270 or i >= 900) for i in range(1000)]
        self.assertEqual([(r["startFrame"], r["endFrame"]) for r in shots.mark_replays(uncut, overlay, 25)], [(100, 199)])

    def test_ball_out_of_play_or_still_is_dead(self):
        def states(path, **extra):
            records = [frame(i, [{**ball_box(0), "projection": {"status": "projected", "pitchPointMetres": {"x": x, "y": y}}}], shotType="wide", **extra)
                       for i, (x, y) in enumerate(path)]
            shots.live_states(records, 25)
            return records[-1]["live"]

        self.assertTrue(states([(20 + i * 0.3, 30) for i in range(60)]))
        self.assertFalse(states([(20, 30)] * 60))
        self.assertFalse(states([(50 + i, -0.2 * i) for i in range(40)]))
        records = [frame(0, [], shotType="replay")]
        shots.live_states(records, 25)
        self.assertIsNone(records[0]["live"])
        gone = [frame(i, [{**ball_box(0), "projection": {"status": "projected", "pitchPointMetres": {"x": 50, "y": -3}}}] if i < 30 else [], shotType="wide")
                for i in range(200)]
        shots.live_states(gone, 25)
        self.assertFalse(gone[-1]["live"])  # went out, then vanished: still dead


@unittest.skipIf(cv2 is None, "OpenCV and lap are not installed")
class MetricTests(unittest.TestCase):
    def test_counts_switches_recall_and_idf1(self):
        truth = [{1: [0, 0, 10, 20], 2: [50, 0, 60, 20]} for _ in range(10)]
        predicted = copy.deepcopy(truth)
        for f in predicted[5:]:
            f["new"] = f.pop(1)  # one identity switch
        predicted[0].pop(2)  # one miss
        result = motmetrics.evaluate(truth, predicted)
        self.assertEqual(result["idSwitches"], 1)
        self.assertAlmostEqual(result["recall"], 19 / 20)
        self.assertEqual(result["precision"], 1.0)
        self.assertAlmostEqual(result["idf1"], 2 * 14 / 39)


if __name__ == "__main__":
    unittest.main()
