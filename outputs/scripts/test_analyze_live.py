import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import cv2
    import numpy as np

    import analyze_live
except ImportError as error:  # openvino/lap are only present in the vision environment
    raise unittest.SkipTest(f"live analysis dependencies missing: {error}") from error

GRASS, RED, WHITE, BLACK = (40, 150, 45), (30, 30, 210), (235, 235, 235), (15, 15, 15)


def pitch(players):
    """1280x720 textured grass with a stand above it and one solid-shirt player per (x, y, colour)."""
    texture = np.random.default_rng(1).integers(0, 40, (720, 1280, 3), dtype=np.uint8)
    frame = texture + np.array(GRASS, np.uint8)
    frame[:200] = (90, 90, 90)
    boxes = []
    for x, y, colour in players:
        frame[y : y + 80, x : x + 30] = colour
        boxes.append([x, y, x + 30, y + 80])
    return frame, np.asarray(boxes, np.float64)


def marked(marker, frame, index, boxes):
    return marker.process(frame, index, boxes, np.zeros(len(boxes), np.int32), np.full(len(boxes), 0.8))


class LiveAnalysisTests(unittest.TestCase):
    def test_only_people_standing_on_grass_are_marked(self):
        frame, boxes = pitch([(300, 400, RED), (600, 60, RED)])  # the second one is up in the stand
        observations = marked(analyze_live.FrameMarker(25, 0.15), frame, 0, boxes)
        self.assertEqual([o["boxXYXY"] for o in observations], [[300, 400, 330, 480]])

    def test_two_kits_are_split_and_a_third_colour_is_other(self):
        teams = analyze_live.TeamClassifier(fit_at=(60,))
        frame, boxes = pitch([(100 + 90 * i, 400, RED if i < 5 else WHITE) for i in range(10)] + [(1100, 400, BLACK)])
        for _ in range(8):
            for index, box in enumerate(boxes[:10]):
                teams.add(f"P{index}", analyze_live.shirt_feature(frame, box))
        teams.add("referee", analyze_live.shirt_feature(frame, boxes[10]))
        teams.fit()
        self.assertEqual({teams.team(f"P{i}") for i in range(5)}, {"team-a"})
        self.assertEqual({teams.team(f"P{i}") for i in range(5, 10)}, {"team-b"})
        self.assertEqual(teams.team("referee"), "unknown")

    def test_ids_survive_a_camera_pan_and_are_not_reused_after_a_cut(self):
        marker = analyze_live.FrameMarker(25, 0.15)
        rng = np.random.default_rng(1)
        texture = rng.integers(0, 40, (720, 2000, 3), dtype=np.uint8) + np.array(GRASS, np.uint8)
        ids = []
        for index in range(4):  # the camera pans 60 px per frame, twice a player's width
            frame = texture[:, index * 60 : index * 60 + 1280].copy()
            x = 700 - index * 60
            frame[400:480, x : x + 30] = RED
            ids.append(marked(marker, frame, index, np.array([[x, 400, x + 30, 480]], np.float64))[0]["id"])
        self.assertEqual(len(set(ids)), 1, ids)

        close_up = np.full((720, 1280, 3), (200, 60, 30), np.uint8)
        self.assertEqual(marked(marker, close_up, 4, np.array([[500, 200, 700, 700]], np.float64)), [])  # not tracked
        self.assertEqual(marker.shot_type, "tight")
        frame = texture[:, :1280].copy()
        frame[400:480, 700:730] = RED
        back = marked(marker, frame, 5, np.array([[700, 400, 730, 480]], np.float64))[0]["id"]
        self.assertEqual(marker.shot, 3)
        self.assertNotEqual(back, ids[0])

    def test_a_fast_player_keeps_their_id_but_another_kit_does_not_take_it(self):
        def ids_after_a_jump(second_colour):
            marker = analyze_live.FrameMarker(25, 0.15)
            ids = []
            for index, (x, colour) in enumerate(((300, RED), (390, second_colour))):  # no box overlap
                frame, boxes = pitch([(x, 400, colour)])
                ids.append(marked(marker, frame, index, boxes)[0]["id"])
            return ids

        first, second = ids_after_a_jump(RED)
        self.assertEqual(first, second)
        first, second = ids_after_a_jump(WHITE)
        self.assertNotEqual(first, second)

    def test_a_still_camera_is_not_slow_motion_but_repeated_frames_are(self):
        rng = np.random.default_rng(2)

        def flags(frames):
            marker = analyze_live.FrameMarker(25, 0.15)
            result = []
            for frame in frames:
                marker.camera_change(frame)
                result.append(marker.duplicate)
            return result

        def wide(step):  # still camera, one tiny player walking
            frame = np.full((180, 640, 3), GRASS, np.uint8)
            frame[90:96, 100 + step : 103 + step] = RED
            return frame

        self.assertFalse(any(flags([wide(i) for i in range(40)])))
        textured = rng.integers(0, 255, (180, 1200, 3), dtype=np.uint8)
        slow = [textured[:, (i // 2) * 4 : (i // 2) * 4 + 640].copy() for i in range(60)]  # each frame twice
        self.assertGreater(np.mean(flags(slow)[20:]), 0.4)

    def test_decodes_both_yolo_output_layouts(self):
        detector = analyze_live.Detector.__new__(analyze_live.Detector)
        detector.scale = 0.5
        end_to_end = np.array([[[10, 20, 30, 60, 0.9, 0], [10, 20, 30, 60, 0.9, 2], [1, 1, 4, 4, 0.05, 32]]], np.float32)
        anchors = np.zeros((1, 84, 100), np.float32)
        for column, score in ((0, 0.9), (1, 0.8)):  # two overlapping anchors for one person
            anchors[0, :4, column] = (20, 40, 20, 40)
            anchors[0, 4, column] = score
        for raw in (end_to_end, anchors):
            boxes, classes, scores = detector.decode(raw, 0.15, 0.15)
            self.assertEqual(boxes.tolist(), [[20, 40, 60, 120]])
            self.assertEqual(classes.tolist(), [0])
            self.assertAlmostEqual(scores[0], 0.9, places=5)


if __name__ == "__main__":
    unittest.main()
