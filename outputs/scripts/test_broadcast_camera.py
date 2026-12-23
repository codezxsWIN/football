import unittest

import cv2
import numpy as np

from broadcast_camera import (
    HybridHomographyTracker,
    build_player_mask,
    classify_shot,
    estimate_frame_delta_homography,
)


def make_textured_pitch_frame(width: int = 320, height: int = 180, shift_x: int = 0, shift_y: int = 0) -> np.ndarray:
    """Create a synthetic green pitch frame with crisp white lines/corners for optical-flow tests."""
    rng = np.random.default_rng(42)
    base = np.zeros((height + 40, width + 40, 3), dtype=np.uint8)
    # Green turf in BGR (H~60, S~150, V~120)
    base[:, :] = (45, 130, 50)
    # Add subtle textured mowing grid & white field lines so Shi-Tomasi corners lock reliably
    noise = rng.integers(-12, 13, size=base.shape, dtype=np.int16)
    base = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for x in range(20, width + 20, 40):
        cv2.line(base, (x, 10), (x, height + 30), (235, 240, 235), 2)
    for y in range(20, height + 20, 40):
        cv2.line(base, (10, y), (width + 30, y), (235, 240, 235), 2)
    cv2.circle(base, (width // 2 + 20, height // 2 + 20), 28, (240, 245, 240), 2)
    x0, y0 = 20 + shift_x, 20 + shift_y
    return base[y0:y0 + height, x0:x0 + width].copy()


class BroadcastCameraTests(unittest.TestCase):
    def test_shot_classifier_distinguishes_wide_tight_graphics_and_replay(self):
        wide_frame = make_textured_pitch_frame()
        wide_boxes = [[40 + i * 20, 60, 52 + i * 20, 92] for i in range(8)]
        wide = classify_shot(wide_frame, wide_boxes)
        self.assertEqual(wide["shotType"], "wide")
        self.assertTrue(wide["projectable"])

        tight_boxes = [[100, 20, 175, 155], [200, 30, 260, 145]]
        tight = classify_shot(wide_frame, tight_boxes)
        self.assertEqual(tight["shotType"], "tight")
        self.assertFalse(tight["projectable"])

        graphics_frame = np.full((180, 320, 3), (35, 25, 90), dtype=np.uint8)
        graphics = classify_shot(graphics_frame, [])
        self.assertEqual(graphics["shotType"], "graphics")
        self.assertFalse(graphics["projectable"])

        replay = classify_shot(wide_frame, wide_boxes, replay_transition_active=True)
        self.assertEqual(replay["shotType"], "replay")
        self.assertFalse(replay["projectable"])

    def test_player_mask_excludes_player_boxes_from_flow(self):
        mask = build_player_mask((100, 200), [[50, 40, 70, 80]], padding_px=5)
        self.assertEqual(mask[60, 60], 0)
        self.assertEqual(mask[36, 46], 0)
        self.assertEqual(mask[5, 5], 255)

    def test_hybrid_homography_tracks_pan_and_reanchors_to_prevent_drift(self):
        f0 = make_textured_pitch_frame(shift_x=0, shift_y=0)
        f1 = make_textured_pitch_frame(shift_x=6, shift_y=0)
        f2 = make_textured_pitch_frame(shift_x=12, shift_y=0)

        h0 = np.array([[0.3, 0.0, 10.0], [0.0, 0.3, 10.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        anchor_calls = []

        def anchor_fn(_frame):
            anchor_calls.append(1)
            return h0.copy()

        tracker = HybridHomographyTracker(
            initial_homography=h0,
            reanchor_interval=2,
            max_drift_px=5.0,
            min_flow_inliers=8,
            anchor_fn=anchor_fn,
        )
        wide_boxes = [[20 + i * 25, 70, 32 + i * 25, 100] for i in range(6)]
        s0 = tracker.update(f0, wide_boxes)
        self.assertEqual(s0.homography_source, "initial-anchor")
        self.assertTrue(s0.projectable)

        s1 = tracker.update(f1, wide_boxes)
        self.assertEqual(s1.homography_source, "optical-flow")
        self.assertGreaterEqual(s1.flow_inliers, 8)
        # Camera panned right by +6 px -> a pixel shifted -6 in f1 should map near original pitch x
        p0 = h0 @ np.array([160.0, 90.0, 1.0])
        p1 = s1.homography @ np.array([154.0, 90.0, 1.0])
        p0 /= p0[2]
        p1 /= p1[2]
        self.assertLess(abs(p1[0] - p0[0]), 0.6)

        # Frame 2 hits reanchor_interval=2 -> re-anchors and resets drift to 0
        s2 = tracker.update(f2, wide_boxes)
        self.assertEqual(s2.homography_source, "anchor")
        self.assertEqual(s2.estimated_drift_px, 0.0)
        self.assertEqual(len(anchor_calls), 1)

    def test_luma_cut_resets_homography_when_no_anchor_available(self):
        f0 = make_textured_pitch_frame()
        cut_frame = np.full_like(f0, 250)
        h0 = np.eye(3, dtype=np.float64)
        tracker = HybridHomographyTracker(initial_homography=h0, anchor_fn=None)
        wide_boxes = [[20 + i * 25, 70, 32 + i * 25, 100] for i in range(6)]
        self.assertTrue(tracker.update(f0, wide_boxes).projectable)
        s_cut = tracker.update(cut_frame, [])
        self.assertTrue(s_cut.luma_cut)
        self.assertFalse(s_cut.projectable)
        self.assertIsNone(s_cut.homography)

    def test_optical_flow_recovers_translation_with_player_masked_out(self):
        f0 = make_textured_pitch_frame(shift_x=0, shift_y=0)
        f1 = make_textured_pitch_frame(shift_x=5, shift_y=0)
        # Paint a moving bright player blob in the center that moves opposite to camera
        cv2.rectangle(f0, (140, 70), (165, 115), (0, 0, 255), -1)
        cv2.rectangle(f1, (175, 70), (200, 115), (0, 0, 255), -1)
        g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
        mask = build_player_mask(g0.shape, [[140, 70, 165, 115], [175, 70, 200, 115]], padding_px=6)
        delta_h, inliers, err = estimate_frame_delta_homography(g0, g1, mask, min_inliers=8)
        self.assertIsNotNone(delta_h)
        self.assertGreaterEqual(inliers, 8)
        self.assertLess(err, 1.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
