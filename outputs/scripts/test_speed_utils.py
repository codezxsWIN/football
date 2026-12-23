import unittest

from speed_utils import (
    PixelROI,
    compute_pitch_roi,
    detection_stride,
    generate_tiles,
    interpolate_frame_observations,
    merge_tile_detections_nms,
)


class SpeedUtilsTests(unittest.TestCase):
    def test_compute_pitch_roi_crops_to_in_pitch_region(self):
        # Projector maps u in [100, 900], v in [200, 500] onto [0, 105] x [0, 68]
        def proj(u, v):
            return [(u - 100.0) / 800.0 * 105.0, (v - 200.0) / 300.0 * 68.0]

        roi = compute_pitch_roi(proj, 1000, 600, margin_px=20, grid_step_px=10)
        self.assertGreater(roi.x1, 50)
        self.assertLess(roi.x2, 950)
        self.assertGreater(roi.y1, 100)
        self.assertLess(roi.y2, 560)

    def test_tiling_and_nms_deduplicate_overlapping_boxes(self):
        tiles = generate_tiles(PixelROI(0, 0, 1000, 500), rows=1, cols=2, overlap_fraction=0.1)
        self.assertEqual(len(tiles), 2)
        self.assertGreater(tiles[0].x2, tiles[1].x1)

        merged = merge_tile_detections_nms([
            {"classId": 0, "confidence": 0.9, "boxXYXY": [480, 100, 520, 200]},
            {"classId": 0, "confidence": 0.7, "boxXYXY": [482, 102, 518, 198]},
            {"classId": 32, "confidence": 0.6, "boxXYXY": [482, 102, 518, 198]},
        ], iou_threshold=0.5)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["confidence"], 0.9)

    def test_detection_stride_and_keyframe_interpolation_respects_gap_and_shot_boundary(self):
        self.assertEqual(detection_stride(25.0, 5.0), 5)
        self.assertEqual(detection_stride(25.0, None), 1)

        f0 = {
            "frameIndex": 0, "timeSeconds": 0.0, "cameraShotId": "shot-1",
            "observations": [{
                "id": "P0001", "class": "person", "className": "person", "confidence": 0.9,
                "boxXYXY": [10, 20, 30, 60], "imageGroundPoint": [20.0, 60.0], "teamCluster": "team-a",
                "projection": {
                    "status": "projected", "cameraModel": "fixed", "calibrationVersion": "v1",
                    "imagePoint": {"u": 20.0, "v": 60.0}, "pitchPointMetres": {"x": 10.0, "y": 20.0},
                    "sensitivityMetresPerPixel": 0.2,
                },
            }],
        }
        f5 = {
            "frameIndex": 5, "timeSeconds": 0.2, "cameraShotId": "shot-1",
            "observations": [{
                "id": "P0001", "class": "person", "className": "person", "confidence": 0.8,
                "boxXYXY": [20, 20, 40, 60], "imageGroundPoint": [30.0, 60.0], "teamCluster": "team-a",
                "projection": {
                    "status": "projected", "cameraModel": "fixed", "calibrationVersion": "v1",
                    "imagePoint": {"u": 30.0, "v": 60.0}, "pitchPointMetres": {"x": 12.0, "y": 20.0},
                    "sensitivityMetresPerPixel": 0.3,
                },
            }],
        }
        mid = interpolate_frame_observations(f0, f5, 2, 0.1, max_gap_seconds=0.25)
        self.assertEqual(mid["detectionMode"], "interpolated")
        self.assertEqual(len(mid["observations"]), 1)
        obs = mid["observations"][0]
        self.assertEqual(obs["trackState"], "interpolated")
        self.assertAlmostEqual(obs["projection"]["pitchPointMetres"]["x"], 11.0, places=5)

        # Gap > max_gap_seconds must refuse to interpolate
        too_far = interpolate_frame_observations(f0, {**f5, "timeSeconds": 1.0}, 10, 0.5, max_gap_seconds=0.25)
        self.assertEqual(too_far["observations"], [])

        # Crossing camera shot boundary must refuse to interpolate
        diff_shot = interpolate_frame_observations(f0, {**f5, "cameraShotId": "shot-2"}, 2, 0.1, max_gap_seconds=0.25)
        self.assertEqual(diff_shot["observations"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
