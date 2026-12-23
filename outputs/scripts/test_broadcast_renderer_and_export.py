import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from broadcast_renderer import render_broadcast_frame
from export_match import export_all


class BroadcastRendererAndExportTests(unittest.TestCase):
    def test_broadcast_renderer_draws_hud_ellipses_connectors_and_minimap(self):
        frame = np.full((360, 640, 3), (40, 100, 45), dtype=np.uint8)
        record = {
            "frameIndex": 0,
            "timeSeconds": 0.0,
            "observations": [
                {
                    "id": "P0008", "class": "person", "teamCluster": "team-a", "displayName": "Ødegaard",
                    "boxXYXY": [280, 180, 310, 260], "imageGroundPoint": [295.0, 260.0],
                    "projection": {"status": "projected", "pitchPointMetres": {"x": 52.0, "y": 34.0}},
                },
                {
                    "id": "P0002", "class": "person", "teamCluster": "team-b",
                    "boxXYXY": [400, 140, 428, 210], "imageGroundPoint": [414.0, 210.0],
                    "projection": {"status": "projected", "pitchPointMetres": {"x": 60.0, "y": 28.0}},
                },
                {
                    "id": "B0001", "class": "ball", "trackState": "observed",
                    "boxXYXY": [320, 200, 332, 212],
                    "projection": {"status": "projected", "pitchPointMetres": {"x": 54.0, "y": 32.0}},
                },
            ],
        }
        metrics = {
            "confidence": "medium",
            "teamB": {
                "lineHeightMetres": 12.0,
                "backLineWidthMetres": 8.0,
                "backLineConnectors": [
                    {"fromId": "P0002", "toId": "P0008", "distanceMetres": 5.0, "fromPixel": [414.0, 210.0], "toPixel": [295.0, 260.0]},
                ],
            },
            "ball": {"speedKmh": 25.0},
            "playerKinematics": {"P0008": {"speedKmh": 13.0, "vx": 3.5, "vy": 0.5}},
        }
        rendered = render_broadcast_frame(frame, record, metrics, highlighted_track_id="P0008")
        self.assertEqual(rendered.shape, frame.shape)
        self.assertGreater(int(np.abs(rendered.astype(int) - frame.astype(int)).sum()), 10000)

    def test_export_all_writes_csv_parquet_kloppy_floodlight_and_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            analysis_path = root / "analysis.json"
            sample = {
                "schema": "touchline-video-analysis-1.0",
                "source": {"filename": "clip.mp4", "fps": 25.0},
                "processing": {"model": "yolo26s.pt", "tracker": "bytetrack.yaml"},
                "pitch": {"lengthMetres": 105.0, "widthMetres": 68.0, "origin": "top-left"},
                "frameCountProcessed": 10,
                "frames": [
                    {
                        "frameIndex": f,
                        "timeSeconds": f / 25.0,
                        "observations": [
                            {
                                "id": "P0001", "class": "person", "teamCluster": "team-a", "confidence": 0.9,
                                "trackState": "observed", "imageGroundPoint": [100.0, 200.0],
                                "projection": {"status": "projected", "pitchPointMetres": {"x": 20.0 + f * 0.2, "y": 30.0}},
                            },
                            {
                                "id": "P0002", "class": "person", "teamCluster": "team-b", "confidence": 0.85,
                                "trackState": "observed", "imageGroundPoint": [300.0, 200.0],
                                "projection": {"status": "projected", "pitchPointMetres": {"x": 70.0 - f * 0.1, "y": 35.0}},
                            },
                        ],
                    }
                    for f in range(10)
                ],
            }
            analysis_path.write_text(json.dumps(sample), encoding="utf-8")
            out_dir = root / "exports"
            res = export_all(analysis_path, out_dir)
            self.assertEqual(res["frames"], 10)
            for expected in (
                "tracking_frames.csv",
                "player_stats.csv",
                "tracking_frames.parquet",
                "player_stats.parquet",
                "kloppy_metadata.json",
                "kloppy_tracking.csv",
                "floodlight_xy.json",
                "match_report.pdf",
                "tactical_metrics.json",
            ):
                p = out_dir / expected
                self.assertTrue(p.is_file(), f"Missing export {expected}")
                self.assertGreater(p.stat().st_size, 0)
            # PDF starts with %PDF
            self.assertTrue((out_dir / "match_report.pdf").read_bytes().startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
