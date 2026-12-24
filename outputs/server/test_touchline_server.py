import http.client
import json
import os
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import touchline_server  # noqa: E402

STUB = textwrap.dedent('''
    import argparse, json, os, sys, time
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("video"); p.add_argument("--output"); p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--start-frame", type=int, default=0); p.add_argument("--chunk-frames", type=int, default=0)
    a, _ = p.parse_known_args()
    mode = os.environ.get("STUB_MODE", "ok")
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    if mode == "crash":
        print("Analysis failed: model weights not found", file=sys.stderr); sys.exit(3)
    if mode == "slow":
        time.sleep(60)
    n = 0 if mode == "zero" else min(a.max_frames or 30, 30)
    header = {"recordType": "metadata", "analysis": {"schema": "touchline-video-analysis-1.0", "frameCountProcessed": n, "stoppedAtCameraChange": "cut at 17" if mode == "cut" else None, "source": {"startFrame": a.start_frame}}}
    lines = [json.dumps(header)] + [json.dumps({"frameIndex": i, "sourceFrameIndex": a.start_frame + i, "observations": []}) for i in range(n)]
    for i in range(1, n + 1):
        if i % 10 == 0:
            (out / "progress.json").write_text(json.dumps({"framesProcessed": i, "targetFrames": a.max_frames, "secondsPerFrame": 0.1, "estimatedRemainingSeconds": 1.0}))
            time.sleep(0.6)
    (out / "analysis.ndjson").write_text("\\n".join(lines) + "\\n")
''')


def write_clip(path: Path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (160, 90))
    rng = np.random.default_rng(2)
    for second in range(30):
        for _ in range(25):
            frame = np.full((90, 160, 3), 30, np.uint8)
            if second >= 6:
                frame[:] = (40, 150, 45)
                frame += rng.integers(0, 40, frame.shape, dtype=np.uint8)
                frame[40:50, 50:110] = (230, 230, 230)
            writer.write(frame)
    writer.release()


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.stub = root / "stub_analyzer.py"
        cls.stub.write_text(STUB)
        cls.clip = root / "clip.avi"
        write_clip(cls.clip)
        cls.env = patch.dict(os.environ, {"TOUCHLINE_ANALYZER": str(cls.stub)})
        cls.env.start()
        cls.server = touchline_server.make_server("127.0.0.1", 0, root / "jobs")
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.env.stop()
        cls.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        data = response.read()
        conn.close()
        return response.status, data

    def submit(self, query="startFrame=auto&maxFrames=30", mode="ok"):
        os.environ["STUB_MODE"] = mode
        status, data = self.request("POST", f"/api/jobs?filename=clip.avi&{query}", body=self.clip.read_bytes(), headers={"Content-Type": "application/octet-stream"})
        self.assertEqual(status, 202, data)
        return json.loads(data)["id"]

    def wait(self, job_id, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            _, data = self.request("GET", f"/api/jobs/{job_id}")
            job = json.loads(data)
            if job["status"] in ("completed", "failed", "cancelled"):
                return job
            time.sleep(0.3)
        self.fail("job did not finish")

    def test_job_completes_with_real_frame_counts_and_auto_start(self):
        job = self.wait(self.submit())
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual(job["framesProcessed"], 30)
        self.assertTrue(job["autoStart"])
        self.assertTrue(6.0 <= job["startFrame"] / 25 <= 9.0, job["startFrame"])
        status, data = self.request("GET", f"/api/jobs/{job['id']}/result")
        self.assertEqual(status, 200)
        lines = data.decode().strip().splitlines()
        self.assertEqual(len(lines), 31)
        self.assertEqual(json.loads(lines[1])["sourceFrameIndex"], job["startFrame"])

    def test_zero_frame_run_is_failed_not_completed(self):
        job = self.wait(self.submit(mode="zero"))
        self.assertEqual(job["status"], "failed")
        self.assertIn("0 frame records", job["error"])

    def test_crash_is_failed_with_log_tail(self):
        job = self.wait(self.submit(mode="crash"))
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["returncode"], 3)
        self.assertIn("model weights not found", job["error"])

    def test_early_stop_at_camera_cut_is_reported_as_a_warning(self):
        job = self.wait(self.submit(mode="cut"))
        self.assertEqual(job["status"], "completed")
        self.assertTrue(any("cut at 17" in w for w in job["warnings"]))

    def test_progress_is_real_while_running(self):
        job_id = self.submit(query="startFrame=0&maxFrames=30")
        seen = set()
        end = time.time() + 30
        while time.time() < end:
            _, data = self.request("GET", f"/api/jobs/{job_id}")
            job = json.loads(data)
            seen.add(job["framesProcessed"])
            if job["status"] != "running" and job["status"] != "queued":
                break
            time.sleep(0.2)
        self.assertEqual(job["status"], "completed")
        self.assertTrue(any(0 < n < 30 for n in seen), f"never saw intermediate progress: {sorted(seen)}")

    def test_result_before_completion_is_conflict(self):
        job_id = self.submit(mode="slow")
        status, _ = self.request("GET", f"/api/jobs/{job_id}/result")
        self.assertEqual(status, 409)
        self.request("DELETE", f"/api/jobs/{job_id}")

    def test_cancel_removes_job(self):
        job_id = self.submit(mode="slow")
        time.sleep(1.0)
        status, _ = self.request("DELETE", f"/api/jobs/{job_id}")
        self.assertEqual(status, 200)
        self.assertEqual(self.request("GET", f"/api/jobs/{job_id}")[0], 404)

    def test_rejects_bad_input_and_foreign_origins(self):
        self.assertEqual(self.request("POST", "/api/jobs?filename=evil.exe", body=b"x", headers={"Content-Type": "application/octet-stream"})[0], 400)
        self.assertEqual(self.request("POST", "/api/jobs?filename=a.mp4&maxFrames=abc", body=b"x", headers={"Content-Type": "application/octet-stream"})[0], 400)
        self.assertEqual(self.request("POST", "/api/jobs?filename=a.mp4", body=b"", headers={"Content-Type": "application/octet-stream"})[0], 400)
        self.assertEqual(self.request("GET", "/api/health", headers={"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self.request("GET", "/api/health", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.request("POST", "/api/jobs", body=json.dumps({"path": str(self.clip)}), headers={"Content-Type": "application/json"})[0], 403)

    def test_cors_allows_file_origin_and_localhost(self):
        for origin in ("null", "http://localhost:8000"):
            conn = http.client.HTTPConnection("127.0.0.1", self.port)
            conn.request("OPTIONS", "/api/jobs", headers={"Origin": origin})
            response = conn.getresponse()
            response.read()
            self.assertEqual(response.status, 204)
            self.assertEqual(response.getheader("Access-Control-Allow-Origin"), origin)

    def test_filename_sanitising_blocks_traversal(self):
        self.assertEqual(touchline_server.safe_filename("..\\..\\Windows\\clip (2).mp4"), "clip (2).mp4")
        with self.assertRaises(ValueError):
            touchline_server.safe_filename("notes.txt")


if __name__ == "__main__":
    unittest.main()
