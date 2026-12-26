#!/usr/bin/env python3
"""Touchline local analysis job server. Python standard library only (no pip installs).

Run:  python server/touchline_server.py            (listens on http://127.0.0.1:8001)

POST   /api/jobs?filename=clip.mp4&startFrame=auto&maxFrames=250   body = the raw video bytes
POST   /api/jobs   (JSON {"path": "...", ...})                     only with --allow-path
GET    /api/jobs/<id>          status, real frame counts, ETA, error
GET    /api/jobs/<id>/frames?cursor=0   frames analysed so far, while the job is still running
GET    /api/jobs/<id>/result   analysis.ndjson (the format the UI imports)
GET    /api/jobs/<id>/log      tail of the analyzer log
DELETE /api/jobs/<id>          cancel and remove
GET    /api/health

A job is "completed" ONLY if the analyzer exited 0 AND wrote at least one frame record.
Anything else is "failed" with the last lines of the analyzer log in `error`.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts"}
ALLOWED_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}
ALLOWED_ORIGIN = re.compile(r"^(null|https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?)$")
PROGRESS_LINE = re.compile(r"Processed frame (\d+)/(\d+|\?)")


def analyzer_path() -> Path:
    return Path(os.environ.get("TOUCHLINE_ANALYZER", SCRIPTS / "analyze_live.py"))


def analyzer_python() -> str:
    """The project's vision environment when it exists, so `npm start` works without activating it."""
    venv = ROOT / ".venv-vision" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return os.environ.get("TOUCHLINE_PYTHON") or (str(venv) if venv.is_file() else sys.executable)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_frames(path: Path, cursor: int, limit: int = 4_000_000) -> tuple[list[dict], int]:
    """Complete frame records after byte offset `cursor`, and the offset to ask from next time."""
    try:
        with path.open("rb") as handle:
            handle.seek(cursor)
            chunk = handle.read(limit)
    except OSError:
        return [], cursor
    end = chunk.rfind(b"\n")
    if end < 0:
        return [], cursor
    return [json.loads(line) for line in chunk[:end].split(b"\n") if line.strip()], cursor + end + 1


def safe_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    base = re.sub(r"[^\w.\- ()]", "_", base).strip(" .") or "video.mp4"
    if Path(base).suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video extension: {Path(base).suffix or '(none)'}; use one of {sorted(VIDEO_EXTENSIONS)}")
    return base


def tail(path: Path, lines: int = 20) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def count_frame_records(ndjson: Path) -> tuple[int, dict | None]:
    """(frame records, header analysis dict). The first line is a metadata record."""
    if not ndjson.is_file():
        return 0, None
    header, frames = None, 0
    with ndjson.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            if index == 0:
                try:
                    header = json.loads(line).get("analysis")
                except ValueError:
                    return 0, None
            else:
                frames += 1
    return frames, header


class Job:
    def __init__(self, job_dir: Path, video: Path, options: dict):
        self.id = job_dir.name
        self.dir = job_dir
        self.video = video
        self.options = options
        self.process: subprocess.Popen | None = None
        self.cancelled = False
        self.state = {
            "id": self.id, "status": "queued", "videoName": video.name, "options": options,
            "createdAt": time.time(), "startedAt": None, "completedAt": None,
            "startFrame": None, "startReason": None, "autoStart": None, "fps": None,
            "framesProcessed": 0, "targetFrames": options.get("maxFrames") or None,
            "progress": 0.0, "secondsPerFrame": None, "etaSeconds": None,
            "error": None, "warnings": [], "returncode": None, "stoppedAtCameraChange": None,
        }
        self.lock = threading.Lock()

    @property
    def output_dir(self) -> Path:
        return self.dir / "analysis"

    def update(self, **fields) -> None:
        with self.lock:
            self.state.update(fields)
            try:
                (self.dir / "job.json").write_text(json.dumps(self.state, indent=2), encoding="utf-8")
            except OSError:
                pass  # the job folder was deleted while the job was running

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.state)


class JobManager:
    def __init__(self, jobs_dir: Path, *, allow_path: bool = False):
        self.jobs_dir = jobs_dir
        self.allow_path = allow_path
        self.jobs: dict[str, Job] = {}
        self.queue: queue.Queue[Job | None] = queue.Queue()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._restore()
        self.worker = threading.Thread(target=self._work, name="touchline-worker", daemon=True)
        self.worker.start()

    def _restore(self) -> None:
        """Jobs survive a restart or reboot; unfinished ones are queued again (long matches resume by chunk)."""
        for state_file in sorted(self.jobs_dir.glob("*/job.json"), key=lambda p: p.stat().st_mtime):
            state = read_json(state_file)
            videos = sorted((state_file.parent / "input").glob("*"))
            video = videos[0] if videos else Path(str((state or {}).get("videoPath", "")))
            if not state or not isinstance(state.get("options"), dict) or not video.is_file():
                continue
            job = Job(state_file.parent, video, state["options"])
            job.state.update(state)
            self.jobs[job.id] = job
            if state.get("status") in ("queued", "running"):
                job.update(status="queued", error=None, resumed=True)
                self.queue.put(job)
            elif state.get("reportStatus") == "running":
                job.update(reportStatus="failed", reportError="The server stopped while building the report.")

    def create(self, video: Path, options: dict, job_dir: Path) -> Job:
        job = Job(job_dir, video, options)
        job.state["videoPath"] = str(video)
        self.jobs[job.id] = job
        job.update()
        self.queue.put(job)
        return job

    def new_job_dir(self) -> Path:
        job_dir = self.jobs_dir / uuid.uuid4().hex[:12]
        job_dir.mkdir(parents=True)
        return job_dir

    def _work(self) -> None:
        while True:
            job = self.queue.get()
            if job is None:
                return
            if job.cancelled:
                continue
            try:
                self.run_job(job)
            except Exception as error:  # noqa: BLE001 - a job bug must never kill the worker
                job.update(status="failed", error=f"Server error while running the job: {error!r}", completedAt=time.time())

    def build_command(self, job: Job, start_frame: int) -> list[str]:
        o = job.options
        analyzer_args = [
            "--no-calibration", "--camera-mode", o["camera"],
            "--tracker", o["tracker"], "--model", o["model"], "--confidence", str(o["confidence"]),
            "--image-size", str(o["imageSize"]), "--format", "ndjson",
        ]
        if o.get("calibration"):
            path = job.dir / "calibration.json"
            if o["calibration"] == "panorama":
                path = ROOT / "data" / "video-demo" / "reference-sample.json"
            else:
                path.write_text(json.dumps(o["calibration"]), encoding="utf-8")
            analyzer_args += ["--calibration", str(path)]
        if o.get("device"):
            analyzer_args += ["--device", o["device"]]
        if o.get("detectFps"):
            analyzer_args += ["--detect-fps", str(o["detectFps"])]
        if not o.get("annotated"):
            analyzer_args.append("--no-annotated-video")
        if o.get("long") and "TOUCHLINE_ANALYZER" not in os.environ:
            return [analyzer_python(), "-u", "-m", "touchline.longmatch", str(job.video), "--output", str(job.output_dir),
                    "--chunk-seconds", str(o.get("chunkSeconds", 300)), "--start-frame", str(start_frame), "--max-frames", str(o["maxFrames"]),
                    "--", *analyzer_args]
        return [
            analyzer_python(), "-u", str(analyzer_path()), str(job.video), "--output", str(job.output_dir),
            "--start-frame", str(start_frame), "--max-frames", str(o["maxFrames"]), "--chunk-frames", str(o["chunkFrames"]), *analyzer_args,
        ]

    def build_report(self, job: Job) -> None:
        """Identity, metrics, events and exports. The tracking result stays usable if this step fails."""
        script = os.environ.get("TOUCHLINE_REPORT")
        if "TOUCHLINE_ANALYZER" in os.environ and not script:
            return
        job.update(reportStatus="running")
        command = [analyzer_python(), "-u", *([script] if script else ["-m", "touchline.report"]), str(job.output_dir), "--video", str(job.video)]
        log_path = job.dir / "report.log"
        with log_path.open("w", encoding="utf-8") as log:
            job.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(SCRIPTS), env=self._env(), stdin=subprocess.DEVNULL)
            returncode = job.process.wait()
        if job.cancelled:
            job.update(reportStatus="cancelled")
        elif returncode == 0 and (job.output_dir / "report.json").is_file():
            job.update(reportStatus="done", reportError=None)
        else:
            job.update(reportStatus="failed", reportError=tail(log_path, 8))

    @staticmethod
    def _env() -> dict:
        return {**os.environ, "TOUCHLINE_NONINTERACTIVE": "1", "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}

    def run_job(self, job: Job) -> None:
        job.update(status="running", startedAt=time.time())
        options = job.options
        start_frame = options["startFrame"]
        if start_frame == "auto":
            from play_segment import find_play_start  # local import keeps server start fast

            found = find_play_start(job.video)
            start_frame = int(found["startFrame"])
            job.update(startFrame=start_frame, startReason=found["reason"], autoStart=bool(found["auto"]), fps=found["fps"])
        else:
            job.update(startFrame=int(start_frame), startReason="chosen by the caller", autoStart=False)
        if job.cancelled:
            job.update(status="cancelled", completedAt=time.time())
            return
        command = self.build_command(job, int(start_frame))
        log_path = job.dir / "run.log"
        env = self._env()
        cwd = SCRIPTS if "-m" in command else ROOT
        with log_path.open("w", encoding="utf-8") as log:
            log.write("$ " + " ".join(command) + "\n")
            log.flush()
            job.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL)
            if job.cancelled:  # cancel arrived between the check above and Popen
                job.process.terminate()
            while job.process.poll() is None:
                self._poll_progress(job, log_path)
                time.sleep(0.4)
        self._poll_progress(job, log_path)
        returncode = job.process.returncode
        if job.cancelled:
            job.update(status="cancelled", returncode=returncode, completedAt=time.time())
            return
        frames, header = count_frame_records(job.output_dir / "analysis.ndjson")
        stopped = (header or {}).get("stoppedAtCameraChange")
        fields = {"returncode": returncode, "completedAt": time.time(), "framesProcessed": frames, "stoppedAtCameraChange": stopped}
        if returncode != 0:
            job.update(status="failed", error=f"Analyzer exited with code {returncode}.\n{tail(log_path)}", **fields)
        elif frames == 0:
            job.update(status="failed", error=f"Analyzer exited 0 but wrote 0 frame records.\n{tail(log_path)}", **fields)
        else:
            warnings = []
            target = job.state.get("targetFrames")
            if stopped:
                warnings.append(f"Stopped early: {stopped}")
            elif target and frames < target:
                warnings.append(f"Video ended after {frames} of {target} requested frames.")
            job.update(status="completed", progress=100.0, warnings=warnings, error=None, **fields)
            self.build_report(job)

    def _poll_progress(self, job: Job, log_path: Path) -> None:
        processed, target, spf, eta = None, job.state.get("targetFrames"), None, None
        progress = job.output_dir / "progress.json"
        if progress.is_file():
            try:
                data = json.loads(progress.read_text(encoding="utf-8"))
                processed, target = int(data["framesProcessed"]), int(data.get("targetFrames") or target or 0) or target
                spf, eta = data.get("secondsPerFrame"), data.get("estimatedRemainingSeconds")
            except (OSError, ValueError, KeyError):
                pass
        if processed is None:
            matches = PROGRESS_LINE.findall(tail(log_path, 5))
            if matches:
                processed = int(matches[-1][0])
        if processed is not None:
            percent = round(min(99.0, 100.0 * processed / target), 1) if target else 0.0
            job.update(framesProcessed=processed, targetFrames=target, progress=percent, secondsPerFrame=spf, etaSeconds=eta)

    def cancel(self, job: Job) -> None:
        job.cancelled = True
        if job.process and job.process.poll() is None:
            try:
                if os.name == "nt":  # also ends the chunk analyzers a long match starts
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(job.process.pid)], capture_output=True, timeout=10)
                else:
                    job.process.terminate()
                job.process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                job.process.kill()

    def delete(self, job: Job) -> None:
        self.cancel(job)
        self.jobs.pop(job.id, None)
        shutil.rmtree(job.dir, ignore_errors=True)


def int_param(params: dict, key: str, default: int, low: int, high: int) -> int:
    try:
        value = int(params.get(key, [default])[0])
    except ValueError as error:
        raise ValueError(f"{key} must be an integer") from error
    if not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}")
    return value


def float_param(params: dict, key: str, default: float, low: float, high: float) -> float:
    try:
        value = float(params.get(key, [default])[0])
    except ValueError as error:
        raise ValueError(f"{key} must be a number") from error
    if not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}")
    return value


def parse_options(params: dict) -> dict:
    start = params.get("startFrame", ["auto"])[0]
    if start != "auto":
        start = int_param(params, "startFrame", 0, 0, 10_000_000)
    tracker = params.get("tracker", ["bytetrack.yaml"])[0]
    if tracker not in ("bytetrack.yaml", "botsort.yaml"):
        raise ValueError("tracker must be bytetrack.yaml or botsort.yaml")
    camera = params.get("camera", ["broadcast"])[0]
    if camera not in ("fixed", "broadcast"):
        raise ValueError("camera must be fixed or broadcast")
    model = params.get("model", ["yolo26n.pt"])[0]
    if not re.fullmatch(r"[\w.\-/\\: ]{1,200}", model):
        raise ValueError("model contains unsupported characters")
    device = params.get("device", [""])[0]
    if device and not re.fullmatch(r"[\w.:,]{1,24}", device):
        raise ValueError("device contains unsupported characters")
    detect_fps = float_param(params, "detectFps", 0, 0, 60)
    return {
        "startFrame": start, "maxFrames": int_param(params, "maxFrames", 250, 1, 500_000),
        "tracker": tracker, "camera": camera, "model": model, "device": device or None,
        "confidence": float_param(params, "confidence", 0.15, 0.01, 0.99), "imageSize": int_param(params, "imageSize", 1280, 320, 4096),
        "chunkFrames": int_param(params, "chunkFrames", 25, 1, 5000), "detectFps": detect_fps or None,
        "annotated": params.get("annotated", ["0"])[0] in ("1", "true", "yes"),
        "calibration": parse_calibration(params.get("calibration", [""])[0]),
        "long": params.get("long", ["0"])[0] in ("1", "true", "yes"),
        "chunkSeconds": int_param(params, "chunkSeconds", 300, 10, 1800),
    }


def parse_calibration(text: str) -> dict | str | None:
    """'', 'panorama', or JSON {imagePoints, landmarks | pitchPointsMetres, camera}."""
    if not text:
        return None
    if text == "panorama":
        return text
    if len(text) > 8000:
        raise ValueError("calibration is too large")
    try:
        data = json.loads(text)
        points = data["imagePoints"]
        targets = data.get("landmarks") or data["pitchPointsMetres"]
        if not 4 <= len(points) <= 64 or len(targets) != len(points):
            raise ValueError
        [(float(u), float(v)) for u, v in points]
        if "landmarks" in data:
            from touchline.calibration_names import LANDMARK_NAMES

            if not set(targets) <= LANDMARK_NAMES:
                raise ValueError
        else:
            [(float(x), float(y)) for x, y in targets]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("calibration needs 4+ imagePoints with matching landmarks or pitchPointsMetres") from error
    camera = data.get("camera", "fixed")
    if camera not in ("fixed", "moving"):
        raise ValueError("calibration camera must be fixed or moving")
    return {"imagePoints": points, **({"landmarks": targets} if "landmarks" in data else {"pitchPointsMetres": targets}), "camera": camera}


class Handler(BaseHTTPRequestHandler):
    server_version = "TouchlineJobServer/1.0"
    manager: JobManager

    def log_message(self, fmt, *args):  # quiet
        if os.environ.get("TOUCHLINE_SERVER_VERBOSE"):
            super().log_message(fmt, *args)

    # ---- helpers
    def _host_ok(self) -> bool:
        host = self.headers.get("Host") or ""
        name = host[: host.index("]") + 1] if host.startswith("[") else host.rsplit(":", 1)[0]
        return name in ALLOWED_HOSTS

    def _origin(self) -> str | None:
        origin = self.headers.get("Origin")
        return origin if origin and ALLOWED_ORIGIN.match(origin) else None

    def _cors(self) -> None:
        origin = self._origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, status: int, payload: dict | list) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _guard(self) -> bool:
        if not self._host_ok():
            self._json(HTTPStatus.FORBIDDEN, {"error": "Host header not allowed (DNS-rebinding protection)."})
            return False
        if self.headers.get("Origin") and not self._origin():
            self._json(HTTPStatus.FORBIDDEN, {"error": "Origin not allowed."})
            return False
        return True

    def _job(self, job_id: str) -> Job | None:
        job = self.manager.jobs.get(job_id)
        if job is None:
            self._json(HTTPStatus.NOT_FOUND, {"error": f"No job {job_id}"})
        return job

    def _file(self, path: Path, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self._cors()
        self.end_headers()
        with path.open("rb") as handle:
            shutil.copyfileobj(handle, self.wfile, length=1024 * 1024)

    def _report(self, job: Job) -> None:
        report = read_json(job.output_dir / "report.json")
        if report is None:
            state = job.snapshot()
            return self._json(HTTPStatus.CONFLICT, {"error": f"No report yet (report status: {state.get('reportStatus') or 'not started'}).", "reportError": state.get("reportError")})
        from touchline.jersey import apply_roster
        from touchline.review import ReviewStore

        report["events"] = ReviewStore(job.output_dir / "reviews.jsonl").apply(report.get("events", []))
        apply_roster(report, read_json(job.output_dir / "roster.json"))
        exports = job.output_dir / "exports"
        report["exportFiles"] = sorted(p.relative_to(exports).as_posix() for p in exports.rglob("*") if p.is_file()) if exports.is_dir() else []
        self._json(HTTPStatus.OK, report)

    def _export(self, job: Job, name: str) -> None:
        exports = job.output_dir / "exports"
        target = (exports / name).resolve()
        if not re.fullmatch(r"[\w.\-]+(/[\w.\-]+)?", name) or not target.is_relative_to(exports.resolve()) or not target.is_file():
            return self._json(HTTPStatus.NOT_FOUND, {"error": "No such export"})
        reviews = job.output_dir / "reviews.jsonl"
        changed = max((p.stat().st_mtime for p in (reviews, job.output_dir / "roster.json") if p.is_file()), default=0)
        if changed > target.stat().st_mtime:  # include the latest review decisions and names
            subprocess.run([analyzer_python(), "-m", "touchline.report", str(job.output_dir), "--exports-only"],
                           cwd=str(SCRIPTS), env=self.manager._env(), stdin=subprocess.DEVNULL, capture_output=True, timeout=1800)
        self._file(target, {".pdf": "application/pdf", ".csv": "text/csv", ".json": "application/json"}.get(target.suffix, "application/octet-stream"))

    def _review(self, job: Job) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(min(length, 100_000)) or b"{}")
            report = read_json(job.output_dir / "report.json") or {}
            if not any(e.get("id") == body.get("eventId") for e in report.get("events", [])):
                raise ValueError("Unknown eventId")
            from touchline.review import ReviewStore

            store = ReviewStore(job.output_dir / "reviews.jsonl")
            store.decide(str(body["eventId"]), str(body.get("action")), body.get("changes"), str(body.get("reviewer") or "reviewer"), body.get("note"))
        except (ValueError, KeyError, TypeError) as error:
            return self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        event = next(e for e in store.apply(report["events"]) if e["id"] == body["eventId"])
        self._json(HTTPStatus.OK, event)

    def _roster(self, job: Job) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        try:
            from touchline.jersey import validate_roster

            roster = validate_roster(json.loads(self.rfile.read(min(length, 100_000)) or b"{}"))
        except (ValueError, TypeError) as error:
            return self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        if not (job.output_dir / "report.json").is_file():
            return self._json(HTTPStatus.CONFLICT, {"error": "No report yet."})
        (job.output_dir / "roster.json").write_text(json.dumps(roster), encoding="utf-8")
        self._json(HTTPStatus.OK, roster)

    # ---- verbs
    def do_OPTIONS(self):  # noqa: N802
        if not self._guard():
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors()
        self.end_headers()

    def do_GET(self):  # noqa: N802
        if not self._guard():
            return
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        if parts == ["api", "health"]:
            return self._json(HTTPStatus.OK, {"ok": True, "analyzer": str(analyzer_path()), "analyzerExists": analyzer_path().is_file(), "jobsDir": str(self.manager.jobs_dir), "allowPath": self.manager.allow_path})
        if parts == ["api", "jobs"]:
            return self._json(HTTPStatus.OK, [j.snapshot() for j in self.manager.jobs.values()])
        if len(parts) >= 3 and parts[:2] == ["api", "jobs"]:
            job = self._job(parts[2])
            if job is None:
                return
            if len(parts) == 3:
                return self._json(HTTPStatus.OK, job.snapshot())
            if parts[3] == "report":
                return self._report(job)
            if parts[3] == "export" and len(parts) >= 5:
                return self._export(job, "/".join(parts[4:]))
            if parts[3] == "dataset":
                report = read_json(job.output_dir / "report.json")
                if report is None:
                    return self._json(HTTPStatus.CONFLICT, {"error": "No report yet."})
                from touchline.review import ReviewStore

                store = ReviewStore(job.output_dir / "reviews.jsonl")
                path = job.output_dir / "labelled_events.jsonl"
                store.export_dataset(store.apply(report.get("events", [])), path)
                return self._file(path, "application/x-ndjson")
            if parts[3] == "log":
                body = tail(job.dir / "run.log", 200).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self._cors()
                self.end_headers()
                return self.wfile.write(body)
            if parts[3] == "frames":
                try:
                    cursor = max(0, int(parse_qs(urlparse(self.path).query).get("cursor", ["0"])[0]))
                except ValueError:
                    return self._json(HTTPStatus.BAD_REQUEST, {"error": "cursor must be an integer"})
                state = job.snapshot()  # taken before reading, so a finished status implies every frame is readable
                frames, cursor = read_frames(job.output_dir / "frames.ndjson", cursor)
                return self._json(HTTPStatus.OK, {
                    "job": state, "frames": frames, "cursor": cursor,
                    "meta": read_json(job.output_dir / "meta.json"),
                    "teams": read_json(job.output_dir / "teams.json") or {},
                    "kits": read_json(job.output_dir / "kits.json") or {},
                })
            if parts[3] == "result":
                final = job.output_dir / "analysis.final.ndjson"  # re-linked IDs and roles, once the report is built
                result = final if job.snapshot().get("reportStatus") == "done" and final.is_file() else job.output_dir / "analysis.ndjson"
                if job.snapshot()["status"] != "completed" or not result.is_file():
                    return self._json(HTTPStatus.CONFLICT, {"error": f"Job is {job.snapshot()['status']}; no result to download.", "job": job.snapshot()})
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(result.stat().st_size))
                self._cors()
                self.end_headers()
                with result.open("rb") as handle:
                    shutil.copyfileobj(handle, self.wfile, length=1024 * 1024)
                return
        self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_DELETE(self):  # noqa: N802
        if not self._guard():
            return
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
            job = self._job(parts[2])
            if job is not None:
                self.manager.delete(job)
                self._json(HTTPStatus.OK, {"deleted": parts[2]})
            return
        self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self):  # noqa: N802
        if not self._guard():
            return
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] in ("review", "roster"):
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "Review decisions and rosters are sent as application/json."})
            job = self._job(parts[2])
            if job is None:
                return
            return self._review(job) if parts[3] == "review" else self._roster(job)
        if parts != ["api", "jobs"]:
            return self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        params = parse_qs(url.query)
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip()
        length = int(self.headers.get("Content-Length") or 0)
        job_dir = None
        try:
            if content_type == "application/json":
                if not self.manager.allow_path:
                    raise PermissionError("Path mode is disabled; start the server with --allow-path or upload the video bytes.")
                body = json.loads(self.rfile.read(min(length, 1_000_000)) or b"{}")
                for key, value in body.items():
                    if key != "path":
                        params.setdefault(key, [str(value)])
                video = Path(str(body.get("path", ""))).expanduser()
                if not video.is_file() or video.suffix.lower() not in VIDEO_EXTENSIONS:
                    raise ValueError(f"path is not a readable video file: {video}")
                options = parse_options(params)
                job_dir = self.manager.new_job_dir()
            else:
                if length <= 0:
                    raise ValueError("Empty body. POST the raw video bytes with Content-Length.")
                filename = safe_filename(params.get("filename", ["video.mp4"])[0])
                options = parse_options(params)
                job_dir = self.manager.new_job_dir()
                video = job_dir / "input" / filename
                video.parent.mkdir()
                remaining = length
                with video.open("wb") as destination:
                    while remaining > 0:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError("Upload ended early (client disconnected).")
                        destination.write(chunk)
                        remaining -= len(chunk)
            job = self.manager.create(video, options, job_dir)
        except PermissionError as error:
            return self._json(HTTPStatus.FORBIDDEN, {"error": str(error)})
        except (ValueError, OSError) as error:
            if job_dir is not None:
                shutil.rmtree(job_dir, ignore_errors=True)
            return self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        self._json(HTTPStatus.ACCEPTED, job.snapshot())


def make_server(host: str, port: int, jobs_dir: Path, *, allow_path: bool = False) -> ThreadingHTTPServer:
    manager = JobManager(jobs_dir, allow_path=allow_path)
    handler = type("BoundHandler", (Handler,), {"manager": manager})
    server = ThreadingHTTPServer((host, port), handler)
    server.manager = manager  # type: ignore[attr-defined]
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--jobs-dir", type=Path, default=ROOT / "analyses")
    parser.add_argument("--allow-path", action="store_true", help="accept JSON {path} requests for videos already on this machine")
    args = parser.parse_args()
    server = make_server(args.host, args.port, args.jobs_dir, allow_path=args.allow_path)
    print(f"Touchline job server on http://{args.host}:{args.port}  analyzer={analyzer_path()}  jobs={args.jobs_dir}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
