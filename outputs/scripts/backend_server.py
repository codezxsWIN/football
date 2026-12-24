#!/usr/bin/env python3
"""
FastAPI backend server for Touchline UI integration.
Provides:
- POST /api/analyze - Start analysis job
- GET /api/jobs/{id} - Poll job status
- GET /api/analysis/{hash}/frames - Stream frame data
"""

import os
import json
import uuid
import asyncio
import hashlib
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel

# Configuration
OUTPUT_DIR = Path(__file__).parent.parent / "outputs"
JOBS_DIR = OUTPUT_DIR / "jobs"
try:
    JOBS_DIR.mkdir(exist_ok=True, parents=True)
except Exception as e:
    print(f"Warning: Could not create JOBS_DIR: {e}")

# In-memory job store (persisted to JSON)
jobs: Dict[str, Dict[str, Any]] = {}

def load_jobs():
    """Load jobs from disk on startup."""
    global jobs
    for job_file in JOBS_DIR.glob("*.json"):
        try:
            with open(job_file) as f:
                job = json.load(f)
                jobs[job["id"]] = job
        except Exception as e:
            print(f"Failed to load job {job_file}: {e}")

def save_job(job_id: str):
    """Persist job to disk."""
    job = jobs.get(job_id)
    if job:
        with open(JOBS_DIR / f"{job_id}.json", "w") as f:
            json.dump(job, f, indent=2)

@dataclass
class AnalysisJob:
    id: str
    status: str  # pending, running, completed, failed
    video_path: str
    video_hash: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    progress: float = 0.0
    current_frame: int = 0
    total_frames: int = 0
    fps: float = 0.0
    output_dir: Optional[str] = None
    error: Optional[str] = None
    config: Optional[Dict] = None

    def to_dict(self) -> Dict:
        return asdict(self)

class AnalyzeRequest(BaseModel):
    video_path: str
    config: Optional[Dict] = None
    priority: int = 0

class JobStatusResponse(BaseModel):
    id: str
    status: str
    progress: float
    current_frame: int
    total_frames: int
    fps: float
    started_at: Optional[str]
    completed_at: Optional[str]
    error: Optional[str]
    output_dir: Optional[str]
    video_hash: Optional[str] = None

def compute_video_hash(video_path: str) -> str:
    """Compute SHA256 of video file (first 1MB for speed)."""
    h = hashlib.sha256()
    with open(video_path, "rb") as f:
        h.update(f.read(1024 * 1024))
    return h.hexdigest()[:16]

def run_analysis(job_id: str):
    """Background analysis worker."""
    job = jobs[job_id]
    job["status"] = "running"
    job["started_at"] = datetime.utcnow().isoformat()
    save_job(job_id)

    try:
        video_path = job["video_path"]
        config = job.get("config", {})

        # If video_path is just a filename, try to find it in known locations
        if not os.path.isabs(video_path):
            known_locations = [
                Path(r"C:\Users\aksha") / video_path,
                Path(r"C:\Users\aksha\football") / video_path,
                Path(r"C:\Users\aksha\football\outputs") / video_path,
                Path(video_path),  # relative to cwd
            ]
            for loc in known_locations:
                if loc.exists():
                    video_path = str(loc)
                    break
            else:
                raise FileNotFoundError(f"Video not found: {job['video_path']}")

        # Build command
        cmd = [
            "python", "-m", "scripts.analyze_video",
            video_path,
            "--model", config.get("model", "yolo26s.pt"),
            "--confidence", str(config.get("confidence", 0.1)),
            "--image-size", str(config.get("image_size", 1280)),
            "--tracker", config.get("tracker", "bytetrack.yaml"),
            "--camera-mode", config.get("camera_mode", "broadcast"),
            "--device", config.get("device", "cpu"),
            "--output", str(OUTPUT_DIR / "analyses" / job["video_hash"]),
        ]

        # Add optional config
        if config.get("max_frames"):
            cmd.extend(["--max-frames", str(config["max_frames"])])
        if config.get("four_way_teams"):
            cmd.append("--four-way-teams")
        if config.get("ball_detection"):
            cmd.append("--ball-detection")
        if config.get("calibration"):
            cmd.extend(["--calibration", config["calibration"]])

        # Set working directory to project root
        project_root = Path(__file__).parent.parent
        env = os.environ.copy()
        env["PYTHONPATH"] = str(project_root)

        print(f"[Job {job_id}] Starting: {' '.join(cmd)}")
        process = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        # Monitor progress from stdout
        if process.stdout:
            for line in process.stdout:
                line = line.strip()
                print(f"[Job {job_id}] {line}")

            # Parse progress from output
            if "Frame" in line and "/" in line:
                try:
                    parts = line.split()
                    for i, p in enumerate(parts):
                        if "/" in p and p.replace("/", "").replace(".", "").isdigit():
                            current, total = p.split("/")
                            job["current_frame"] = int(current)
                            job["total_frames"] = int(total)
                            job["progress"] = int(current) / int(total) * 100
                            save_job(job_id)
                            break
                except:
                    pass

        process.wait()

        if process.returncode == 0:
            job["status"] = "completed"
            job["completed_at"] = datetime.utcnow().isoformat()
            job["progress"] = 100.0
            job["output_dir"] = str(OUTPUT_DIR / "analyses" / job["video_hash"])
        else:
            job["status"] = "failed"
            job["completed_at"] = datetime.utcnow().isoformat()
            job["error"] = f"Process exited with code {process.returncode}"

    except Exception as e:
        job["status"] = "failed"
        job["completed_at"] = datetime.utcnow().isoformat()
        job["error"] = str(e)

    save_job(job_id)

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_jobs()
    yield

app = FastAPI(title="Touchline Analysis API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/analyze")
async def start_analysis(request: AnalyzeRequest, background_tasks: BackgroundTasks):
    """Start a new video analysis job."""
    video_path = request.video_path

    # Resolve video path if relative
    if not os.path.isabs(video_path):
        known_locations = [
            Path(r"C:\Users\aksha") / video_path,
            Path(r"C:\Users\aksha\football") / video_path,
            Path(r"C:\Users\aksha\football\outputs") / video_path,
            Path(video_path),
        ]
        for loc in known_locations:
            if loc.exists():
                video_path = str(loc)
                break
        else:
            raise HTTPException(status_code=404, detail=f"Video not found: {request.video_path}")

    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail=f"Video not found: {video_path}")

    video_hash = compute_video_hash(video_path)
    job_id = str(uuid.uuid4())[:8]

    job = AnalysisJob(
        id=job_id,
        status="pending",
        video_path=video_path,
        video_hash=video_hash,
        config=request.config or {},
    )

    jobs[job_id] = job.to_dict()
    save_job(job_id)

    background_tasks.add_task(run_analysis, job_id)

    return {"job_id": job_id, "video_hash": video_hash, "status": "pending"}

@app.get("/api/jobs/raw/{job_id}")
async def get_job_raw(job_id: str):
    """Get raw job status (debug)."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]

@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """Get job status."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id].copy()
    # Ensure video_hash is included
    if "video_hash" not in job:
        job["video_hash"] = None
    return job

@app.get("/api/jobs")
async def list_jobs():
    """List all jobs."""
    return [{"id": j["id"], "status": j["status"], "video_hash": j["video_hash"], "progress": j["progress"]} for j in jobs.values()]

@app.get("/api/analysis/{video_hash}/frames")
async def get_analysis_frames(
    video_hash: str,
    start: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000)
):
    """Stream analysis frames from NDJSON or JSON."""
    analysis_dir = OUTPUT_DIR / "analyses" / video_hash
    ndjson_path = analysis_dir / "analysis.ndjson"
    json_path = analysis_dir / "analysis.json"

    if ndjson_path.exists():
        frames = []
        with open(ndjson_path) as f:
            for i, line in enumerate(f):
                if i < start:
                    continue
                if len(frames) >= limit:
                    break
                try:
                    frames.append(json.loads(line.strip()))
                except:
                    pass
        return {"frames": frames, "start": start, "limit": limit, "video_hash": video_hash}
    
    elif json_path.exists():
        with open(json_path) as f:
            data = json.load(f)
        frames = data.get("frames", [])
        return {"frames": frames[start:start+limit], "start": start, "limit": limit, "video_hash": video_hash}
    
    else:
        raise HTTPException(status_code=404, detail="Analysis not found")

@app.get("/api/analysis/{video_hash}/meta")
async def get_analysis_meta(video_hash: str):
    """Get analysis metadata (analysis.json)."""
    analysis_dir = OUTPUT_DIR / "analyses" / video_hash
    json_path = analysis_dir / "analysis.json"

    if not json_path.exists():
        raise HTTPException(status_code=404, detail="Analysis not found")

    with open(json_path) as f:
        return json.load(f)

@app.get("/api/analysis/{video_hash}/video")
async def get_annotated_video(video_hash: str):
    """Serve annotated video."""
    analysis_dir = OUTPUT_DIR / "analyses" / video_hash
    video_path = analysis_dir / "annotated.mp4"

    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Annotated video not found")

    return FileResponse(str(video_path), media_type="video/mp4")

@app.get("/health")
async def health():
    return {"status": "ok", "jobs": len(jobs)}

@app.get("/debug/video-path")
async def debug_video_path(filename: str = "clip_play.mp4"):
    import os
    from pathlib import Path
    known_locations = [
        Path(r"C:\Users\aksha") / filename,
        Path(r"C:\Users\aksha\football") / filename,
        Path(r"C:\Users\aksha\football\outputs") / filename,
        Path(filename),
    ]
    results = []
    for loc in known_locations:
        results.append({"path": str(loc), "exists": loc.exists(), "absolute": loc.is_absolute()})
    return {"filename": filename, "locations": results}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)