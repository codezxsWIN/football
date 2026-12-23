#!/usr/bin/env python3
"""Fetch and normalize a short, attributed panoramic video reference sample.

The clip and calibration are rights-cleared SoccerTrack v2 derived fixtures
distributed by the FutTraffic project. The detector outputs are a frozen
upstream reference result, not Touchline inference or ground truth.
"""

import hashlib
import gzip
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "video-demo"
COMMIT = "729c384b45500910e06357537ec720604103bda2"
BASE = f"https://raw.githubusercontent.com/danrublop/futtraffic/{COMMIT}"
SOURCES = {
    "video": {
        "url": f"{BASE}/model/validation/fixtures/detect/118575.f0-19.mp4",
        "path": OUT / "118575.f0-19.mp4",
        "sha256": "4ff8b291041a23249270d54acab6d3f0a6f89500b95ceaf1656a5ccfa9fd9ce3",
    },
    "golden": {
        "url": f"{BASE}/model/validation/fixtures/detect/golden.json",
        "path": OUT / "upstream-golden.json",
        "sha256": "a047f8ff9314de03b6ca620a5922314ed7826c6229d5856590f9ab9969ef6d6f",
    },
    "calibration": {
        "url": f"{BASE}/model/validation/fixtures/track/118575.p35.calibration.json",
        "path": OUT / "upstream-calibration.json",
        "sha256": "8de4e4a68b3640ffee4564937c56996ffc8de76c48d5adc4fbbff70c5909f2db",
    },
    "tracking": {
        "url": f"{BASE}/model/validation/fixtures/identity/118575.nostitch.f0-2999.tracks.json.gz",
        "path": OUT / "upstream-tracks.json.gz",
        "sha256": "937ef94cdae8695a1f48796739eadbf089312fc0b566383588b9166798e6cd63",
    },
    "groundTruth": {
        "url": f"{BASE}/model/validation/soccertrack/118575_1st.tracks.json.gz",
        "path": OUT / "upstream-ground-truth.json.gz",
        "sha256": "c5957cfe1c683e6c02bcfa7ab4fbe4555ea9cbe27821a8d830065638791934c4",
        "bytes": 4_843_816,
    },
}

SOURCE_HALF_FRAME_ZERO = 6000
GSR_FRAME_ID_ZERO = 3_000_001


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(source):
    path = source["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and sha256(path) == source["sha256"]:
        return path
    partial = path.with_suffix(path.suffix + ".part")
    try:
        curl = shutil.which("curl.exe") or shutil.which("curl")
        if curl:
            subprocess.run(
                [curl, "--fail", "--location", "--silent", "--show-error", "--max-time", "180",
                 "--output", str(partial), source["url"]],
                check=True,
            )
        else:
            request = urllib.request.Request(source["url"], headers={"User-Agent": "Touchline-video-reference/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as target:
                while block := response.read(1024 * 1024):
                    target.write(block)
        if source.get("bytes") is not None and partial.stat().st_size != source["bytes"]:
            raise ValueError(f"Size mismatch for {path.name}; source changed.")
        if sha256(partial) != source["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path.name}; source changed.")
        partial.replace(path)
    finally:
        if partial.exists():
            partial.unlink()
    return path


def main():
    paths = {name: fetch(source) for name, source in SOURCES.items()}
    golden = json.loads(paths["golden"].read_text(encoding="utf-8"))
    calibration = json.loads(paths["calibration"].read_text(encoding="utf-8"))
    if golden.get("picked") != "coreml":
        raise ValueError("The pinned detector reference is no longer the CoreML output.")
    detector = golden["detectors"]["coreml"]
    config = golden.get("config", {})
    if config.get("stride") != 2 or config.get("conf") != 0.5:
        raise ValueError("The pinned detection sample settings changed; review before importing.")
    if calibration.get("projection_type") != "spherical" or len(calibration.get("camera", [])) != 10:
        raise ValueError("Expected the pinned 10-parameter spherical camera calibration.")

    frames = {}
    source_frames = detector.get("frames", {})
    expected_frames = [str(frame) for frame in range(0, 20, 2)]
    if sorted(source_frames, key=int) != expected_frames:
        raise ValueError("The reference clip must have saved detections on source frames 0,2,...,18.")
    upstream_tracks = json.loads(gzip.open(paths["tracking"], "rt", encoding="utf-8").read())
    if upstream_tracks.get("fps") != 25.0:
        raise ValueError("The pinned upstream track excerpt no longer declares a 25 fps source.")
    tracks = {frame_id: [] for frame_id in expected_frames}
    for item in upstream_tracks.get("detections", []):
        frame_id = str(item.get("f"))
        if frame_id not in tracks:
            continue
        tracks[frame_id].append({
            "id": int(item["id"]),
            "team": item["team"],
            "foot": [float(item["x"]), float(item["y"])],
        })

    for frame_id in expected_frames:
        people = []
        for item in source_frames[frame_id]:
            if item.get("cls") != "person" or item.get("conf", 0) < 0.5:
                continue
            x1, y1, x2, y2 = (float(v) for v in item["xyxy"])
            people.append({
                "class": "person",
                "score": float(item["conf"]),
                "box": [x1, y1, x2 - x1, y2 - y1],
            })
        used = set()
        for track in tracks[frame_id]:
            px, py = track["foot"]
            candidates = [
                (abs((box["box"][0] + box["box"][2] / 2) - px) ** 2 + abs((box["box"][1] + box["box"][3]) - py) ** 2, index)
                for index, box in enumerate(people)
                if index not in used
            ]
            if not candidates:
                raise ValueError(f"No detector candidate matches upstream track {track['id']} on frame {frame_id}.")
            distance_squared, index = min(candidates)
            if distance_squared > 1.0:
                raise ValueError(f"Upstream track {track['id']} does not align to its detector box on frame {frame_id}.")
            people[index]["trackId"] = track["id"]
            people[index]["team"] = track["team"]
            used.add(index)
        frames[frame_id] = people

    # This GSR excerpt aligns to the exact same half video as the 20-frame MOT
    # clip. FutTraffic records that clip frame 0 is panorama frame 6000, with
    # pixel-identical neighbours, while SoccerTrack's GSR frame IDs are a
    # 3,000,001-prefixed 1-based sequence whose normalized index is zero-based.
    gsr = json.loads(gzip.open(paths["groundTruth"], "rt", encoding="utf-8").read())
    if gsr.get("fps") != 25.0:
        raise ValueError("The pinned GSR reference must declare 25 fps.")
    gsr_rows = gsr.get("detections", [])
    if not gsr_rows or min(int(item["f"]) for item in gsr_rows) != GSR_FRAME_ID_ZERO:
        raise ValueError("The pinned GSR frame-ID base changed; review alignment before importing.")
    ground_truth_frames = {str(frame): [] for frame in range(20)}
    for item in gsr_rows:
        source_frame = int(item["f"]) - GSR_FRAME_ID_ZERO
        if source_frame not in range(SOURCE_HALF_FRAME_ZERO, SOURCE_HALF_FRAME_ZERO + 20):
            continue
        frame_id = str(source_frame - SOURCE_HALF_FRAME_ZERO)
        ground_truth_frames[frame_id].append({
            "id": str(item["id"]),
            "team": item["team"],
            "jersey": item.get("jersey"),
            "position": [float(item["x"]), float(item["y"])],
        })
    if any(len(ground_truth_frames[str(frame)]) != 22 for frame in range(20)):
        raise ValueError("Expected 22 annotated player positions on each aligned video frame.")

    sample = {
        "schema": "touchline-video-reference-1.1",
        "clip": "SoccerTrack v2 sequence 118575, 20-frame excerpt",
        "clipUrl": "https://github.com/AtomScott/SoccerTrack-v2",
        "clipLicense": "CC BY 4.0",
        "citation": "Scott et al. (2025), SoccerTrack v2, arXiv:2508.01802",
        "frameRate": 25,
        "frameCount": 20,
        "detectionStride": 2,
        "detectionSource": "FutTraffic frozen CoreML RF-DETR medium 576 reference output",
        "detectionSourceUrl": f"https://github.com/danrublop/futtraffic/tree/{COMMIT}",
        "detectionThreshold": 0.5,
        "detectionIsGroundTruth": False,
        "trackingSource": "FutTraffic frozen track output; anonymous short-term IDs, not ground truth",
        "trackingSourceUrl": f"https://github.com/danrublop/futtraffic/tree/{COMMIT}",
        "anonymousShortTermTracksIncluded": True,
        "playerIdentitiesIncluded": False,
        "ballOutputIncluded": False,
        "frameAlignment": {
            "clipFrameZero": SOURCE_HALF_FRAME_ZERO,
            "frameRate": 25,
            "videoEvidenceUrl": f"{BASE}/model/validation/n37_full_half.py",
            "annotationFrameIdZero": GSR_FRAME_ID_ZERO,
            "annotationFrameEvidenceUrl": "https://github.com/AtomScott/SoccerTrack-v2/blob/main/docs/format-gsr.md",
            "method": "The upstream source records the MOT clip as half-video frames 6000–11999 and documents a pixel-identical frame-0 join. GSR image IDs use a 3000001 prefix; subtracting that base yields the 0-based half-video frame index.",
        },
        "pitch": [float(calibration["pitch"]["length"]), float(calibration["pitch"]["width"])],
        "coordinateOrigin": "bottom-left",
        "projection": {
            "type": calibration["projection_type"],
            "camera": calibration["camera"],
            "imageWh": calibration["image_wh"],
            "upstreamFitResidualMetres": calibration.get("rms_error_m"),
            "upstreamLineFitResidualPixels": calibration.get("auto", {}).get("line_rms_px"),
            "calibrationSource": "FutTraffic fixture; fixed panoramic camera model",
        },
        "frames": frames,
        "tracks": tracks,
        "groundTruthFrames": ground_truth_frames,
        "provenance": {
            "futTrafficCommit": COMMIT,
            "videoSha256": SOURCES["video"]["sha256"],
            "calibrationSha256": SOURCES["calibration"]["sha256"],
            "goldenSha256": SOURCES["golden"]["sha256"],
            "tracksSha256": SOURCES["tracking"]["sha256"],
            "groundTruthSha256": SOURCES["groundTruth"]["sha256"],
        },
    }
    output = OUT / "reference-sample.json"
    output.write_text(json.dumps(sample, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    subprocess.run(["node", str(ROOT / "scripts" / "evaluate_video_reference.mjs")], cwd=ROOT, check=True)
    for name in ("golden", "calibration", "tracking", "groundTruth"):
        paths[name].unlink(missing_ok=True)
    print(f"Imported {len(frames)} sampled detector frames, {sum(map(len, frames.values()))} person detections, "
          f"and {sum(map(len, ground_truth_frames.values()))} frame-aligned annotated positions.")
    print(f"Verified pinned video, annotation, detector, track, and calibration checksums. Output: {output}")


if __name__ == "__main__":
    main()
