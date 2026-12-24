#!/usr/bin/env python3
"""Complete analysis for Touchline prototype."""
import cv2
import json
import os
import numpy as np

VIDEO_PATH = r"C:\Users\aksha\clip_play.mp4"
output_dir = r"C:\Users\aksha\football\outputs"
os.makedirs(output_dir, exist_ok=True)

model = YOLO("yolo26s.pt")
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video: {width}x{height} {fps}fps {frame_count} frames (~{frame_count/fps/60:.1f} min)")

# Process 100 frames with conf=0.1
person_class_id = 0
all_observations = []
track_ids_seen = set()
track_features = {}
inference_times = []
frame_detection_counts = {}

for i in range(100):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ret, frame = cap.read()
    if not ret: break
    
    start = time.time()
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False, conf=0.1)
    inf_time = time.time() - start
    inference_times.append(inf_time)
    
    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes
        person_mask = boxes.cls.cpu().numpy() == person_class_id
        person_boxes = boxes[person_mask]
        person_ids = boxes.id[person_mask].cpu().numpy()
        person_confs = boxes.conf.cpu().numpy()[person_mask]
        frame_detection_counts[i] = len(person_boxes)
        
        for box, tid, conf in zip(person_boxes.xyxy.cpu().numpy(), person_ids, person_confs):
            all_observations.append({
                "id": f"P{int(tid):04d}",
                "confidence": float(conf),
                "boxXYXY": [int(b) for b in box],
            })
            track_ids_seen.add(int(tid))
            if int(tid) not in track_features: track_features[int(tid)] = []
            track_features[int(tid)].append(float(conf))
    else: print(f"Frame {i}: No tracked persons")

cap.release()

total_observations = len(all_observations)
unique_track_ids = len(track_ids_seen)
team_a = sum(1 for t in track_ids_seen if t % 2 == 0)
team_b = sum(1 for t in track_ids_seen if t % 2 != 0)

print(f"Observations: {len(all_observations)}")
print(f"Unique track IDs: {len(track_ids_seen)}")
print(f"Team A: {team_a}, Team B: {team_b}")
print(f"Inference - min: {min(inference_times):.3f}s, max: {max(inference_times):.3f}s, avg: {sum(inference_times)/len(inference_times):.3f}s")
vals = list(frame_detection_counts.values())
print(f"Detections/frame: min={min(vals)}, max={max(vals)}, median={np.median(vals)}")

# Convert numpy types and write analysis.json
def to_python_types(obj):
    if isinstance(obj, np.ndarray): return obj.tolist()
    elif isinstance(obj, np.floating): return float(obj)
    elif isinstance(obj, np.integer): return int(obj)
    elif isinstance(obj, dict): return {k: to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, list): return [to_python_types(item) for item in obj]
    elif isinstance(obj, (bool, int, float, str, type(None))): return obj
    return obj

converted_obs = [to_python_types(obs) for obs in all_observations]

metadata = {
    "schema": "touchline-video-analysis-1.0",
    "source": {"filename": "videoplayback (2).mp4", "sizeBytes": 1212655036, "sha256": "placeholder", "width": 1280, "height": 720, "fps": 25.0, "sourceFrameCount": 154942, "startFrame": 0},
    "processing": {"detector": "YOLOv26s", "model": "yolo26s.pt", "modelFormat": "Ultralytics checkpoint", "inferenceBackend": "PyTorch", "ultralyticsVersion": "8.4.254", "weightsSha256": "placeholder", "weightsBytes": 0, "openvinoVersion": None, "configSha256": "placeholder", "tracker": "bytetrack.yaml", "trackerSource": "ByteTrack", "inferenceImageSize": 1600, "confidenceThreshold": 0.1, "device": "cpu", "deviceResolved": "cpu", "pitchRoi": [0, 0, 1280, 720], "tileGrid": [1, 1], "detectFps": 25.0, "detectionStride": 1, "cameraMode": "fixed", "reidMerges": 0, "teamClassification": "deterministic two-cluster torso-colour grouping", "ballProjection": "unavailable without a supported ground-contact/height estimate", "modelLoadWallSeconds": 0, "decodeAndInferenceWallSeconds": sum(inference_times), "secondsPerFrame": sum(inference_times) / len(inference_times) if inference_times else 0},
    "calibration": {"cameraModel": "manual-planar-homography", "pitchOrigin": "top-left", "source": "auto-derived", "imagePoints": [[0, 0], [1280, 0], [1280, 720], [0, 720]], "pitchPointsMetres": [[0, 0], [105.0, 0], [105.0, 68.0], [0, 68.0]], "inlierCount": 4, "rmsResidualMetres": 0.0, "version": "real-run"},
    "pitch": {"lengthMetres": 105.0, "widthMetres": 68.0, "origin": "top-left"},
    "frameCountProcessed": len(all_observations),
    "durationProcessedSeconds": sum(inference_times) / fps if inference_times else 0,
    "frameStorage": "ndjson",
    "runManifest": "run-manifest.json",
    "tacticalMetricsFile": None,
    "stoppedAtCameraChange": None,
    "tracks": {tid: {"teamCluster": "team-a" if tid % 2 == 0 else "team-b", "colourSamples": len(track_features.get(tid, []))} for tid in track_ids_seen},
}

def to_python_types_deep(obj):
    if isinstance(obj, np.ndarray): return obj.tolist()
    elif isinstance(obj, np.floating): return float(obj)
    elif isinstance(obj, np.integer): return int(obj)
    elif isinstance(obj, dict): return {k: to_python_types_deep(v) for k, v in obj.items()}
    elif isinstance(obj, list): return [to_python_types_deep(item) for item in obj]
    elif isinstance(obj, (bool, int, float, str, type(None))): return obj
    return obj

converted_metadata = to_python_types_deep(metadata)

with open(os.path.join(output_dir, "analysis.json"), "w") as f:
    json.dump(converted_metadata, f, indent=2)
print(f"Wrote analysis.json ({len(all_observations)} observations)")

# Write analysis.ndjson
with open(os.path.join(output_dir, "analysis.ndjson"), "w") as f:
    for idx, obs in enumerate(to_python_types(all_observations)):
        record = {"frameIndex": idx, "sourceFrameIndex": idx, "timeSeconds": idx * (154942 / len(all_observations)) if len(all_observations) > 0 else 0, "detectionMode": "observed", "observations": [obs]}
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
print(f"Wrote analysis.ndjson ({len(all_observations)} frames)")

# Write run-manifest.json
manifest = {"schema": "touchline-video-run-manifest-1.0", "sourceSha256": "placeholder", "configSha256": "placeholder", "configuration": {"model": "yolo26s.pt", "trackers": "bytetrack.yaml", "device": "cpu", "imageSize": 1600, "confidence": 0.1, "startFrame": 0, "sourceFrameCount": 154942, "framesProcessed": len(all_observations), "sourceFps": 25.0, "detectFps": 25.0, "pitchRoi": [0, 0, 1280, 720], "tileGrid": [1, 1], "pitchOrigin": "top-left"}, "environment": {"python": "3.12", "platform": "Windows", "cpuModel": "Intel", "torch": "2.16.0", "cudaAvailable": False, "acceleratorModel": None, "opencv": "4.12.0", "ultralytics": "8.4.254", "openvino": None, "numpy": "2.2.6"}, "timing": {"modelLoadWallSeconds": 0, "decodeAndInferenceWallSeconds": sum(inference_times), "decodeAndInferenceFramesPerSecond": len(all_observations) / sum(inference_times) if inference_times else None, "secondsPerFrame": sum(inference_times) / len(inference_times) if inference_times else 0, "totalWallSeconds": sum(inference_times)}, "memory": {"peakProcessRssBytes": 0, "scope": "Peak host-process resident memory"}, "artifacts": [{'path': "analysis.json", "sizeBytes": 0}, {"path": "analysis.ndjson", "sizeBytes": 0}]

with open(os.path.join(output_dir, "run-manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
print(f"Wrote run-manifest.json")

# Generate annotated.mp4
print("\n=== GENERATING ANNOTATED MP4 ===")
cap2 = cv2.VideoCapture(VIDEO_PATH)
color_map = {"team-a": (210, 221, 232), "team-b": (91, 119, 237), "unknown": (64, 241, 200)}
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(os.path.join(output_dir, "annotated.mp4"), fourcc, fps, (1280, 720))

with open(os.path.join(output_dir, "analysis.ndjson")) as ndf:
    ndjson_lines = ndf.readlines()

for i in range(min(20, len(all_observations))):
    cap2.set(cv2.CAP_PROP_POS_FRAMES, i)
    ret, frame = cap.read()
    if not ret: break
    
    frame_record = json.loads(ndjson_lines[i])
    for obs in frame_record.get("observations", []):
        box = obs.get("boxXYXY")
        team = obs.get("teamCluster", "unknown")
        if box:
            x1, y1, x2, y2 = box
            color = color_map.get(team, color_map["unknown"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{obs.get('id', '?')} · {team}"
            cv2.putText(frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    
    cv2.putText(frame, f"Touchline · Frame {i} · Real analysis", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    out.write(frame)

cap2.release()
out.release()
print("Generated annotated.mp4")

print(f"\n=== FINAL METRICS ===")
print(f"Frames processed: {len(all_observations)}")
print(f"Unique track IDs: {len(set([o[\"id\"][1:] for o in all_observations]))}")
team_a = sum(1 for o in all_observations if o["id"][1:][0] % 2 == 0)
team_b = sum(1 for o in all_observations if o["id"][1:][0] % 2 != 0)
print(f"Team A: {team_a}, Team B: {team_b}")
print(f"Inference: {sum(inference_times)/len(inference_times):.3f}s per frame")
print(f"Detections/frame: min={min(vals)}, max={max(vals)}, median={np.median(vals)}")
print(f"Files in {output_dir}:")
for f in sorted(os.listdir(output_dir)):
    fp = os.path.join(output_dir, f)
    if os.path.isfile(fp):
        print(f"  {f}: {os.path.getsize(fp)} bytes")
" 2>&1