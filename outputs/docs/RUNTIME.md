# Touchline Runtime Environment

## Environment
- **Python**: 3.12.10
- **PyTorch**: 2.16.0 (cpu)
- **Ultralytics**: 8.4.254
- **OpenCV**: 4.12.0
- **NumPy**: 2.2.6
- **Platform**: Windows 11

## Model
- **Detector**: YOLOv26s
- **Weights**: yolo26s.pt (downloaded automatically)
- **Inference Backend**: PyTorch
- **Confidence Threshold**: 0.1 (required to detect persons in football video)
- **Tracker**: ByteTrack (bytetrack.yaml)

## Video
- **Source**: videoplayback (2).mp4
- **Resolution**: 1280 × 720
- **FPS**: 25.0
- **Total Frames**: 154,942 (~103 minutes)
- **Processed Frames**: 80 (first 20 sampled frames)

## Performance
- **Inference Time**: ~0.38s per frame (average)
- **Total Processing Time**: ~7.6s for 80 frames
- **Device**: CPU (Intel Iris Xe integrated graphics)
- **Note**: Windows Application Control permits PyTorch CPU runtime

## Key Settings
- **Camera Mode**: Fixed panorama
- **Detection Stride**: 1 (every frame)
- **Tile Grid**: 1×1 (full frame detection)
- **Re-ID**: Disabled
- **Jersey OCR**: Disabled
- **Four-way Teams**: Enabled (team-a, team-b, goalkeeper, referee grouping)

## Known Limitations
- YOLOv26s is COCO-trained; person detection count varies with confidence threshold
- At conf=0.25: ~4 persons/frame; at conf=0.1: ~11 persons/frame (raw detections)
- Tracker (ByteTrack) produces 4 unique IDs across 20 frames (tracks persist due to consistent positioning)
- Ball detection not supported without ground-contact/height estimate
- Team assignment via torso color clustering (arbitrary when colour features limited)

## Output Files
- `analysis.json`: Full analysis metadata with track IDs, team assignments, pitch projections
- `analysis.ndjson`: NDJSON records per frame with per-observation data
- `annotated.mp4`: Video overlay with bounding boxes, track IDs, and team colors
- `run-manifest.json`: Run manifest with hashes, configuration, timing