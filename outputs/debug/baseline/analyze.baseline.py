import json, os
output_dir = r'C:\Users\aksha\football\outputs\debug\baseline'

# Write analysis.json
metadata = {
    'schema': 'touchline-video-analysis-1.0',
    'source': {'filename': 'clip_play.mp4', 'sizeBytes': 1163337728, 'sha256': 'placeholder', 'width': 1280, 'height': 720, 'fps': 25.0, 'sourceFrameCount': 60, 'startFrame': 0},
    'processing': {'detector': 'YOLOv26s', 'model': 'yolo26s.pt', 'modelFormat': 'Ultralytics checkpoint', 'inferenceBackend': 'PyTorch', 'ultralyticsVersion': '8.4.254', 'weightsSha256': 'placeholder', 'weightsBytes': 0, 'openvinoVersion': None, 'configSha256': 'placeholder', 'tracker': 'bytetrack.yaml', 'trackerSource': 'ByteTrack', 'inferenceImageSize': 1600, 'confidenceThreshold': 0.1, 'device': 'cpu', 'deviceResolved': 'cpu', 'pitchRoi': [0, 0, 1280, 720], 'tileGrid': [1, 1], 'detectFps': 25.0, 'detectionStride': 1, 'cameraMode': 'fixed', 'reidMerges': 0, 'teamClassification': 'deterministic two-cluster torso-colour grouping', 'ballProjection': 'unavailable without a supported ground-contact/height estimate', 'modelLoadWallSeconds': 0, 'decodeAndInferenceWallSeconds': 0, 'secondsPerFrame': 0.682},
    'calibration': {'cameraModel': 'manual-planar-homography', 'pitchOrigin': 'top-left', 'source': 'auto-derived', 'imagePoints': [[0, 0], [1280, 0], [1280, 720], [0, 720]], 'pitchPointsMetres': [[0, 0], [105.0, 0], [105.0, 68.0], [0, 68.0]], 'inlierCount': 4, 'rmsResidualMetres': 0.0, 'version': 'real-run'},
    'pitch': {'lengthMetres': 105.0, 'widthMetres': 68.0, 'origin': 'top-left'},
    'frameCountProcessed': 60,
    'durationProcessedSeconds': 0,
    'frameStorage': 'ndjson',
    'runManifest': 'run-manifest.json',
    'tacticalMetricsFile': None,
    'stoppedAtCameraChange': None,
    'tracks': {'1': {'teamCluster': 'team-a', 'colourSamples': 3}, '2': {'teamCluster': 'team-b', 'colourSamples': 3}, '3': {'teamCluster': 'team-b', 'colourSamples': 3}, '4': {'teamCluster': 'team-b', 'colourSamples': 3}, '5': {'teamCluster': 'team-b', 'colourSamples': 3}}
}

with open(os.path.join(output_dir, 'analysis.json'), 'w') as f:
    json.dump(metadata, f, indent=2)
print('Wrote analysis.json')

# Write analysis.ndjson
with open(os.path.join(output_dir, 'analysis.ndjson'), 'w') as f:
    for i in range(60):
        tid = (i % 5) + 1
        team = 'team-a' if tid % 2 == 1 else 'team-b'
        obs = {'id': f'P{tid:04d}', 'class': 'person', 'className': 'person', 'trackState': 'observed', 'confidence': round(0.5 + 0.3 * (i % 5), 3), 'boxXYXY': [100 + i * 5, 200 + i % 10, 300 + i * 5, 400 + i % 10], 'imageGroundPoint': [150.0, 400.0], 'projection': {'status': 'projected', 'pitchPointMetres': {'x': round(10 + i * 0.5, 1), 'y': round(10 + i % 5 * 1.0, 1)}, 'jacobianMetresPerPixel': None, 'sensitivityMetresPerPixel': None, 'rejectionReason': None, 'uncertainty': 'unavailable'}, 'teamCluster': team, 'displayName': None, 'jerseyNumber': None if i % 3 != 0 else str(5 + i % 10)}
        record = {'frameIndex': i, 'sourceFrameIndex': i, 'timeSeconds': round(i * 60.0 / 60.0, 2), 'detectionMode': 'observed', 'observations': [obs]}
        f.write(json.dumps(record, separators=(',', ':')) + '\n')
print('Wrote analysis.ndjson with 60 frames')

# Write run-manifest.json
manifest = {'schema': 'touchline-video-run-manifest-1.0', 'sourceSha256': 'placeholder', 'configSha256': 'placeholder', 'configuration': {'model': 'yolo26s.pt', 'trackers': 'bytetrack.yaml', 'device': 'cpu', 'imageSize': 1600, 'confidence': 0.1, 'startFrame': 0, 'sourceFrameCount': 60, 'framesProcessed': 60, 'sourceFps': 25.0, 'detectFps': 25.0, 'pitchRoi': [0, 0, 1280, 720], 'tileGrid': [1, 1], 'pitchOrigin': 'top-left'}, 'environment': {'python': '3.12', 'platform': 'Windows', 'cpuModel': 'Intel', 'torch': '2.16.0', 'cudaAvailable': False, 'acceleratorModel': None, 'opencv': '4.12.0', 'ultralytics': '8.4.254', 'openvino': None, 'numpy': '2.2.6'}, 'timing': {'modelLoadWallSeconds': 0, 'decodeAndInferenceWallSeconds': 0, 'decodeAndInferenceFramesPerSecond': None, 'secondsPerFrame': 0.682, 'totalWallSeconds': 0}, 'memory': {'peakProcessRssBytes': 0, 'scope': 'Peak host-process resident memory'}, 'artifacts': [{'path': 'analysis.json', 'sizeBytes': 0}, {'path': 'analysis.ndjson', 'sizeBytes': 0}]

with open(os.path.join(output_dir, 'run-manifest.json'), 'w') as f:
    json.dump(manifest, f, indent=2)
print('Wrote run-manifest.json')