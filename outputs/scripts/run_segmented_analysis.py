import os
import subprocess
import math
import cv2
from pathlib import Path

# Configuration
INPUT_VIDEO = Path("C:/Users/aksha/Downloads/football/outputs/videoplayback_copy.mp4")
OUTPUT_ROOT = Path("C:/Users/aksha/football/outputs/analyses/full_video_segmented")
CHUNK_DURATION_SECONDS = 300  # 5 minutes per chunk

def get_video_info(video_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, frame_count

def run_chunked_analysis():
    if not INPUT_VIDEO.exists():
        print(f"Error: Input video not found at {INPUT_VIDEO}")
        return

    fps, total_frames = get_video_info(INPUT_VIDEO)
    chunk_frames = int(CHUNK_DURATION_SECONDS * fps)
    
    print(f"Video: {total_frames} frames at {fps} fps. Chunk size: {chunk_frames} frames.")
    
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    
    start_frame = 0
    chunk_idx = 0
    
    while start_frame < total_frames:
        chunk_output = OUTPUT_ROOT / f"chunk_{chunk_idx:03d}"
        print(f"\n--- Processing Chunk {chunk_idx}: Frames {start_frame} to {min(start_frame + chunk_frames, total_frames)} ---")
        
        cmd = [
            "python", "-m", "scripts.analyze_video",
            str(INPUT_VIDEO),
            "--no-calibration",
            "--camera-mode", "broadcast",
            "--model", "yolo26s.pt",
            "--detect-fps", "5",
            "--crop-pitch-roi",
            "--start-frame", str(start_frame),
            "--max-frames", str(chunk_frames),
            "--output", str(chunk_output)
        ]
        
        # Run sequentially
        subprocess.run(cmd, check=True)
        
        start_frame += chunk_frames
        chunk_idx += 1

    print("\nAll chunks processed.")

if __name__ == "__main__":
    run_chunked_analysis()
