#!/usr/bin/env python3
"""Build a source-bound, per-shot pitch calibration file from a local clip."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

try:
    import cv2
except ImportError as error:
    print("OpenCV is required; install scripts/requirements-vision.txt.", file=sys.stderr)
    raise SystemExit(2) from error


PITCH_CORNERS = [[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def calibrate(video: Path, output: Path) -> dict:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open video: {video}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_count < 1 or fps <= 0 or width < 1 or height < 1:
        capture.release()
        raise ValueError("Video must report a known frame count, frame rate and size.")

    window = "Touchline shot calibration · source frames"
    preview_scale = min(1.0, 1280 / width, 720 / height)
    preview_width, preview_height = max(1, round(width * preview_scale)), max(1, round(height * preview_scale))
    cursor = {"frame": 0}
    last_displayed = [-1]
    current_preview = {"image": None}
    saved: list[dict] = []
    active_start = 0
    points: list[list[float]] = []
    phase = "calibrating"

    def on_seek(value: int) -> None:
        cursor["frame"] = int(value)

    def paint() -> None:
        if current_preview["image"] is None:
            return
        view = current_preview["image"].copy()
        for index, (u, v) in enumerate(points):
            x, y = round(u * preview_scale), round(v * preview_scale)
            cv2.circle(view, (x, y), 7, (64, 240, 190), -1)
            cv2.putText(view, str(index + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        shot_number = len(saved) + 1
        if phase == "calibrating":
            line = f"SHOT {shot_number} · begins at frame {active_start} · click pitch corners TL TR BR BL ({len(points)}/4) · Enter saves"
        else:
            line = f"SHOT {len(saved)} saved · seek to the first frame of the next camera view and press N · W writes file"
        cv2.rectangle(view, (0, 0), (preview_width, 56), (10, 15, 12), -1)
        cv2.putText(view, line[:115], (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 235), 1, cv2.LINE_AA)
        cv2.putText(view, f"Frame {cursor['frame']} / {frame_count - 1} · Esc cancels · R clears points", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 215, 200), 1, cv2.LINE_AA)
        cv2.imshow(window, view)

    def on_click(event: int, x: int, y: int, _flags: int, _parameter: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or phase != "calibrating" or len(points) >= 4:
            return
        points.append([x / preview_scale, y / preview_scale])
        paint()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, preview_width, preview_height)
    cv2.createTrackbar("Source frame", window, 0, max(1, frame_count - 1), on_seek)
    cv2.setMouseCallback(window, on_click)
    print("Calibrate each camera view separately. Seek to the exact first frame of a new view before pressing N.")
    print("For each shot, click pitch corners in TL, TR, BR, BL order and press Enter. Press W to save; Esc cancels.")
    try:
        while True:
            frame_index = cursor["frame"]
            if last_displayed[0] != frame_index:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Could not read source frame {frame_index}.")
                current_preview["image"] = cv2.resize(frame, (preview_width, preview_height), interpolation=cv2.INTER_AREA if preview_scale < 1 else cv2.INTER_LINEAR)
                last_displayed[0] = frame_index
                paint()
            key = cv2.waitKey(25) & 0xFF
            if key == 27:
                raise ValueError("Shot calibration cancelled; no schedule was written.")
            if key in (ord("r"), ord("R")) and phase == "calibrating":
                points.clear()
                paint()
            elif key in (10, 13) and phase == "calibrating":
                if frame_index != active_start:
                    print(f"Select frame {active_start} before saving this shot calibration.")
                elif len(points) != 4:
                    print(f"Shot {len(saved) + 1} needs exactly four pitch-corner clicks (have {len(points)}).")
                else:
                    saved.append({"id": f"shot-{len(saved) + 1:03d}", "startFrame": active_start, "imagePoints": [point[:] for point in points], "pitchPointsMetres": PITCH_CORNERS})
                    phase = "saved"
                    paint()
                    print(f"Saved shot {len(saved)} starting at frame {active_start}.")
            elif key in (ord("n"), ord("N")) and phase == "saved":
                if frame_index <= active_start:
                    print("Seek forward to the first frame of the next camera view before pressing N.")
                else:
                    active_start = frame_index
                    points.clear()
                    phase = "calibrating"
                    paint()
                    print(f"Next camera shot starts at frame {active_start}; calibrate this view now.")
            elif key in (ord("w"), ord("W")) and phase == "saved":
                shots = []
                for index, entry in enumerate(saved):
                    end_frame = saved[index + 1]["startFrame"] - 1 if index + 1 < len(saved) else frame_count - 1
                    shots.append({**entry, "endFrame": end_frame})
                document = {
                    "schema": "touchline-shot-calibrations-1.0",
                    "pitchOrigin": "top-left",
                    "sourceVideoSha256": sha256_file(video),
                    "sourceFrameCount": frame_count,
                    "sourceFps": fps,
                    "frameSize": [width, height],
                    "pitch": {"lengthMetres": 105, "widthMetres": 68, "origin": "top-left"},
                    "selectionMethod": "manual shot start frames and four clicked pitch corners",
                    "shots": shots,
                }
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
                print(f"Wrote {output} with {len(shots)} source-bound shot calibrations.")
                return document
    finally:
        cv2.destroyWindow(window)
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Rights-cleared local source clip")
    parser.add_argument("--output", type=Path, help="Schedule path; defaults beside the clip as <stem>.shot-calibrations.json")
    args = parser.parse_args()
    video = args.video.expanduser().resolve()
    if not video.is_file():
        parser.error(f"Video not found: {video}")
    output = args.output.expanduser().resolve() if args.output else video.with_name(f"{video.stem}.shot-calibrations.json")
    calibrate(video, output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Calibration failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
