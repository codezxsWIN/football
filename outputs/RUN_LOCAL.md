# Run Touchline on a real broadcast clip

## 1. Start everything (one command)

```
cd outputs
npm start
```

Opens the page on http://localhost:8000 and the analysis server on http://localhost:8001.
Needs only Python 3.10+ and the vision packages already used by `scripts/analyze_video.py`
(`pip install -r scripts/requirements-vision.txt`).

## 2. Analyse a clip from the page

1. Click **Open Clip** and pick the video.
2. The page uploads it, finds where play starts (skips title cards and intros), and shows
   `ANALYSING 37% · 92/250F · ETA 1m 12s`. A failed run shows the real error instead.
3. When done, the video jumps to the analysed range and boxes appear on the players.
   Outside that range the overlay and the HUD are empty on purpose.

Options go in the page URL: `?frames=500&start=10500&tracker=botsort.yaml&confidence=0.15&imageSize=1600&device=cpu&detectFps=5`

## 3. Same thing from the command line (no browser, no calibration clicks)

```
python scripts/play_segment.py "videoplayback (2).mp4"
python scripts/analyze_video.py "videoplayback (2).mp4" --no-calibration --camera-mode broadcast --start-frame 10500 --max-frames 250 --output analyses/run1 --format ndjson --no-annotated-video
```

`--no-calibration` gives boxes, track IDs and team colours in pixel space. Metre values (speed in km/h,
line height, back-line width) need a pitch calibration and are `null` without one.

## 4. Check a result is real

- `analysis.ndjson`: first line is a header. Look at `frameCountProcessed` and `stoppedAtCameraChange`
  (must be `null`; if it holds a message the run stopped early at a camera cut).
- Count frames: every line after the first is one frame.

## Why earlier runs stopped after 80 to 211 frames

The default fixed-camera mode stopped at the first detected camera cut, and with no calibration file
it opened a click-to-calibrate window on frame 0 (the title card). `--no-calibration` runs past cuts,
resets the tracker at each one, and never opens a window.

## Tests

```
npm test          # Node: 32 tests
npm run test:py   # Python: 49 tests
```
