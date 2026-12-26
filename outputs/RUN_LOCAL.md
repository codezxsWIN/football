# Run Touchline on a real broadcast clip

## 1. One-time setup

```
cd outputs
python -m venv .venv-vision
.venv-vision\Scripts\python -m pip install -r scripts/requirements-vision.txt -r scripts/requirements-openvino.txt
```

On macOS or Linux use `.venv-vision/bin/python`. The server uses this environment automatically.

## 2. Start everything (one command)

```
npm start
```

Opens the page on http://localhost:8000 and the analysis server on http://localhost:8001.

## 3. Analyse a clip from the page

1. Click **Open Clip** (or drop a video on the stage). H.264 MP4 and VP8 WebM play in any Chromium browser.
2. The page uploads it and draws boxes while the analysis is still running. Playback starts after a short
   lead and pauses only if it catches up with the analysis.
3. Players are coloured by the two kits found in the footage (Team A / Team B are not home/away labels).
   Goalkeeper and referee labels appear once the report is built.

The first run downloads the official YOLO26 weights and converts them to OpenVINO (cached in
`~/.cache/touchline`). If PyTorch is blocked, ready-made ONNX copies (checked by hash) are downloaded
instead. It runs on the Intel GPU when present, otherwise on the CPU, which is slower than real time for
HD video.

Options go in the page URL: `?model=yolo26s.pt&imageSize=960&confidence=0.2&device=cpu&start=300&frames=500`
(`model=yolo26s.pt` is more accurate and slower; a larger `imageSize` finds smaller players and is slower).

Measured on a Core Ultra 7 165H with Arc graphics, 1080p clip, YOLO26n at 1280 plus the ball search on
the NPU: about 44 frames/s on a cool machine. The same laptop later managed only 10–20 frames/s while
throttled; the video then pauses to let the analysis stay ahead.

## 4. Play-by-play

The **Play-by-Play** tab fills in as the video plays.

| Automatic (estimated from the video) | You tag (button or key) |
| --- | --- |
| Possession %, passes, long balls, "ball won", passing moves, crowd roars | Goal `G`, Shot `S`, Corner `C`, Foul `F`, Yellow `Y`, Red `R` |

- Pick the team with `1` / `2` before tagging. Tagged goals drive the score.
- Type over the team names (they default to the kit colours). Tags and names are saved in the browser per file.
- **Export** saves the feed and stats as JSON.
- The ball is found in only about a third of frames with general-purpose models, so passes are undercounted
  and possession is approximate. Replays in TV footage are counted as play.

## 5. Match report, pitch calibration and review

When analysis finishes, the **Match Report** tab shows physical metrics per player, tactics, detected
events, downloads and a list of what not to trust. The boxes are then updated with re-linked IDs and
goalkeeper/referee labels.

- **Pitch calibration** (needed for metres, km/h, offside and most tactics): open *Pitch calibration*,
  choose *Moving* (broadcast or hand-held) or *Fixed* camera, pause on a clear view, then pick at least
  four landmarks and click each on the video. **Re-analyse with pitch** runs it again. A moving-camera
  calibration is followed with optical flow until the next camera cut.
- **Review**: every detected event is a *candidate*. Confirm (✓), dismiss (✗) or edit (✎) it. Decisions are
  saved on the server, applied to every export, and downloadable as a labelled dataset.
- **Player names**: shirt numbers are read when players are large enough (candidates). Open *Player names*,
  enter lines such as `A 10 Name` (team A or B, number, name) and press *Apply names*. From the command
  line: `python -m touchline.report DIR --video V --roster roster.json`.
- Click a player for speed bands, pitch zones, accelerations, fatigue trend and heatmap.
- **Exports**: JSON, CSV, Parquet, kloppy (Metrica CSV), floodlight and a PDF report.
- **Long matches**: videos over 10 minutes run as 5-minute chunks. Progress and time left are shown, and
  the job continues after a restart of the server or computer. Reopen finished reports from
  *Earlier reports…*. The command line equivalent, with one file per half:

```
python -m touchline.longmatch first_half.mp4 second_half.mp4 --output analyses/match
python -m touchline.report analyses/match --video first_half.mp4
```

(Run both from `outputs/scripts`. Whistles and graphics are only read from the file given to `--video`.)

## 6. What is not measured

Read `docs/ACCURACY.md`. In short: the ball is often missed (especially far from the camera and on phone
footage), so passes, possession, offside, shots and restarts from video are weak; top speeds and sprint
counts read high; cards, substitutions and VAR come only from broadcast graphics, tested on composite
clips, not real broadcasts; track IDs can change when players are hidden or leave the frame.

## 7. Machines where Windows blocks PyTorch

Analysis and the report use OpenVINO and ONNX Runtime only. PyTorch is needed only to convert the YOLO
weights; without it the pinned ONNX models are downloaded automatically. To work offline, copy
`~/.cache/touchline` from another computer.

## 8. Offline analyzer from the command line

```
python scripts/play_segment.py "videoplayback (2).mp4"
python scripts/analyze_video.py "videoplayback (2).mp4" --no-calibration --camera-mode broadcast --start-frame 10500 --max-frames 250 --output analyses/run1 --format ndjson --no-annotated-video
```

`--no-calibration` gives boxes, track IDs and team colours in pixel space. Metre values (speed in km/h,
line height, back-line width) need a pitch calibration and are `null` without one.

## 9. Check a result is real

- `analysis.ndjson`: first line is a header. Look at `frameCountProcessed` and `stoppedAtCameraChange`
  (must be `null`; if it holds a message the run stopped early at a camera cut).
- Count frames: every line after the first is one frame.

## Why earlier offline runs stopped after 80 to 211 frames

The default fixed-camera mode stopped at the first detected camera cut, and with no calibration file
it opened a click-to-calibrate window on frame 0 (the title card). `--no-calibration` runs past cuts,
resets the tracker at each one, and never opens a window.

## Tests

```
npm test          # Node
npm run test:py   # Python, inside the environment above; also needs pandas and kloppy
```

No video or raw dataset may be committed (`test_tl_repository.py`). The sample video used by the
**Sample** button is therefore not in the repository.
