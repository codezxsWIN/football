# Touchline accuracy

Only measured numbers, each with the data it came from. Anything not listed here is **not validated**.
Measured 2026-12-24/25 on a Core Ultra 7 165H laptop with Arc graphics (not an Iris Xe).

## Reproduce

```
cd outputs/scripts
python validate_tracking.py --data <folder with SoccerTrack v2 videos/ and annotations/> --work run --frames 1500
python validate_metrica.py --data <folder with the six Metrica sample CSVs>
python -m unittest discover -p "test_*.py"
```

## Video pipeline: SoccerTrack v2 panoramas

Source: <https://huggingface.co/datasets/trackbench/soccertrack_v2> (CC BY 4.0). Player boxes are
labelled; the ball, referees and teams are not. Team labels come from the 20 reference frames in
`data/video-demo/reference-sample.json`. Settings were tuned on the first minute of match 118575, so
match 117093 (never used for tuning, no calibration) is the better guide to other footage.

Match 118575, first 60 s (1500 frames):

| Measure | Value |
|---|---|
| Player detection recall / precision (IoU 0.5) | 0.81 / 0.84. Many "false positives" are people the labels omit (referees, staff) or loose boxes |
| ID switches, before → after re-linking | 177 → 175 (22 players) |
| IDF1, before → after re-linking | 0.62 → 0.65 |
| Track IDs, before → after re-linking | 73 → 53 |
| Team (kit) accuracy | 85% (8% left "unknown", including goalkeepers) |
| Position error vs labelled metres, median / p90 | 2.2 m / 3.5 m (20 frames; about 1.8 m of this is a fixed offset of this camera's bundled calibration) |
| Box foot point vs labelled box, same calibration, median / p90 | 0.30 m / 0.96 m |
| Running distance per player-minute, pipeline vs labelled boxes | 100.4 m vs 97.7 m (+3%) |
| Top speed, pipeline vs labelled boxes | **32 vs 25 km/h** |
| Sprints, pipeline vs labelled boxes | 0 vs 0 |
| Speed of analysis | about 7–13 frames/s at 4096×1080 (the video is 25 fps); a 6000-frame run on a warm laptop fell to 4.7 |

Unseen match 117093, first 60 s, previous tracker → current tracker (whole pipeline):

| Measure | Value |
|---|---|
| ID switches after re-linking | 290 → 297 |
| IDF1 after re-linking | 0.43 → 0.56 |
| Track IDs for 22 players | 105 → 77 |
| Detection recall / precision | 0.87 / 0.65 → 0.86 / 0.75 |

Tracker alone, replayed on saved detections over longer stretches (before re-linking): the rest of
match 118575 (3 min) went from 530 to 437 switches, IDF1 0.35 → 0.46; match 117093 (2 min) from 557 to
548 switches, IDF1 0.27 → 0.40. **IDs still change often**: per-player totals over a match are not
reliable yet; team totals are steadier.

The remaining top speed error comes from track swaps and from far-side boxes a few pixels short, which
is several metres at that distance. Treat speed peaks and sprint counts from video as indicative only.

On the handheld stands clip (no labels), the current tracker marks 12.9 players per frame against 14.2
before, with 66 track IDs against 79. Detections scoring under 0.5 start a track there only after about
0.4 s of consistent sightings (never on panoramas, where this mostly added people beside the pitch).

### Ball

- **Wide panorama**, all 6000 frames: a ball is reported in 29% of frames (46% with flagged gap filling).
  Of 73 reported sightings (one every 25th frame with a ball) checked by eye by the assistant, 71 were the
  ball and 2 the assistant referee's flag. Very little is found in the first 70 s, where the ball is far
  from the camera and about 5 px wide. **Recall is not measured**: there is no labelled ball. The rules
  below were tuned on this video. (This full run used the previous player tracker.)
  - Small search tiles (the far ball is only found when a crop is enlarged, not shrunk).
  - On a fixed camera, candidates that match a median background of the last minute are rejected (pitch
    markings, lettering); a new track must move or be next to a player; flag-sized blobs are rejected.
  - An earlier version of this file said the ball could not be found on panoramas. That was wrong: the
    search used for the claim skipped the far half of the pitch.
- Broadcast-style fan footage (1080p, 17 s, France match): a ball is reported in 34% of frames (80% with
  flagged gap filling). In a sample of 22 sightings checked by eye by the assistant, 19 were the ball,
  2 the assistant referee's flag and 1 unclear. **Ball recall on broadcast footage is not measured**:
  there is no labelled ball for this clip and the ball cannot be picked out reliably by eye.

## Event and tactics logic: Metrica Sports sample games 1 and 2 (full matches)

Source: <https://github.com/metrica-sports/sample-data>. Positions are given, so these measure the
**logic on good tracking data only**. Video detection, ID and calibration errors are not included;
expect clearly worse results from video.

| Event / metric | Game 1 | Game 2 |
|---|---|---|
| Passes: precision / recall (±1 s, same team) | 0.91 / 0.77 (799 labelled) | 0.92 / 0.76 (964) |
| Pass sender correct (matched passes) | 97% | 96% |
| Turnovers: precision / recall (±2 s) | 0.54 / 0.67 | 0.49 / 0.65 |
| Possession, predicted vs labelled (team A) | 52.2% vs 51.3% | 52.5% vs 52.7% |
| Ball dead: precision / recall | 0.82 / 0.43 | 0.71 / 0.35 |
| Possible offside: flags on completed (allowed) passes | 3 of 799 | 1 of 964 |
| Labelled offside caught, from labelled passes | 1 of 1 | none labelled with a pass |
| Labelled offside caught, from detected passes | 0 of 1 | – |
| Foul suggestions without a whistle | 0 of 22 found, 32 wrong | 0 of 20 found, 25 wrong |
| Distance per full-match player: min / median / max | 3.7 / 10.2 / 11.2 km | 3.5 / 9.8 / 11.8 km |
| Maximum top speed | 36.1 km/h | 36.9 km/h |

- Offside is flagged only for the player the pass went to. Listing every team-mate standing offside
  would have produced about 180 flags in game 1, nearly all with no offence.
- Fouls: contact, slowing down and stoppage alone never matched a labelled foul, so the report
  suggests fouls **only when a whistle is also heard**. Foul accuracy with whistles is not measured.

## Synthetic benchmarks (unit tests)

**Pace** (`test_tl_pace.py`): a 5.0 m/s track reads 18.0 km/h and 50.00 m. With 0.5 m frame-to-frame
noise, distance over 240 m is within 0.2%. A standing player with 0.5 m noise gains about 5 m per minute;
with slowly drifting noise about **36 m per minute**, which is flagged and widens the uncertainty.

**Whistle** (`test_tl_events_whistle.py`, synthetic whistles in generated noise, 40 clips per row):
precision/recall 1.00 at −5 dB or better in white, pink and crowd noise; crowd noise at −10 dB
0.91/0.75, at −15 dB 0.83/0.48; no detection in white/pink noise at −15 dB. A 2.5 kHz electronic beep
also triggers. **Not tested on real match audio.**

**Broadcast graphics** (`test_tl_events_graphics.py`): rendered scoreboards read 40/40 (clock, score,
banner keyword), including 480×270 JPEG. Real broadcast fonts and overlays are **not tested**.

## Long matches and resume

A 30 s chunked run (10 s chunks) was killed during chunk 2 and restarted: chunk 1 was not redone and the
750 frames were continuous. Each chunk warms up on the previous 4 s: IDF1 on that run is 0.66 against
0.67 for a single pass, and 17–18 of 19 players keep their ID across each boundary. A full 45-minute half
has not been run end to end on video; at the measured speeds it
would take about 2–4 hours of analysis for a 4K panorama and 60–80 minutes for 1080p at 30 fps, plus the
report. The report for a 4-minute panorama took 37 s; before unneeded scoreboard OCR was skipped it took
291 s. Scoreboard reading is capped at 600 reads per video.

## PyTorch

The analyzer and report run with `torch` and `ultralytics` blocked (`test_tl_no_torch.py`, plus a
real run). Converting a model to OpenVINO the first time does need PyTorch, so on a blocked machine
copy `~/.cache/touchline` from another computer.

## Not validated

- Any match other than those above, and any Iris Xe machine.
- Ball recall (no labelled ball anywhere); ball rules on any panorama other than the test one.
- Goalkeeper, referee and staff labels (rules over kit colour and position; no labelled data).
- Cards, substitutions, VAR, goals, shots and corners from video or graphics on real footage.
- Foul suggestions with whistles; offside from video.
- Moving-camera calibration accuracy.
- Jersey-number reading (not implemented).
