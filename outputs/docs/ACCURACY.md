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
  Single-frame ball figures on labelled frames are below.

## Detection on hand-labelled frames

Source: <https://github.com/skaczylo/Football-Image-Dataset> (CC BY 4.0), 1920×1080 frames with ball,
player and referee boxes. Nothing was tuned on it. Video-game frames are left out. Frames are judged one
at a time, so the live pipeline's tracking over time is not included.

```
python validate_images.py --data <dataset folder> --work run
```

| Measure | TV broadcast (57 frames) | Phone/camera (512 frames) |
|---|---|---|
| People (players and referees): recall / precision | 0.94 / 0.97 | 0.89 / 0.92 |
| Ball: recall / precision | 0.78 / 0.86 (46 balls) | 0.48 / 0.46 (417 balls) |
| Players given a team | 96% | 64% |
| Referees kept out of both teams | 96% | 73% |

With the ready-made ONNX models (used when PyTorch is blocked), TV broadcast: people 0.92 / 0.97, ball
0.76 / 0.83, referees kept out 97%. Team accuracy is not measured here (the dataset has no team labels).

**Jersey numbers**: on 60 large player crops from the TV frames, with 15 numbers read by eye, text
recognition read 6 correctly and 1 wrongly per single crop. A track needs two agreeing reads; on a
5-minute panorama stretch 8 numbers were reported and all 8 were correct when checked by eye (the
assistant), 5 of them single reads shown at low confidence. Players smaller than about 70 px are not read.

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
| Maximum top speed | 33.4 km/h | 33.8 km/h |
| Throw-ins: precision / recall (±5 s) | 0.90 / 0.96 (28) | 0.88 / 0.94 (32) |
| Corners: precision / recall (±5 s) | 1.00 / 0.55 (11) | 1.00 / 0.57 (7) |
| Shots: precision / recall (±2 s) | 0.50 / 0.54 (24) | 0.71 / 0.63 (24) |
| Goals: precision / recall (±5 s) | 0.75 / 1.00 (3) | 0.83 / 1.00 (5) |

- Restart and shot rules were tuned on game 1; game 2 is the held-out figure. They need the ball, so from
  video, where the ball is often missed, expect far lower recall.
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

## Live test with broadcast graphics (composite clip)

A 90 s clip made from SoccerTrack footage with synthetic TV graphics and whistle tones, run through the
app: 5 of 5 whistles, both yellow cards with shirt number and team, the second-yellow red card, the goal
(scoreboard and banner), the substitution, the VAR check and the slow-motion replay were all found, and the
full-screen graphic was classified as graphics. This shows the paths work end to end; it is **not**
accuracy on real broadcasts.

## Long matches and resume

A full 45-minute half (67,500 frames at 4096×1080, a 4-minute SoccerTrack clip looped, with pitch
calibration) ran as 9 chunks. It was killed during chunk 2 and resumed, and a crash in chunk 3 was also
resumed; finished chunks were not redone and the merged timeline has no frame gaps. At chunk boundaries
16–21 of about 21 players keep their ID (except where the looped footage jumps back to its start).
Analysis ran at 2–14 frames/s (about 4–5 typical), so a 4K half takes roughly 3–5 hours here; the report
then took 11 minutes with a peak of 4.5 GB of memory. **Over a half the tracker produced about 1,200
track IDs**, so per-player totals do not cover a whole half; team totals are the usable figure. The same
fragmentation makes the kloppy CSV very wide (about 370 MB per team).

A shorter 30 s run killed mid-chunk matched a single pass closely: IDF1 0.66 against 0.67.
The report for a 4-minute panorama took 37 s; 1080p footage is faster to analyse. Scoreboard reading is
capped at 600 reads per video.

## PyTorch

The analyzer and report run with `torch` and `ultralytics` blocked (`test_tl_no_torch.py`, plus real
runs). When PyTorch cannot convert the YOLO weights, hash-pinned ONNX copies are downloaded instead
(figures above).

## Exports

The floodlight export loads with floodlight 1.2.0 (positions match; `DistanceModel` runs). The kloppy
export loads with kloppy (tests).

## Not validated

- Any match other than those above, and any Iris Xe machine.
- Ball recall on video (the labelled frames measure single-frame detection only); ball rules on any
  panorama other than the test one.
- Goalkeeper and staff labels (rules over kit colour and position; no labelled data).
- Cards, substitutions, VAR, goals and replays from real broadcast footage.
- Foul suggestions with whistles; offside, shots, corners and throw-ins from video.
- Moving-camera calibration accuracy.
