# Requirements checklist

Each requirement, its status and the evidence. **Done** = built and checked. **Partly** = built, but the
quality or validation limits below apply. Numbers and their data are in [ACCURACY.md](ACCURACY.md).

## Original asks

| Ask | Status | Notes |
|---|---|---|
| Run it locally | Done | `npm start`, see [RUN_LOCAL.md](../RUN_LOCAL.md) |
| Analyse your own video and mark players, not a preplanned demo | Done | Upload in the page; boxes appear while it analyses |
| Fast enough to watch | Partly | About 9 frames/s on 1080p and 4–5 on a 4K panorama on an Arc laptop; video plays at 25, so playback pauses to let analysis stay ahead |
| Compete with live play-by-play (FotMob) | Partly | Automatic candidates plus one-key tagging. FotMob's feed is entered by people; this is not as complete or reliable |

## 1. Detection

| Requirement | Status | Notes |
|---|---|---|
| Ball tracking with smoothing and flagged gaps | Partly | Built; single-frame ball recall 0.78 on TV frames, 0.48 on phone frames, often lost on panoramas |
| Player / goalkeeper / referee / staff / other, teams by kit | Partly | Rules over kit and position; referees kept out of teams 96% on TV frames; goalkeeper and staff unmeasured |
| Ignore spectators, bench, ball boys, signage | Done | Pitch-grass and calibration filters; people precision 0.97 on TV frames |
| Re-link broken tracks, ID switches before and after | Partly | Measured (IDF1 0.62→0.65); IDs still swap and fragment over long matches |
| Jersey numbers and player names (optional) | Done | Read by voting; roster names in UI, API, CLI and exports. Needs players of about 70 px or more |
| Shot type; track wide only; exclude replays | Partly | Replays found by hidden scoreboard or slow motion; tested on a composite clip, not real broadcasts |
| Ball live or dead | Partly | Dead precision 0.71–0.82, recall 0.35–0.43 on Metrica |

## 2. Pace and physical metrics

| Requirement | Status | Notes |
|---|---|---|
| Speed, acc/dec (±3 m/s², 0.5 s), sprints (25.2 km/h, 1 s), HSR (19.8), top speed, distance | Done | Table, player detail and PDF |
| Zones, speed bands, fatigue, heatmaps; per player, team, period, 15 min | Done | Player detail and team blocks in the page and PDF |
| Smoothing, >37 km/h invalid, gaps not invented, uncertainty, 5 m/s = 18.0 km/h | Done | `test_tl_pace.py` |
| Accuracy from video | Partly | Distance +3% against labelled boxes; top speed reads high (32 vs 25 km/h) |

## 3. Events

| Requirement | Status | Notes |
|---|---|---|
| Whistles from audio | Done | Synthetic noise P/R 1.00 at −5 dB or better; real match audio untested |
| Clock, score, cards, VAR, substitutions from graphics | Partly | All found on a composite clip; real broadcast graphics untested |
| Second yellow becomes red | Done | Same player, at least 60 s after the first |
| Possible offside (level is onside, always "possible") | Partly | 3 flags on 799 allowed passes (Metrica); needs calibration and the ball; unvalidated on video |
| Foul suggestions | Partly | Contact, deceleration, fall, stoppage; only with a whistle; accuracy unmeasured |
| Goals, shots, corners, throw-ins (optional model) | Done | Ball-path rules (held-out: throw-ins 0.88/0.94, shots 0.71/0.63, corners 1.00/0.57, goals 0.83/1.00 on good tracking); optional ONNX model hook fails quietly, no model included |
| Combine sources, raise confidence on agreement | Done | |

## 4. Tactics

| Requirement | Status | Notes |
|---|---|---|
| Possession, chains, passes, networks, turnovers, PPDA, formation, compactness, line height, width, pitch control, each with confidence | Partly | Passes P 0.91 / R 0.76 on good tracking data; from video they depend on calibration and a visible ball |

## 5. Human review

| Requirement | Status | Notes |
|---|---|---|
| Confirm, dismiss, edit; stored; exported as a labelled dataset | Done | Checked in the page |

## 6. Long matches

| Requirement | Status | Notes |
|---|---|---|
| Resumable halves with progress and ETA, merged timeline | Done | 45-minute half killed and resumed; survives restart (a physical reboot was not tried) |
| Tracks continue across chunks | Done | 16–21 of 21 kept at boundaries |
| JSON, CSV, Parquet, kloppy, floodlight, PDF | Done | floodlight checked with 1.2.0; kloppy file is very wide for long matches |

## 7. Validation

| Requirement | Status | Notes |
|---|---|---|
| Detection P/R, ball recall, ID switches, position error, event P/R per type, pace checks | Partly | Ball recall is single-frame; event P/R is on tracked positions, not video |
| State only measured accuracy and what is not validated | Done | ACCURACY.md |

## Constraints

| Constraint | Status | Notes |
|---|---|---|
| Intel Iris Xe | **Not checked** | No Iris Xe machine; measured on Arc |
| No PyTorch at run time (OpenVINO/ONNX) | Done | Pinned ONNX models download automatically if PyTorch is blocked |
| SoccerNet optional until NDA | Done | Not used |
| No video or datasets in the repository | Done | `test_tl_repository.py` |
| Existing tests pass; new modules tested | Done | Python, server and Node suites; CI |

## What would close the gaps

1. A run on an Iris Xe laptop.
2. A real TV recording of one half with its broadcast graphics and sound.
3. A football-specific ball model (check its licence) or labelled footage to train one.
4. Better re-identification (appearance model) to stop IDs fragmenting.
