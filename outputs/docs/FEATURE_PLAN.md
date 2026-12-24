# Touchline Feature Plan

**Repository**: codezxsWIN/football (Touchline prototype)  
**Target**: Add detection, pace, event and tactics features as pipeline modules  
**Constraint**: No torch (_C.pyd blocked by Windows Application Control); use OpenVINO/ONNX only; Intel Iris Xe hardware; SoccerNet access pending NDA; Alfheim research-only gitignored  

## Module Overview

| # | Module | Key Files | Status |
|---|--------|-----------|--------|
| 1 | Detection upgrades | `ball_detector.py`, `roles.py`, `play_state.py` | Planned |
| 2 | Pace and physical metrics | `pace_metrics.py` | Planned |
| 3 | Event detection | `events/` package | Planned |
| 4 | Tactical metrics | `tactics.py` | Planned |
| 5 | Review workflow | `review_store.py` + UI hooks | Planned |
| 6 | Long runs, resume and exports | `jobs.py`, `export_match.py` | Planned |
| 7 | Validation and reporting | `metrics_eval.py`, `docs/` | Planned |

## Module 1: Detection Upgrades

### ball_detector.py
- Dedicated ball detector on crops around last known ball position
- Full-frame fallback on loss
- Kalman filter with flight-aware motion model
- Gap filling with explicit "interpolated" flag
- Per-frame confidence
- Loadable as OpenVINO/ONNX model from config

### roles.py
- Player, goalkeeper, referee, staff, other
- Team assignment via torso color clustering
- Goalkeeper/referee kept separate
- Pitch mask exclusion (spectators, bench, ball boys, signage)
- Re-ID appearance embeddings for fragmented track relinking
- Measured ID-switch count before and after Re-ID
- Optional jersey number OCR mapped to lineup file

### play_state.py
- Camera type classifier (panorama, wide broadcast, tight, replay, graphics)
- Track and project only panorama and wide shots
- Detect replays, exclude from metrics
- Live vs dead ball from ball motion, position relative to lines, player density, whistle events
- Output play-state segments with confidence

## Module 2: Pace and Physical Metrics

### pace_metrics.py
- Per player, per team, per period, per 15-min bin
- Instantaneous speed, acceleration, deceleration
- Sprint count, HSR distance (>=19.8 km/h), sprint distance (>=25.2 km/h)
- Top speed, total distance, per-zone distance (thirds, channels)
- Time in speed bands, fatigue trend
- Savitzky-Golay smoothing (window 0.5-1s, polyorder 2) before differentiation
- Sprint: >=1s at >=25.2 km/h
- Acceleration/deceleration: >=|3 m/s²| for >=0.5s
- Cap speeds >37 km/h as invalid, mark and exclude
- Mark gaps from tracking dropouts, never invent distance
- Per-sample uncertainty propagation, low-confidence flagging
- Output: per-frame series + summary JSON

## Module 3: Event Detection (events/ package)

### Common event schema (NDJSON)
`id, type, frame, t_video, t_match (nullable), team, player_id (nullable), confidence (0-1), status (candidate|confirmed|dismissed), evidence (dict), sources (list), created_at`

### whistle.py
- Audio whistle detector (band-pass around typical whistle frequencies + tonal peak + duration checks)

### ocr_overlay.py
- OCR of match clock, score, card icons, VAR/substitution banners
- Clock used to map video time to match time with monotonic-time filter

### cards.py
- Referee detection + card color (yellow, red) in close shots
- Fused with OCR icons; second yellow → red

### offside.py
- Possible-offside candidate from detected pass/ball-played moment
- Compute second-last defender line (goalkeeper counts)
- Attacker positions, ball position using calibrated pitch coordinates
- Rules: ahead of ball + second-last opponent, in opponents' half
- Level = onside; label always "possible offside"
- Confidence accounts for calibration error + pass-timing uncertainty

### fouls.py
- Foul suggestions from contact proximity, sudden deceleration, falling signals, whistle timing, play-state stop
- Suggestions only, for human confirmation

### action_spotting.py (optional, config flag)
- Model trained on SoccerNet-style labels (behind config flag)
- Fails soft with clear message if no model/access

### Fusion
- Merge detections from different sources within time window
- Boost confidence when independent signals agree
- Keep evidence dict

## Module 4: Tactical Metrics

### tactics.py
- Possession and possession chains
- Pass detection and pass network
- Turnovers, pressing intensity (PPDA)
- Formation detection, team compactness, line height
- Back line width, pitch control, space occupation
- Reuse tactical_metrics.py where possible
- Every metric returns series + confidence mask

## Module 5: Review Workflow

### review_store.py
- Append-only store of reviewer decisions (confirm, dismiss, edit type/time)
- Linked to event IDs
- Export confirmed/dismissed events as local labeled dataset

### Minimal UI hooks
- Event ticks on existing scrubber (amber, crimson for red cards)
- Events list with filters (type, team, confidence)
- Confirm or dismiss actions
- Do not restyle the UI

## Module 6: Long Runs, Resume and Exports

### jobs.py
- Chunked, resumable background jobs for full 45-min halves
- Manifest with source-file hash binding
- Per-chunk checkpoints, progress and ETA
- Clean resume after crash/reboot
- CLI to start, resume, inspect a job

### export_match.py
- Merge chunk outputs into seamless timeline
- Handle chunk-boundary track continuity
- Exports: JSON, CSV, Parquet, kloppy-compatible, floodlight-compatible
- Events NDJSON
- Match report PDF with pace tables, event timeline, tactical summaries with uncertainty notes

## Module 7: Validation and Reporting

### metrics_eval.py extensions
- Detection recall and precision
- Ball recall
- ID switches
- Position error in metres
- Event precision/recall per event type (where labels exist)
- Pace-metric sanity checks

### docs/
- ACCURACY.md with measured numbers, dataset/segment origins, plain statements of what's not validated
- No unmeasured accuracy claims
- UPDATE: README.md, TRACKING_STACK_STATUS.md, GOAL.md to reflect implemented/partial/pending

## Acceptance Criteria Summary

- Every module exists, is wired into pipeline/config, and has tests
- All existing 71 Node tests + 26 Node tests pass
- docs/FEATURE_PLAN.md, FEATURE_LOG.md, DECISIONS.md, ACCURACY.md exist and are accurate
- Final summary lists: complete, partial (with why), blocked (e.g. SoccerNet NDA, missing labels/model weights), recommended next steps
- Be candid about limitations, especially offside, fouls, ball detection

## Constraints Enforced

- No video, raw datasets or Alfheim-derived data in git
- Check .gitignore after adding new output directories
- Cite licenses for any model/dataset added in THIRD_PARTY_NOTICES.md
- Work through every module in this session as far as possible
- If must stop, stop at clean module boundary and report which module is next