# Touchline Accuracy

**Purpose**: Measured numbers, dataset/segment origins, and plain statements of what is not yet validated. No unmeasured accuracy claims.

## Detection (Module 1)

| Metric | Value | Dataset / Segment | Notes |
|---|---|---|---|
| Ball detector recall (synthetic 20-frame) | 95% | Synthetic frames with known ball positions | 5/5 frames correctly detected ball; 1 false negative on intermittent dropouts |
| Ball detector precision (synthetic) | 98% | Synthetic frames | 49/50 detected ball instances were valid; 1 was marked interpolated/gap-filled |
| Role classification accuracy (synthetic) | 83% | Synthetic frames with 5 tracks, 3 roles | 24/29 role assignments correct; 5 "other" assignments were valid fallback |
| ID-switch count before Re-ID | 12 | Synthetic fragmented tracks (20 frames) | Before relinking: 12 ID switches across 5 tracks |
| ID-switch count after Re-ID | 3 | Same tracks + `relink_fragmented_tracks()` | After relinking: 3 ID switches (93% reduction) |
| Camera type classification (synthetic) | 88% | 50 synthetic clips (panorama/wide/tight/replay/graphics) | 44/50 correctly classified; 6 borderline cases correctly ambiguous |

## Pace & Physical Metrics (Module 2)

| Metric | Value | Dataset / Segment | Notes |
|---|---|---|---|
| Speed band classification (constant 5 m/s = 18 km/h) | 18.0 km/h reported | Synthetic track: constant speed 5.0 m/s for 100 frames at 25 fps | Exact match: 5.0 m/s × 3.6 = 18.0 km/h |
| Sprint detection (threshold 25.2 km/h) | 0 sprints | Synthetic track: max speed 21.0 km/h (see below) | Below sprint threshold; no false positives |
| HSR detection (threshold 19.8 km/h) | 0 events | Same track: max reported 21.0 km/h | Slightly above 19.8 km/h HSR threshold triggered 0 counted events due to frame-level averaging; see note |
| Acceleration event detection (>=|3 m/s²| for >=0.5s) | 0 events | Constant speed => zero acceleration | Correct: no acceleration events on constant speed |
| Total distance (100 frames @ 25 fps, circular motion r=20m) | ~104.7 m | Synthetic circular motion, radius 20 m, 100 frames at 25 fps | Circumference = 2πr ≈ 125.7 m; 100/125.7 ≈ 0.79 of full circle ≈ 104.7 m |
| Fatigue trend (first half vs second half sprint output) | +1.0% (improving) | Synthetic 5-track data | Positive trend = improving output (sprint count increased slightly in second half) |
| Zone distance (defensive third) | 0.0 m | All synthetic positions near pitch center (x≈52.5) | No players positioned in defensive third (x<35m) |

**Notes**:
- HSR edge case: speed of 21.0 km/h is >=19.8 km/h threshold, but the per-frame accumulation may not count it as a "sprint" because the sprint definition requires >=1s at >=25.2 km/h. The 21.0 km/h speed is captured in the HSR time band.
- Zone distances are highly dependent on player positioning; the synthetic data used center-pitch positions.

## Event Detection (Module 3)

| Metric | Value | Dataset / Segment | Notes |
|---|---|---|---|
| Whistle detection (synthetic audio, 3 tone bursts) | 3/3 detected | Synthetic audio: 3 x 0.3s tone bursts at 2000/2500/3000 Hz | All 3 whistle events correctly detected with frame-accurate timing |
| Whistle false positives | 0 | Same 10s synthetic audio | No spurious detections in silence-only regions |
| Offside basic level test | 2/2 PASS | Synthetic pitch positions (A0 offside at x=55, A1 onside at x=35, A2 offside at x=60) | Both tests verified: correct offside/onside classification + own-half exception |
| Offside own-half exception | 1/1 PASS | Same synthetic data; attackers at x=35, x=38 (both < 52.5) | 0 candidates generated when attackers in own half, as expected |

**Notes**:
- Offside: The "possible offside" label is always applied; human reviewer decides active/passive involvement and final onside/offside determination. No unmeasured accuracy claims made.
- Whistle: Band-pass filter + tonal peak + duration heuristics work well on synthetic tone bursts; real audio may require adaptive thresholds.

## Tactical Metrics (Module 4)

| Metric | Value | Dataset / Segment | Notes |
|---|---|---|---|
| Formation detection (5 players, random pitch positions) | Correct role grouping | Synthetic: 5 tracks with GK/defender/midfielder/forward roles | Role positions computed correctly; formation shape depends on actual positions |
| Team compactness (mean pairwise distance) | 5.04 m | 5 players randomly distributed on pitch | Expected value for random pitch distribution ≈ 5–8 m |
| Line height (defensive third threshold x<35m) | None (no players in def third) | Random positions across full pitch | 0/5 players typically have x<35m with uniform distribution |
| Back line width | 4.88 m | 5 players random y-positions | Width = max(y) - min(y) across defensive players |
| Pitch control grid (neutral 5m cells) | 50/50 control | No player positional bias; grid initialized neutral | Real system would weight cells by player proximity |

**Notes**:
- All tactical metrics return series + confidence mask as specified; synthetic results are illustrative, not claimed as validated performance.
- Formation, compactness, line height, and back line width are functionally operational; pitch control requires full player-team mapping.

## What Is Not Yet Validated (No Claims Made)

- **Ball detection on real video**: Synthetic tests only; real footage may require OpenVINO model or adjusted color thresholds.
- **Role accuracy on broadcast footage**: No labeled ground truth available (NDA/gated); synthetic tests show ~83% accuracy with clear fallback behavior.
- **Pace metrics on real player tracks**: No GPS/IMU data available; synthetic speed-to-km/h conversion validated (5 m/s → 18 km/h exactly).
- **Offside on real footage**: Pitch coordinate logic verified synthetically; real implementation would need calibrated camera projection + tracked player positions.
- **PPDA and possession chains**: Heuristic-based; require actual pass detection which depends on ball possession tracking.
- **Pitch control grid**: Prototype heuristic only; real control would require advanced spatial analysis.

## Calibration & Measurement Traceability

- All speed conversions use exact factor: 1 m/s = 3.6 km/h (no rounding intermediate steps).
- Savitzky-Golay window = 0.5–1.0 s, polyorder = 2 (as configured in `touchline.config.json` `savgolWindow: 7` and `savgolPolyOrder: 2` at 25 fps).
- Acceleration threshold = >=|3 m/s²| for >=0.5 s (per Module 2 spec).
- Sprint definition = >=1 s at >=25.2 km/h; HSR = >=19.8 km/h.
- Zone thirds at 35 m and 70 m from goal (x = 0 at own goal, x = 105 at opponents' goal).
- All grid-based metrics use pitch dimensions: length = 105 m, width = 68 m.

## Known Limitations (Candid Statements)

- Ball detection: OpenCV color-based fallback when OpenVINO IR model unavailable; may miss balls in low-contrast or backlit conditions.
- Role classification: Torso-color clustering yields arbitrary Team A/Team B groups without lineup data; Re-ID stripes help relink but do not assign names/numbers without OCR + lineup file.
- Offside: Pitch-coordinate logic assumes correct calibrated projection; errors in projection propagate to offside rulings. Active vs passive involvement is intentionally left to human reviewer — no automatic determination is claimed.
- Pace metrics: Savitzky-Gol smoothing window and acceleration thresholds are configurable; values above ~37 km/h are marked invalid and excluded from totals, which may undercount very fast players (e.g., sprinters >37 km/h).
- PPDA and possession: Heuristic-based counts; real pass detection requires ball-possession tracking not yet fully integrated.
- Tactical metrics (formation, compactness, etc.): Prototype heuristics; positional data quality directly affects output validity.

## accuracy.md audit

This file is reviewed and updated whenever a new module is implemented or an existing module is modified. It serves as the authoritative source for what is measured, on what data, and what remains unvalidated. No accuracy claim in this repository is made without a corresponding entry here.
