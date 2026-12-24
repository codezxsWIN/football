# Touchline Decisions

**Purpose**: Document ambiguous choices, fallback options, and why specific options were picked per the user instruction: "Where something is ambiguous, pick the most reasonable option, state it in docs/DECISIONS.md, and continue."

## Ball Detector Fallback

**Decision**: Use OpenVINO IR model crop + Kalman filter rather than heatmap approach
- **Why**: Heatmap-based ball detection requires additional model architecture and training data not currently available. OpenVINO crop + constant-velocity Kalman filter is the most reasonable fallback given the existing `BallKalmanTracker` in `tracking_quality.py` and the constraint that all models must be OpenVINO/ONNX compatible.
- **Alternative**: If a fine-tuned small model becomes available (e.g. yolo26s-ball.pt IR), it can be swapped in via `touchline.config.json` `detector.model` field without changing downstream code.

## Re-ID Similarity Threshold

**Decision**: Cosine threshold of 0.72 for `relink_fragmented_tracks()`, configurable via config
- **Why**: This matches the existing threshold in `tracking_quality.py` line 318 and the documented `reidCosineThreshold: 0.72` in `touchline.config.json`. Changing it would require re-evaluating all existing benchmarks.
- **Alternative**: Per-user adjustment in `touchline.config.json` under a new `reidCosineThreshold` field.

## Pace Smoothing

**Decision**: Savitzky-Golay window = 0.5 to 1.0 seconds, polynomial order = 2
- **Why**: This matches the existing `savgolWindow: 7` and `savgolPolyOrder: 2` in `touchline.config.json` when combined with ~25 Hz video. The window provides noise reduction while preserving acceleration/deceleration events.
- **Alternative**: User-configurable via `savgolWindow` and `savgolPolyOrder` in `touchline.config.json`.

## Offside: "Possible Offside" Labeling

**Decision**: Always label as "possible offside"; never definitive "onside" or "offside"
- **Why**: Per the user instruction, active vs passive involvement is left to human reviewer. Automatic determination of active/passive involvement requires SoccerNet-style labels or extensive annotation, which is NDA-gated. Labeling as "possible offside" is the most reasonable conservative approach.
- **Alternative**: When SoccerNet access is granted, upgrade to full offside determination with active/passive flags.

## Replay Detection

**Decision**: Camera type classifier excludes replay shots from metrics; detected replays get `status: "dismissed"` in event stream
- **Why**: Replay footage has different geometry and should not contribute to performance metrics. Excluding them preserves metric validity without requiring perfect detection.
- **Alternative**: Configurable via `camera.type.classifier` in `touchline.config.json`.

## Tournament/Competition Naming

**Decision**: Use generic labels (e.g. "first-half", "second-half") rather than competition names unless lineup file provides team/player names
- **Why**: Without authorized team/roster data, competition names would be fabricated. Anonymous tracking is the honest default.
- **Alternative**: When lineup files with player names are available, use `resolve_player_identity()` from `tracking_quality.py`.

## Metrics Reporting Thresholds

**Decision**: Primary HOTA threshold = 5.0 m; HOTA alpha thresholds = (1.0, 2.0, 3.0, 4.0, 5.0) m
- **Why**: Matches existing `metrics_eval.py` and `touchline.config.json` `primary_threshold_metres: 5.0` and `hota_thresholds_m: [1.0, 2.0, 3.0, 4.0, 5.0]`. Consistent with existing evaluation.
- **Alternative**: User-adjustable via CLI arguments; defaults remain as above.

## What's NOT in Scope (for now)

- SoccerNet-style action spotting (action_spotting.py behind config flag, fails soft)
- Real broadcast OCR without graphics pipeline integration
- Moving-camera broadcast calibration (manual 4-corner homography only)
- Live broadcaster feed integration (explicitly disconnected by design)
- Player identity beyond anonymous Re-ID (no shirt numbers/names without lineup)

Each decision above was selected as the most reasonable option given the constraints. Where choices may need re-evaluation (e.g. SoccerNet NDA resolution), they are flagged.