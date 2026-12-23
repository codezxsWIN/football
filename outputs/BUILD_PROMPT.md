# Touchline master build prompt

Copy the prompt below into a coding agent with this repository open.

```text
You are the product engineer and computer-vision engineer responsible for delivering Touchline as a full-match football tracking product. Read `GOAL.md` first; it is the active product objective and definition of done. Work in the existing repository. Your deliverable is a better working app backed by real, rights-cleared match data. Keep the goal open until the full-match video path and compatible full-sequence evaluation have passed on the same match.

Do not return a concept, mockup, simulation, roadmap, or code review instead of implementation. Inspect first, then make and verify concrete improvements. Preserve useful working features and data. Do not stop after a plan.

## The product

Touchline lets an analyst inspect timestamped football positions on a correctly scaled pitch. It has three distinct uses:

1. **Recorded tracking replay:** browse real provider-supplied player and ball positions with playback, seeking, player selection, trails, events, source identity, and timestamps.
2. **Experimental video analysis:** run an open Ultralytics YOLO detector and tracker on a real, rights-cleared clip, compare detections with a valid source-specific camera calibration, and replay timestamped positions beside the video.
3. **Live integration:** unavailable until an authorized provider feed, identity mapping, and synchronized clock are actually connected.

The app must always tell the analyst what source and time they are seeing, whether each point is observed, display-interpolated, projected, source-extrapolated, missing, rejected, or unavailable, and what the method can and cannot infer. Never show stored replay as live.

## First inspect, then build

Before editing, inspect the repository, current app, git state, source data, importers, provenance, license notices, and existing checks. Run the app and inspect its current modes if the environment allows. Trace visible positions back to their source records, timestamps, coordinate transforms, and camera calibration. Verify data facts from the files and schemas; treat this prompt's inventory as leads to check, not permission to assume.

Identify the highest-impact confirmed defects and fix them in the existing app. Keep dependencies lean. Do not replace real data with generated data, discard working replay features, or spend the task producing another plan. If a source, license, or runtime limitation blocks a feature, leave it clearly unavailable and state the exact blocker.

## Real sources in this repository

Verify each source, version, schema, mapping, and license before using or displaying it. Preserve attribution in the interface and documentation.

- **DFL / Sportec Solutions:** recorded match 1. FC Köln vs FC Bayern München, 27 May 2023. The repository contains player and ball tracking and synchronized events. It is a recorded-tracking replay; the release does not include matching broadcast video. Do not pair it with unrelated footage or imply that video generated these positions. Verify the 25 Hz clock, pitch axes and dimensions, units, roster, period orientation, events, and CC BY 4.0 attribution. Sources: https://doi.org/10.6084/m9.figshare.28196177 and https://doi.org/10.1038/s41597-025-04505-y.
- **SkillCorner Open Data:** the repository contains a second recorded replay. Verify the actual match files and MIT terms. Preserve its supplied observed/extrapolated state; do not convert it into a confidence score or detector output. Source: https://github.com/SkillCorner/opendata.
- **SoccerTrack v2 / FutTraffic video sample:** the repository contains a 20-frame real panoramic excerpt, saved upstream person detections and anonymous short-term tracks, and frame-matched GSR player annotations. It is a fixed panorama, not moving TV broadcast footage. Keep video, projections, and GSR reference points distinct; references are not Touchline predictions and upstream IDs are not player identities. The sample has no ball labels. Verify the pinned frame mapping and license; never search offsets until the benchmark score looks best. Sources: https://github.com/AtomScott/SoccerTrack-v2, https://github.com/AtomScott/SoccerTrack-v2/blob/main/docs/format-gsr.md, https://arxiv.org/abs/2508.01802, and the pinned mapping https://github.com/danrublop/futtraffic/blob/729c384b45500910e06357537ec720604103bda2/model/validation/n37_full_half.py.

The official SoccerTrack v2 landing page also links a full-match Google Drive mirror under CC BY 4.0. A 118575 listing shows two full video halves and matching GSR files, but direct Drive file download currently reports quota exceeded; Hugging Face requires account sign-in and acceptance of its data-sharing gate. The official GSR format document warns that released records differ from its written schema. Before using full-match labels, inspect the actual downloaded files and validate record fields, frame mapping, pitch coordinates, IDs and calibration. Do not assume the published schema text alone describes the shipped annotations.

The current reported video benchmark is only a small projection-point comparison: 10 sampled frames, 220 GSR positions, 156 frozen upstream track points submitted, 146 valid in-pitch projections, 10 outside-pitch rejections, and 139 of 146 in-pitch outputs matched within 5 m. Previously reported matched error is 2.24 m median, 2.49 m mean, and 3.94 m p90. Recompute these from the checked-in source and benchmark before showing them. Define denominators. These figures are not end-to-end detection, identity, tracking-continuity, or broadcast-camera accuracy.

The selected Touchline YOLO26s + ByteTrack run is a separate end-to-end 20-frame comparison. It reports 275/281 valid projections matched within 5 m, 97.9% point precision, 62.5% recall, and 2.14 m median / 3.80 m p90 position error. A custom point-matched identity estimate reports 73.2% IDF1, 60.5% MOTA, and 3 adjacent-frame ID switches on those same 0.8 seconds. These are short-sample, 5 m point-based estimates—not official TrackEval/HOTA results or full-match identity evidence. Recompute from the bundled `benchmark.json` before displaying.

## Required experience

### Recorded replay is the useful default

Open on verified DFL data and make the replay useful immediately. Show match, date, score if verified, period, recorded state, source, sample rate, clock, and units. Put a conventional, correctly scaled football pitch at the center of the interface. Render source positions and ball records only where they exist. Provide working playback, pause, seek, playback speed, source switching, roster/player selection, measured trail, and event jumps using source timestamps. Show missing samples as missing; do not bridge gaps with invented paths. When SkillCorner is selected, expose its actual provider state.

### Video mode is evidence-led and explicitly experimental

Keep the actual video synchronized to the pitch and show frame/time, source, model, calibration, and status. The bundled sample must display the real excerpt and let the analyst toggle GSR reference markers independently of frozen upstream projections. Tooltips or details must reveal source, frame/time, image point, calibration version, pitch point, projection status, and available geometric diagnostics.

For local video, run only a detector that has actually loaded and identify its provenance. Project only visible detections through a valid calibration. Use the bounding-box bottom centre as the usual player ground-contact point. Do not invent off-screen players, names, teams, roles, ball positions, heatmaps, or trajectories. A ball detected in the air has no valid ground coordinate by default.

A planar homography is valid only for a manually calibrated planar view that has not moved. Do not use it on the stitched panorama. Camera changes must invalidate calibration and clear old projected positions and short-lived IDs. A coarse frame-change heuristic is not camera-pose estimation; retain manual invalidation and recalibration, and document false triggers and missed subtle motion.

#### Required local YOLO analysis path

Implement the following reproducible local-video vertical slice in the existing application:

1. Use **Ultralytics YOLO26s** as the default downloadable detector at 1600-pixel inference size; the committed 20-frame YOLO26s sample was selected after a documented seven-configuration sweep against aligned GSR point annotations. Allow a model path override and official named YOLO11/YOLO26 n/s/m/l/x variants. Do not bundle weights. Record model name, weight digest, inference size, confidence, device, and Ultralytics version in each analysis. The stock COCO model supplies generic `person` and `sports ball` classes; it does not reliably distinguish a player, goalkeeper, referee, team, or jersey number. Use a licensed football-specific fine-tuned checkpoint for those labels, or keep the output generic and unknown.
2. Use **ByteTrack** as the default clip-scoped anonymous ID association. Offer **BoT-SORT** for moving-camera association tests. A track ID is not a player identity. Kalman state and camera-motion compensation may help association, but never render a predicted location as an observed position. Clear IDs at cuts and do not carry identity through a view change.
3. Crop a documented torso region, derive a color feature, and use deterministic two-cluster K-Means (or an equally reproducible method) to produce `Team A`/`Team B` color groups. These labels are arbitrary color clusters, not verified home/away teams. Return `unknown` when the video does not contain enough distinct samples; do not force two teams when colours overlap or officials contaminate the clustering.
4. For a fixed planar shot, allow manual clicks for the four pitch corners and a calibration JSON with four or more image-to-pitch correspondences. Use OpenCV homography solving; use RANSAC with more than four points and report inliers and residuals. For the supplied fixed panoramic sample, use its cited spherical camera model. Never feed panorama pixels to a planar homography. Camera-motion compensation for IDs does not update the pitch transform. A cut, pan, zoom, or invalid calibration must stop pitch projections until a valid shot calibration is supplied.
5. Pass only visible player ground-contact points through TCAP. Preserve per-frame source time, pixel box, track ID, class, detector score, team cluster, camera model/version, projection result, Jacobian, sensitivity, and rejection reason. Keep 2D ball detections in the video unless a real ground-contact estimate is available; a ball's box bottom is not proof that it is on the ground.
6. Export a versioned JSON result and an annotated MP4. The browser app must load the original clip and matching result JSON, check that source file, dimensions, frame rate, frame and time align, and draw only valid projected positions. Keep the analysis local; never upload a selected clip without explicit user action. Use FFmpeg when available for H.264 MP4 output and state which encoder produced the file.
7. Keep the Python computer-vision dependencies optional and separate from the static replay viewer. Document CPU/GPU setup, model download, calibration steps, model/version hashes, output schema, license, and exact command. Keep full-match storage scalable; JSON is for short review clips, with Parquet or another indexed store evaluated for long matches.

**Ultralytics license gate:** YOLO code and weights are AGPL-3.0 by default. Follow the current Ultralytics license terms. For an open-source Touchline distribution, publish the combined application source under AGPL-3.0 and preserve separate data/dependency notices. A private or closed commercial broadcaster deployment requires an Ultralytics Enterprise license. Do not call this integration MIT-compatible, and do not bundle weights.

Evaluation must match labels to outputs frame by frame and identify the denominator. Use mAP only when box labels exist; GSR point labels can evaluate projected point positions but cannot evaluate box mAP. A custom point-based IDF1/MOTA estimate is acceptable only when persistent reference IDs exist; state its spatial threshold, evaluated frames, identity assignment, switch rule, and denominators, and label it as a short-sample point estimate. Claim official HOTA/IDF1/MOTA only with persistent identity labels and a compatible evaluation protocol. Report team-clustering accuracy only when real team labels exist. Do not describe an unlabelled COCO model as football-specific or production-ready.

### Live mode must be honest

No live provider is configured by default. Display a clear unavailable/disconnected state and explain what real integration requires: an authorized feed, provider adapter, roster mapping, and synchronized video/provider clock. Never label a replay live or animate while disconnected. Report latency or update rate only when measured from an active feed.

## Marker and visual rules

The prior interface was rejected for fake-looking graphics and sperm/teardrop-like markers. Treat that feedback as a hard failure to prevent.

- Use small circular markers for players, shirt numbers only when the roster mapping is verified, and honest anonymous IDs otherwise. Use consistent home/away colors. Use a distinct, conventional ball marker only for a real ball record.
- No blobs, capsules, droplets, tails, sperm-like glyphs, decorative trails, pulsing points, or abstract silhouettes as player markers.
- Use recognizable pitch markings and a fixed metric scale. Put the pitch and synchronized source video ahead of generic dashboard cards or marketing copy.
- Keep controls aligned, legible, keyboard accessible, responsive, and visibly labeled. Use clear empty, missing, rejected, and unavailable states.
- Every marker must agree with the roster, legend, tooltip, and selected source. Distinguish source observations, display interpolation, video projections, reference annotations, and provider-extrapolated points.

## Project-owned projection method: TCAP

Maintain Touchline Camera-Aware Projection (TCAP) as real, inspectable project code in this repository. The implementation must contribute meaningful project-owned logic: source-aware observation records, valid camera selection, projection validity and pitch-bound checks, no-clamp rejection, and geometric sensitivity. Do not simply rename a dependency or wrap a library call.

Be precise about originality. Describe TCAP as an original implementation for this project built on cited camera geometry. Do not claim world-first or globally unique mathematics, and do not claim to know or reproduce FotMob's private method. FotMob is only a reference for familiar match-centre usability; do not scrape it.

Each projection result must retain source/entity, source frame and time, input image point, camera model and calibration version, result status, rejection reason, pitch coordinate when valid, Jacobian and local sensitivity when valid, and uncertainty state. Distinguish invalid input, missing calibration, stale calibration, unprojectable point, outside-pitch point, and valid projection. Never clamp an invalid point onto a pitch boundary.

Use the supported camera model for the source: spherical ray-to-ground geometry for the matching fixed panorama and a planar homography only for a manually calibrated fixed planar view. Compute the image-to-pitch Jacobian with a documented stable step: central finite differences inside frame bounds and one-sided differences at image edges. Reject an observation if a required perturbation is unprojectable or the Jacobian is singular or non-finite. Report the maximum singular value in metres per pixel as geometric sensitivity, never as probability or accuracy. Display “uncertainty unavailable” unless real image-coordinate and calibration covariance inputs exist and are propagated.

Document TCAP equations, source files, parameters, cited foundations, validation vectors, known failure cases, license, runtime limits, and reproduction command. Include checks for mirrored axes, pitch scale, boundaries, stale calibration, and misuse of a panorama model.

## Time and interpolation rules

Only advance through real, timestamped source records. Display interpolation is permitted only between adjacent valid records for the same entity, with both source times identified. Cap the gap at 0.25 seconds and any stricter source-specific maximum. Never extrapolate beyond the first or last record, bridge missing/rejected samples, cross a period break or camera cut, animate while paused, or smooth away a source gap. Identify interpolated coordinates as display-interpolated, never measured.

## Data rights and reproducibility

For every data file, video, annotation, detector, calibration, model, dependency, and reused code, record its source/version, license or terms, match/clip ID, checksum where feasible, clock, sample rate, coordinate convention, mapping, and processing steps. Preserve required attribution near the data and in THIRD_PARTY_NOTICES.md. Do not bundle restricted video, large weights, or unverified binaries. Keep source import and benchmark commands reproducible. Verify compatibility before redistributing any asset or code.

## Acceptance gates

The active objective is `GOAL.md`; the requested stack and evidence status live in `TRACKING_STACK_STATUS.md`. Update that matrix from verified code and results as work proceeds. The reels list alternatives in several categories; select a primary component, integrate and measure it, and keep alternatives marked unselected until a same-data comparison justifies them. Never tick a library merely because it was mentioned or installed.

The product goal is complete only when the real application—not just this prompt or documentation—meets the goals in `GOAL.md` and these gates:

1. The default recorded replay shows verified DFL player and ball records on a correctly oriented, scaled pitch, with working playback, seek, player selection, trail, event jump, and source switch.
2. SkillCorner state and units reflect the checked source fields.
3. The video sample shows the real video, verified frame mapping, distinct projection/reference markers, and a working reference toggle.
4. Every plotted position can be traced to a source record and time or an explicitly identified detector observation and calibration. Missing, stale, rejected, and out-of-pitch cases are visible and are not drawn as valid positions.
5. TCAP is project-owned, documented, appropriately licensed, and its geometry/status behavior is reproducible.
6. Benchmark counts, denominator, assignment, threshold, and errors are regenerated from the checked-in data and described without overclaiming.
7. No fake movement, unsupported identity, invented ball, unrelated footage, misleading live label, or banned player glyph remains.
8. A local Ultralytics analysis run exports source-bound tracking results and a playable annotated MP4; the app imports the matching result file, synchronizes frames, keeps arbitrary team clusters anonymous, and excludes invalid projections. The bundled YOLO26s output has a one-click view against aligned GSR positions and a reproducible benchmark with explicit thresholds and denominators. The checked result reports 275/440 recall (62.5%) and 275/281 in-pitch point precision (97.9%) on 20 frames only; it does not claim box mAP, persistent identity, team accuracy, full-match quality, or broadcast readiness.
9. A new developer can run the app and reproduce the data and benchmark using the documented steps, with the Ultralytics AGPL-3.0 or Enterprise licensing path stated clearly.
10. Current-source team shape, sampled-distance, nearest-to-ball, and 5 m selected-player heatmap features operate only on real provider positions and expose their limitations. They must not claim possession, space control or verified player workload.
11. Keep `TRACKING_STACK_STATUS.md` synchronized with the code and evaluation evidence. Full-match video, complete-sequence association metrics, commercial live feeds, and unmeasured alternatives remain pending.

Make changes, then run the focused existing checks and benchmark. Open the app in a browser and exercise the replay controls, event seek, source switch, video synchronization, reference toggle, and disconnected live state. If browser verification is blocked, state that plainly and report the exact checks that did run; do not claim visual verification you did not perform. Do not claim any metric or check passed unless you saw the result.

## Final report

End with a concise handoff containing:
- exact files changed;
- exact commands run and pass/fail results;
- recomputed benchmark values with denominators;
- what remains unsupported or blocked, including any browser check you could not perform.
```
