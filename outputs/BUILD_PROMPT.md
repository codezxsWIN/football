# Build brief: Touchline, a real-data football tracking workspace

Paste the prompt below into a coding agent with this project open.

```text
You are the senior product engineer and computer-vision engineer responsible for finishing Touchline, a football movement-tracking workspace for match analysts and broadcasters.

Your job is to inspect the existing repository, improve the actual app, and leave it runnable. Do not answer with a product proposal, a static mockup, a simulation, or a list of recommendations. Preserve verified work and implement a complete, reviewable improvement in the codebase.

## Product outcome

An analyst must be able to open a real recorded match or an authorized football video, identify the source and time of the data, and inspect supported player movement on a correctly scaled pitch. Every marker must trace to real source data. At a playback time between adjacent source samples, interpolation is allowed only between those two valid observations for the same entity, within a documented maximum gap; identify that as display-interpolated, never as a new measurement. The analyst must be able to tell whether each position was measured, display-interpolated, projected, inferred by the source, missing, rejected, or unavailable.

The product must answer, on the screen:

1. Which match, clip, source, and timestamp am I looking at?
2. Which positions were actually supplied or detected at this time?
3. How did the app map the source coordinates or image locations onto the pitch?
4. Which positions are unreliable, out of view, unavailable, or extrapolated?
5. What can this sample support, and what has not been measured?

The result should feel like a restrained professional broadcast-analysis tool, not a generic dashboard. Make the pitch and its source evidence the main interface.

## User feedback that must be addressed

Previous output was rejected as a fake-looking simulation and for using unrecognizable teardrop-shaped symbols instead of football player markers. Treat this as a hard product failure to correct. Never draw blobs, capsules, teardrops, tail-shaped decorative markers, pulsing dots, or unexplained paths. Use a standard football pitch, small circular player markers, readable shirt numbers or honest anonymous IDs, distinct home/away colors, and a separate conventional ball marker. Motion must be based on timestamped source records during playback; an allowed interpolation is only a display position between adjacent valid measurements, as defined above.

## Inspect the project before editing

1. Read the source, data files, current documentation, license notices, scripts, and git state. Run the existing app and inspect each mode before changing it.
2. Trace every visible position to the exact input record, detector output, coordinate transform, and timestamp that produced it. Check the actual files and schemas; do not infer facts from filenames or old notes.
3. Preserve useful real-data functionality. Do not replace the current app with a fresh mockup or throw away a working replay to make room for decoration.
4. Write down concrete defects you confirm, then fix them. Continue through implementation and browser verification; do not stop after an audit or plan.

## Real data already present in this project

Verify this inventory against the repository before relying on it. Keep each source visibly distinct in the UI and in the documentation.

### DFL recorded optical-tracking replay

- The current project includes the DFL / Sportec Solutions match 1. FC Köln vs FC Bayern München, 27 May 2023, with player and ball positions and synchronized event records.
- Use it as a recorded tracking replay. The released DFL files do not contain matching broadcast video. Do not display unrelated footage beside it or imply that video detections generated the DFL positions.
- Verify the roster, 25 Hz time base, timestamps, units, pitch dimensions, axis/origin, period orientation, ball records, and event join from the actual source data.
- Preserve required attribution and the CC BY 4.0 terms. Source: https://doi.org/10.6084/m9.figshare.28196177 and https://doi.org/10.1038/s41597-025-04505-y.

### SkillCorner open-data replay

- The repository includes a second replay from SkillCorner Open Data. Verify the actual data and terms before use.
- Preserve its source-provided observed/extrapolated state. Do not turn those categories into invented confidence probabilities, player detections, or live status.
- Source: https://github.com/SkillCorner/opendata.

### SoccerTrack v2 video sample

- The project includes a real 20-frame panoramic video excerpt and frozen upstream person detections/anonymous short-term tracks. It also includes matching SoccerTrack v2 GSR player annotations for the sample frames.
- This is a fixed panoramic camera sample, not a moving TV broadcast shot. Display the actual clip beside the pitch projection. Distinguish hollow GSR reference markers from filled upstream-track projections. GSR rings are labels for comparison, not Touchline predictions. Upstream anonymous IDs are not player names. The excerpt has no ball output.
- Verify the clip-to-annotation frame mapping in the cited source. Do not search offsets until one happens to fit. Preserve the source frame, video frame, match ID, time base, pitch transform, jersey/team fields where available, and license.
- Current reference benchmark scope is only 10 sampled frames (every second video frame): 220 reference positions, 156 upstream track positions submitted, 146 in-pitch projections, and 10 outside-pitch rejects. The current spatial assignment matches 139/146 projections to a reference position within 5 m, with median matched error about 2.24 m, mean about 2.49 m, and p90 about 3.94 m. Recompute from the source before presenting any number. These are point-position/projection results on this short sample; they are not end-to-end detector accuracy, player identity accuracy, tracking continuity, or broadcast-camera performance. Define the denominators for precision and recall wherever those rates appear.
- Sources: https://github.com/AtomScott/SoccerTrack-v2, https://github.com/AtomScott/SoccerTrack-v2/blob/main/docs/format-gsr.md, https://arxiv.org/abs/2508.01802, and the pinned FutTraffic mapping record at https://github.com/danrublop/futtraffic/blob/729c384b45500910e06357537ec720604103bda2/model/validation/n37_full_half.py. Check current and pinned licenses independently before copying, bundling, or redistributing anything.

If any inventory item, checksum, or source mapping fails verification, do not conceal the failure. Fix the importer if possible; otherwise disable the affected view and state the exact missing or invalid input.

## Product modes

Keep these three modes separate in both navigation and language.

### 1. Recorded match replay — the default useful experience

- Open on the real DFL replay with match, date, score, time base, source, and “recorded” status visible.
- Render source player and ball coordinates on a correctly dimensioned, conventionally marked pitch. Confirm team side/orientation and labels against source records.
- Provide play/pause, seeking, playback speed, source selection, player selection, measured player trail, event navigation, and match clock. Seeking to an event must use the source timestamp.
- Show a roster/track list and selected-player details derived from the selected source record. Show gaps where records are missing; never bridge them with a fabricated smooth line.
- When switching to SkillCorner, expose its actual source observation state and units/time base.
- Label the replay “recorded” and keep “live feed not connected” visible unless a configured, authorized provider is demonstrably streaming current data.

### 2. Video analysis — clearly experimental where appropriate

- Keep the actual video and pitch view synchronized to the same frame/time. Show the frame index, time base, data source, and calibration state.
- The bundled SoccerTrack sample must show actual source video, frozen upstream results, and the corresponding GSR reference annotations with distinct marker styles and a usable show/hide control.
- Do not call frozen upstream detections Touchline detections. Do not call a spatial projection comparison “tracking accuracy.” Show its exact sample size, metric definitions, threshold, and source mapping near the results.
- For a user-selected local clip, run only a detector that is genuinely available and loaded. Make detector provenance clear. Draw a projected marker only when a frame detection and valid camera calibration support it. A bounding-box bottom centre is the usual ground-contact point for a visible standing player; document exceptions.
- A single camera does not see off-screen players. Do not add off-screen players, player names, a ball, heatmaps, or inferred trajectories unless real outputs and licensed labels support them. A ball detected in the air is not automatically a ground coordinate.
- Fixed panoramic projection and local planar calibration are distinct camera models. Do not apply a planar homography to a fisheye/panorama. If camera motion, cuts, or calibration validity are not handled, state that limitation and stop stale projections after a cut or invalid calibration.

### 3. Live integration — honest disconnected state by default

- There is no live provider configured in this project. Keep this mode unavailable and explain that a broadcaster/provider adapter, authorization, roster/identity mapping, video clock alignment, and a real updating feed are required.
- Never replay stored records with a “LIVE” label. Never animate positions while disconnected. Only display latency, update rate, and provider clock when measured from a real connection.

## Project-owned open-source projection algorithm

Implement and maintain a real project-owned method named **Touchline Camera-Aware Projection (TCAP)** in this repository. The user wants an original method and open-source implementation. Make the method meaningfully project-authored rather than renaming a dependency or wrapping one library call. Keep the implementation under the project’s MIT license if all dependencies and reused assets are compatible; verify and document compatibility.

TCAP must define a typed, inspectable result for each observation, including the input frame/time and detection point, selected camera model/calibration version, pitch coordinate if valid, status, rejection reason, and geometric quality information. At minimum, distinguish invalid input, missing/stale calibration, unprojectable point, out-of-pitch point, and valid projection. Never clamp a bad projection to a pitch edge.

For a valid time-specific camera map (g_t), image point (p=(u,v)), and pitch point (q=g_t(p)=(x,y)), implement and document:

- the correct map for the supported camera type (the spherical model for the bundled panorama; a planar transform only for a manually calibrated planar view);
- the numerical or analytic image-to-pitch Jacobian (J=\partial g_t/\partial p), including units and the stable finite-difference step if numerical;
- local scale/sensitivity (s=\sigma_{max}(J)), in metres per pixel, presented as a geometric diagnostic and never as probability or accuracy;
- calibration validation, pitch-bound rejection, and explicit failure statuses;
- uncertainty propagation only when its inputs are real and available. If image-coordinate covariance (\Sigma_p) and independent calibration-error covariance (\Sigma_c) are supported, document and calculate (\Sigma_q=J\Sigma_pJ^T+\Sigma_c). If they are not measured, display “uncertainty unavailable” and the geometric sensitivity only; do not manufacture a confidence score.

Keep original authorship claims precise: say “original to this project” for the implementation and describe its cited foundations. Do not say “world-first,” “unique in football,” or claim it is FotMob’s method without evidence from a real prior-art review. Do not scrape FotMob or imply access to its private code/data. FotMob is only a reference for familiar match-centre usability.

Document TCAP’s equations, supported camera models, parameters, source-code files, test vectors, known failure cases, runtime/limits, cited foundations, and license. Add known-point checks for mirrored axes, wrong pitch scale, boundary errors, stale calibration, and panoramic-camera misuse. Do not tune the method on the held-out evaluation labels.

## Interface and visual quality bar

- Use a restrained analyst-console visual system: clear hierarchy, consistent spacing, readable type, accessible contrast, aligned controls, and deliberate empty space. Put the pitch first. Avoid stacks of generic cards and marketing copy.
- The pitch must use recognizable football markings and a fixed coordinate scale. Every home/away/player/ball style must be consistent across the pitch, roster, and legend. Never substitute abstract silhouettes or animated decorative objects for players.
- Render players as small circular markers with jersey numbers where the source mapping is verified; otherwise use anonymous IDs. Render the ball with a distinct, conventional small marker only when a real ball record exists.
- Show source, period, match/clip time, sample rate, selected player or anonymous track ID, and data state in context. Distinguish observed source positions, video projections, reference annotations, source-extrapolated points, missing points, and unavailable positions in the legend and tooltips.
- Playback may advance through actual timestamped records. Between two adjacent valid records for the same entity, you may interpolate only to place the marker at the current playhead, only below the documented maximum sample gap, and only with the data state identified as display-interpolated. Do not extrapolate beyond the first/last sample, bridge missing coordinates or long gaps, smooth through a camera cut, animate while paused, or fill empty space with fake metrics.
- Keep the real video visible and the comparison understandable. A reference overlay must be independently toggleable, and markers/tooltips must identify whether they are a projection or a reference annotation.
- Use responsive layout and keyboard-accessible buttons/controls. Ensure focus, labels, and contrast remain usable.

## Provenance, licenses, and reproducibility

For every dataset, video, annotation, detector, model, transform, and reused code, document the source URL, commit/version or release, license/terms, match/clip ID, checksum when feasible, time base, sample rate, units, coordinate axes, frame mapping, and processing steps. Preserve attribution close to the data and in `THIRD_PARTY_NOTICES.md`.

Importers must be reproducible and validate their inputs (including size/checksum where applicable). If access or redistribution terms require the user to fetch the source, explain the exact permitted download and import steps; do not silently bundle restricted material. Keep a method note and exact reproduction commands in the README.

## Verification and finish criteria

Make the changes, then verify the actual app. Do not claim a check passed unless you ran it and saw the result. Keep verification focused on real behavior and source-backed values.

Completion requires all of the following:

1. The default view presents the verified DFL recorded replay with real player/ball positions and working playback, seek, player selection, trail, event jump, and source switching.
2. SkillCorner state labels reflect the source fields and are not rewritten as confidence scores.
3. The video sample loads real video, uses the verified frame mapping, distinguishes frozen upstream projections from real GSR reference positions, and lets the user toggle those references.
4. Every plotted point has a traceable source/time and valid transform. Missing, invalid, stale, and out-of-pitch points are handled explicitly.
5. TCAP contains project-owned projection/validity/quality logic, is licensed compatibly, and is documented with equations, validation cases, and limitations.
6. The benchmark report is reproducible, its counts/denominators are defined, and its wording does not overclaim detection, identity, tracking, or broadcast-camera accuracy.
7. The application never claims to be live while disconnected and contains no fake player movement, fake ball, fake footage, unsupported player name, or teardrop, capsule, or tail-shaped decorative markers.
8. Setup, data import, provenance, licenses, and reproduction steps are sufficient for another developer to run the same result.

Run the app in a browser and verify the default replay, seeking, a selected player and trail, an event jump, source switching, the video sample, its reference toggle, and honest disconnected/unavailable states. Report exact commands and results, real metric values, what remains unsupported, and any gate that could not be met. If an input or license blocks a feature, leave it explicitly unavailable with the precise reason; never hide the blocker behind a polished animation.
```
