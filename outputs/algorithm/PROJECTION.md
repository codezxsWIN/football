# Touchline Camera-Aware Projection (TCAP)

TCAP is the project-owned image-to-pitch observation method in `tracking.js`, with a Python implementation in `scripts/analyze_video.py` for local Ultralytics analyses. The application is GNU AGPL-3.0-licensed in this build because it integrates Ultralytics YOLO. Its fixed panorama camera geometry is based on a cited open-source spherical-camera model; TCAP adds Touchline's ground-contact input, per-point validity gate, no-clamp pitch handling, and local pixel-to-pitch sensitivity diagnostic.

This is an original implementation for this project, not a claim that the underlying camera model is globally new or that Touchline has established superior accuracy.

## Supported camera paths

- **Bundled panorama:** a fixed, calibrated spherical camera model. It is only applied to the matching SoccerTrack v2 excerpt and is not a model for a moving broadcast camera.
- **User video:** a manually marked four-corner planar homography. It applies only while that view's geometry stays fixed. Recalibrate after a camera move or cut. This is manual calibration, not automatic pitch-line detection.

The bundled spherical model uses the SoccerTrack-derived bottom-left pitch origin. The manual four-corner calibration wizard records a top-left origin. Analysis metadata records the selected origin and the browser reverses the vertical display axis only for bottom-left coordinates; raw pitch values and evaluation coordinates are not changed by this display transform.

The two paths are explicit. A planar homography is not used on the stitched panorama. A camera calibration is never reused on an unrelated video.

## Spherical camera foundation

The pinned reference calibration stores:

`q = [fu, fv, cu, cv, rx, ry, rz, tx, ty, tz]`

For image pixel `(u,v)`, form angular coordinates:

`a = (u - cu) / fu`, `e = (v - cv) / fv`

The camera ray is:

`d_camera = [sin(a), tan(e), cos(a)]`

Convert Rodrigues vector `(rx,ry,rz)` to rotation matrix `R`. In the camera model's row-vector convention:

`d = d_camera R`

Recover camera centre `C = -Rᵀ t`. For ground plane `z = 0`, intersect the ray at:

`λ = -C_z / d_z`, `P = C + λd`

The fixed panorama projection returns pitch coordinates `(P_x,P_y)` only when all inputs are finite and `λ > 0`. The camera model is referenced from FutTraffic's `SphericalCamera` and inverse projection code at pinned commit [`729c384`](https://github.com/danrublop/futtraffic/tree/729c384b45500910e06357537ec720604103bda2); its Apache-2.0 notice is in `licenses/FUTTRAFFIC-APACHE-2.0.txt`.

## TCAP observation method

For each observed player box `[x,y,w,h]`:

1. Use its ground-contact pixel, `u = x + w/2`, `v = y + h`. Do not project the box centre.
2. Run the selected camera projector at `(u,v)`.
3. If the ray or homography cannot produce a finite pitch point, return `unprojectable` and draw no marker.
4. If the point falls outside the 105 × 68 m field, return `outside-pitch`. Do not clamp it to a boundary; the current pitch view omits it and the benchmark counts it separately.
5. For a valid point, estimate local geometry sensitivity with a numerical Jacobian using a one-pixel step `h = 1 px`. Pass source-frame bounds to TCAP. Use central differences when both perturbed pixels remain inside the image; use a one-sided finite difference at an image edge:

   `J = [[∂X/∂u, ∂X/∂v], [∂Y/∂u, ∂Y/∂v]]`

   TCAP reports `s = σ_max(J) = √λ_max(JᵀJ)` in metres per pixel and returns the Jacobian itself. If any required in-bounds perturbed pixel is unprojectable, or the Jacobian is singular or non-finite, the observation is rejected as `unprojectable`; no pitch marker is drawn. This tells the analyst how much the projected point can move locally for a one-pixel image change. It does not claim that the detector's actual footpoint error is one pixel.
6. Return the pitch position, status, rejection reason, Jacobian, sensitivity, and the explicit `uncertainty: unavailable` state. Detector score remains a detector score; it is not converted to a probability of position accuracy.

Local video detections also pass through the project's short-lived tracklet association before rendering. For each frame, each existing track's previous image point is predicted using its smoothed image-space velocity, `p̂ = pₜ + vₜ Δt`, capped at 1.25 seconds. A same-class candidate within the configured distance gate receives cost `0.8(d / dmax) + 0.2(1 - IoU)`, where `d` is distance from the predicted footpoint and `IoU` is the overlap of the detected box and the last box shifted by that prediction. A global Hungarian assignment chooses one-to-one matches; unmatched detections start anonymous IDs. Velocity updates use `vₜ₊₁ = 0.55vₜ + 0.45(pₜ₊₁ - pₜ)/Δt`. This filter is only for association: the app draws and projects the current detector's observed point, never the predicted point. Tracklets expire after 1.25 seconds without an observation and reset on video seeking. The cost weights, gates, and expiry are engineering parameters, not learned confidence scores.

The geometry gate is `projectTouchlineObservation(projector, u, v, pitch, stepPx, imageBounds)` in `tracking.js`; pass `imageBounds` as `{minU,maxU,minV,maxV}` in source-image pixels for production frames. It returns one of `invalid-input`, `unprojectable`, `outside-pitch`, or `projected`, with explicit reasons and the numerical Jacobian when valid. `projectTouchlineRecord(...)` adds source time, frame index, input pixel, camera model, calibration version, entity/source identity, pitch metres, rejection reason, and quality fields. It also returns `missing-calibration` and `stale-calibration` when the camera map cannot be used. The UI exposes this provenance in the projected marker details. Missing rays and out-of-field points are not replaced with a smooth path or a guessed boundary point. The local video pipeline clears detections after seeking and removes pitch markers when their detector timestamp falls more than 0.35 seconds behind the displayed video time.

## Validation vectors

The focused checks in `test/tracking.test.js` use known coordinates rather than fitted benchmark labels:

- A rectangular 100 × 80 px calibration maps `(0,0)`, `(50,0)`, `(0,40)`, `(50,40)`, and `(100,80)` to `(0,0)`, `(52.5,0)`, `(0,34)`, `(52.5,34)`, and `(105,68)` metres. These checks pin axis direction, handedness, centre, and configured pitch scale; a mirrored axis or wrong field dimensions fails the expected point.
- The general four-corner calibration checks all 105 × 68 m corners and an interior point. The degenerate-corner test must reject an unstable transform.
- The TCAP gate keeps a projected point outside the pitch out of the renderer without clamping it, and rejects a missing, stale, singular, out-of-frame, or unprojectable observation with a distinct status or reason.
- The panorama known-point check uses the bundled camera calibration and real detection footpoint, while malformed calibration and an unprojectable ray return no pitch position. The bundled panorama UI selects this spherical path; the manual planar homography is reserved for user video and is never used to project that panorama.

## Coordinates and reference labels

The app's panorama pitch uses a bottom-left corner origin over `[0,105] × [0,68]` metres. SoccerTrack v2 GSR coordinates use a centre origin. The pinned FutTraffic annotation loader converts GSR coordinates into the app convention by adding `52.5` to x and `34` to y. GSR positions describe the player ground point and may have a jersey number and team side; they are shown as hollow rings. The projected anonymous track output is shown as filled circles.

The clip's frame mapping is recorded in `data/video-demo/reference-sample.json`:

- FutTraffic's pinned `n37_full_half.py` records that MOT clip `118575.mp4` covers full first-half panorama frames 6000–11999. Its frame 0 is reported pixel-identical to panorama frame 6000, with adjacent-frame checks. The source mapping is documented in the [pinned file](https://github.com/danrublop/futtraffic/blob/729c384b45500910e06357537ec720604103bda2/model/validation/n37_full_half.py).
- SoccerTrack v2 documents the GSR annotations at 25 fps and frames from the half panorama; the released image IDs use a sequence prefix. The importer maps the raw base `3000001` to zero-based GSR frame 0, then maps clip frame `i` to GSR frame `6000 + i`. See the [GSR frame and time format](https://github.com/AtomScott/SoccerTrack-v2/blob/main/docs/format-gsr.md).
- The benchmark evaluates only source output frames 0, 2, …, 18 against the corresponding 22 GSR players at half-video frames 6000, 6002, …, 6018. It does not search for a frame offset by maximizing score against those labels.

## Measured sample result

Run the reproduction flow in `README.md`; `scripts/evaluate_video_reference.mjs` calls TCAP from `tracking.js` and writes `data/video-demo/position-benchmark.json`.

For this 20-frame SoccerTrack v2 excerpt, upstream track footpoints are saved on 10 frames at 12.5 Hz. The source provides 220 annotated player positions on those frames. TCAP received 156 upstream track points; it projected 146 inside the pitch and rejected 10 outside. Of the 146 in-pitch projections, 139 matched a unique GSR position within 5 m under per-frame Hungarian assignment. This gives 95.2% point precision among in-pitch outputs and 63.2% recall against the 220 annotated player positions. Error among the 139 accepted matches is 2.24 m median, 2.49 m mean, and 3.94 m at the 90th percentile.

The median local one-pixel sensitivity is 0.32 m/px; the 90th percentile is 0.45 m/px. That is the Jacobian diagnostic, not an empirical error interval.

This is a short **projection-point** check on frozen FutTraffic detector/tracker output. The per-frame Hungarian match uses location and does not test cross-frame identity continuity. It does not establish Touchline detection accuracy, track IDF1/HOTA, ball tracking, live performance, moving-camera calibration, or performance on broadcast footage. The upstream anonymous IDs do not map to the GSR players, so no identity score is reported. Runtime is not reported because this reproduction evaluates saved upstream outputs rather than running detector inference.

## Multi-shot calibration contract

`scripts/calibrate_shots.py` can create a `touchline-shot-calibrations-1.0` schedule for a constant-frame-rate local clip. The operator marks each shot's exact first source-frame index and calibrates each fixed view independently. The generated schedule is bound to the source video SHA-256, frame count, frame rate and dimensions. Shot ranges are inclusive, ordered, contiguous, non-overlapping and must cover the complete source. Each shot uses its own four-point planar homography; the analyzer checks that image landmarks fall inside the image, pitch landmarks fall on the 105 × 68 m field, and the fitted mapping is nonsingular. The JSON format also accepts more than four known correspondences and uses OpenCV RANSAC.

At a declared boundary, the analyzer switches to that shot's homography and calls Ultralytics tracking with `persist=False` once, which creates a new tracker state for the new view. Track IDs are prefixed with the shot ID. Team color clustering is also partitioned by shot. Every frame stores its `cameraShotId`, whether it is a declared boundary, and whether the coarse change detector agreed; every player projection stores the selected camera model and calibration version. Imported results validate the source-bound schedule and frame-to-shot mapping before drawing.

This supports manually reviewed fixed camera views; it does not detect a complete edit list or estimate replacement camera pose. A detected cut not represented at the same frame boundary stops processing before that frame. A missed gradual pan inside a declared shot can still make its homography stale. The bundled wizard assumes all four pitch corners are visible; partial views need an edited schedule with four or more known image-to-pitch correspondences. This path is not a substitute for automatic broadcast calibration or a multi-camera tracking feed.

## Limits and provenance

- The fixed panorama calibration, detection boxes, and anonymous short-term tracks come from FutTraffic's pinned fixture. Touchline supplies the JavaScript projection path, field gate, sensitivity computation, normalized sample schema, reference overlay, and benchmark runner.
- The video is a stitched panoramic SoccerTrack v2 match, not a moving main-broadcast camera.
- Local video samples a 32 × 18 grayscale signature while inference runs. `compareFrameLuma` measures mean absolute luma difference and the fraction of pixels changing by at least 28/255. `isPotentialCameraViewChange` triggers at mean change ≥34/255 and changed fraction ≥0.32 for samples 0.04–0.75 seconds apart. A trigger clears the active homography, detections, and short-term IDs, so the old mapping is no longer used. This guard neither estimates nor validates a new camera pose. Exposure changes may trigger it; gradual or visually subtle pans may not. It is a safety heuristic, not camera calibration. Users must still invalidate and manually recalibrate after a known camera move or cut.
- No ball output is bundled. Local-video ball detections remain in the source image because the prototype does not estimate ball height or ground contact.
- The app does not estimate off-screen positions, name players from generic boxes, automatically find pitch lines, automatically update geometry after camera motion, or preserve identities through a long occlusion or cut. The coarse frame-change guard can stop a local analysis at a large full-frame change, but it is not reliable camera-cut detection and does not estimate replacement geometry. An explicit shot-indexed calibration schedule supports manual per-view homographies and tracker resets; every cut must be declared at its exact frame. Gradual or unlisted movement can still make a calibration stale.
- Detector output, calibration-fit residual, and pixel sensitivity are not calibrated probabilities of position accuracy.

Data, calibration, detector-output sources, checksums, versions, and licenses are recorded in `THIRD_PARTY_NOTICES.md` and the sample metadata. SoccerTrack v2 video and annotations are licensed CC BY 4.0; see the [dataset licence](https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA). The reused spherical camera reference is Apache-2.0. Touchline application code is GNU AGPL-3.0 for this Ultralytics-integrated build. Ultralytics lists an Enterprise license for private or closed commercial deployments; see its [official license guidance](https://www.ultralytics.com/license).
