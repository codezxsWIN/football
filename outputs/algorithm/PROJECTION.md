# Touchline Camera-Aware Projection (TCAP)

TCAP is the project-owned image-to-pitch observation method in `tracking.js`. The application source, including TCAP, is MIT-licensed. Its fixed panorama camera geometry is based on a cited open-source spherical-camera model; TCAP adds Touchline's ground-contact input, per-point validity gate, no-clamp pitch handling, and local pixel-to-pitch sensitivity diagnostic.

This is an original implementation for this project, not a claim that the underlying camera model is globally new or that Touchline has established superior accuracy.

## Supported camera paths

- **Bundled panorama:** a fixed, calibrated spherical camera model. It is only applied to the matching SoccerTrack v2 excerpt and is not a model for a moving broadcast camera.
- **User video:** a manually marked four-corner planar homography. It applies only while that view's geometry stays fixed. Recalibrate after a camera move or cut. This is manual calibration, not automatic pitch-line detection.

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
5. For a valid point, estimate local geometry sensitivity with a central-difference Jacobian using a one-pixel step `h`:

   `J = [[∂X/∂u, ∂X/∂v], [∂Y/∂u, ∂Y/∂v]]`

   `J` is evaluated numerically by perturbing each image coordinate by `±h`. TCAP reports `s = σ_max(J) = √λ_max(JᵀJ)` in metres per pixel. This tells the analyst how much the projected point can move locally for a one-pixel image change. It does not claim that the detector's actual footpoint error is one pixel.
6. Return the pitch position, status, and sensitivity as separate values. Detector score remains a detector score; it is not converted to a probability of position accuracy.

Local video detections also pass through the project's short-lived tracklet association before rendering. For each frame, each existing track's previous image point is predicted using its smoothed image-space velocity, `p̂ = pₜ + vₜ Δt`, capped at 1.25 seconds. A same-class candidate within the configured distance gate receives cost `0.8(d / dmax) + 0.2(1 - IoU)`, where `d` is distance from the predicted footpoint and `IoU` is the overlap of the detected box and the last box shifted by that prediction. A global Hungarian assignment chooses one-to-one matches; unmatched detections start anonymous IDs. Velocity updates use `vₜ₊₁ = 0.55vₜ + 0.45(pₜ₊₁ - pₜ)/Δt`. This filter is only for association: the app draws and projects the current detector's observed point, never the predicted point. Tracklets expire after 1.25 seconds without an observation and reset on video seeking. The cost weights, gates, and expiry are engineering parameters, not learned confidence scores.

The public function is `projectTouchlineObservation(projector, u, v, pitch, stepPx)` in `tracking.js`. It returns one of `invalid-input`, `unprojectable`, `outside-pitch`, or `projected`. The same gate is used for the panorama and manual homography paths. The UI exposes the sensitivity on projected marker hover text. Missing rays and out-of-field points are not replaced with a smooth path or a guessed boundary point. The local video pipeline clears detections after seeking and removes pitch markers when their detector timestamp falls more than 0.35 seconds behind the displayed video time.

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

## Limits and provenance

- The fixed panorama calibration, detection boxes, and anonymous short-term tracks come from FutTraffic's pinned fixture. Touchline supplies the JavaScript projection path, field gate, sensitivity computation, normalized sample schema, reference overlay, and benchmark runner.
- The video is a stitched panoramic SoccerTrack v2 match, not a moving main-broadcast camera.
- No ball output is bundled. Local-video ball detections remain in the source image because the prototype does not estimate ball height or ground contact.
- The app does not estimate off-screen positions, name players from generic boxes, automatically find pitch lines, automatically update geometry after camera motion, detect camera cuts, or preserve identities through a long occlusion or cut. Local manual calibration must be repeated after a pan, zoom, or cut. The **Camera moved / cut** control invalidates the homography and clears projected markers until the next four-corner calibration; automatic change detection is not available.
- Detector output, calibration-fit residual, and pixel sensitivity are not calibrated probabilities of position accuracy.

Data, calibration, detector-output sources, checksums, versions, and licenses are recorded in `THIRD_PARTY_NOTICES.md` and the sample metadata. SoccerTrack v2 video and annotations are licensed CC BY 4.0; see the [dataset licence](https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA). The reused spherical camera reference is Apache-2.0. Touchline code is MIT.
