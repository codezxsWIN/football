# Touchline — football tracking prototype

Touchline replays real tracking feeds on a scaled pitch and provides a separate, experimental video-analysis workspace. The replay screen is populated immediately with a cited match passage. No live provider is connected.

## Run

Requires Python 3 and Node.js 18 or later.

1. Open a terminal in this directory.
2. Run `npm start`.
3. Open `http://localhost:8000`.

Run focused data, coordinate, projection, and interpolation checks with `npm test`.

## What works

- **DFL replay:** 1. FC Köln vs FC Bayern München, a 26-second first-half passage, 22 player tracks plus the ball, 25 Hz, five synchronized events.
- **SkillCorner replay:** Brisbane Roar FC vs Adelaide United, a 26-second first-half passage, 22 player tracks plus the ball, 10 Hz, provider activity labels, and the source's observed/extrapolated flag.
- **Player inspection:** select by shirt or roster, inspect pitch position and measured speed, show an eight-second path, seek, and jump to a time-coded event.
- **Video reference:** load a rights-cleared 20-frame SoccerTrack v2 panoramic excerpt with saved upstream detections and anonymous short-term tracks. The matching GSR player positions are overlaid as hollow rings, while Touchline projections of upstream tracks appear as filled markers. Frame matching and pitch coordinates are recorded in the sample provenance. The sample includes a source-frame slider and one-frame step controls for its 20 frames (0.8 seconds). No ball labels are included.
- **Local-video prototype:** select a local clip, load a generic person/sports-ball detector on request, associate short-lived anonymous IDs with motion-predicted global one-to-one matching, manually calibrate the current view, and project only current-frame visible player detections. Motion prediction is used to associate IDs; predicted positions are never drawn. Tracks reset on seeking, stale detections disappear, and ball detections remain image-only because their height is unknown. Use **Camera moved / cut** to invalidate the current mapping before a pan, zoom, or shot change, then recalibrate the new view. Camera changes are not detected automatically. Video frames stay in the browser; detector scripts and model files are downloaded from jsDelivr only after **Load detector**.

The interface identifies both feeds as recorded data and labels the live feed as not connected.

## Data, coordinates, and processing

The common data schema is `touchline-tracking-1.0`. Match-level fields store pitch dimensions, coordinate origin, sample frequency, period, source, and license. Each track stores entity ID, display name, shirt number, role, team, source state where available, and samples. A sample is:

`[time_seconds, x_metres, y_metres, speed_metres_per_second, is_detected?]`

Sample time is relative to the passage start. The last field is present only for SkillCorner. `false` means SkillCorner marked that position as extrapolated; it is not a detector confidence score. Null speed is unknown and stays unknown. Null positions are not drawn. At an in-between playhead time, the renderer only interpolates between adjacent valid coordinates within 1.5 source-frame intervals, and labels the result `display-interpolated` with the bounding source times. It never presents that display position as a new source observation. At exact sample times it reports the source flag when the provider supplies one; for DFL the sample has no per-position observed/extrapolated flag, so the UI says `source state not supplied`. Missing coordinates and long gaps are not bridged. Coordinates slightly outside the touchline are preserved within a small display tolerance rather than clamped onto the boundary.

### DFL IDSSE

The bundled excerpt comes from DFL IDSSE match `DFL-MAT-J03WMX`, played 27 May 2023. It spans 13:37:50–13:38:16 UTC and includes the shot/goal event at 13:38:02 UTC. Source positions use metres around the pitch centre; the adapter maps them to the pitch display with `x + 52.5` and `y + 34`. The source speed field is in km/h and is normalized to m/s. Event timestamps are converted to UTC; event positions are retained in the source's top-left-origin pitch coordinates. A focused check verifies Kingsley Coman's position against the synchronized shot location.

Attribution: DFL, Sportec Solutions, Bassek et al. (2025), *An integrated dataset of spatiotemporal and event data in elite soccer*. [Dataset DOI](https://doi.org/10.6084/m9.figshare.28196177), [paper DOI](https://doi.org/10.1038/s41597-025-04505-y). Data license: CC BY 4.0. The release contains no matching broadcast video, so this replay is not paired with unrelated footage.

### SkillCorner Open Data

The excerpt is match `1874553`, Brisbane Roar FC vs Adelaide United, dated 23 November 2024. Source coordinates are centred on a 104 × 68 m pitch and are mapped with `x + 52` and `y + 34`. Tracking player IDs join to the match roster by the provider's match-player `id`. The preserved `is_detected` flag drives the observed/extrapolated marker style.

Attribution: [SkillCorner Open Data](https://github.com/SkillCorner/opendata), match 1874553. Repository license: MIT. This repository does not include the corresponding broadcast video. Its event list contains SkillCorner dynamic activity annotations, not a broadcast event feed.

### Rebuild the bundled excerpts

The bundled JavaScript samples are ready to replay. To regenerate them from pinned source files, run:

```powershell
python scripts/import_samples.py
python scripts/import_video_reference.py
```

The importer queries Figshare's public metadata and checks the DFL article ID, version, CC BY 4.0 license, file IDs, sizes, and MD5 values before export. It downloads the three required DFL files and checks them again. It checks out SkillCorner Open Data at a pinned commit, requires its MIT license marker, fetches only the required match files with Git LFS, and validates each size and SHA-256 digest. It checks roster counts, frame counts, observed/extrapolated flags, and the DFL shooter/event alignment before writing `match-data.js`, `skillcorner-data.js`, and `data/sample_manifest.json`.

Raw source downloads go under `data/raw` and are not included here. The DFL position XML is approximately 419 MB. Git and Git LFS must be installed for the SkillCorner source fetch.

The video importer downloads the pinned SoccerTrack-derived clip, detector/tracker outputs, calibration, and compact GSR position file. It verifies SHA-256 digests, the clip's source-frame mapping, 22 annotated players on each frame, and same-frame track-to-box alignment. It extracts only the 20 aligned GSR frames into the bundled sample, then runs the projection benchmark. Attribution and processing steps are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

To rerun the benchmark against the already imported sample without downloading sources, run `npm run benchmark:video`. This rewrites `data/video-demo/position-benchmark.json` and updates the sample's displayed benchmark summary.

## Projection and video-analysis limits

The source code in tracking.js is Touchline code under the MIT license. It implements Touchline Camera-Aware Projection (TCAP): a ground-contact point projection, no-clamp field gate, and one-pixel local geometric sensitivity diagnostic. Local video uses a manually selected planar homography and a motion-predicted Hungarian one-to-one association with a box-overlap term for short-lived image-space IDs. That motion prediction preserves anonymous IDs only; it is never rendered as a measured position. The **Camera moved / cut** control disables the active homography and removes projected positions until the current view is calibrated again. Camera changes are not inferred automatically. The fixed panorama uses a calibrated spherical ray-to-ground intersection. TCAP's equations, data alignment, benchmark, limits, and source licenses are documented in [algorithm/PROJECTION.md](algorithm/PROJECTION.md).

TCAP is an original project implementation released under MIT, built on cited open spherical-camera geometry. The project makes no claim that the geometry is globally novel or that it is FotMob's method. FutTraffic's Apache-2.0 attribution and license are included in THIRD_PARTY_NOTICES.md and licenses/FUTTRAFFIC-APACHE-2.0.txt. [TVCalib (WACV 2023)](https://github.com/MM4SPA/tvcalib) remains a reference for future automatic calibration of moving broadcast shots; Touchline does not bundle TVCalib code or weights. Current video analysis does not automatically detect pitch markings, update calibration after a pan or cut, identify footballers by name or shirt, estimate teams or roles, or reconstruct off-screen players.

The video detector is COCO-SSD, which recognizes generic `person` and `sports ball` classes. TensorFlow.js 4.22.0 and `@tensorflow-models/coco-ssd` 2.2.3 package code is Apache-2.0. The app does not redistribute the library or model files; the browser fetches them from jsDelivr only when requested. This app has not independently cleared the model's training-image rights, so the experimental detector is not presented as commercially cleared.

The 20-frame excerpt is aligned to the same first-half panorama as the GSR reference positions. FutTraffic's pinned source records that the excerpt starts at half-video frame 6000; SoccerTrack GSR's sequence-prefixed IDs normalize to those video frame indices. On the 10 frames with upstream track output, TCAP received 156 points, projected 146 inside the pitch, and rejected 10 outside. Of the 146 in-pitch points, 139 matched an annotated player within 5 m under per-frame Hungarian assignment. That is 95.2% point precision and 63.2% recall. Matched error is 2.24 m median, 2.49 m mean, and 3.94 m p90. These numbers describe TCAP applied to frozen upstream tracks in a 0.8-second panoramic excerpt; they are not end-to-end Touchline tracking or identity metrics. The reproducible report is `data/video-demo/position-benchmark.json`. The importer does not access the gated full dataset; it fetches the pinned compact source file and sample fixture.

## Licenses

- Application source code: MIT; see [LICENSE](LICENSE).
- DFL replay data: CC BY 4.0; attribution and source DOI above.
- SkillCorner replay data: MIT; attribution and match ID above.
- SoccerTrack v2 video excerpt: CC BY 4.0; attribution in THIRD_PARTY_NOTICES.md.
- FutTraffic projection reference: Apache-2.0; license and source provenance included in licenses/.
- TensorFlow.js and COCO-SSD package code: Apache-2.0, fetched at runtime and not bundled.
- These data licenses do not grant rights to unrelated broadcast footage.

