# Touchline — football tracking prototype

Touchline replays real tracking feeds on a scaled pitch and provides a separate, experimental video-analysis workspace. The replay screen is populated immediately with a cited match passage. No live provider is connected.

## Run

The active product objective and full-match definition of done are in [GOAL.md](GOAL.md). The implementation and evidence checklist for the requested detector, tracking, calibration, analytics, storage, evaluation and runtime stack is in [TRACKING_STACK_STATUS.md](TRACKING_STACK_STATUS.md). It distinguishes implemented components from pending full-match validation and alternatives that are not selected.

Requires Python 3 and Node.js 18 or later.

1. Open a terminal in this directory.
2. Run `npm start`.
3. Open `http://localhost:8000`.

Run focused data, coordinate, projection, and interpolation checks with `npm test`.

## What works

- **DFL replay:** 1. FC Köln vs FC Bayern München, a 26-second first-half passage, 22 player tracks plus the ball, 25 Hz, five synchronized events.
- **SkillCorner replay:** Brisbane Roar FC vs Adelaide United, a 26-second first-half passage, 22 player tracks plus the ball, 10 Hz, provider activity labels, and the source's observed/extrapolated flag.
- **Metrica full-match replay:** choose **Metrica · full-match tracking sample** to stream the public Sample_Game_1 home and away CSVs from the [pinned Metrica Sports sample-data revision](https://github.com/metrica-sports/sample-data/commit/e706dd506b360d69d9d123d5b8026e7294b13996). It checks 145,006 aligned source frames, then replays the 25 Hz source sampled at 5 Hz. On this real full-match feed, Touchline shows current-source team hulls and length/width, an optional 5 m nearest-player space map, the closest available player track to the supplied ball point (proximity only, not possession), a selected-track 5 m position-count heatmap, and top-five sampled movement summaries. Outlier steps over 12 m/s are excluded from derived speed/distance summaries and are counted in the panel. The data has anonymous IDs, no matching video, no named identities, result or event labels, and no explicit commercial data license. This is provider tracking replay, not YOLO video detection.
- **Player inspection:** select by shirt or roster, inspect pitch position and measured speed, show an eight-second path, seek, jump to a time-coded event, and play at 0.5×, 1×, or 2× against the same recorded timestamps.
- **Video reference:** load a rights-cleared 20-frame SoccerTrack v2 panoramic excerpt with saved upstream detections and anonymous short-term tracks. The matching GSR player positions are overlaid as hollow rings. Choose **Load YOLO26s sample** to view the actual bundled Ultralytics YOLO26s + ByteTrack output against these references, or **Load 20-frame sample** for the older frozen upstream tracks. Frame matching and pitch coordinates are recorded in the sample provenance. The sample includes a source-frame slider and one-frame step controls for its 20 frames (0.8 seconds). No ball labels are included.
- **Ultralytics local-video pipeline:** run YOLO26s at 1600-pixel inference size by default with ByteTrack, choose another [official YOLO11/YOLO26 size](https://docs.ultralytics.com/models/yolo26/) (n/s/m/l/x), or choose BoT-SORT for a comparison on moving-camera clips. Use optional source-hash-bound shot calibration JSON with four or more point pairs per camera view; each view has an explicit inclusive frame range, and the app's existing spherical calibration remains exclusive to its matching panorama. The analyzer writes `analysis.json` with per-frame detections, IDs, anonymous torso-colour clusters, TCAP statuses/Jacobians, source SHA-256, and camera calibration, plus `annotated.mp4`. Import the result beside the exact original clip to replay synchronized detections and valid pitch projections. Team A/B are arbitrary color clusters; stock COCO labels people and sports balls only, not football roles or names. Kalman prediction is for association; predicted coordinates are never drawn. Ball positions stay image-only unless ground contact is established.
- **Browser quick detector:** COCO-SSD remains an optional single-device preview for short clips. It is not the primary tracking pipeline and does not provide production-grade identities or role labels.

The interface separates Match replay, Analyze video, and Live feed. The Live feed tab is an explicit disconnected state that lists the provider adapter, authorized match feed, roster and identity mapping, and video-clock synchronization required before live positions can appear. It reports update rate, latency, and provider time only after a working connection supplies them; none are fabricated.

## Data, coordinates, and processing

The common data schema is `touchline-tracking-1.0`. Match-level fields store pitch dimensions, coordinate origin, sample frequency, period, source, and license. Each track stores entity ID, display name, shirt number, role, team, source state where available, and samples. A sample is:

`[time_seconds, x_metres, y_metres, speed_metres_per_second, is_detected?]`

Sample time is relative to the passage start. The last field is present only for SkillCorner. `false` means SkillCorner marked that position as extrapolated; it is not a detector confidence score. Null speed is unknown and stays unknown. Null positions are not drawn. At an in-between playhead time, the renderer only interpolates between adjacent valid coordinates within 1.5 source-frame intervals and never more than 0.25 seconds, and labels the result `display-interpolated` with the bounding source times. It never presents that display position as a new source observation. At exact sample times it reports the source flag when the provider supplies one; for DFL the sample has no per-position observed/extrapolated flag, so the UI says `source state not supplied`. Missing coordinates and long gaps are not bridged. Coordinates slightly outside the touchline are preserved within a small display tolerance rather than clamped onto the boundary.

### DFL IDSSE

The bundled excerpt comes from DFL IDSSE match `DFL-MAT-J03WMX`, played 27 May 2023. It spans 13:37:50–13:38:16 UTC and includes the shot/goal event at 13:38:02 UTC. Source positions use metres around the pitch centre; the adapter maps them to the pitch display with `x + 52.5` and `y + 34`. The source speed field is in km/h and is normalized to m/s. Event timestamps are converted to UTC; event positions are retained in the source's top-left-origin pitch coordinates. A focused check verifies Kingsley Coman's position against the synchronized shot location.

Attribution: DFL, Sportec Solutions, Bassek et al. (2025), *An integrated dataset of spatiotemporal and event data in elite soccer*. [Dataset DOI](https://doi.org/10.6084/m9.figshare.28196177), [paper DOI](https://doi.org/10.1038/s41597-025-04505-y). Data license: CC BY 4.0. The release contains no matching broadcast video, so this replay is not paired with unrelated footage.

### SkillCorner Open Data

The excerpt is match `1874553`, Brisbane Roar FC vs Adelaide United, dated 23 November 2024. Source coordinates are centred on a 104 × 68 m pitch and are mapped with `x + 52` and `y + 34`. Tracking player IDs join to the match roster by the provider's match-player `id`. The preserved `is_detected` flag drives the observed/extrapolated marker style.

Attribution: [SkillCorner Open Data](https://github.com/SkillCorner/opendata), match 1874553. Repository license: MIT. This repository does not include the corresponding broadcast video. Its event list contains SkillCorner dynamic activity annotations, not a broadcast event feed.

### Metrica full-match tracking sample

The Match replay selector streams Metrica Sports' public `Sample_Game_1` home and away tracking CSVs directly in the browser from pinned revision `e706dd506b360d69d9d123d5b8026e7294b13996`. The parser verifies matching period, frame, and time fields and a continuous 145,006-frame clock before displaying the data. The source runs at 25 Hz; the replay keeps every fifth frame (5 Hz) to limit browser memory, and estimates speed from those sampled positions. Coordinates are normalized in the source and mapped to its documented 105 × 68 m pitch. The displayed player IDs are anonymous source IDs, not roster identities. The data repository does not include matching video, event labels, teams, date, score, or an explicit commercial data license; the sample must not be represented as YOLO output or as a licensed commercial feed.

Attribution: [Metrica Sports Sample Data, pinned revision](https://github.com/metrica-sports/sample-data/commit/e706dd506b360d69d9d123d5b8026e7294b13996). The repository asks that public use acknowledge the source. Review the source terms before using the data outside this prototype. Current playhead hulls use available source positions and exclude provider-extrapolated SkillCorner points. The optional nearest-player map divides a 5 m pitch grid among currently available player positions; it is a simple Euclidean partition, not a possession or control claim. Heatmap cells count sampled source positions and exclude coordinates outside the pitch without clamping. Movement distance sums adjacent valid 5 Hz steps separated by at most 0.25 seconds; steps above a stated 12 m/s anomaly gate do not contribute. These derived sample indicators have not been validated against a physical workload reference.

### Rebuild the bundled excerpts

The bundled JavaScript samples are ready to replay. To regenerate them from pinned source files, run:

```powershell
python scripts/import_samples.py
python scripts/import_video_reference.py
```

The importer queries Figshare's public metadata and checks the DFL article ID, version, CC BY 4.0 license, file IDs, sizes, and MD5 values before export. It downloads the three required DFL files and checks them again. It checks out SkillCorner Open Data at a pinned commit, requires its MIT license marker, fetches only the required match files with Git LFS, and validates each size and SHA-256 digest. It checks roster counts, frame counts, observed/extrapolated flags, and the DFL shooter/event alignment before writing `match-data.js`, `skillcorner-data.js`, and `data/sample_manifest.json`.

Raw source downloads go under `data/raw` and are not included here. The DFL position XML is approximately 419 MB. Git and Git LFS must be installed for the SkillCorner source fetch.

The video importer downloads the pinned SoccerTrack-derived clip, detector/tracker outputs, calibration, and compact GSR position file. It verifies SHA-256 digests, the clip's source-frame mapping, 22 annotated players on each frame, and same-frame track-to-box alignment. It extracts only the 20 aligned GSR frames into the bundled sample, then runs the projection benchmark. Attribution and processing steps are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

To rerun the upstream-track benchmark against the imported sample without downloading sources, run `npm run benchmark:video`. This rewrites `data/video-demo/position-benchmark.json`. After running YOLO analysis on the bundled clip, regenerate its point comparison with `npm run benchmark:yolo`; this writes `data/video-demo/yolo26s-analysis/benchmark.json`. The report uses independent per-frame assignment that maximizes matches within 5 m, publishes all denominators, and includes a short-sample point-based IDF1/MOTA estimate with the identity-switch rule documented in its JSON.

## Projection and video-analysis limits

The source code in tracking.js implements Touchline Camera-Aware Projection (TCAP): a ground-contact point projection, no-clamp field gate, bounded one-sided/central numerical Jacobian, singularity rejection, and explicit observation records carrying source time/frame, pixel, camera model, calibration version, source/entity, status, rejection reason, pitch coordinate, sensitivity, and uncertainty-unavailable state. The local Ultralytics pipeline has a Python implementation of the same result states and geometric diagnostics. Local video uses a manual planar homography or the sample's fixed spherical panorama model; the two camera paths are never interchanged. The browser preview retains a motion-predicted Hungarian one-to-one associator, but prediction preserves anonymous IDs only and is never rendered as a measured position. Imported shot-indexed analyses expose their active shot and projection calibration version in frame statistics and marker details. TCAP's equations, data alignment, benchmark, limits, and source licenses are documented in [algorithm/PROJECTION.md](algorithm/PROJECTION.md).

TCAP is an original project implementation released with the application under GNU AGPL-3.0, built on cited open spherical-camera geometry. The project makes no claim that the geometry is globally novel or that it is FotMob's method. FutTraffic's Apache-2.0 attribution and license are included in THIRD_PARTY_NOTICES.md and licenses/FUTTRAFFIC-APACHE-2.0.txt. [TVCalib (WACV 2023)](https://github.com/MM4SPA/tvcalib) remains a reference for future automatic calibration of moving broadcast shots; Touchline does not bundle TVCalib code or weights. Current video analysis does not automatically detect pitch markings or estimate camera pose after a pan or cut. A manual shot-calibration wizard supports separate fixed homographies and tracker-ID resets per declared view; an unlisted detected cut stops analysis. The system still does not identify footballers by name or shirt, determine verified teams or roles, or reconstruct off-screen players.

#### Run YOLO video analysis

Python 3.10–3.12 and FFmpeg are recommended. The Ultralytics pipeline is optional; the recorded replay and browser viewer do not require it. Create an environment and install the pinned vision dependencies:

```powershell
python -m venv .venv-vision
.\.venv-vision\Scripts\Activate.ps1
python -m pip install -r scripts/requirements-vision.txt
```

Run the analyzer on a local, rights-cleared clip. For one fixed view, without a calibration JSON, it opens the first frame and asks you to click pitch corners in pitch-coordinate order: (0,0), (105,0), (105,68), (0,68). For a clip with multiple wide views, run `python scripts/calibrate_shots.py "C:\path\to\match-clip.mp4"`; seek to each new view’s exact first frame, click its pitch corners in that same pitch-coordinate order, and press Enter to save the shot. Press N after seeking to the next shot start and W to write the hash-bound schedule. Then pass it with `--shot-calibrations path\to\clip.shot-calibrations.json`. The analyzer resets anonymous ByteTrack IDs at each declared boundary. A detected camera cut not present in the schedule stops analysis before that frame. This is manual per-shot calibration, not camera-pose estimation.

```powershell
python scripts/analyze_video.py "C:\path\to\match-clip.mp4" --model yolo26s.pt --image-size 1600 --tracker bytetrack.yaml
```

For a clip with camera cuts, create and then use a source-bound shot schedule:

```powershell
python scripts/calibrate_shots.py "C:\path\to\match-clip.mp4" --output "C:\path\to\match-clip.shot-calibrations.json"
python scripts/analyze_video.py "C:\path\to\match-clip.mp4" --shot-calibrations "C:\path\to\match-clip.shot-calibrations.json" --model yolo26s.pt --image-size 1600 --tracker bytetrack.yaml
```

The schedule contains inclusive, gap-free frame ranges and a separate homography for each manually declared view. Its video SHA-256, frame count, frame rate, dimensions, landmark bounds, and calibration stability are checked before inference. ByteTrack resets at each scheduled boundary and IDs carry the shot prefix. The existing coarse cut heuristic stops before an unlisted hard cut; it can miss gradual pans and does not estimate camera pose. The four-click wizard is for views where all pitch corners are visible; for partial views, supply four or more known image-to-pitch line intersections in the same JSON schema.

Before scoring a complete SoccerTrack v2 half, validate the exact downloaded video and matching GSR file with `python scripts/validate_soccertrack_gsr.py --video <half.mp4> --gsr <half.json> --output <validation.json>`. This uses the shipped SoccerNet-COCO structure and streams the large `images` and `annotations` arrays with `ijson`; it does not load a multi-gigabyte label file into memory. It checks image IDs, video/GSR frame counts and rates, object records, finite pitch coordinates, and writes source hashes and a validation report. Install the optional evaluation dependencies with `python -m pip install -r scripts/requirements-evaluation.txt`. Then score a full Touchline NDJSON run with `python scripts/evaluate_fullmatch_gsr.py --video <half.mp4> --analysis <run/analysis.ndjson> --gsr <half.json> --validation-report <validation.json> --output <run/fullmatch-benchmark.json>`. Full-sequence scoring is the default and rejects incomplete runs, source-hash mismatches, non-bottom-left pitch coordinates, or a validation report for another video/label pair. It streams GSR annotations into temporary SQLite storage, converts centre-origin GSR points to the matching bottom-left panorama convention, and reports position precision/recall and errors at 5 m by default. This is a position benchmark only; it does not claim official GS-HOTA, IDF1, or detector box mAP. The official format page documents the shipped SoccerNet-COCO structure and pitch convention; coordinate alignment must still be verified against the exact video calibration before scoring.

For restricted research work only, `python scripts/validate_alfheim_zxy.py <raw-zxy.csv> --output <validation.json>` streams the official Alfheim raw sensor CSV and reports its SHA-256, aggregate timestamp/coordinate coverage, and anonymous sensor count without publishing sensor IDs or per-sensor movement profiles. The current dataset terms allow non-commercial research only and prohibit player re-identification and player/club profiling; these records must not be used as product/customer data. A validated CSV alone does not prove synchronization with the panorama video.

To snapshot the official first-half panorama segment timeline without downloading the large video, run `python scripts/index_alfheim_segments.py --output <segment-index.json>`. The index includes the directory-listing hash, segment filenames and timestamps, and sequence/clock-gap checks. It rejects non-official hosts and quota/error HTML. Its nominal coverage is an estimate based on the one decoded opening segment; it does not prove frame-level synchronization with ZXY. The 2013 Alfheim material remains restricted to non-commercial anonymous research.

The first run downloads the Ultralytics model weights to its local cache; Touchline does not bundle them. To use more than four known landmarks, provide JSON with matching `imagePoints` and `pitchPointsMetres` arrays; OpenCV RANSAC is used for more than four pairs. `botsort.yaml` is available for a tracker comparison, but its camera-motion compensation only assists ID association and does not update pitch calibration.

#### Optional Intel GPU inference

OpenVINO can run an exported YOLO26 model on a supported Intel GPU. The pinned OpenVINO 2026.5.1 package requires Python 3.11 or newer. Install the pinned optional runtime alongside the vision dependencies with `python -m pip install -r scripts/requirements-vision.txt -r scripts/requirements-openvino.txt`. Export a static FP16 OpenVINO model at the input size you will use:

```powershell
yolo export model=yolo26s.pt format=openvino imgsz=1280 quantize=16 nms=False
python scripts/analyze_video.py "C:\path\to\match-clip.mp4" --model "C:\path\to\yolo26s_openvino_model" --device xpu --image-size 1280 --tracker bytetrack.yaml
```

The OpenVINO directory must contain its `.xml`, `.bin`, and `metadata.yaml` files. The analyzer records a hash over that full model bundle and rejects an image size that differs from the export's fixed input. Intel GPU visibility depends on the local graphics driver and OpenVINO GPU plugin; check `openvino.Core().available_devices` before analysis. The 75-frame Alfheim research smoke measured 1.369 FPS on Iris Xe versus 0.691 FPS with PyTorch CPU on the same video and settings. Even that GPU run was about 18 times slower than the source's 25 FPS, so it does not support a real-time claim. Alfheim data is non-commercial research only and cannot be used as product/customer data.

Open the same original video in **Analyze video**, then choose **Import analysis…** and select the generated `analysis.json` or `analysis.ndjson`. Up to 3,000 processed frames are written as a JSON array for convenient short-clip review. Longer runs automatically write JSON Lines: one metadata record followed by one frame record per line. The browser validates each frame while streaming the file, keeps a byte-offset index, and reads only the requested frame during playback or seeking. Use `--format ndjson` to force this storage for shorter review clips. The importer checks source filename, file size, edge fingerprint, dimensions, frame rate, complete frame clock, and per-shot calibration versions before displaying results. In the pitch review, select an anonymous track and enable its movement trail. Long NDJSON is streamed to build trails from projected player observations; ball points, rejected positions, calibration changes, camera cuts, and gaps over 1.25 seconds are excluded or split into separate path segments. This trail is movement history for the loaded video analysis, not a named-player identity claim. The generated `annotated.mp4` contains boxes and anonymous IDs; H.264 is used when local FFmpeg with `libx264` is available, otherwise OpenCV's MP4V encoder is used. Each run now writes `run-manifest.json` with model-load, decode/inference, artifact-export and end-to-end wall time; inference throughput; peak host-process RSS (accelerator memory excluded); software/platform versions; and analysis/annotated artifact sizes. These are per-run measurements, not a completed full-match benchmark; full-match tracking accuracy remains unmeasured.

Ultralytics YOLO code and default pretrained models use AGPL-3.0. [Ultralytics says](https://www.ultralytics.com/license) a combined open-source project must be released under AGPL-3.0; private or closed commercial deployments require an Ultralytics Enterprise license. Touchline's YOLO integration and application code are therefore licensed under AGPL-3.0 in this build. DFL, SkillCorner, SoccerTrack, FutTraffic, and other package/data assets keep their separate license notices. The stock YOLO26s COCO classes do not identify players by role or name. Its point-projection output must not be presented as football-specific detection accuracy or production-ready broadcaster tracking.

The optional browser quick detector uses COCO-SSD for generic `person` and `sports ball` boxes. TensorFlow.js 4.22.0 and `@tensorflow-models/coco-ssd` 2.2.3 package code is Apache-2.0; the app fetches these only if the preview is requested.

The 20-frame excerpt is aligned to the same first-half panorama as the GSR reference positions. FutTraffic's pinned source records that the excerpt starts at half-video frame 6000; SoccerTrack GSR's sequence-prefixed IDs normalize to those video frame indices. On the 10 frames with upstream track output, TCAP received 156 points, projected 146 inside the pitch, and rejected 10 outside. Of the 146 in-pitch points, 139 matched an annotated player within 5 m under per-frame Hungarian assignment. That is 95.2% point precision and 63.2% recall. Matched error is 2.24 m median, 2.49 m mean, and 3.94 m p90. These numbers describe TCAP applied to frozen upstream tracks in a 0.8-second panoramic excerpt; they are not end-to-end Touchline tracking or identity metrics. The reproducible report is `data/video-demo/position-benchmark.json`. The importer does not fetch full-match media; it fetches the pinned compact source file and sample fixture. The official page links a CC BY 4.0 Google Drive mirror, but those full files are not bundled here. The refreshed official Drive folder listing is reachable, but direct downloads tested for match 118575 video, match 132877 GSR, and a 132877 MOT clip returned Google's “Too many users have viewed or downloaded this file recently” response. The Hugging Face copy requires sign-in and acceptance of its account-sharing gate.

### Bundled YOLO26s result

The repository includes the 20-frame YOLO26s + ByteTrack output, indexed NDJSON for frame seeking, a run manifest, and a reproducible point benchmark. Model weights are downloaded into the local Ultralytics cache and are not bundled. To regenerate the exact sample analysis (with the optional vision environment installed), run `python scripts/analyze_video.py data/video-demo/118575.f0-19.mp4 --model yolo26s.pt --image-size 1600 --tracker bytetrack.yaml --calibration data/video-demo/reference-sample.json --output data/video-demo/yolo26s-analysis`, then `python scripts/export_analysis_ndjson.py data/video-demo/yolo26s-analysis/analysis.json`, then `npm run benchmark:yolo`. The one-click **Load YOLO26s sample** viewer compares projected detections with the aligned GSR positions. The measured configuration is Ultralytics 8.4.249, `yolo26s.pt`, 1600-pixel inference size, confidence 0.25, automatic device selection, ByteTrack, and the checked weight digest in `analysis.json`. On these same 20 frames (0.8 seconds), 275 of 281 valid in-pitch projections match a distinct annotated point within 5 m (97.9% position precision); 275 of 440 annotated player positions are matched (62.5% recall). Matched position error is 2.14 m median, 2.27 m mean, and 3.80 m p90. The benchmark and seven-configuration model sweep are recorded in `data/video-demo/yolo26s-analysis/benchmark.json` and `data/video-demo/yolo-model-sweep.json`. These are spatial point metrics, not box mAP. The same 20-frame run estimates point IDF1 at 73.2%, point MOTA at 60.5%, and 3 adjacent-frame ID switches. This custom 5 m point-matched estimate is not official TrackEval/HOTA and does not establish roster identity or full-sequence tracking quality. Team classification, moving-camera performance, full-match accuracy, live latency, and broadcaster readiness remain unvalidated. The short fixed-panorama sample is not enough to establish performance across a full match.

The sample `run-manifest.json` was generated on this Windows 11 host (Intel64 Family 6 Model 154, PyTorch 2.16.0 CPU, CUDA unavailable) from all 20 source frames with YOLO26s at 1600 pixels and ByteTrack. It records 19.51 seconds for decode/inference (1.025 frames/s), 618,004,480 bytes peak host-process RSS, and a 26.70-second total run. The analysis is 270,189 bytes and the annotated MP4 is 2,108,533 bytes. These are measured on a 0.8-second sample, including cold-frame overhead; they are not a full-match throughput or GPU benchmark. Accelerator memory is not included in the RSS figure.

## Licenses

- Application and Ultralytics integration source code: GNU AGPL-3.0; see [LICENSE](LICENSE). Proprietary commercial deployment requires an Ultralytics Enterprise license for this model path.
- DFL replay data: CC BY 4.0; attribution and source DOI above.
- SkillCorner replay data: MIT; attribution and match ID above.
- SoccerTrack v2 video excerpt: CC BY 4.0; attribution in THIRD_PARTY_NOTICES.md.
- FutTraffic projection reference: Apache-2.0; license and source provenance included in licenses/.
- TensorFlow.js and COCO-SSD package code: Apache-2.0, fetched at runtime and not bundled.
- Ultralytics YOLO package, code, and default weights: AGPL-3.0 by default; model weights download locally on first use and are not bundled.
- These data licenses do not grant rights to unrelated broadcast footage.


### Tracker comparison (short sample only)

Touchline ran YOLO26s at 1600 pixels on the same 20-frame SoccerTrack excerpt with ByteTrack and BoT-SORT, holding the weights, calibration, confidence and frames constant. ByteTrack measured 97.9% point precision, 62.5% point recall, 2.14 m median matched error, 73.2% custom point IDF1, 60.5% point MOTA, and 3 adjacent-frame ID switches. BoT-SORT measured 97.2% point precision, 63.4% point recall, 2.17 m median matched error, 74.0% custom point IDF1, 61.1% point MOTA, and 2 adjacent-frame ID switches. Both results cover only 0.8 seconds on a fixed panorama; this comparison does not establish a better tracker for full-match or moving-camera footage. ByteTrack remains the default pending full-sequence evaluation. The exact outputs, run manifests, and per-run benchmarks are under `data/video-demo/{yolo26s-analysis,botsort-analysis}`. Regenerate the summary from the saved benchmarks with `npm run benchmark:trackers`; regenerate a run with `python scripts/analyze_video.py ... --tracker botsort.yaml` and then `node scripts/evaluate_yolo_reference.mjs data/video-demo/botsort-analysis/analysis.json`.

### Configuration, broadcast pipeline, speed optimizations, and exports

Pipeline defaults live in [touchline.config.json](touchline.config.json) (hashed into every `run-manifest.json` as `configSha256`).

- **Resumable chunked processing:** pass `--chunk-frames 500 --resume` to write completed chunks under `chunks/` plus `progress.json` (with `secondsPerFrame` and ETA), allowing long runs to resume safely after interruption.
- **Speed optimizations (`scripts/speed_utils.py` & `scripts/openvino_detector.py`):**
  - `--crop-pitch-roi` (or `--roi x1,y1,x2,y2`) crops out stands/crowd before detection.
  - `--tile-cols 3` runs overlapping tiled inference for small far-side players with cross-tile NMS.
  - `--detect-fps 5` detects keyframes and linearly interpolates intermediate frames up to 0.25 s (explicitly tagged `trackState: "interpolated"`).
  - `--hwaccel auto` probes FFmpeg hardware-accelerated decode (`d3d11va`/`dxva2`/`qsv`) and falls back to OpenCV CPU.
  - Native OpenVINO IR (`yolo11s-int8-ov`, `yolo11n-int8-ov`, `yolo11s-fp16-ov`) runs directly on Intel Iris Xe GPU or CPU without requiring PyTorch native DLLs.
- **Measured 3-segment & OpenVINO speed benchmark (`data/video-demo/speed-and-segment-benchmark.json`):**
  - On the full 45-min `118575_panorama_1st_half.mp4` (4096×1080, 25 fps, 71,850 frames) across kickoff (`frame 0`), mid-play GSR-aligned (`frame 6000`), and high-action (`frame 35000`) 50-frame segments using `yolo11s-int8-ov` on Intel Iris Xe `GPU.0` + `ffmpeg-d3d11va` + pitch ROI `[88, 96, 3960, 760]` + 3-tile inference: **0.256–0.310 s/frame** (3.23–3.90 FPS, projected full half 5.1–6.2 hrs vs ~13.8 hrs prior).
  - On the 20-frame GSR-aligned slice: `yolo11s-int8-ov` + pitch crop + 3 tiles achieved **HOTA 0.4781, IDF1 0.7295, MOTA 0.5955, recall 65.5%, precision 95.1%, median error 1.96 m** (vs bundled `yolo26s.pt` CPU baseline HOTA 0.4673, recall 62.5%, median error 2.14 m). Adding `--detect-fps 5` measured **0.248 s/frame** (4.03 FPS) with HOTA 0.4689 and 2.09 m median error.
- **Broadcast moving-camera tracking (`scripts/broadcast_camera.py`):** `--camera-mode broadcast` runs a hybrid homography tracker (pitch-line/keypoint re-anchoring every `N` frames bridged by player-masked Lucas-Kanade optical flow), a 4-class shot classifier (`wide`, `tight`, `replay`, `graphics` — projecting `wide` shots only), and luma cut reset.
- **Tracking quality (`scripts/tracking_quality.py`):** `--ball-kalman` (2D Kalman gap-filling), `--four-way-teams` (`team-a`, `team-b`, `goalkeeper`, `referee`), `--reid` (OSNet-style stripe appearance relinking), and optional `--lineup` / `--jersey-ocr`.
- **Tactical & physical metrics (`scripts/tactical_metrics.py`):** Savitzky-Golay speed smoothing with physical caps (12 m/s player, 40 m/s ball), line height, back-line width, compactness, offside line, distance, sprints, possession, pass detection, pass network, pitch control, pressing/PPDA, and explicit `confidence` / `lowConfidenceReasons` tags.
- **Kestrel + 21st.dev Sports Tactical UI (`scripts/broadcast_renderer.py`, `broadcast-overlay.js`, `index.html`):** Fixed `100vh` matte obsidian (`#0a0c0d` / `#111517`) sports telemetry command center with Space Grotesk / Inter / JetBrains Mono typography and emerald (`#4ce384`) live telemetry accents. Includes Kestrel-style left instrument cards (Defensive Block + 22-tick Segmented LED Meter, Player Velocity 240° Radial Arc Gauge, Key Moments jump list + GSR guard), center Video Player Pro stage (real HTML broadcast HUD strip, Canvas 2D broadcast ellipses/connectors/velocity arrow with direct click-to-select, floating inset scrubber dock with event pins) + interactive 21st.dev Hover Trace Bar Chart (`[SPEED]`, `[LINE HEIGHT]`, `[BACK WIDTH]`), and right 2D Tactical Radar + Kestrel Player Inspector with clickable in-pitch roster, track merge/split editor, and Tools popover (NDJSON/benchmark/progress import, COCO-SSD, 4-corner calibration, CSV/JSON export). Collapses cleanly into a 2-column layout with top KPI ribbon below `1320px`; verified overflow-free at `1130×1000`, `1366×768`, and `1920×1080`.
- **Exports (`scripts/export_match.py`):** `python scripts/export_match.py <analysis.ndjson> --output <dir>` writes CSV, Parquet (`pyarrow`), kloppy-compatible (`kloppy_metadata.json` + `kloppy_tracking.csv`), floodlight-compatible (`floodlight_xy.json`), `tactical_metrics.json`, and a per-team/per-player PDF match report (`match_report.pdf` via `reportlab`).
- **Evaluation (`scripts/metrics_eval.py`):** computes point-HOTA (`DetA`, `AssA`, `HOTA`), `IDF1`, `MOTA`, and metre position errors against both SoccerTrack v2 GSR and restricted Alfheim ZXY CSV (kept strictly gitignored in `outputs/data/raw/alfheim-research-only/`).
- **CI:** `.github/workflows/ci.yml` runs all Node tests, Python bytecode compilation, and the full Python unit test suite on every push and pull request.

