# Third-party data and software notices

## SoccerTrack v2 reference video

The bundled 20-frame excerpt, sequence 118575, is derived from SoccerTrack v2. The dataset authors release its videos and annotations under CC BY 4.0. This excerpt is attributed to Scott et al., University of Tsukuba, *SoccerTrack v2: A Full-Pitch Panoramic Video Dataset for Game State Reconstruction and Ball Action Spotting* (2025), arXiv:2508.01802.

- Dataset: https://github.com/AtomScott/SoccerTrack-v2
- Dataset paper: https://arxiv.org/abs/2508.01802
- License: https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA
- Clip source: https://github.com/danrublop/futtraffic/tree/729c384b45500910e06357537ec720604103bda2/model/validation/fixtures/detect
- Clip SHA-256: 4ff8b291041a23249270d54acab6d3f0a6f89500b95ceaf1656a5ccfa9fd9ce3

Changes: the 20-frame excerpt is kept in its supplied 4096 × 1080 format. A separate JSON file contains 204 person boxes and upstream anonymous short-term track positions sampled on frames 0, 2, …, 18. These are frozen upstream model outputs described below, not SoccerTrack annotations, real player identities, or Touchline inference. Ball detections are not bundled.

The bundled sample also contains 440 frame-aligned player positions (22 players on each of 20 frames) extracted from SoccerTrack v2 GSR. The source is the compact GSR-derived track file in the pinned FutTraffic commit below; it is a derivative of the SoccerTrack v2 CC BY 4.0 annotations. The importer retains only half-video frames 6000–6019, converts GSR's centre-origin coordinates to Touchline's bottom-left pitch origin, and records the changed frame/coordinate convention in the sample metadata. FutTraffic's pinned `n37_full_half.py` records the MOT clip as panorama frames 6000–11999 and documents a pixel-identical clip-frame-0 join. SoccerTrack's GSR format documents the 25 fps half-video frame clock and sequence-prefixed image IDs.

- GSR-derived source file: https://github.com/danrublop/futtraffic/blob/729c384b45500910e06357537ec720604103bda2/model/validation/soccertrack/118575_1st.tracks.json.gz
- GSR source-file SHA-256: `c5957cfe1c683e6c02bcfa7ab4fbe4555ea9cbe27821a8d830065638791934c4`
- Frame-mapping record: https://github.com/danrublop/futtraffic/blob/729c384b45500910e06357537ec720604103bda2/model/validation/n37_full_half.py
- GSR format and timebase: https://github.com/AtomScott/SoccerTrack-v2/blob/main/docs/format-gsr.md
- Dataset license: https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA

## Projection model and frozen detector outputs

The Touchline spherical-camera ray/ground projection in tracking.js is an independent JavaScript implementation of the fixed panoramic camera model used by FutTraffic. The upstream reference is licensed under Apache-2.0; its license is included at licenses/FUTTRAFFIC-APACHE-2.0.txt.

- FutTraffic source at pinned commit: https://github.com/danrublop/futtraffic/tree/729c384b45500910e06357537ec720604103bda2
- Projection reference: model/engine/calibrators.py, SphericalCamera; model/engine/autocal.py, _inv
- Reference calibration SHA-256: 8de4e4a68b3640ffee4564937c56996ffc8de76c48d5adc4fbbff70c5909f2db
- Frozen detection source: FutTraffic's model/validation/fixtures/detect/golden.json, CoreML RF-DETR medium 576 output, pinned above
- Frozen tracking source: FutTraffic's model/validation/fixtures/identity/118575.nostitch.f0-2999.tracks.json.gz
- Track excerpt SHA-256: 937ef94cdae8695a1f48796739eadbf089312fc0b566383588b9166798e6cd63
- RF-DETR project: https://github.com/roboflow/rf-detr

The app does not bundle RF-DETR code or weights. The saved detections are shown as upstream reference outputs and are never described as ground truth, Touchline model predictions, or measured tracking accuracy. The source score is shown only as a detector score.

Touchline's `projectTouchlineObservation` gate and sensitivity diagnostic are original project code. The ray-to-ground camera model that TCAP uses for the fixed panorama is an existing open-source foundation, attributed above; Touchline does not claim FotMob's private method or global algorithmic novelty.

## Ultralytics YOLO video-analysis integration

- Package: Ultralytics YOLO `8.4.249`; default model: `yolo26n.pt`; supported comparison: `yolo11n.pt`.
- Package and default model license: AGPL-3.0 by default. The code downloads the weights into the local Ultralytics cache and does not check weights into this repository.
- Tracking: Ultralytics track mode with `bytetrack.yaml` by default; `botsort.yaml` may be selected for comparisons.
- Official model documentation: https://docs.ultralytics.com/models/yolo26/ and https://docs.ultralytics.com/modes/track/.
- Official licensing: https://www.ultralytics.com/license.
- Model output: generic COCO `person` and `sports ball` labels do not identify football roles, teams, shirt numbers, or names. The optional torso-colour clustering yields arbitrary Team A/Team B groups only.
- The existing Touchline code was MIT-licensed before this integration. Because Ultralytics states that a combined open-source project must use AGPL-3.0, the application license is changed to GNU AGPL-3.0 for this build. A closed or private commercial broadcaster deployment requires an Ultralytics Enterprise license; do not ship the model path until the required license is in place. The complete license text is in `LICENSE`.

## Existing application dependencies

- Touchline application code: GNU AGPL-3.0, see LICENSE.
- TensorFlow.js and COCO-SSD are fetched from jsDelivr only when a user requests local-clip detection. Their package code is Apache-2.0; model-training data rights have not been independently cleared for commercial use.
- DFL and SkillCorner replay sources and licenses are documented in README.md.
- Optional full-match evaluation dependencies from `scripts/requirements-evaluation.txt`: ijson 3.6.0 (BSD-3-Clause and ISC), lap 0.5.14 (BSD-2-Clause), NumPy 2.2.6 (BSD-3-Clause), and OpenCV-Python 4.12.0.88 (Apache-2.0). They are used for streaming GSR parsing, one-to-one point assignment, numeric summaries, and video metadata checks; they do not provide model weights or data.
- Optional Intel GPU inference dependency from `scripts/requirements-openvino.txt`: OpenVINO 2026.5.1 (Apache-2.0). This runtime is installed separately and is not bundled in the browser application.

Every model, package, camera calibration, and dataset has its own provenance. A data license does not grant rights to unrelated broadcast footage.
