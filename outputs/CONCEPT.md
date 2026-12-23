# Touchline: broadcaster movement-tracking concept

## The product idea

Give analysts and viewers a synchronized pitch view of player movement. Every point must answer four questions: which source produced it, what frame or timestamp it represents, whether it was observed or estimated, and how the app mapped it onto the pitch.

The app has three separate data paths:

1. **Provider tracking replay:** ingest a real tracking feed such as DFL or SkillCorner. Show the 22 players, ball when supplied, source identity, match clock, provider state flags, and time-coded events.
2. **Video-derived movement:** process a rights-cleared football video. Detect visible people, estimate their ground contact, associate detections between frames, calibrate the camera to the pitch, and show only positions supported by the image and calibration. Any anonymous detection ID stays anonymous. Off-screen players are not reconstructed.
3. **Live broadcast integration:** connect through a licensed provider or broadcaster adapter. Normalize timestamps, period, orientation, pitch dimensions, player identities, ball, and observed/inferred state into the app's common schema. The current prototype has no live provider configured, so its live label stays disconnected.

FotMob is a useful product reference for clear match-centre presentation. Touchline does not scrape FotMob, use private FotMob data, or claim to reproduce its tracking stack.

## How the tracking view is produced

For a provider feed, measured coordinates go directly through the source adapter and onto the correctly scaled pitch. The app does not need a video projection step for this source.

For a video view, the prototype uses these steps:

```mermaid
flowchart LR
    V[Rights-cleared video] --> D[Frame detections]
    D --> F[Player ground-contact point]
    F --> C[Camera-to-pitch calibration]
    C --> P[TCAP projection and validity gate]
    P --> A[Pitch positions with frame and source state]
    A --> U[Synchronized video and pitch view]
    R[Optional GSR annotations] --> U
    T[Authorized provider tracking] --> N[Common tracking schema]
    N --> U
```

The bundled video path is a fixed panoramic camera, so it uses the matching spherical calibration. Local user video uses a manually marked planar transform. This prototype does not yet automate pitch-line detection, handle moving broadcast camera cuts, recognize player names, estimate off-screen positions, or project ball height to a pitch position.

For local clips, a generic COCO-SSD detector supplies visible person and sports-ball boxes. The project-owned short-term associator uses motion-predicted global Hungarian matching with a bounding-box overlap term to preserve anonymous IDs. Predictions are used only to match IDs; the pitch shows current-frame person detections only. A track disappears from the pitch when the detector no longer sees it, expires after 1.25 seconds, and resets when the user seeks. Ball detections stay in the image because their height is unknown. The user must press **Camera moved / cut** and recalibrate after each camera change; automatic camera-motion detection and calibration accuracy measurement are not implemented.

## Original open-source contribution

**Touchline Camera-Aware Projection (TCAP)** is the project's own code under MIT. It combines a cited camera-geometry foundation with a Touchline implementation that:

- projects the player's box bottom-centre rather than the box centre;
- reports `unprojectable`, `outside-pitch`, and `projected` states without clamping invalid points to a boundary;
- calculates the local largest singular value of the image-to-pitch Jacobian, in metres per pixel, so the display can show how sensitive that location is to a one-pixel image change.

The one-pixel sensitivity is a geometric diagnostic, not an empirical confidence interval. The underlying spherical camera model is an existing open-source method. TCAP is original to this project; no claim is made that FotMob uses it or that it is globally novel.

## Real data in this prototype

- **DFL replay:** real positions for 22 players and the ball, with synchronized events. The open DFL release does not contain matching video, so this is a standalone tracking replay.
- **SkillCorner replay:** real broadcast-derived positions with the source's observed-versus-extrapolated flag. The public open-data repository does not include corresponding video.
- **SoccerTrack v2 video sample:** a real 20-frame panoramic excerpt, saved upstream person detections/anonymous short-term tracks, and matching GSR reference positions. Touchline projects the upstream track feet and shows GSR annotation rings for comparison. Frame stepping and a frame slider expose the 25 fps sample one frame at a time. The 10 output frames have a known source-frame mapping and a reproducible spatial position report. This is a short projection check, not end-to-end tracking or identity validation.

Data providers, frame mapping, coordinate transforms, checksums, and licenses are recorded in [README.md](README.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [algorithm/PROJECTION.md](algorithm/PROJECTION.md).

## What an actual live deployment needs

The live view becomes useful only after a broadcaster or tracking provider supplies an authorized feed with:

- stable player IDs and roster/substitution updates;
- pitch coordinates, axis/origin conventions, dimensions, and period orientation;
- frame/sample timestamps on a known clock, with the corresponding video or broadcast clock;
- ball positions and source flags for observed, extrapolated, missing, and uncertain values;
- a documented transport, authentication method, rate limit, and data-use permission.

An adapter can then normalize the feed into `touchline-tracking-1.0`, retain source state and timestamps, and stream updates to the pitch renderer. The interface must show source clock, last update, connection state, and measured latency; it must not fabricate a live animation while waiting for a provider.

## Build sequence

1. Keep the DFL and SkillCorner replays useful without credentials.
2. Use aligned SoccerTrack GSR frames to inspect projection results against real labels and improve TCAP using the same reproducible benchmark.
3. Build and validate automatic calibration and camera-cut handling on correctly licensed moving-camera footage before claiming broadcast-video tracking.
4. Add live provider adapters when an authorized feed and clock mapping are available.

The current app implements the first two steps in the scope described above. Steps three and four need a suitable moving-camera benchmark and a real provider feed, respectively.
