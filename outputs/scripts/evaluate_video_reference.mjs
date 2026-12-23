import { readFileSync, writeFileSync } from 'node:fs';
import { projectSphericalPitchPoint, projectTouchlineRecord } from '../tracking.js';

const samplePath = new URL('../data/video-demo/reference-sample.json', import.meta.url);
const reportPath = new URL('../data/video-demo/position-benchmark.json', import.meta.url);
const sample = JSON.parse(readFileSync(samplePath, 'utf8'));
const thresholdM = 5;
const pitch = sample.pitch;

function hungarian(costs) {
  if (!costs.length || !costs[0]?.length) return [];
  const transposed = costs.length > costs[0].length;
  const matrix = transposed
    ? costs[0].map((_, column) => costs.map((row) => row[column]))
    : costs;
  const n = matrix.length, m = matrix[0].length;
  const u = Array(n + 1).fill(0), v = Array(m + 1).fill(0);
  const p = Array(m + 1).fill(0), way = Array(m + 1).fill(0);
  for (let i = 1; i <= n; i += 1) {
    p[0] = i;
    let j0 = 0;
    const minv = Array(m + 1).fill(Infinity), used = Array(m + 1).fill(false);
    do {
      used[j0] = true;
      const i0 = p[j0];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= m; j += 1) {
        if (used[j]) continue;
        const current = matrix[i0 - 1][j - 1] - u[i0] - v[j];
        if (current < minv[j]) { minv[j] = current; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= m; j += 1) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }
  const pairs = [];
  for (let j = 1; j <= m; j += 1) {
    if (!p[j]) continue;
    const pair = [p[j] - 1, j - 1];
    pairs.push(transposed ? [pair[1], pair[0]] : pair);
  }
  return pairs;
}

function percentile(sorted, p) {
  if (!sorted.length) return null;
  const position = (sorted.length - 1) * p;
  const lower = Math.floor(position), upper = Math.ceil(position);
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

const outputFrames = Object.keys(sample.tracks).map(Number).sort((a, b) => a - b);
const frameReports = [];
const errors = [];
let submittedTrackCount = 0, predictionCount = 0, referenceCount = 0, matchedCount = 0, rejectedOutOfPitch = 0, rejectedUnprojectable = 0;
const sensitivityValues = [];

for (const frame of outputFrames) {
  const gt = sample.groundTruthFrames[String(frame)] || [];
  const tracks = sample.tracks[String(frame)] || [];
  submittedTrackCount += tracks.length;
  const projections = [];
  for (const track of tracks) {
    const halfFrame = sample.frameAlignment.clipFrameZero + frame;
    const observation = projectTouchlineRecord({
      projector: (u, v) => projectSphericalPitchPoint(sample.projection.camera, u, v),
      imagePoint: track.foot,
      pitch,
      imageBounds: { minU: 0, maxU: sample.projection.imageWh[0] - 1, minV: 0, maxV: sample.projection.imageWh[1] - 1 },
      sourceTimeSeconds: frame / sample.frameRate,
      frameIndex: halfFrame,
      cameraModel: 'fixed-spherical-panorama',
      calibrationVersion: 'FutTraffic-729c384-118575-frame6000',
      entityId: `T${track.id}`,
      source: sample.trackingSourceUrl,
    });
    if (observation.status === 'outside-pitch') {
      rejectedOutOfPitch += 1;
      continue;
    }
    if (observation.status !== 'projected') {
      rejectedUnprojectable += 1;
      continue;
    }
    if (Number.isFinite(observation.quality.localSensitivityMetresPerPixel)) sensitivityValues.push(observation.quality.localSensitivityMetresPerPixel);
    projections.push({ id: track.id, team: track.team, point: [observation.pitchPointMetres.x, observation.pitchPointMetres.y] });
  }
  const reference = gt.map((entity) => entity.position);
  const distances = projections.map((prediction) => reference.map((point) => Math.hypot(prediction.point[0] - point[0], prediction.point[1] - point[1])));
  const pairs = hungarian(distances);
  const frameErrors = pairs.map(([predictionIndex, referenceIndex]) => distances[predictionIndex][referenceIndex])
    .filter((error) => error <= thresholdM);
  errors.push(...frameErrors);
  predictionCount += projections.length;
  referenceCount += reference.length;
  matchedCount += frameErrors.length;
  frameReports.push({
    clipFrame: frame,
    halfVideoFrame: sample.frameAlignment.clipFrameZero + frame,
    upstreamTrackOutputs: tracks.length,
    projectedTracks: projections.length,
    annotatedPlayers: reference.length,
    matchedWithinThreshold: frameErrors.length,
    medianErrorM: frameErrors.length ? percentile([...frameErrors].sort((a, b) => a - b), 0.5) : null,
  });
}

const sortedErrors = [...errors].sort((a, b) => a - b);
const sortedSensitivity = sensitivityValues.sort((a, b) => a - b);
const report = {
  schema: 'touchline-projection-benchmark-1.0',
  scope: 'TCAP projection of frozen upstream anonymous track footpoints on a short annotated panoramic excerpt. This is not end-to-end Touchline detection or identity-tracking accuracy.',
  clip: sample.clip,
  sampleRateHz: sample.frameRate / sample.detectionStride,
  sampledFrames: outputFrames,
  frameAlignment: sample.frameAlignment,
  projection: 'Touchline Camera-Aware Projection (TCAP): projectTouchlineRecord binds each bounded image-to-pitch result to its time, source frame, input pixel, fixed spherical camera version, anonymous track, source URL, Jacobian, sensitivity, and explicit status.',
  matching: {
    method: 'Independent per-frame Hungarian assignment by Euclidean pitch distance; pairs beyond the threshold remain unmatched.',
    thresholdM,
    identityTrackingEvaluated: false,
    identityTrackingReason: 'Upstream anonymous track IDs do not map to SoccerTrack GSR player IDs in this sample.',
  },
  counts: {
    annotatedPlayerPositions: referenceCount,
    upstreamTrackPositionsSubmitted: submittedTrackCount,
    inPitchProjectedTrackPositions: predictionCount,
    matchedWithinThreshold: matchedCount,
    projectionRejectedOutsidePitch: rejectedOutOfPitch,
    projectionRejectedUnprojectable: rejectedUnprojectable,
  },
  precision: predictionCount ? matchedCount / predictionCount : null,
  recall: referenceCount ? matchedCount / referenceCount : null,
  rateDefinitions: {
    precision: 'Matched in-pitch projected positions divided by all in-pitch projected positions; positions rejected outside the pitch are reported separately.',
    recall: 'Matched in-pitch projected positions divided by annotated players on frames where upstream track outputs were saved.',
  },
  matchedPositionErrorM: {
    count: errors.length,
    mean: errors.length ? errors.reduce((sum, value) => sum + value, 0) / errors.length : null,
    median: percentile(sortedErrors, 0.5),
    p90: percentile(sortedErrors, 0.9),
  },
  localOnePixelSensitivityMPerPixel: {
    count: sensitivityValues.length,
    median: percentile(sortedSensitivity, 0.5),
    p90: percentile(sortedSensitivity, 0.9),
    interpretation: 'Largest singular value of the local pixel-to-pitch Jacobian. This is a geometric sensitivity measure, not a calibrated probability or measured error bound.',
  },
  perFrame: frameReports,
  limitation: 'The clip covers 20 frames and projections are saved every second frame. The frozen detector and track outputs are from FutTraffic, not Touchline. No identity, temporal continuity, ball tracking, moving-camera, or broadcast-camera performance is measured.',
};

writeFileSync(reportPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');
sample.positionBenchmark = report;
writeFileSync(samplePath, `${JSON.stringify(sample)}\n`, 'utf8');
console.log(`Matched ${matchedCount}/${predictionCount} projected track points to ${referenceCount} annotated positions (≤${thresholdM} m).`);
console.log(`Position error: median ${report.matchedPositionErrorM.median.toFixed(2)} m, mean ${report.matchedPositionErrorM.mean.toFixed(2)} m, p90 ${report.matchedPositionErrorM.p90.toFixed(2)} m.`);
