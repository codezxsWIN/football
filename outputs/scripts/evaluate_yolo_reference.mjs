import { readFileSync, writeFileSync } from 'node:fs';

const resultPath = process.argv[2] || 'data/video-demo/yolo26s-analysis/analysis.json';
const samplePath = 'data/video-demo/reference-sample.json';
const sample = JSON.parse(readFileSync(samplePath, 'utf8'));
const analysis = JSON.parse(readFileSync(resultPath, 'utf8'));
if (analysis.schema !== 'touchline-video-analysis-1.0'
    || analysis.source.sha256 !== sample.provenance.videoSha256
    || analysis.calibration.cameraModel !== 'fixed-spherical-panorama') {
  throw new Error('YOLO analysis must use the bundled SoccerTrack clip and its matching fixed spherical calibration.');
}

const thresholdM = 5;
const frames = [];
const errors = [];
const sensitivity = [];
let submitted = 0, projectedCount = 0, outside = 0, invalid = 0, references = 0, matched = 0, idSwitches = 0;
const identityCooccurrence = new Map();
let previousFrameMatches = new Map();

function hungarian(costs) {
  if (!costs.length || !costs[0]?.length) return [];
  const transposed = costs.length > costs[0].length;
  const matrix = transposed ? costs[0].map((_, column) => costs.map(row => row[column])) : costs;
  const n = matrix.length, m = matrix[0].length;
  const u = Array(n + 1).fill(0), v = Array(m + 1).fill(0), p = Array(m + 1).fill(0), way = Array(m + 1).fill(0);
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
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0 !== 0);
  }
  const pairs = [];
  for (let j = 1; j <= m; j += 1) {
    if (!p[j]) continue;
    const pair = [p[j] - 1, j - 1];
    pairs.push(transposed ? [pair[1], pair[0]] : pair);
  }
  return pairs;
}

function percentile(values, p) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const position = (sorted.length - 1) * p, lower = Math.floor(position), upper = Math.ceil(position);
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

for (let frameIndex = 0; frameIndex < analysis.frames.length; frameIndex += 1) {
  const frame = analysis.frames[frameIndex];
  const groundTruth = sample.groundTruthFrames[String(frameIndex)] || [];
  const observations = frame.observations.filter(item => item.class === 'person');
  submitted += observations.length;
  const predictions = [];
  for (let observationIndex = 0; observationIndex < observations.length; observationIndex += 1) {
    const observation = observations[observationIndex];
    const projection = observation.projection;
    if (projection.status === 'outside-pitch') { outside += 1; continue; }
    if (projection.status !== 'projected' || !projection.pitchPointMetres) { invalid += 1; continue; }
    projectedCount += 1;
    if (Number.isFinite(projection.sensitivityMetresPerPixel)) sensitivity.push(projection.sensitivityMetresPerPixel);
    predictions.push({
      id: observation.id ?? `untracked-${frameIndex}-${observationIndex}`,
      point: [projection.pitchPointMetres.x, projection.pitchPointMetres.y],
    });
  }
  const points = groundTruth.map(item => item.position);
  const distances = predictions.map(prediction => points.map(point => Math.hypot(prediction.point[0] - point[0], prediction.point[1] - point[1])));
  // Give every prediction its own unmatched option. A valid match costs at
  // most thresholdM; an unmatched prediction costs thresholdM + 1. This
  // maximizes the count of threshold-valid matches before minimizing error.
  const assignmentCosts = distances.map(row => [
    ...row.map(distance => distance <= thresholdM ? distance : 1e6),
    ...predictions.map(() => thresholdM + 1),
  ]);
  const matchedPairs = hungarian(assignmentCosts)
    .filter(([predictionIndex, referenceIndex]) => referenceIndex < points.length && distances[predictionIndex][referenceIndex] <= thresholdM);
  const matchedErrors = matchedPairs.map(([predictionIndex, referenceIndex]) => distances[predictionIndex][referenceIndex]);
  const currentFrameMatches = new Map();
  for (const [predictionIndex, referenceIndex] of matchedPairs) {
    const predictedId = String(predictions[predictionIndex].id);
    const groundTruthId = String(groundTruth[referenceIndex].id);
    currentFrameMatches.set(groundTruthId, predictedId);
    if (!identityCooccurrence.has(groundTruthId)) identityCooccurrence.set(groundTruthId, new Map());
    const counts = identityCooccurrence.get(groundTruthId);
    counts.set(predictedId, (counts.get(predictedId) || 0) + 1);
  }
  const frameIdSwitches = [...currentFrameMatches].filter(([groundTruthId, predictedId]) =>
    previousFrameMatches.has(groundTruthId) && previousFrameMatches.get(groundTruthId) !== predictedId).length;
  idSwitches += frameIdSwitches;
  // A miss breaks the consecutive-frame continuity check for that identity.
  previousFrameMatches = currentFrameMatches;
  errors.push(...matchedErrors); matched += matchedErrors.length; references += points.length;
  frames.push({ frameIndex, timeSeconds: frame.timeSeconds, personDetections: observations.length, projectedPersons: predictions.length, referencePlayers: points.length, matchesWithinThreshold: matchedErrors.length, consecutiveFrameIdSwitches: frameIdSwitches, medianErrorMetres: percentile(matchedErrors, 0.5) });
}

const groundTruthIds = [...identityCooccurrence.keys()];
const predictedIds = [...new Set([...identityCooccurrence.values()].flatMap(counts => [...counts.keys()]))];
const globalIdentityAssignment = hungarian(groundTruthIds.map(groundTruthId => predictedIds.map(predictedId => -(identityCooccurrence.get(groundTruthId)?.get(predictedId) || 0))));
const identityTruePositives = globalIdentityAssignment.reduce((sum, [groundTruthIndex, predictedIndex]) => sum + (identityCooccurrence.get(groundTruthIds[groundTruthIndex])?.get(predictedIds[predictedIndex]) || 0), 0);
const identityFalsePositives = projectedCount - identityTruePositives;
const identityFalseNegatives = references - identityTruePositives;
const identityF1Denominator = 2 * identityTruePositives + identityFalsePositives + identityFalseNegatives;
const idf1 = identityF1Denominator ? (2 * identityTruePositives) / identityF1Denominator : null;
const falsePositives = projectedCount - matched;
const falseNegatives = references - matched;
const mota = references ? 1 - (falsePositives + falseNegatives + idSwitches) / references : null;

const report = {
  schema: 'touchline-yolo-position-benchmark-2.0',
  scope: 'Ultralytics detections tracked with ByteTrack, projected by Touchline TCAP, and compared with GSR player points and identities on the 20-frame fixed-panorama sample. Identity scores are short-sample, point-matched estimates, not a full-sequence TrackEval or SoccerTrack GS-HOTA result.',
  source: { videoSha256: analysis.source.sha256, weightsSha256: analysis.processing.weightsSha256, model: analysis.processing.model, ultralyticsVersion: analysis.processing.ultralyticsVersion, tracker: analysis.processing.tracker, inferenceImageSize: analysis.processing.inferenceImageSize ?? null, confidenceThreshold: analysis.processing.confidenceThreshold ?? null, device: analysis.processing.device ?? null, cameraModel: analysis.calibration.cameraModel },
  frameRateHz: analysis.source.fps,
  sampledFrames: frames.length,
  matching: { method: 'Independent per-frame Hungarian assignment by Euclidean pitch distance; pairs beyond the threshold remain unmatched. IDF1 then uses one global Hungarian assignment over matched ground-truth/predicted identity co-occurrences.', thresholdMetres: thresholdM },
  counts: { annotatedPlayerPositions: references, personDetectionsSubmitted: submitted, validInPitchProjections: projectedCount, matchedWithinThreshold: matched, rejectedOutsidePitch: outside, rejectedOther: invalid },
  precision: projectedCount ? matched / projectedCount : null,
  recall: references ? matched / references : null,
  rateDefinitions: { precision: 'Unique projected detections matched within the distance threshold divided by all valid in-pitch projections.', recall: 'Unique projected detections matched within the distance threshold divided by all GSR positions on the evaluated frames.' },
  matchedPositionErrorMetres: { count: errors.length, median: percentile(errors, 0.5), mean: errors.length ? errors.reduce((sum, value) => sum + value, 0) / errors.length : null, p90: percentile(errors, 0.9) },
  pointIdentityMetrics: {
    idf1,
    idTruePositives: identityTruePositives,
    idFalsePositives: identityFalsePositives,
    idFalseNegatives: identityFalseNegatives,
    mota,
    falsePositives,
    falseNegatives,
    consecutiveFrameIdSwitches: idSwitches,
    definitions: {
      idf1: '2 × IDTP / (2 × IDTP + IDFP + IDFN), with identity matches maximized globally from the 5 m framewise point matches.',
      mota: '1 − (point false positives + point false negatives + consecutive-frame identity switches) / annotated player observations.',
      idSwitches: 'A ground-truth player matched in adjacent evaluated frames to different predicted track IDs. A missed frame breaks continuity.',
    },
    limitation: 'These are point-based estimates for this 20-frame excerpt and 5 m threshold. They are not official TrackEval, HOTA, or SoccerTrack GS-HOTA metrics.',
  },
  localSensitivityMetresPerPixel: { count: sensitivity.length, median: percentile(sensitivity, 0.5), p90: percentile(sensitivity, 0.9), interpretation: 'Jacobian geometric sensitivity; not an error interval or confidence.' },
  identityTrackingMetrics: 'Short-sample point-based IDF1/MOTA estimate calculated from GSR player IDs and ByteTrack track IDs. Full-match and official TrackEval/GS-HOTA evaluation remain pending.',
  detectorBoxMetrics: 'Not evaluated: the bundled labels are ground-position points, not box annotations.',
  teamClassificationMetrics: 'Not evaluated: the sample is too short and the color-cluster output remains unknown where shirt-color separation is insufficient.',
  limitations: ['20 frames (0.8 s), one fixed panoramic camera.', 'The identity scores use GSR player IDs, ByteTrack IDs, and a 5 m point-match threshold; they do not measure detector boxes or establish named/roster identities.', 'No moving-camera, full-match, ball-ground-position, or broadcast-production performance is measured.'],
  perFrame: frames,
};
const outputPath = resultPath.replace(/analysis\.json$/i, 'benchmark.json');
writeFileSync(outputPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');
console.log(`YOLO ${report.source.model} · ${matched}/${projectedCount} valid projections matched within ${thresholdM} m · ${references} annotated positions · ${submitted} person detections.`);
console.log(`Point precision ${report.precision === null ? 'n/a' : (report.precision * 100).toFixed(1) + '%'} · recall ${report.recall === null ? 'n/a' : (report.recall * 100).toFixed(1) + '%'} · matched error median ${report.matchedPositionErrorMetres.median?.toFixed(2) ?? 'n/a'} m, p90 ${report.matchedPositionErrorMetres.p90?.toFixed(2) ?? 'n/a'} m.`);
console.log(`Point IDF1 ${(idf1 * 100).toFixed(1)}% · point MOTA ${(mota * 100).toFixed(1)}% · ${idSwitches} consecutive-frame ID switches (20-frame sample only).`);
