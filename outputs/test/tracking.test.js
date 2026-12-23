import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { advanceReplayTime, appendProjectedTrailSample, assertMatchData, assignDetections, compareFrameLuma, computeBroadcastFrameMetrics, computeVoronoiGrid, countPositionHeatmap, displayPitchY, fitPitchHomography, formatEtaSeconds, interpolateSamples, isPotentialCameraViewChange, mergeTrackIds, normalizeDflPosition, projectPoint, projectSphericalPitchPoint, projectTouchlineObservation, projectTouchlineRecord, sampleObservationAt, splitTrackAtFrame, summarizeMovement, summarizeTeamShape, validatePositionBenchmark } from '../tracking.js';

function loadBundledData(file, variable) {
  const context = { window: {} };
  vm.runInNewContext(readFileSync(new URL(file, import.meta.url), 'utf8'), context);
  return context.window[variable];
}

test('DFL centre-origin coordinates become top-left pitch metres', () => {
  assert.deepEqual(normalizeDflPosition(-52.5, -34), [0, 0]);
  assert.deepEqual(normalizeDflPosition(52.5, 34), [105, 68]);
  assert.deepEqual(normalizeDflPosition(35.66, 10.94), [88.16, 44.94]);
});

test('four-point homography maps corners and an interior point', () => {
  const image = [[211, 94], [940, 122], [995, 628], [80, 601]];
  const transform = fitPitchHomography(image);
  image.forEach((point, index) => {
    const projected = projectPoint(transform, ...point);
    const expected = [[0, 0], [105, 0], [105, 68], [0, 68]][index];
    assert.ok(Math.hypot(projected[0] - expected[0], projected[1] - expected[1]) < 1e-6);
  });
  const centre = projectPoint(transform, (image[0][0] + image[2][0]) / 2, (image[0][1] + image[2][1]) / 2);
  assert.ok(centre[0] > 40 && centre[0] < 65 && centre[1] > 25 && centre[1] < 43);
});

test('known planar points preserve pitch axis direction and 105 by 68 metre scale', () => {
  const transform = fitPitchHomography([[0, 0], [100, 0], [100, 80], [0, 80]]);
  const knownPoints = [
    [[0, 0], [0, 0]],
    [[50, 0], [52.5, 0]],
    [[0, 40], [0, 34]],
    [[50, 40], [52.5, 34]],
    [[100, 80], [105, 68]],
  ];
  for (const [imagePoint, expectedPitchPoint] of knownPoints) {
    const projected = projectPoint(transform, ...imagePoint);
    assert.ok(Math.hypot(projected[0] - expectedPitchPoint[0], projected[1] - expectedPitchPoint[1]) < 1e-8,
      `expected ${imagePoint} to map to ${expectedPitchPoint}, got ${projected}`);
  }
});

test('pitch positions render with the declared top-left or bottom-left origin', () => {
  assert.equal(displayPitchY(0, 68, 'top-left'), 0);
  assert.equal(displayPitchY(68, 68, 'top-left'), 68);
  assert.equal(displayPitchY(0, 68, 'bottom-left'), 68);
  assert.equal(displayPitchY(68, 68, 'bottom-left'), 0);
  assert.throws(() => displayPitchY(Number.NaN), /finite pitch y/);
});

test('full-sequence position benchmark must match the loaded source and its denominators', () => {
  const analysis = {
    source: { sha256: 'a'.repeat(64), sourceFrameCount: 100 },
    processing: { model: 'yolo26s.pt', weightsSha256: 'c'.repeat(64), tracker: 'bytetrack.yaml' },
    pitch: { origin: 'bottom-left' },
  };
  const report = {
    schema: 'touchline-fullmatch-position-benchmark-1.0',
    source: { videoSha256: 'a'.repeat(64), gsrSha256: 'b'.repeat(64), model: 'yolo26s.pt', weightsSha256: 'c'.repeat(64), tracker: 'bytetrack.yaml', pitchOrigin: 'bottom-left' },
    evaluation: { frames: 100, sourceFrames: 100, thresholdMetres: 5 },
    counts: { groundTruthPlayerAndGoalkeeperPositions: 200, validProjectedPersonPositions: 120, matchedPositionsWithinThreshold: 100 },
    precision: 100 / 120,
    recall: 0.5,
    matchedPositionErrorMetres: { count: 100, mean: 1.1, median: 1, p90: 2 },
  };
  assert.deepEqual(validatePositionBenchmark(report, analysis), {
    frames: 100, sourceFrames: 100, fullCoverage: true, thresholdMetres: 5,
    groundTruthPositions: 200, projectedPositions: 120, matchedPositions: 100,
    precision: 100 / 120, recall: 0.5, medianErrorMetres: 1, p90ErrorMetres: 2,
    gsrSha256: 'b'.repeat(64), model: 'yolo26s.pt', tracker: 'bytetrack.yaml',
  });
  assert.throws(() => validatePositionBenchmark({ ...report, source: { ...report.source, videoSha256: 'c'.repeat(64) } }, analysis), /does not match/);
  assert.throws(() => validatePositionBenchmark({ ...report, source: { ...report.source, tracker: 'botsort.yaml' } }, analysis), /model, tracker, pitch origin, or calibration/);
  assert.throws(() => validatePositionBenchmark({ ...report, precision: 0.9 }, analysis), /numerator and denominator/);
});

test('video movement trails contain only projected player points and split at gaps and camera changes', () => {
  const trails = new Map();
  const frame = (timeSeconds, cameraShotId, status = 'projected', x = 1) => ({
    timeSeconds, cameraShotId,
    observations: [
      { id: 'P0001', class: 'person', teamCluster: 'team-a', projection: { status, pitchPointMetres: status === 'projected' ? { x, y: 2 } : null, calibrationVersion: cameraShotId } },
      { id: 'B0001', class: 'ball', projection: { status: 'projected', pitchPointMetres: { x: 8, y: 8 } } },
    ],
  });
  appendProjectedTrailSample(trails, frame(0, 'shot-a'));
  appendProjectedTrailSample(trails, frame(0.2, 'shot-a', 'missing-calibration'));
  appendProjectedTrailSample(trails, frame(0.4, 'shot-a', 'projected', 2));
  appendProjectedTrailSample(trails, frame(4, 'shot-a', 'projected', 3));
  appendProjectedTrailSample(trails, frame(4.2, 'shot-b', 'projected', 4));
  const track = trails.get('P0001');
  assert.equal(trails.has('B0001'), false);
  assert.equal(track.segments.length, 3);
  assert.deepEqual(track.segments.map((segment) => segment.points.length), [2, 1, 1]);
  assert.equal(track.segments[0].cameraShot, 'shot-a');
  assert.equal(track.segments[2].cameraShot, 'shot-b');
});

test('degenerate calibration is rejected', () => {
  assert.throws(() => fitPitchHomography([[0, 0], [1, 1], [2, 2], [3, 3]]), /stable pitch projection/);
});

test('TCAP reports local geometric sensitivity and rejects out-of-pitch points without clamping', () => {
  const map = (u, v) => [2 * u, 3 * v];
  const inside = projectTouchlineObservation(map, 10, 10, [105, 68], 0.5);
  assert.equal(inside.status, 'projected');
  assert.deepEqual(inside.position, [20, 30]);
  assert.ok(Math.abs(inside.sensitivityMPerPixel - 3) < 1e-9);
  const outside = projectTouchlineObservation(map, 60, 10, [105, 68]);
  assert.equal(outside.status, 'outside-pitch');
  assert.deepEqual(outside.position, [120, 30]);
  assert.equal(projectTouchlineObservation(() => null, 10, 10).status, 'unprojectable');
  assert.equal(projectTouchlineObservation(map, NaN, 10).status, 'invalid-input');
});

test('TCAP observation records retain timestamp, image point, camera version and explicit rejection state', () => {
  const projected = projectTouchlineRecord({
    projector: (u, v) => [2 * u, 2 * v], imagePoint: [10, 12], pitch: [105, 68],
    sourceTimeSeconds: 1.2, frameIndex: 30, cameraModel: 'planar-homography',
    calibrationVersion: 'local-planar-2', entityId: 'P04', source: 'local COCO-SSD',
  });
  assert.equal(projected.status, 'projected');
  assert.deepEqual(projected.pitchPointMetres, { x: 20, y: 24 });
  assert.deepEqual(projected.imagePoint, { u: 10, v: 12 });
  assert.equal(projected.sourceTimeSeconds, 1.2);
  assert.equal(projected.frameIndex, 30);
  assert.equal(projected.calibrationVersion, 'local-planar-2');
  assert.equal(projected.quality.uncertainty, 'unavailable');

  const missing = projectTouchlineRecord({ imagePoint: [10, 12], frameIndex: 31, cameraModel: 'planar-homography', source: 'local COCO-SSD', calibrationStatus: 'missing' });
  assert.equal(missing.status, 'missing-calibration');
  assert.match(missing.rejectionReason, /No camera-to-pitch calibration/);
  const stale = projectTouchlineRecord({ imagePoint: [10, 12], sourceTimeSeconds: 1.24, cameraModel: 'planar-homography', source: 'local COCO-SSD', calibrationStatus: 'stale' });
  assert.equal(stale.status, 'stale-calibration');
  const outside = projectTouchlineRecord({ projector: (u, v) => [u + 200, v], imagePoint: [1, 2], sourceTimeSeconds: 1, cameraModel: 'test', source: 'test' });
  assert.equal(outside.status, 'outside-pitch');
  assert.equal(outside.pitchPointMetres, null);
  const invalid = projectTouchlineRecord({ projector: (u, v) => [u, v], imagePoint: [1, 2], cameraModel: 'test', source: 'test' });
  assert.equal(invalid.status, 'invalid-input', 'each observation needs a source time or frame index');
});

test('TCAP uses bounded one-sided edge differences and rejects invalid or singular Jacobians', () => {
  const bounds = { minU: 0, maxU: 20, minV: 0, maxV: 20 };
  const map = (u, v) => [2 * u, 3 * v];
  const edge = projectTouchlineObservation(map, 0, 10, [105, 68], 1, bounds);
  assert.equal(edge.status, 'projected');
  assert.deepEqual(edge.jacobian, [[2, 0], [0, 3]]);
  const oppositeEdge = projectTouchlineObservation(map, 20, 10, [105, 68], 1, bounds);
  assert.equal(oppositeEdge.status, 'projected');
  assert.deepEqual(oppositeEdge.jacobian, [[2, 0], [0, 3]]);
  assert.equal(projectTouchlineObservation(map, -0.1, 10, [105, 68], 1, bounds).status, 'invalid-input');

  const badNeighbour = projectTouchlineObservation((u, v) => (u > 10 ? null : [u, v]), 10, 10, [105, 68], 1, bounds);
  assert.equal(badNeighbour.status, 'unprojectable');
  assert.match(badNeighbour.rejectionReason, /finite-difference neighbour/);
  const singular = projectTouchlineObservation((u) => [u, 10], 10, 10, [105, 68], 1, bounds);
  assert.equal(singular.status, 'unprojectable');
  assert.match(singular.rejectionReason, /Jacobian is singular/);
});

test('global detection assignment avoids the greedy nearest-centre identity switch', () => {
  const detections = [
    { class: 'person', x: 1, y: 0 },
    { class: 'person', x: -1, y: 0 },
  ];
  const tracks = [
    { class: 'person', x: 0, y: 0 },
    { class: 'person', x: 2, y: 0 },
  ];
  const result = assignDetections(detections, tracks, 3);
  assert.deepEqual(result.matches.map(({ detectionIndex, trackIndex }) => [detectionIndex, trackIndex]).sort(), [[0, 1], [1, 0]]);
  assert.deepEqual(result.unmatchedDetections, []);
});

test('detection association uses recent motion for matching but preserves unmatched and class gates', () => {
  const predicted = assignDetections(
    [{ class: 'person', x: 10, y: 0 }],
    [{ class: 'person', x: 0, y: 0, vx: 10, vy: 0, lastSeenAt: 0 }],
    2,
    1,
  );
  assert.equal(predicted.matches.length, 1);
  assert.equal(predicted.matches[0].distance, 0);
  const gated = assignDetections(
    [{ class: 'sports ball', x: 0, y: 0 }],
    [{ class: 'person', x: 0, y: 0 }],
    90,
  );
  assert.equal(gated.matches.length, 0);
  assert.deepEqual(gated.unmatchedDetections, [0]);
  assert.deepEqual(gated.unmatchedTracks, [0]);
});

test('spherical panorama projection maps a real reference detection foot to pitch metres', () => {
  const sample = JSON.parse(readFileSync(new URL('../data/video-demo/reference-sample.json', import.meta.url), 'utf8'));
  assert.equal(sample.anonymousShortTermTracksIncluded, true);
  assert.equal(sample.playerIdentitiesIncluded, false);
  const detection = sample.frames['0'][0];
  const [x, y, width, height] = detection.box;
  const projected = projectSphericalPitchPoint(sample.projection.camera, x + width / 2, y + height);
  assert.ok(Math.abs(projected[0] - 23.31947) < 0.001);
  assert.ok(Math.abs(projected[1] - 30.08948) < 0.001);
  const tracked = sample.tracks['0'][0];
  assert.equal(tracked.id, 0);
  assert.equal(tracked.team, 'home');
  const trackedPitch = projectSphericalPitchPoint(sample.projection.camera, ...tracked.foot);
  assert.ok(Math.hypot(trackedPitch[0] - projected[0], trackedPitch[1] - projected[1]) < 0.001);
  assert.equal(projectSphericalPitchPoint(sample.projection.camera.slice(0, 9), x, y), null);
});

test('interpolation preserves uncertainty and refuses to bridge missing coordinates', () => {
  assert.deepEqual(interpolateSamples([[0, 2, 4, 1], [0.2, 4, 6, 3]], 0.1), [3, 5, 2]);
  assert.equal(interpolateSamples([[0, 2, 4, 1], [1, 4, 6, 3]], 0.5), null, 'default interpolation ceiling is 0.25 seconds');
  assert.equal(interpolateSamples([[0, 2, 4, 1], [1, null, null, null, false], [2, 4, 6, 3]], 1), null);
  assert.equal(interpolateSamples([[0, 2, 4, 1], [1, 4, 6, 3]], 0.5, 0.25), null);
});

test('replay interpolation reports source provenance without calling display values observations', () => {
  const dfl = [[0, 2, 4, 1], [1, 4, 6, 3]];
  assert.deepEqual(sampleObservationAt(dfl, 0), {
    values: [2, 4, 1], displayState: 'source-sample', sourceState: 'unspecified', sourceTimes: [0],
  });
  assert.deepEqual(sampleObservationAt(dfl, 0.5, 1), {
    values: [3, 5, 2], displayState: 'display-interpolated', sourceState: 'unspecified', sourceTimes: [0, 1],
  });

  const flagged = [[0, 2, 4, 1, true], [0.1, 4, 6, 3, false]];
  assert.equal(sampleObservationAt(flagged, 0).sourceState, 'observed');
  assert.equal(sampleObservationAt(flagged, 0.1).sourceState, 'extrapolated');
  assert.deepEqual(sampleObservationAt(flagged, 0.05), {
    values: [3, 5, 2, false], displayState: 'display-interpolated', sourceState: 'extrapolated', sourceTimes: [0, 0.1],
  });
});

test('replay provenance refuses interpolation across missing points or an excessive sample gap', () => {
  assert.equal(sampleObservationAt([[0, 1, 2], [1, 3, 4]], 0.5, 0.2), null);
  assert.equal(sampleObservationAt([[0, 1, 2], [0.5, null, null], [1, 3, 4]], 0.75), null);
});

test('full-match distance summaries use adjacent valid samples and never bridge gaps', () => {
  const summary = summarizeMovement([
    [0, 0, 0, 1], [0.2, 3, 4, 2], [0.4, null, null, null],
    [1, 10, 10, 6], [1.2, 12, 10, 7],
  ]);
  assert.deepEqual(summary, {
    distanceMetres: 2, peakSampleSpeedMetresPerSecond: 7,
    validPositions: 4, measuredSteps: 1, skippedIntervals: 1, excludedHighSpeedSteps: 1,
  });
  const speedOutlier = summarizeMovement([[0, 0, 0, 0], [0.2, 4, 0, 20], [0.4, 4.2, 0, 1]]);
  assert.ok(Math.abs(speedOutlier.distanceMetres - 0.2) < 1e-9);
  assert.equal(speedOutlier.peakSampleSpeedMetresPerSecond, 1);
  assert.equal(speedOutlier.excludedHighSpeedSteps, 1);
  assert.throws(() => summarizeMovement([], 0), TypeError);
});

test('team shape reports real point extents and a unique convex hull', () => {
  const shape = summarizeTeamShape([[0, 0], [20, 0], [20, 10], [0, 10], [10, 4], [20, 0], [NaN, 3]]);
  assert.equal(shape.visibleTracks, 6);
  assert.equal(shape.uniquePositions, 5);
  assert.equal(shape.lengthMetres, 20);
  assert.equal(shape.widthMetres, 10);
  assert.deepEqual(shape.hull, [[0, 0], [20, 0], [20, 10], [0, 10]]);
  assert.deepEqual(summarizeTeamShape([[2, 3], [2, 3]]).hull, [[2, 3]]);
  assert.equal(summarizeTeamShape([]), null);
});

test('heatmap counts 5 m source-position cells and excludes outside samples without clamping', () => {
  const heatmap = countPositionHeatmap([
    [0, 0, 0], [0.2, 5, 5], [0.4, 105, 68], [0.6, -0.1, 10], [0.8, null, null],
  ]);
  assert.equal(heatmap.columns, 21);
  assert.equal(heatmap.rows, 14);
  assert.equal(heatmap.validSamples, 4);
  assert.equal(heatmap.outOfPitchSamples, 1);
  assert.equal(heatmap.binnedSamples, 3);
  assert.deepEqual(heatmap.cells.map(({ column, row, count }) => [column, row, count]), [[0, 0, 1], [1, 1, 1], [20, 13, 1]]);
  assert.equal(heatmap.cells.at(-1).width, 3);
  assert.throws(() => countPositionHeatmap([], [0, 68], 5), TypeError);
});

test('nearest-player grid assigns actual pitch cells to the closest available team point', () => {
  const grid = computeVoronoiGrid([
    { trackId: 'H1', team: 'home', x: 2, y: 2 },
    { trackId: 'A1', team: 'away', x: 8, y: 2 },
    { trackId: 'A2', team: 'away', x: 11, y: 2 },
  ], [10, 4], 2);
  assert.equal(grid.cells.length, 10);
  assert.equal(grid.availablePlayers, 2);
  assert.equal(grid.excludedPositions, 1);
  assert.equal(grid.controlAreaSquareMetres.home + grid.controlAreaSquareMetres.away, 40);
  assert.equal(grid.cells.find((cell) => cell.column === 1 && cell.row === 0).playerId, 'H1');
  assert.equal(grid.cells.find((cell) => cell.column === 4 && cell.row === 1).team, 'away');
  assert.deepEqual(computeVoronoiGrid([], [10, 4], 2).cells, []);
});

test('replay speed advances recorded time at the selected rate and clamps to passage end', () => {
  assert.equal(advanceReplayTime(4, 0.2, 0.5, 26), 4.1);
  assert.equal(advanceReplayTime(4, 0.2, 2, 26), 4.4);
  assert.equal(advanceReplayTime(25.9, 0.2, 2, 26), 26);
  assert.throws(() => advanceReplayTime(1, 0.1, 0, 26), RangeError);
});

test('frame-change guard requires a large full-frame luminance change', () => {
  const unchanged = compareFrameLuma([10, 20, 30, 40], [10, 20, 30, 40]);
  assert.deepEqual(unchanged, { meanAbsoluteDifference: 0, changedFraction: 0 });
  assert.equal(isPotentialCameraViewChange(unchanged), false);
  const localMotion = compareFrameLuma([0, 0, 0, 0, 0, 0, 0, 0], [100, 0, 0, 0, 0, 0, 0, 0]);
  assert.equal(isPotentialCameraViewChange(localMotion), false, 'a small changed image region does not clear calibration');
  const sceneChange = compareFrameLuma(new Array(100).fill(0), new Array(100).fill(100));
  assert.equal(isPotentialCameraViewChange(sceneChange), true);
  assert.equal(compareFrameLuma([1, 2], [1]), null);
});

test('the bundled DFL passage contains 22 players, a ball and source-aligned goal location', () => {
  const data = loadBundledData('../match-data.js', 'MATCH_DATA');
  assert.deepEqual(assertMatchData(data), { players: 22, balls: 1, framesPerTrack: 651 });
  const coman = data.tracks.find((track) => track.name.includes('Coman'));
  const position = interpolateSamples(coman.data, 12);
  const goal = data.events.find((event) => event.type === 'ShotAtGoal');
  assert.equal(goal.player, 'Kingsley Coman');
  assert.ok(Math.hypot(position[0] - goal.x, position[1] - goal.y) < 4);
  assert.ok(position[2] < 10, 'DFL source speed must be converted from km/h to m/s');
  assert.equal(data.schemaVersion, 'touchline-tracking-1.0');
});

test('the broadcast sample keeps observed and extrapolated positions separate', () => {
  const data = loadBundledData('../skillcorner-data.js', 'SKILLCORNER_DATA');
  assert.deepEqual(assertMatchData(data), { players: 22, balls: 1, framesPerTrack: 261 });
  const samples = data.tracks.flatMap((track) => track.data);
  assert.ok(samples.some((sample) => sample[4] === true));
  assert.ok(samples.some((sample) => sample[4] === false));
  assert.equal(data.tracks.filter((track) => track.team === 'home').length, 11);
  assert.equal(data.tracks.filter((track) => track.team === 'away').length, 11);
  assert.ok(data.tracks.every((track) => !track.name.startsWith('Player ')));
  assert.equal(data.tracks[0].data[0][3], null, 'speed before the first measurable interval stays unknown');
});

test('broadcast frame metrics compute line height, back-line width, connectors, speed, and confidence', () => {
  const prev = {
    frameIndex: 0, timeSeconds: 0.0,
    observations: [
      { id: 'P1', class: 'person', teamCluster: 'team-b', imageGroundPoint: [100, 200], projection: { status: 'projected', pitchPointMetres: { x: 80, y: 20 }, sensitivityMetresPerPixel: 0.25 } },
      { id: 'P2', class: 'person', teamCluster: 'team-b', imageGroundPoint: [200, 200], projection: { status: 'projected', pitchPointMetres: { x: 80, y: 25 }, sensitivityMetresPerPixel: 0.25 } },
      { id: 'P3', class: 'person', teamCluster: 'team-b', imageGroundPoint: [300, 200], projection: { status: 'projected', pitchPointMetres: { x: 80, y: 28 }, sensitivityMetresPerPixel: 0.25 } },
      { id: 'P4', class: 'person', teamCluster: 'team-a', imageGroundPoint: [150, 260], projection: { status: 'projected', pitchPointMetres: { x: 40, y: 30 }, sensitivityMetresPerPixel: 0.25 } },
      { id: 'B1', class: 'ball', projection: { status: 'projected', pitchPointMetres: { x: 42, y: 30 } } },
    ],
  };
  const curr = {
    frameIndex: 1, timeSeconds: 0.2,
    observations: [
      { id: 'P1', class: 'person', teamCluster: 'team-b', imageGroundPoint: [100, 200], projection: { status: 'projected', pitchPointMetres: { x: 80, y: 20 }, sensitivityMetresPerPixel: 0.25 } },
      { id: 'P2', class: 'person', teamCluster: 'team-b', imageGroundPoint: [200, 200], projection: { status: 'projected', pitchPointMetres: { x: 80, y: 25 }, sensitivityMetresPerPixel: 0.25 } },
      { id: 'P3', class: 'person', teamCluster: 'team-b', imageGroundPoint: [300, 200], projection: { status: 'projected', pitchPointMetres: { x: 80, y: 28 }, sensitivityMetresPerPixel: 0.25 } },
      { id: 'P4', class: 'person', teamCluster: 'team-a', imageGroundPoint: [160, 260], projection: { status: 'projected', pitchPointMetres: { x: 41, y: 30 }, sensitivityMetresPerPixel: 0.25 } },
      { id: 'B1', class: 'ball', projection: { status: 'projected', pitchPointMetres: { x: 44, y: 30 } } },
    ],
  };
  const metrics = computeBroadcastFrameMetrics(curr, prev);
  assert.equal(metrics.teamB.lineHeightMetres, 25);
  assert.equal(metrics.teamB.backLineWidthMetres, 8);
  assert.equal(metrics.teamB.backLineConnectors.length, 2);
  assert.equal(metrics.teamB.backLineConnectors[0].distanceMetres, 5);
  assert.equal(metrics.teamB.backLineConnectors[1].distanceMetres, 3);
  assert.ok(Math.abs(metrics.playerKinematics.P4.speedKmh - 18) < 1e-6);
  assert.ok(Math.abs(metrics.ballSpeedKmh - 36) < 1e-6);
  assert.equal(metrics.confidence, 'medium');
});

test('track merge and split corrections update observations immutably and formatEtaSeconds formats cleanly', () => {
  const frames = [
    { frameIndex: 0, observations: [{ id: 'P1', class: 'person' }, { id: 'P2', class: 'person' }] },
    { frameIndex: 1, observations: [{ id: 'P2', class: 'person' }] },
    { frameIndex: 2, observations: [{ id: 'P1', class: 'person' }] },
  ];
  const merged = mergeTrackIds(frames, 'P2', 'P1');
  assert.equal(merged.updatedObservations, 2);
  assert.equal(frames[1].observations[0].id, 'P2', 'original frames must not mutate');
  assert.equal(merged.frames[1].observations[0].id, 'P1');

  const split = splitTrackAtFrame(merged.frames, 'P1', 2, 'P1_split');
  assert.equal(split.splitObservations, 1);
  assert.equal(split.frames[0].observations[0].id, 'P1');
  assert.equal(split.frames[2].observations[0].id, 'P1_split');

  assert.equal(formatEtaSeconds(45), '45s');
  assert.equal(formatEtaSeconds(125), '2m 5s');
  assert.equal(formatEtaSeconds(3720), '1h 2m');
  assert.equal(formatEtaSeconds(-1), 'n/a');
});

