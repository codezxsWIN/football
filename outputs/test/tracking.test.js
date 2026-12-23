import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { assertMatchData, assignDetections, fitPitchHomography, interpolateSamples, normalizeDflPosition, projectPoint, projectSphericalPitchPoint, projectTouchlineObservation, sampleObservationAt } from '../tracking.js';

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
  assert.deepEqual(interpolateSamples([[0, 2, 4, 1], [1, 4, 6, 3]], 0.5), [3, 5, 2]);
  assert.equal(interpolateSamples([[0, 2, 4, 1], [1, null, null, null, false], [2, 4, 6, 3]], 1), null);
  assert.equal(interpolateSamples([[0, 2, 4, 1], [1, 4, 6, 3]], 0.5, 0.25), null);
});

test('replay interpolation reports source provenance without calling display values observations', () => {
  const dfl = [[0, 2, 4, 1], [1, 4, 6, 3]];
  assert.deepEqual(sampleObservationAt(dfl, 0), {
    values: [2, 4, 1], displayState: 'source-sample', sourceState: 'unspecified', sourceTimes: [0],
  });
  assert.deepEqual(sampleObservationAt(dfl, 0.5), {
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
