import test from 'node:test';
import assert from 'node:assert/strict';
import { calibrationPayload, confidenceLabel, distanceText, eventRows, metricRows, paceRows } from '../report-panel.js';

test('calibration needs four distinct landmarks and keeps the last click for each', () => {
  const point = (landmark, x = 1) => ({ landmark, x, y: 2.6 });
  assert.equal(calibrationPayload([point('a'), point('b'), point('c'), point('c')], 'fixed'), null);
  assert.deepEqual(calibrationPayload([point('a'), point('b'), point('c'), point('a', 9), point('d')], 'moving'), {
    imagePoints: [[9, 3], [1, 3], [1, 3], [1, 3]], landmarks: ['a', 'b', 'c', 'd'], camera: 'moving',
  });
});

test('pace rows drop barely seen tracks and rank by distance', () => {
  const player = (id, distanceM, minutes) => ({ id, team: 'team-a', role: 'player', overall: { distanceM, minutes } });
  const rows = paceRows({ pace: { players: [player('x', 50, 1), player('y', 90, 1), player('z', 500, 0.02)] } });
  assert.deepEqual(rows.map((r) => r.id), ['y', 'x']);
  assert.deepEqual([distanceText(57.4), distanceText(9870)], ['57 m', '9.87 km']);
});

test('tactics rows show missing values as a dash with their confidence', () => {
  const report = { tactics: { available: true, possession: { value: { 'team-a': 61.4, 'team-b': 38.6 }, confidence: 0.5 },
    passes: [{ team: 'team-a' }], turnovers: [{ team: 'team-b' }], ppda: { 'team-a': { value: null, confidence: 0 } },
    formation: { 'team-a': { value: '4-4-2', confidence: 0.3 } }, pitchControl: { value: { 'team-a': 0.45, 'team-b': 0.55 }, confidence: 0.4 } } };
  const rows = Object.fromEntries(metricRows(report).map(([label, a, b]) => [label, [a.text, b.text]]));
  assert.deepEqual(rows.Possession, ['61%', '39%']);
  assert.deepEqual(rows.Passes, ['1', '0']);
  assert.deepEqual(rows['Turnovers won'], ['0', '1']);
  assert.deepEqual(rows.PPDA, ['–', '–']);
  assert.deepEqual(rows.Formation, ['4-4-2', '–']);
  assert.deepEqual(rows['Space control'], ['45%', '55%']);
  assert.deepEqual(metricRows({ tactics: { available: false } }), []);
});

test('events are listed in time order with a readable name and confidence level', () => {
  const rows = eventRows({ events: [{ type: 'possible_offside', t_video: 9, confidence: 0.45 }, { type: 'whistle', t_video: 2, confidence: 0.8 }] });
  assert.deepEqual(rows.map((r) => [r.name, r.level]), [['Whistle', 'high'], ['Possible offside', 'medium']]);
  assert.equal(confidenceLabel(0.39), 'low');
});
