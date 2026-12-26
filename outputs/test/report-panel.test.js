import test from 'node:test';
import assert from 'node:assert/strict';
import { calibrationPayload, confidenceLabel, distanceText, eventRows, metricRows, paceRows, parseRoster, playerDetail, playerLabel, teamBlockRows } from '../report-panel.js';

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

test('player detail shares speed bands, scales the heatmap and explains a missing trend', () => {
  const player = { overall: { distanceM: 1500, distanceSigmaM: 40, accelerations: 3, decelerations: 1, confidence: 0.5,
    speedBandsSeconds: { walking: 30, sprinting: 10 }, zoneDistanceM: { defensive: 500, middle: 1000, attacking: 0 } },
    blocks: [{ period: 2, startMinute: 15, stats: { distanceM: 700 } }], fatigue: { trendPercentPer15Min: null, note: 'Not enough data.' },
    heatmap: { seconds: [[0, 2], [4, 0]] } };
  const detail = playerDetail(player);
  assert.equal(detail.facts[0][1], '1.50 km ± 40 m');
  assert.equal(detail.bands.find((b) => b.label === 'Sprinting').share, 0.25);
  assert.deepEqual([detail.zones[1].text, detail.blocks[0].label, detail.fatigue], ['1000 m', 'H2 15′', 'Not enough data.']);
  assert.deepEqual(detail.heat, [[0, 0.5], [1, 0]]);
  assert.equal(playerDetail({}).heat, null);
  assert.deepEqual(teamBlockRows({ pace: { teamBlocks: { 'team-b': [{ period: 1, startMinute: 0, stats: { minutes: 3 } }, { period: 1, startMinute: 15, stats: { minutes: 0 } }] } } }).map((r) => r.label), ['H1 0′']);
});

test('player labels and roster lines use shirt numbers', () => {
  assert.equal(playerLabel({ id: 'P1', jerseyNumber: '10', name: 'Messi' }), '#10 Messi (P1)');
  assert.equal(playerLabel({ id: 'P2' }), 'P2');
  assert.deepEqual(parseRoster('A 10 Messi\nb,7: Kane Jr\nC 3 nope\nA 0 zero'), {
    roster: { 'team-a': { 10: 'Messi' }, 'team-b': { 7: 'Kane Jr' } }, bad: ['C 3 nope', 'A 0 zero'],
  });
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
