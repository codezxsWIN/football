import test from 'node:test';
import assert from 'node:assert/strict';
import { certainty, commentary, createFeed, extendFeed, matchStats, momentum, timeline } from '../play-feed.js';

const frame = (possession, events = []) => ({ possession, events });
const frames = [
  frame(null),
  frame('team-a'),
  frame('team-a', [{ type: 'pass', team: 'team-a', frame: 2, long: false }]),
  frame('team-a', [{ type: 'pass', team: 'team-a', frame: 3, long: true }]),
  frame('team-b', [{ type: 'turnover', team: 'team-b', frame: 4 }]),
];
const tags = [{ id: 't1', type: 'goal', team: 'team-b', frame: 4 }, { id: 't2', type: 'shot', team: 'team-a', frame: 1 }];

test('play-by-play stats only include what has happened by the current frame', () => {
  const feed = extendFeed(createFeed(), frames.slice(0, 3));
  extendFeed(feed, frames);
  const early = matchStats(feed, tags, 2);
  assert.deepEqual(early.possession, [100, 0]);
  assert.deepEqual([early.passes, early.wins, early.shot, early.score], [[1, 0], [0, 0], [1, 0], [0, 0]]);
  const full = matchStats(feed, tags, 4);
  assert.deepEqual(full.possession, [75, 25]);
  assert.deepEqual([full.passes, full.wins, full.score], [[2, 0], [0, 1], [0, 1]]);
  assert.equal(matchStats(feed, tags, -1).possession, null);
  assert.deepEqual(momentum(feed, 4, 1), [0.4]);
});

test('commentary lists notable moments newest first and keeps the running score', () => {
  const feed = extendFeed(createFeed(), frames);
  assert.equal(certainty({ confidence: 0.35 }), 'candidate · 35%');
  assert.equal(certainty({ tagged: true }), 'tagged by you');
  const items = timeline(feed, tags, 4);
  assert.deepEqual(items.map((i) => i.type), ['goal', 'turnover', 'pass', 'shot']);
  assert.equal(commentary(items[0], ['Reds', 'Blues'], tags).text, 'GOAL! Blues score. Reds 0–1 Blues');
  assert.equal(timeline(feed, tags, 0).length, 0);
});
