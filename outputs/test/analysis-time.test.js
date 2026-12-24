import assert from 'node:assert/strict';
import test from 'node:test';
import { analysisFrameForTime, videoTimeForAnalysisFrame } from '../analysis-time.js';

const base = { fps: 25, startFrame: 10500, frameCountProcessed: 250 };

test('video time inside the analysed range maps with the start offset', () => {
  assert.equal(analysisFrameForTime({ ...base, currentTime: 420 }), 0);        // 7:00 = frame 10500
  assert.equal(analysisFrameForTime({ ...base, currentTime: 425 }), 125);      // 5 s later
  assert.equal(analysisFrameForTime({ ...base, currentTime: 429.96 }), 249);   // last analysed frame
});

test('before the analysed range there is no frame (old code mapped 00:05 to frame 125)', () => {
  assert.equal(analysisFrameForTime({ ...base, currentTime: 5 }), -1);
  assert.equal(analysisFrameForTime({ ...base, currentTime: 0 }), -1);
  assert.equal(analysisFrameForTime({ ...base, currentTime: 419.9 }), -1);
});

test('after the analysed range there is no frame (old code stuck on the last frame)', () => {
  assert.equal(analysisFrameForTime({ ...base, currentTime: 430 }), -1);
  assert.equal(analysisFrameForTime({ ...base, currentTime: 700 }), -1);
});

test('analysis starting at frame 0 behaves like before', () => {
  const zero = { fps: 25, startFrame: 0, frameCountProcessed: 100 };
  assert.equal(analysisFrameForTime({ ...zero, currentTime: 0 }), 0);
  assert.equal(analysisFrameForTime({ ...zero, currentTime: 3.96 }), 99);
  assert.equal(analysisFrameForTime({ ...zero, currentTime: 4 }), -1);
});

test('invalid inputs never produce a frame', () => {
  assert.equal(analysisFrameForTime({ ...base, currentTime: NaN }), -1);
  assert.equal(analysisFrameForTime({ ...base, fps: 0, currentTime: 420 }), -1);
  assert.equal(analysisFrameForTime({ ...base, frameCountProcessed: 0, currentTime: 420 }), -1);
});

test('seeking to an analysis frame goes to the right video time and clamps to the range', () => {
  assert.equal(videoTimeForAnalysisFrame({ ...base, frameIndex: 0 }), 420);
  assert.equal(videoTimeForAnalysisFrame({ ...base, frameIndex: 125 }), 425);
  assert.equal(videoTimeForAnalysisFrame({ ...base, frameIndex: 9999 }), (10500 + 249) / 25);
  assert.equal(videoTimeForAnalysisFrame({ ...base, frameIndex: -4 }), 420);
});
