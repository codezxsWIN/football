// Pure time <-> analysis-frame mapping. An analysis can start part-way through a video
// (source.startFrame), so video time must be shifted by that offset and must NOT be clamped
// to the last analysed frame: outside the analysed range there is nothing to draw.
export function analysisFrameForTime({ currentTime, fps, startFrame = 0, frameCountProcessed }) {
  if (!Number.isFinite(currentTime) || !Number.isFinite(fps) || fps <= 0 || !Number.isInteger(frameCountProcessed) || frameCountProcessed <= 0) return -1;
  const index = Math.round(currentTime * fps) - (startFrame || 0);
  return index >= 0 && index < frameCountProcessed ? index : -1;
}

export function videoTimeForAnalysisFrame({ frameIndex, fps, startFrame = 0, frameCountProcessed }) {
  if (!Number.isFinite(fps) || fps <= 0 || !Number.isFinite(frameIndex)) return 0;
  const last = Math.max(0, (frameCountProcessed || 1) - 1);
  const clamped = Math.min(last, Math.max(0, Math.round(frameIndex)));
  return ((startFrame || 0) + clamped) / fps;
}
