import { readFileSync, writeFileSync } from 'node:fs';

const byteTrackPath = process.argv[2] || 'data/video-demo/yolo26s-analysis/benchmark.json';
const boTSORTPath = process.argv[3] || 'data/video-demo/botsort-analysis/benchmark.json';
const outputPath = process.argv[4] || 'data/video-demo/tracker-comparison.json';
const reports = [
  { label: 'ByteTrack', path: byteTrackPath },
  { label: 'BoT-SORT', path: boTSORTPath },
].map(({ label, path }) => ({ label, report: JSON.parse(readFileSync(path, 'utf8')) }));

const [byteTrack, boTSORT] = reports.map(({ report }) => report);
const fixedFields = ['videoSha256', 'weightsSha256', 'model', 'ultralyticsVersion', 'inferenceImageSize', 'confidenceThreshold', 'cameraModel'];
for (const key of fixedFields) {
  if (byteTrack.source[key] !== boTSORT.source[key]) {
    throw new Error(`Tracker comparison must hold ${key} constant (${byteTrack.source[key]} != ${boTSORT.source[key]}).`);
  }
}
if (byteTrack.source.tracker === boTSORT.source.tracker) throw new Error('The two reports must use distinct tracker configurations.');
if (byteTrack.sampledFrames !== boTSORT.sampledFrames) throw new Error('Tracker reports must cover the same frames.');

const pickMetrics = ({ label, report }) => ({
  label,
  tracker: report.source.tracker,
  frames: report.sampledFrames,
  counts: report.counts,
  positionPrecision: report.precision,
  positionRecall: report.recall,
  matchedPositionErrorMetres: report.matchedPositionErrorMetres,
  pointIdentityMetrics: report.pointIdentityMetrics,
});
const summary = {
  schema: 'touchline-tracker-comparison-1.0',
  source: {
    video: '118575.f0-19.mp4',
    videoSha256: byteTrack.source.videoSha256,
    evaluatedFrames: byteTrack.sampledFrames,
    durationSeconds: byteTrack.sampledFrames / byteTrack.frameRateHz,
    frameRateHz: byteTrack.frameRateHz,
    cameraModel: byteTrack.source.cameraModel,
  },
  sharedConfiguration: {
    model: byteTrack.source.model,
    weightsSha256: byteTrack.source.weightsSha256,
    ultralyticsVersion: byteTrack.source.ultralyticsVersion,
    inferenceImageSize: byteTrack.source.inferenceImageSize,
    confidenceThreshold: byteTrack.source.confidenceThreshold,
    matchingThresholdMetres: byteTrack.matching.thresholdMetres,
  },
  runs: reports.map(pickMetrics),
  interpretation: 'This 20-frame, fixed-camera excerpt shows a small short-sample difference only. It cannot select a tracker for full-match or moving-camera use. The identity scores are custom point-matched estimates, not official TrackEval HOTA/IDF1/MOTA or SoccerTrack GS-HOTA.',
  status: 'No tracker alternative selected; full-match evaluation remains required.',
};

writeFileSync(outputPath, `${JSON.stringify(summary, null, 2)}\n`, 'utf8');
console.log(`Wrote ${outputPath}: ${summary.runs.map(run => `${run.label} ${run.positionRecall === null ? 'n/a' : (run.positionRecall * 100).toFixed(1) + '% recall'}`).join(' · ')} on ${summary.source.evaluatedFrames} frames.`);
