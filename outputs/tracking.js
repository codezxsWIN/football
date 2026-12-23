export const FIELD_LENGTH = 105;
export const FIELD_WIDTH = 68;

export function solveLinearSystem(matrix, values) {
  const size = values.length;
  const augmented = matrix.map((row, index) => [...row, values[index]]);
  for (let column = 0; column < size; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    if (Math.abs(augmented[pivot][column]) < 1e-10) throw new Error('Calibration points do not define a stable pitch projection.');
    [augmented[pivot], augmented[column]] = [augmented[column], augmented[pivot]];
    const divisor = augmented[column][column];
    for (let index = column; index <= size; index += 1) augmented[column][index] /= divisor;
    for (let row = 0; row < size; row += 1) {
      if (row === column) continue;
      const factor = augmented[row][column];
      for (let index = column; index <= size; index += 1) augmented[row][index] -= factor * augmented[column][index];
    }
  }
  return augmented.map((row) => row[size]);
}

export function fitPitchHomography(imagePoints, fieldPoints = [[0, 0], [FIELD_LENGTH, 0], [FIELD_LENGTH, FIELD_WIDTH], [0, FIELD_WIDTH]]) {
  if (imagePoints.length !== 4 || imagePoints.some((point) => point.length !== 2 || !point.every(Number.isFinite))) {
    throw new Error('Select four valid pitch corners in the video.');
  }
  const matrix = [];
  const values = [];
  for (let index = 0; index < 4; index += 1) {
    const [imageX, imageY] = imagePoints[index];
    const [fieldX, fieldY] = fieldPoints[index];
    matrix.push([imageX, imageY, 1, 0, 0, 0, -fieldX * imageX, -fieldX * imageY]);
    values.push(fieldX);
    matrix.push([0, 0, 0, imageX, imageY, 1, -fieldY * imageX, -fieldY * imageY]);
    values.push(fieldY);
  }
  return [...solveLinearSystem(matrix, values), 1];
}

export function projectPoint(homography, x, y) {
  const denominator = homography[6] * x + homography[7] * y + 1;
  if (Math.abs(denominator) < 1e-9) return null;
  const fieldX = (homography[0] * x + homography[1] * y + homography[2]) / denominator;
  const fieldY = (homography[3] * x + homography[4] * y + homography[5]) / denominator;
  if (!Number.isFinite(fieldX) || !Number.isFinite(fieldY)) return null;
  return [fieldX, fieldY];
}

/*
 * The spherical ray/ground intersection follows the calibrated camera model
 * used by FutTraffic's SphericalCamera. This JavaScript implementation is
 * Touchline code; source and license attribution are in THIRD_PARTY_NOTICES.md.
 */
function rodriguesRotation(vector) {
  const [x, y, z] = vector;
  const angle = Math.hypot(x, y, z);
  if (angle < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const kx = x / angle, ky = y / angle, kz = z / angle;
  const c = Math.cos(angle), s = Math.sin(angle), d = 1 - c;
  return [
    [c + kx * kx * d, kx * ky * d - kz * s, kx * kz * d + ky * s],
    [ky * kx * d + kz * s, c + ky * ky * d, ky * kz * d - kx * s],
    [kz * kx * d - ky * s, kz * ky * d + kx * s, c + kz * kz * d],
  ];
}

/**
 * Intersect a pixel ray from a calibrated central spherical camera with the
 * ground plane. Camera parameters use [fu,fv,cu,cv,rx,ry,rz,tx,ty,tz].
 * This is appropriate for a fixed panoramic view; it is not a broadcast-shot
 * or moving-camera solution. Returns null when the ray misses the ground.
 */
export function projectSphericalPitchPoint(camera, u, v) {
  if (!Array.isArray(camera) || camera.length !== 10 || !camera.every(Number.isFinite)
      || !Number.isFinite(u) || !Number.isFinite(v)
      || Math.abs(camera[0]) < 1e-12 || Math.abs(camera[1]) < 1e-12) return null;
  const [fu, fv, cu, cv, ...pose] = camera;
  const rotation = rodriguesRotation(pose.slice(0, 3));
  const translation = pose.slice(3, 6);
  const azimuth = (u - cu) / fu;
  const elevation = (v - cv) / fv;
  const localRay = [Math.sin(azimuth), Math.tan(elevation), Math.cos(azimuth)];
  const ray = [0, 1, 2].map((column) => localRay.reduce((sum, value, row) => sum + value * rotation[row][column], 0));
  const centre = [0, 1, 2].map((column) => -[0, 1, 2].reduce((sum, row) => sum + rotation[row][column] * translation[row], 0));
  if (Math.abs(ray[2]) < 1e-12) return null;
  const distance = -centre[2] / ray[2];
  if (!Number.isFinite(distance) || distance <= 0) return null;
  const point = [centre[0] + distance * ray[0], centre[1] + distance * ray[1]];
  return point.every(Number.isFinite) ? point : null;
}

/**
 * Touchline Camera-Aware Projection (TCAP) observation gate.
 *
 * Given any documented image-to-pitch projector, project a ground-contact
 * pixel, reject unsupported/out-of-field results without clamping, and report
 * the local metres-per-pixel sensitivity from a central-difference Jacobian.
 * The sensitivity is a geometry diagnostic, not a probability or calibrated
 * position-error interval. The image-space point should be the bottom-centre
 * of a player detection, not the box centre.
 */
export function projectTouchlineObservation(projector, u, v, pitch = [FIELD_LENGTH, FIELD_WIDTH], stepPx = 1) {
  if (typeof projector !== 'function' || !Number.isFinite(u) || !Number.isFinite(v)
      || !Array.isArray(pitch) || pitch.length !== 2 || !pitch.every(Number.isFinite)
      || !Number.isFinite(stepPx) || stepPx <= 0) {
    return { status: 'invalid-input', position: null, sensitivityMPerPixel: null };
  }
  const position = projector(u, v);
  if (!position || position.length !== 2 || !position.every(Number.isFinite)) {
    return { status: 'unprojectable', position: null, sensitivityMPerPixel: null };
  }

  const left = projector(u - stepPx, v), right = projector(u + stepPx, v);
  const up = projector(u, v - stepPx), down = projector(u, v + stepPx);
  let sensitivityMPerPixel = null;
  if ([left, right, up, down].every((point) => point && point.length === 2 && point.every(Number.isFinite))) {
    const j00 = (right[0] - left[0]) / (2 * stepPx);
    const j10 = (right[1] - left[1]) / (2 * stepPx);
    const j01 = (down[0] - up[0]) / (2 * stepPx);
    const j11 = (down[1] - up[1]) / (2 * stepPx);
    const a = j00 * j00 + j10 * j10;
    const b = j00 * j01 + j10 * j11;
    const d = j01 * j01 + j11 * j11;
    const largestEigenvalue = (a + d + Math.sqrt((a - d) ** 2 + 4 * b * b)) / 2;
    if (Number.isFinite(largestEigenvalue) && largestEigenvalue >= 0) sensitivityMPerPixel = Math.sqrt(largestEigenvalue);
  }

  const insidePitch = position[0] >= 0 && position[0] <= pitch[0] && position[1] >= 0 && position[1] <= pitch[1];
  return {
    status: insidePitch ? 'projected' : 'outside-pitch',
    position,
    sensitivityMPerPixel,
  };
}

export function normalizeDflPosition(rawX, rawY, pitchLength = FIELD_LENGTH, pitchWidth = FIELD_WIDTH) {
  return [rawX + pitchLength / 2, rawY + pitchWidth / 2];
}

export function interpolateSamples(samples, time, maximumGap = Infinity) {
  if (!samples.length || time < samples[0][0] || time > samples.at(-1)[0]) return null;
  let low = 0;
  let high = samples.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (samples[middle][0] < time) low = middle + 1;
    else high = middle;
  }
  const after = samples[low];
  const before = samples[Math.max(0, low - 1)];
  if (after[1] == null || before[1] == null) return null;
  if (after[0] !== time && after[0] - before[0] > maximumGap) return null;
  if (after[0] === before[0]) return after.slice(1);
  const fraction = (time - before[0]) / (after[0] - before[0]);
  const interpolated = after.slice(1).map((value, index) => {
    const previousValue = before[index + 1];
    return value == null || previousValue == null ? null : previousValue + (value - previousValue) * fraction;
  });
  if (before.length > 4 && after.length > 4) interpolated[3] = before[4] && after[4];
  return interpolated;
}

/**
 * Return a replay position with provenance for the source timestamps used.
 * Interpolation is only permitted between adjacent valid coordinates and is
 * explicitly marked as a display value, never as a new source observation.
 */
export function sampleObservationAt(samples, time, maximumGap = Infinity) {
  if (!samples.length || !Number.isFinite(time) || time < samples[0][0] || time > samples.at(-1)[0]) return null;
  let low = 0;
  let high = samples.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (samples[middle][0] < time) low = middle + 1;
    else high = middle;
  }

  const after = samples[low];
  const sourceState = (sample) => typeof sample[4] === 'boolean'
    ? (sample[4] ? 'observed' : 'extrapolated')
    : 'unspecified';
  const exact = Math.abs(after[0] - time) <= 1e-6;
  if (exact) {
    if (after[1] == null || after[2] == null) return null;
    return {
      values: after.slice(1),
      displayState: 'source-sample',
      sourceState: sourceState(after),
      sourceTimes: [after[0]],
    };
  }

  if (low === 0) return null;
  const before = samples[low - 1];
  if (before[1] == null || before[2] == null || after[1] == null || after[2] == null) return null;
  const gap = after[0] - before[0];
  if (gap > maximumGap) return null;
  const fraction = (time - before[0]) / gap;
  const values = after.slice(1).map((value, index) => {
    const previousValue = before[index + 1];
    return value == null || previousValue == null ? null : previousValue + (value - previousValue) * fraction;
  });
  if (before.length > 4 && after.length > 4) values[3] = before[4] && after[4];
  const endpointStates = [sourceState(before), sourceState(after)];
  const interpolatedSourceState = endpointStates.includes('extrapolated')
    ? 'extrapolated'
    : endpointStates.every((state) => state === 'observed') ? 'observed' : 'unspecified';
  return {
    values,
    displayState: 'display-interpolated',
    sourceState: interpolatedSourceState,
    sourceTimes: [before[0], after[0]],
  };
}

export function assertMatchData(data) {
  if (!data || !Array.isArray(data.tracks) || !Array.isArray(data.events)) throw new Error('Match data is missing tracks or events.');
  const players = data.tracks.filter((track) => track.team !== 'ball');
  const balls = data.tracks.filter((track) => track.team === 'ball');
  if (players.length !== 22 || balls.length !== 1) throw new Error(`Expected 22 player tracks and one ball track, received ${players.length} players and ${balls.length} balls.`);
  const ids = new Set();
  for (const track of data.tracks) {
    if (ids.has(track.id)) throw new Error(`Duplicate track ID ${track.id}.`);
    ids.add(track.id);
    let previousTime = -Infinity;
    for (const [time, x, y, speed] of track.data) {
      if (!Number.isFinite(time) || time <= previousTime) throw new Error(`Invalid or unordered sample in ${track.name}.`);
      if (x != null && (!Number.isFinite(x) || !Number.isFinite(y) || (speed != null && (!Number.isFinite(speed) || speed < 0)) || x < -2 || x > data.pitch[0] + 2 || y < -2 || y > data.pitch[1] + 2)) throw new Error(`Invalid coordinate or negative speed in ${track.name}.`);
      previousTime = time;
    }
  }
  for (const event of data.events) {
    if (!Number.isFinite(event.t) || event.t < 0 || event.t > data.duration) throw new Error('Event timestamp falls outside the replay passage.');
    if ((event.x != null && (!Number.isFinite(event.x) || event.x < -2 || event.x > data.pitch[0] + 2)) || (event.y != null && (!Number.isFinite(event.y) || event.y < -2 || event.y > data.pitch[1] + 2))) throw new Error('Event coordinate exceeds the pitch boundary tolerance.');
  }
  return { players: players.length, balls: balls.length, framesPerTrack: data.tracks[0].data.length };
}

function predictTrackPoint(track, timeSeconds) {
  const elapsed = Number.isFinite(timeSeconds) && Number.isFinite(track.lastSeenAt)
    ? Math.max(0, Math.min(1.25, timeSeconds - track.lastSeenAt))
    : 0;
  return [track.x + (Number.isFinite(track.vx) ? track.vx : 0) * elapsed,
    track.y + (Number.isFinite(track.vy) ? track.vy : 0) * elapsed];
}

function shiftedBox(box, dx, dy) {
  return Array.isArray(box) && box.length === 4 && box.every(Number.isFinite)
    ? [box[0] + dx, box[1] + dy, box[2], box[3]]
    : null;
}

function boxIntersectionOverUnion(left, right) {
  if (!left || !right) return null;
  const overlapWidth = Math.max(0, Math.min(left[0] + left[2], right[0] + right[2]) - Math.max(left[0], right[0]));
  const overlapHeight = Math.max(0, Math.min(left[1] + left[3], right[1] + right[3]) - Math.max(left[1], right[1]));
  const intersection = overlapWidth * overlapHeight;
  const union = left[2] * left[3] + right[2] * right[3] - intersection;
  return union > 0 ? intersection / union : 0;
}

function minimumCostAssignment(costs) {
  const rows = costs.length;
  if (!rows) return [];
  const columns = costs[0].length;
  if (rows > columns) throw new Error('Assignment requires at least as many columns as rows.');
  const u = new Array(rows + 1).fill(0), v = new Array(columns + 1).fill(0);
  const assignedRow = new Array(columns + 1).fill(0), previousColumn = new Array(columns + 1).fill(0);
  for (let row = 1; row <= rows; row += 1) {
    assignedRow[0] = row;
    let currentColumn = 0;
    const minimum = new Array(columns + 1).fill(Infinity), used = new Array(columns + 1).fill(false);
    do {
      used[currentColumn] = true;
      const currentRow = assignedRow[currentColumn];
      let delta = Infinity, nextColumn = 0;
      for (let column = 1; column <= columns; column += 1) {
        if (used[column]) continue;
        const reduced = costs[currentRow - 1][column - 1] - u[currentRow] - v[column];
        if (reduced < minimum[column]) { minimum[column] = reduced; previousColumn[column] = currentColumn; }
        if (minimum[column] < delta) { delta = minimum[column]; nextColumn = column; }
      }
      for (let column = 0; column <= columns; column += 1) {
        if (used[column]) { u[assignedRow[column]] += delta; v[column] -= delta; }
        else minimum[column] -= delta;
      }
      currentColumn = nextColumn;
    } while (assignedRow[currentColumn] !== 0);
    do {
      const nextColumn = previousColumn[currentColumn];
      assignedRow[currentColumn] = assignedRow[nextColumn];
      currentColumn = nextColumn;
    } while (currentColumn !== 0);
  }
  return assignedRow.slice(1).map((row, index) => row ? [row - 1, index] : null).filter(Boolean);
}

/**
 * Match current frame detections to anonymous short-lived tracklets.
 * Motion is used only to predict the association point; returned positions
 * always come from the current detector output. Gated Hungarian assignment
 * avoids greedy order effects and a box-overlap term helps separate nearby
 * people with similar motion.
 */
export function assignDetections(detections, tracks, maximumDistance = 90, timeSeconds = null) {
  if (!detections.length) return { matches: [], unmatchedDetections: [], unmatchedTracks: tracks.map((_, index) => index) };
  const unmatchedCost = 1.25;
  const invalidCost = 1e6;
  const realCosts = detections.map((detection) => tracks.map((track) => {
    if (detection.class !== track.class) return invalidCost;
    const [predictedX, predictedY] = predictTrackPoint(track, timeSeconds);
    const distance = Math.hypot(detection.x - predictedX, detection.y - predictedY);
    if (!Number.isFinite(distance) || distance > maximumDistance) return invalidCost;
    const elapsed = Number.isFinite(timeSeconds) && Number.isFinite(track.lastSeenAt)
      ? Math.max(0, Math.min(1.25, timeSeconds - track.lastSeenAt)) : 0;
    const oldBox = shiftedBox(track.box, predictedX - track.x, predictedY - track.y);
    const overlap = boxIntersectionOverUnion(detection.box, oldBox);
    const distanceCost = distance / maximumDistance;
    const cost = overlap == null ? distanceCost : 0.8 * distanceCost + 0.2 * (1 - overlap);
    return cost + elapsed * 1e-8;
  }));
  const costs = realCosts.map((row) => [...row, ...new Array(detections.length).fill(unmatchedCost)]);
  const assignment = minimumCostAssignment(costs);
  const usedDetections = new Set(), usedTracks = new Set(), matches = [];
  for (const [detectionIndex, column] of assignment) {
    if (column >= tracks.length || realCosts[detectionIndex][column] >= unmatchedCost) continue;
    const detection = detections[detectionIndex], track = tracks[column];
    const [predictedX, predictedY] = predictTrackPoint(track, timeSeconds);
    matches.push({ detectionIndex, trackIndex: column, distance: Math.hypot(detection.x - predictedX, detection.y - predictedY), cost: realCosts[detectionIndex][column] });
    usedDetections.add(detectionIndex); usedTracks.add(column);
  }
  return {
    matches,
    unmatchedDetections: detections.map((_, index) => index).filter((index) => !usedDetections.has(index)),
    unmatchedTracks: tracks.map((_, index) => index).filter((index) => !usedTracks.has(index)),
  };
}
