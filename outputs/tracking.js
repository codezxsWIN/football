export const FIELD_LENGTH = 105;
export const FIELD_WIDTH = 68;

/** Convert pitch y metres to SVG row metres for the declared coordinate origin. */
export function displayPitchY(y, pitchWidth = FIELD_WIDTH, origin = 'top-left') {
  if (!Number.isFinite(y) || !Number.isFinite(pitchWidth) || pitchWidth <= 0
      || !['top-left', 'bottom-left'].includes(origin)) {
    throw new TypeError('A finite pitch y, positive width, and supported coordinate origin are required.');
  }
  return origin === 'bottom-left' ? pitchWidth - y : y;
}

/** Validate a full-sequence position report against the loaded video analysis. */
export function validatePositionBenchmark(report, analysis) {
  if (!report || !analysis || report.schema !== 'touchline-fullmatch-position-benchmark-1.0'
      || !report.source || !report.evaluation || !report.counts) {
    throw new TypeError('A Touchline full-sequence position benchmark and loaded analysis are required.');
  }
  if (report.source.videoSha256 !== analysis.source?.sha256) {
    throw new Error('Position benchmark video SHA-256 does not match the loaded analysis.');
  }
  if (report.source.model !== analysis.processing?.model
      || report.source.weightsSha256 !== analysis.processing?.weightsSha256
      || report.source.tracker !== analysis.processing?.tracker
      || report.source.pitchOrigin !== analysis.pitch?.origin
      || (report.source.calibrationVersion && report.source.calibrationVersion !== analysis.calibration?.version)
      || (report.source.shotCalibrationSha256 && report.source.shotCalibrationSha256 !== analysis.processing?.shotCalibrationSha256)) {
    throw new Error('Position benchmark model, tracker, pitch origin, or calibration does not match the loaded analysis.');
  }
  const { frames, sourceFrames, thresholdMetres } = report.evaluation;
  if (!Number.isInteger(frames) || frames < 1 || !Number.isInteger(sourceFrames)
      || sourceFrames !== analysis.source.sourceFrameCount || frames > sourceFrames
      || !Number.isFinite(thresholdMetres) || thresholdMetres <= 0) {
    throw new Error('Position benchmark frame coverage or distance threshold is invalid.');
  }
  const { groundTruthPlayerAndGoalkeeperPositions, validProjectedPersonPositions, matchedPositionsWithinThreshold } = report.counts;
  if (![groundTruthPlayerAndGoalkeeperPositions, validProjectedPersonPositions, matchedPositionsWithinThreshold].every((value) => Number.isInteger(value) && value >= 0)
      || matchedPositionsWithinThreshold > groundTruthPlayerAndGoalkeeperPositions
      || matchedPositionsWithinThreshold > validProjectedPersonPositions) {
    throw new Error('Position benchmark counts or denominators are invalid.');
  }
  const expectedPrecision = validProjectedPersonPositions ? matchedPositionsWithinThreshold / validProjectedPersonPositions : null;
  const expectedRecall = groundTruthPlayerAndGoalkeeperPositions ? matchedPositionsWithinThreshold / groundTruthPlayerAndGoalkeeperPositions : null;
  for (const [label, reported, expected] of [['precision', report.precision, expectedPrecision], ['recall', report.recall, expectedRecall]]) {
    if (expected === null ? reported !== null : !Number.isFinite(reported) || Math.abs(reported - expected) > 1e-9) {
      throw new Error(`Position benchmark ${label} does not match its saved numerator and denominator.`);
    }
  }
  const sourceHash = report.source.gsrSha256;
  if (typeof sourceHash !== 'string' || !/^[a-f0-9]{64}$/i.test(sourceHash)) {
    throw new Error('Position benchmark is missing the GSR source SHA-256.');
  }
  const errors = report.matchedPositionErrorMetres;
  if (!errors || errors.count !== matchedPositionsWithinThreshold
      || (errors.count > 0 && ![errors.mean, errors.median, errors.p90].every(Number.isFinite))) {
    throw new Error('Position benchmark matched error statistics are incomplete.');
  }
  return {
    frames,
    sourceFrames,
    fullCoverage: frames === sourceFrames,
    thresholdMetres,
    groundTruthPositions: groundTruthPlayerAndGoalkeeperPositions,
    projectedPositions: validProjectedPersonPositions,
    matchedPositions: matchedPositionsWithinThreshold,
    precision: expectedPrecision,
    recall: expectedRecall,
    medianErrorMetres: errors.median,
    p90ErrorMetres: errors.p90,
    gsrSha256: sourceHash,
    model: report.source.model,
    tracker: report.source.tracker,
  };
}

/** Add only valid projected person samples, splitting trails at camera changes and long gaps. */
export function appendProjectedTrailSample(index, frame, maximumGapSeconds = 1.25) {
  if (!(index instanceof Map) || !frame || !Array.isArray(frame.observations)
      || !Number.isFinite(maximumGapSeconds) || maximumGapSeconds <= 0) {
    throw new TypeError('A trail map, frame observations, and positive gap limit are required.');
  }
  for (const item of frame.observations) {
    const position = item.projection?.pitchPointMetres;
    if (!item.id || item.class === 'ball' || item.className === 'sports ball'
        || item.projection?.status !== 'projected' || !position
        || !Number.isFinite(position.x) || !Number.isFinite(position.y)
        || !Number.isFinite(frame.timeSeconds)) continue;
    let track = index.get(item.id);
    if (!track) {
      track = { team: item.teamCluster || 'unknown', segments: [] };
      index.set(item.id, track);
    }
    const cameraShot = frame.cameraShotId ?? 'single-camera';
    const calibrationVersion = item.projection.calibrationVersion ?? 'unknown-calibration';
    let segment = track.segments[track.segments.length - 1];
    const previousTime = segment?.points[segment.points.length - 1]?.[0];
    if (!segment || segment.cameraShot !== cameraShot || segment.calibrationVersion !== calibrationVersion
        || frame.timeSeconds - previousTime > maximumGapSeconds || frame.timeSeconds <= previousTime) {
      segment = { cameraShot, calibrationVersion, points: [] };
      track.segments.push(segment);
    }
    segment.points.push([frame.timeSeconds, position.x, position.y]);
  }
}

/**
 * Summarize sampled path length and peak finite source speed for one track.
 * Missing positions and intervals longer than maximumGap are never bridged.
 * Distance is a straight-line sample sum, not an official workload measure.
 */
export function summarizeMovement(samples, maximumGap = 0.25, maximumStepSpeed = 12) {
  if (!Array.isArray(samples) || !Number.isFinite(maximumGap) || maximumGap <= 0
      || !Number.isFinite(maximumStepSpeed) || maximumStepSpeed <= 0) {
    throw new TypeError('Movement samples, a positive maximum gap, and a positive speed gate are required.');
  }
  let distanceMetres = 0, peakSampleSpeedMetresPerSecond = null;
  let validPositions = 0, measuredSteps = 0, skippedIntervals = 0, excludedHighSpeedSteps = 0, previous = null;
  for (const sample of samples) {
    const [time, x, y, speed] = sample || [];
    if (Number.isFinite(speed) && speed >= 0 && speed <= maximumStepSpeed) {
      peakSampleSpeedMetresPerSecond = peakSampleSpeedMetresPerSecond == null
        ? speed : Math.max(peakSampleSpeedMetresPerSecond, speed);
    }
    if (!Number.isFinite(time) || !Number.isFinite(x) || !Number.isFinite(y)) {
      if (previous) skippedIntervals += 1;
      previous = null;
      continue;
    }
    validPositions += 1;
    if (previous) {
      const interval = time - previous[0];
      if (interval > 0 && interval <= maximumGap) {
        const stepDistance = Math.hypot(x - previous[1], y - previous[2]);
        if (stepDistance / interval > maximumStepSpeed) {
          excludedHighSpeedSteps += 1;
        } else {
          distanceMetres += stepDistance;
          measuredSteps += 1;
        }
      } else {
        skippedIntervals += 1;
      }
    }
    previous = [time, x, y];
  }
  return { distanceMetres, peakSampleSpeedMetresPerSecond, validPositions, measuredSteps, skippedIntervals, excludedHighSpeedSteps };
}

/** Compute a convex hull and metric extents from real pitch-space positions. */
export function summarizeTeamShape(points) {
  if (!Array.isArray(points)) throw new TypeError('Team positions must be an array.');
  const unique = new Map();
  for (const point of points) {
    const x = Array.isArray(point) ? point[0] : point?.x;
    const y = Array.isArray(point) ? point[1] : point?.y;
    if (Number.isFinite(x) && Number.isFinite(y)) unique.set(`${x},${y}`, [x, y]);
  }
  const positions = [...unique.values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (!positions.length) return null;
  const cross = (origin, left, right) => (left[0] - origin[0]) * (right[1] - origin[1]) - (left[1] - origin[1]) * (right[0] - origin[0]);
  const lower = [], upper = [];
  for (const point of positions) {
    while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), point) <= 0) lower.pop();
    lower.push(point);
  }
  for (const point of [...positions].reverse()) {
    while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), point) <= 0) upper.pop();
    upper.push(point);
  }
  const hull = positions.length <= 2 ? positions : [...lower.slice(0, -1), ...upper.slice(0, -1)];
  const xs = positions.map(([x]) => x), ys = positions.map(([, y]) => y);
  return {
    visibleTracks: points.filter((point) => {
      const x = Array.isArray(point) ? point[0] : point?.x;
      const y = Array.isArray(point) ? point[1] : point?.y;
      return Number.isFinite(x) && Number.isFinite(y);
    }).length,
    uniquePositions: positions.length,
    lengthMetres: Math.max(...xs) - Math.min(...xs),
    widthMetres: Math.max(...ys) - Math.min(...ys),
    hull,
  };
}

/** Count source positions in exact pitch-grid cells; out-of-pitch samples are excluded, never clamped. */
export function countPositionHeatmap(samples, pitch = [FIELD_LENGTH, FIELD_WIDTH], cellSize = 5) {
  if (!Array.isArray(samples) || !Array.isArray(pitch) || pitch.length !== 2
      || !pitch.every((value) => Number.isFinite(value) && value > 0)
      || !Number.isFinite(cellSize) || cellSize <= 0) {
    throw new TypeError('Heatmap samples, pitch dimensions, and positive cell size are required.');
  }
  const [length, width] = pitch;
  const columns = Math.ceil(length / cellSize), rows = Math.ceil(width / cellSize);
  const cells = new Map();
  let validSamples = 0, outOfPitchSamples = 0;
  for (const sample of samples) {
    const x = sample?.[1], y = sample?.[2];
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    validSamples += 1;
    if (x < 0 || x > length || y < 0 || y > width) { outOfPitchSamples += 1; continue; }
    const column = Math.min(columns - 1, Math.floor(x / cellSize));
    const row = Math.min(rows - 1, Math.floor(y / cellSize));
    const key = `${column}:${row}`;
    cells.set(key, (cells.get(key) || 0) + 1);
  }
  return {
    cellSizeMetres: cellSize, columns, rows, validSamples, outOfPitchSamples,
    binnedSamples: [...cells.values()].reduce((sum, count) => sum + count, 0),
    cells: [...cells].map(([key, count]) => {
      const [column, row] = key.split(':').map(Number);
      return { column, row, x: column * cellSize, y: row * cellSize,
        length: Math.min(cellSize, length - column * cellSize),
        width: Math.min(cellSize, width - row * cellSize), count };
    }),
  };
}

/** Approximate a team space partition by assigning each pitch-grid cell centre to its nearest available player. */
export function computeVoronoiGrid(positions, pitch = [FIELD_LENGTH, FIELD_WIDTH], cellSize = 5) {
  if (!Array.isArray(positions) || !Array.isArray(pitch) || pitch.length !== 2
      || !pitch.every((value) => Number.isFinite(value) && value > 0)
      || !Number.isFinite(cellSize) || cellSize <= 0) {
    throw new TypeError('Space-control positions, pitch dimensions, and positive cell size are required.');
  }
  const [length, width] = pitch;
  const available = positions.filter((position) => position
    && (position.team === 'home' || position.team === 'away')
    && Number.isFinite(position.x) && Number.isFinite(position.y)
    && position.x >= 0 && position.x <= length && position.y >= 0 && position.y <= width);
  const excludedPositions = positions.length - available.length;
  const columns = Math.ceil(length / cellSize), rows = Math.ceil(width / cellSize);
  const controlAreaSquareMetres = { home: 0, away: 0 };
  const cells = [];
  if (!available.length) return { columns, rows, cellSizeMetres: cellSize, availablePlayers: 0, excludedPositions, controlAreaSquareMetres, cells };
  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) {
      const x = column * cellSize, y = row * cellSize;
      const cellLength = Math.min(cellSize, length - x), cellWidth = Math.min(cellSize, width - y);
      const centreX = x + cellLength / 2, centreY = y + cellWidth / 2;
      let nearest = null;
      for (const position of available) {
        const distanceSquared = (centreX - position.x) ** 2 + (centreY - position.y) ** 2;
        if (!nearest || distanceSquared < nearest.distanceSquared) nearest = { ...position, distanceSquared };
      }
      controlAreaSquareMetres[nearest.team] += cellLength * cellWidth;
      cells.push({ column, row, x, y, length: cellLength, width: cellWidth,
        team: nearest.team, playerId: nearest.trackId ?? null, distanceMetres: Math.sqrt(nearest.distanceSquared) });
    }
  }
  return { columns, rows, cellSizeMetres: cellSize, availablePlayers: available.length,
    excludedPositions, controlAreaSquareMetres, cells };
}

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
 * the local metres-per-pixel sensitivity from a bounded numerical Jacobian.
 * The sensitivity is a geometry diagnostic, not a probability or calibrated
 * position-error interval. The image-space point should be the bottom-centre
 * of a player detection, not the box centre.
 */
export function projectTouchlineObservation(projector, u, v, pitch = [FIELD_LENGTH, FIELD_WIDTH], stepPx = 1, imageBounds = null) {
  const invalid = (reason) => ({ status: 'invalid-input', position: null, sensitivityMPerPixel: null, jacobian: null, rejectionReason: reason });
  const unprojectable = (reason) => ({ status: 'unprojectable', position: null, sensitivityMPerPixel: null, jacobian: null, rejectionReason: reason });
  if (typeof projector !== 'function' || !Number.isFinite(u) || !Number.isFinite(v)
      || !Array.isArray(pitch) || pitch.length !== 2 || !pitch.every(Number.isFinite)
      || !Number.isFinite(stepPx) || stepPx <= 0) {
    return invalid('Projector, image point, pitch bounds, or finite-difference step is invalid.');
  }
  if (imageBounds !== null && (!imageBounds || !['minU', 'maxU', 'minV', 'maxV'].every((key) => Number.isFinite(imageBounds[key]))
      || imageBounds.maxU <= imageBounds.minU || imageBounds.maxV <= imageBounds.minV)) {
    return invalid('Image bounds must contain finite, increasing minU, maxU, minV, and maxV values.');
  }
  if (imageBounds && (u < imageBounds.minU || u > imageBounds.maxU || v < imageBounds.minV || v > imageBounds.maxV)) {
    return invalid('Image point falls outside the source frame bounds.');
  }

  const safeProject = (x, y) => {
    try {
      const point = projector(x, y);
      return point && point.length === 2 && point.every(Number.isFinite) ? point : null;
    } catch { return null; }
  };
  const position = safeProject(u, v);
  if (!position) return unprojectable('Camera model did not produce a finite ground-plane point.');

  const insidePitch = position[0] >= 0 && position[0] <= pitch[0] && position[1] >= 0 && position[1] <= pitch[1];
  if (!insidePitch) {
    return { status: 'outside-pitch', position, sensitivityMPerPixel: null, jacobian: null, rejectionReason: 'Projected point falls outside the configured pitch bounds.' };
  }

  const derivative = (axis) => {
    const coordinate = axis === 0 ? u : v;
    const lowerKey = axis === 0 ? 'minU' : 'minV';
    const upperKey = axis === 0 ? 'maxU' : 'maxV';
    const lowerRoom = imageBounds ? coordinate - imageBounds[lowerKey] : Infinity;
    const upperRoom = imageBounds ? imageBounds[upperKey] - coordinate : Infinity;
    const pointAt = (offset) => axis === 0 ? safeProject(u + offset, v) : safeProject(u, v + offset);

    if (lowerRoom >= stepPx && upperRoom >= stepPx) {
      const negative = pointAt(-stepPx), positive = pointAt(stepPx);
      if (!negative || !positive) return null;
      return positive.map((value, index) => (value - negative[index]) / (2 * stepPx));
    }
    if (upperRoom > 0) {
      const step = Math.min(stepPx, upperRoom);
      const positive = pointAt(step);
      if (!positive) return null;
      return positive.map((value, index) => (value - position[index]) / step);
    }
    if (lowerRoom > 0) {
      const step = Math.min(stepPx, lowerRoom);
      const negative = pointAt(-step);
      if (!negative) return null;
      return position.map((value, index) => (value - negative[index]) / step);
    }
    return null;
  };

  const du = derivative(0), dv = derivative(1);
  if (!du || !dv || ![...du, ...dv].every(Number.isFinite)) {
    return unprojectable('A finite-difference neighbour is unprojectable inside the source frame.');
  }
  const jacobian = [[du[0], dv[0]], [du[1], dv[1]]];
  const j00 = jacobian[0][0], j01 = jacobian[0][1], j10 = jacobian[1][0], j11 = jacobian[1][1];
  const a = j00 * j00 + j10 * j10;
  const b = j00 * j01 + j10 * j11;
  const d = j01 * j01 + j11 * j11;
  const largestEigenvalue = (a + d + Math.sqrt((a - d) ** 2 + 4 * b * b)) / 2;
  const determinant = j00 * j11 - j01 * j10;
  if (!Number.isFinite(largestEigenvalue) || !Number.isFinite(determinant)
      || largestEigenvalue <= 1e-14 || Math.abs(determinant) <= 1e-12 * Math.max(1, largestEigenvalue)) {
    return unprojectable('Image-to-pitch Jacobian is singular or numerically unstable at this pixel.');
  }
  return {
    status: 'projected',
    position,
    sensitivityMPerPixel: Math.sqrt(largestEigenvalue),
    jacobian,
    rejectionReason: null,
  };
}

/**
 * @typedef {Object} TouchlineProjectionRecord
 * @property {number|null} sourceTimeSeconds
 * @property {number|null} frameIndex
 * @property {{u:number,v:number}|null} imagePoint
 * @property {string} cameraModel
 * @property {string|null} calibrationVersion
 * @property {string|null} entityId
 * @property {string} source
 * @property {'invalid-input'|'missing-calibration'|'stale-calibration'|'unprojectable'|'outside-pitch'|'projected'} status
 * @property {{x:number,y:number}|null} pitchPointMetres
 * @property {string|null} rejectionReason
 * @property {{jacobianMetresPerPixel:number[][]|null,localSensitivityMetresPerPixel:number|null,uncertainty:'unavailable'}} quality
 */

/**
 * Build the inspectable TCAP record used by renderers and downstream logs.
 * Geometry and quality logic remain in projectTouchlineObservation; this
 * wrapper binds the result to its image point, source time, camera model,
 * calibration version, and entity provenance.
 * @returns {TouchlineProjectionRecord}
 */
export function projectTouchlineRecord({
  projector,
  imagePoint,
  pitch = [FIELD_LENGTH, FIELD_WIDTH],
  stepPx = 1,
  imageBounds = null,
  sourceTimeSeconds = null,
  frameIndex = null,
  cameraModel = 'unspecified',
  calibrationVersion = null,
  entityId = null,
  source = 'unspecified',
  calibrationStatus = 'valid',
}) {
  const validImagePoint = Array.isArray(imagePoint) && imagePoint.length === 2
    && imagePoint.every(Number.isFinite);
  const validSourceTime = Number.isFinite(sourceTimeSeconds) && sourceTimeSeconds >= 0;
  const validFrameIndex = Number.isInteger(frameIndex) && frameIndex >= 0;
  const validTimestamp = validSourceTime || validFrameIndex;
  const validMetadata = typeof cameraModel === 'string' && cameraModel.length > 0
    && typeof source === 'string' && source.length > 0;
  let result;
  if (!validImagePoint || !validTimestamp || !validMetadata) {
    result = { status: 'invalid-input', position: null, sensitivityMPerPixel: null };
  } else if (calibrationStatus === 'missing') {
    result = { status: 'missing-calibration', position: null, sensitivityMPerPixel: null };
  } else if (calibrationStatus === 'stale') {
    result = { status: 'stale-calibration', position: null, sensitivityMPerPixel: null };
  } else if (calibrationStatus !== 'valid') {
    result = { status: 'invalid-input', position: null, sensitivityMPerPixel: null };
  } else {
    result = projectTouchlineObservation(projector, imagePoint[0], imagePoint[1], pitch, stepPx, imageBounds);
  }

  const rejectionReasons = {
    'invalid-input': 'Required observation metadata, image point, or projection input is invalid.',
    'missing-calibration': 'No camera-to-pitch calibration is available for this frame.',
    'stale-calibration': 'The camera view changed after this calibration was created.',
    unprojectable: 'The camera model did not produce a finite ground-plane intersection.',
    'outside-pitch': 'The projected point falls outside the configured pitch bounds.',
  };
  return {
    sourceTimeSeconds: validSourceTime ? sourceTimeSeconds : null,
    frameIndex: validFrameIndex ? frameIndex : null,
    imagePoint: validImagePoint ? { u: imagePoint[0], v: imagePoint[1] } : null,
    cameraModel: validMetadata ? cameraModel : 'unspecified',
    calibrationVersion: typeof calibrationVersion === 'string' ? calibrationVersion : null,
    entityId: entityId == null ? null : String(entityId),
    source: validMetadata ? source : 'unspecified',
    status: result.status,
    pitchPointMetres: result.status === 'projected'
      ? { x: result.position[0], y: result.position[1] }
      : null,
    rejectionReason: result.rejectionReason || rejectionReasons[result.status] || null,
    quality: {
      jacobianMetresPerPixel: result.jacobian,
      localSensitivityMetresPerPixel: result.sensitivityMPerPixel,
      uncertainty: 'unavailable',
    },
  };
}

export function normalizeDflPosition(rawX, rawY, pitchLength = FIELD_LENGTH, pitchWidth = FIELD_WIDTH) {
  return [rawX + pitchLength / 2, rawY + pitchWidth / 2];
}

export function interpolateSamples(samples, time, maximumGap = 0.25) {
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
export function sampleObservationAt(samples, time, maximumGap = 0.25) {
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

export function advanceReplayTime(time, elapsedSeconds, playbackRate, duration) {
  if (![time, elapsedSeconds, playbackRate, duration].every(Number.isFinite)
      || elapsedSeconds < 0 || playbackRate <= 0 || duration < 0) {
    throw new RangeError('Replay time, elapsed time, playback rate, and duration must be finite and non-negative (rate must be positive).');
  }
  return Math.min(duration, time + elapsedSeconds * playbackRate);
}

export function compareFrameLuma(previous, current, changedPixelThreshold = 28) {
  if (!previous || !current || previous.length !== current.length || !previous.length
      || !Number.isFinite(changedPixelThreshold) || changedPixelThreshold < 0) return null;
  let absoluteDifference = 0, changedPixels = 0;
  for (let index = 0; index < previous.length; index += 1) {
    const difference = Math.abs(previous[index] - current[index]);
    absoluteDifference += difference;
    if (difference >= changedPixelThreshold) changedPixels += 1;
  }
  return {
    meanAbsoluteDifference: absoluteDifference / previous.length,
    changedFraction: changedPixels / previous.length,
  };
}

export function isPotentialCameraViewChange(comparison, meanThreshold = 34, changedFractionThreshold = 0.32) {
  return Boolean(comparison
    && Number.isFinite(comparison.meanAbsoluteDifference)
    && Number.isFinite(comparison.changedFraction)
    && comparison.meanAbsoluteDifference >= meanThreshold
    && comparison.changedFraction >= changedFractionThreshold);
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

/**
 * Compute per-frame broadcast HUD metrics (line height, back-line width,
 * adjacent back-line metre connectors, player/ball speed, and confidence)
 * directly from projected frame observations.
 */
export function computeBroadcastFrameMetrics(frame, previousFrame = null, {
  backLineCount = 4,
  maxConnectorMetres = 18,
  maxPlayerSpeedMps = 12,
  maxBallSpeedMps = 40,
  lowConfidenceMinPlayers = 6,
  lowConfidenceMaxSensitivity = 0.65,
} = {}) {
  if (!frame || !Array.isArray(frame.observations)) return null;
  const dt = previousFrame && Number.isFinite(frame.timeSeconds) && Number.isFinite(previousFrame.timeSeconds)
    ? frame.timeSeconds - previousFrame.timeSeconds
    : 0;
  const prevById = new Map();
  let prevBall = null;
  if (previousFrame && Array.isArray(previousFrame.observations) && dt > 0 && dt <= 0.5) {
    for (const obs of previousFrame.observations) {
      const pt = obs.projection?.pitchPointMetres;
      if (obs.projection?.status !== 'projected' || !pt) continue;
      if (obs.class === 'ball') prevBall = pt;
      else if (obs.id) prevById.set(obs.id, pt);
    }
  }

  const byTeam = { 'team-a': [], 'team-b': [] };
  const playerKinematics = {};
  const sensitivities = [];
  let ballSpeedKmh = null;
  let projectedPlayers = 0;

  for (const obs of frame.observations) {
    const proj = obs.projection || {};
    const pt = proj.pitchPointMetres;
    if (proj.status !== 'projected' || !pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y)) continue;
    if (obs.class === 'ball') {
      if (prevBall && dt > 0) {
        const rawSpeed = Math.hypot(pt.x - prevBall.x, pt.y - prevBall.y) / dt;
        ballSpeedKmh = Math.min(rawSpeed, maxBallSpeedMps) * 3.6;
      }
      continue;
    }
    projectedPlayers += 1;
    if (Number.isFinite(proj.sensitivityMetresPerPixel)) sensitivities.push(proj.sensitivityMetresPerPixel);
    let vx = 0, vy = 0, speedKmh = null;
    if (obs.id && prevById.has(obs.id) && dt > 0) {
      const prev = prevById.get(obs.id);
      vx = (pt.x - prev.x) / dt;
      vy = (pt.y - prev.y) / dt;
      const spd = Math.hypot(vx, vy);
      if (spd > maxPlayerSpeedMps) {
        const s = maxPlayerSpeedMps / spd;
        vx *= s; vy *= s;
        speedKmh = maxPlayerSpeedMps * 3.6;
      } else {
        speedKmh = spd * 3.6;
      }
      playerKinematics[obs.id] = { vx, vy, speedKmh };
    }
    const team = obs.teamCluster === 'team-a' || obs.teamCluster === 'team-b' ? obs.teamCluster : null;
    if (team) {
      byTeam[team].push({
        id: obs.id,
        x: pt.x,
        y: pt.y,
        pixel: obs.imageGroundPoint || (proj.imagePoint ? [proj.imagePoint.u, proj.imagePoint.v] : null),
      });
    }
  }

  const shapeForTeam = (players, defendingGoalX) => {
    if (!players.length) return null;
    const ordered = [...players].sort((a, b) => Math.abs(a.x - defendingGoalX) - Math.abs(b.x - defendingGoalX));
    const outfield = ordered.length > backLineCount && Math.abs(ordered[0].x - defendingGoalX) <= 14 ? ordered.slice(1) : ordered;
    const backLine = outfield.slice(0, Math.min(backLineCount, outfield.length));
    const lineHeightMetres = backLine.reduce((sum, p) => sum + Math.abs(p.x - defendingGoalX), 0) / backLine.length;
    const ys = backLine.map((p) => p.y);
    const backLineWidthMetres = ys.length >= 2 ? Math.max(...ys) - Math.min(...ys) : 0;
    const sortedY = [...backLine].sort((a, b) => a.y - b.y);
    const backLineConnectors = [];
    for (let i = 0; i < sortedY.length - 1; i += 1) {
      const a = sortedY[i], b = sortedY[i + 1];
      const distanceMetres = Math.hypot(b.x - a.x, b.y - a.y);
      if (distanceMetres <= maxConnectorMetres) {
        backLineConnectors.push({ fromId: a.id, toId: b.id, distanceMetres, fromPixel: a.pixel, toPixel: b.pixel });
      }
    }
    return { lineHeightMetres, backLineWidthMetres, backLineConnectors, playerCount: players.length };
  };

  const meanA = byTeam['team-a'].length ? byTeam['team-a'].reduce((s, p) => s + p.x, 0) / byTeam['team-a'].length : 35;
  const meanB = byTeam['team-b'].length ? byTeam['team-b'].reduce((s, p) => s + p.x, 0) / byTeam['team-b'].length : 70;
  const goalA = meanA <= meanB ? 0 : FIELD_LENGTH;
  const goalB = meanA <= meanB ? FIELD_LENGTH : 0;

  const lowConfidenceReasons = [];
  if (projectedPlayers < lowConfidenceMinPlayers) lowConfidenceReasons.push(`Only ${projectedPlayers} projected players visible.`);
  if (frame.detectionMode === 'interpolated') lowConfidenceReasons.push('Interpolated keyframe.');
  if (sensitivities.length) {
    const sortedSens = [...sensitivities].sort((a, b) => a - b);
    const medSens = sortedSens[Math.floor(sortedSens.length / 2)];
    if (medSens > lowConfidenceMaxSensitivity) lowConfidenceReasons.push(`High sensitivity (${medSens.toFixed(2)} m/px).`);
  }
  const confidence = lowConfidenceReasons.length === 0 ? 'high' : (lowConfidenceReasons.length === 1 ? 'medium' : 'low');

  return {
    frameIndex: frame.frameIndex,
    projectedPlayers,
    confidence,
    lowConfidenceReasons,
    teamA: shapeForTeam(byTeam['team-a'], goalA),
    teamB: shapeForTeam(byTeam['team-b'], goalB),
    ballSpeedKmh,
    playerKinematics,
  };
}

/** Immutably merge `sourceId` into `targetId` across a frame array (track-correction tool). */
export function mergeTrackIds(frames, sourceId, targetId) {
  if (!Array.isArray(frames) || !sourceId || !targetId || sourceId === targetId) {
    throw new TypeError('Frames array and two distinct track IDs are required.');
  }
  let updatedObservations = 0;
  const nextFrames = frames.map((frame) => {
    let changed = false;
    const observations = (frame.observations || []).map((obs) => {
      if (obs.id !== sourceId) return obs;
      changed = true;
      updatedObservations += 1;
      return { ...obs, id: targetId, correctedFromId: sourceId };
    });
    return changed ? { ...frame, observations } : frame;
  });
  return { frames: nextFrames, updatedObservations };
}

/** Immutably split `trackId` into `newTrackId` starting at `splitFrameIndex` (inclusive). */
export function splitTrackAtFrame(frames, trackId, splitFrameIndex, newTrackId) {
  if (!Array.isArray(frames) || !trackId || !newTrackId || trackId === newTrackId || !Number.isInteger(splitFrameIndex) || splitFrameIndex < 0) {
    throw new TypeError('Frames array, track IDs, and non-negative splitFrameIndex are required.');
  }
  let splitObservations = 0;
  const nextFrames = frames.map((frame) => {
    if (!Number.isInteger(frame.frameIndex) || frame.frameIndex < splitFrameIndex) return frame;
    let changed = false;
    const observations = (frame.observations || []).map((obs) => {
      if (obs.id !== trackId) return obs;
      changed = true;
      splitObservations += 1;
      return { ...obs, id: newTrackId, splitFromId: trackId };
    });
    return changed ? { ...frame, observations } : frame;
  });
  return { frames: nextFrames, splitObservations };
}

/** Format remaining duration in seconds as human-readable ETA (e.g. `1h 12m`, `4m 30s`). */
export function formatEtaSeconds(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return 'n/a';
  const total = Math.round(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${secs}s`;
  return `${secs}s`;
}

