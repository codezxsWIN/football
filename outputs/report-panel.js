// Match report panel: pace, tactics, event review, exports, limits and pitch calibration.

export const LANDMARK_OPTIONS = [
  ['corner-top-left', 'Corner · far left'], ['corner-top-right', 'Corner · far right'],
  ['corner-bottom-left', 'Corner · near left'], ['corner-bottom-right', 'Corner · near right'],
  ['halfway-top', 'Halfway line · far'], ['halfway-bottom', 'Halfway line · near'],
  ['centre-spot', 'Centre spot'], ['circle-top', 'Centre circle · far'], ['circle-bottom', 'Centre circle · near'],
  ['left-area-top-inner', 'Left box · far corner'], ['left-area-bottom-inner', 'Left box · near corner'],
  ['left-area-top-outer', 'Left box · far goal line'], ['left-area-bottom-outer', 'Left box · near goal line'],
  ['right-area-top-inner', 'Right box · far corner'], ['right-area-bottom-inner', 'Right box · near corner'],
  ['right-area-top-outer', 'Right box · far goal line'], ['right-area-bottom-outer', 'Right box · near goal line'],
  ['left-six-top', 'Left 6-yard · far'], ['left-six-bottom', 'Left 6-yard · near'],
  ['right-six-top', 'Right 6-yard · far'], ['right-six-bottom', 'Right 6-yard · near'],
  ['left-penalty-spot', 'Left penalty spot'], ['right-penalty-spot', 'Right penalty spot'],
];

const EVENT_NAMES = {
  whistle: 'Whistle', crowd_roar: 'Crowd roar', pass: 'Pass', turnover: 'Turnover', possible_offside: 'Possible offside',
  possible_foul: 'Possible foul', yellow_card: 'Yellow card', red_card: 'Red card', goal: 'Goal', shot: 'Shot',
  corner: 'Corner', substitution: 'Substitution', var: 'VAR check', score_change: 'Score change',
};
export const eventName = (type) => EVENT_NAMES[type] || String(type || 'event').replaceAll('_', ' ');

export const confidenceLabel = (value) => (value >= 0.7 ? 'high' : value >= 0.4 ? 'medium' : 'low');

export function calibrationPayload(points, camera) {
  const unique = new Map(points.map((p) => [p.landmark, p]));
  if (unique.size < 4) return null;
  const list = [...unique.values()];
  return { imagePoints: list.map((p) => [Math.round(p.x), Math.round(p.y)]), landmarks: list.map((p) => p.landmark), camera };
}

export function paceRows(report, minimumMinutes = 0.1) {
  return (report?.pace?.players || [])
    .filter((p) => (p.overall?.minutes || 0) >= minimumMinutes)
    .map((p) => ({ id: p.id, team: p.team, role: p.role, ...p.overall }))
    .sort((a, b) => b.distanceM - a.distanceM);
}

export const distanceText = (metres) => (metres >= 1000 ? `${(metres / 1000).toFixed(2)} km` : `${Math.round(metres || 0)} m`);

const show = (value, digits = 0, unit = '') => (value == null || Number.isNaN(value) ? '–' : `${Number(value).toFixed(digits)}${unit}`);

export function metricRows(report) {
  const t = report?.tactics;
  if (!t?.available) return [];
  const count = (list, team) => (list || []).filter((item) => item.team === team).length;
  const per = (key, digits, unit) => ['team-a', 'team-b'].map((team) => ({
    text: typeof t[key]?.[team]?.value === 'string' ? t[key][team].value : show(t[key]?.[team]?.value, digits, unit),
    confidence: t[key]?.[team]?.confidence || 0,
  }));
  const share = (source, scale) => ['team-a', 'team-b'].map((team) => ({
    text: show(source?.value?.[team] == null ? null : source.value[team] * scale, 0, '%'), confidence: source?.confidence || 0,
  }));
  return [
    ['Possession', ...share(t.possession, 1)],
    ['Passes', ...['team-a', 'team-b'].map((team) => ({ text: String(count(t.passes, team)), confidence: t.possession?.confidence || 0 }))],
    ['Turnovers won', ...['team-a', 'team-b'].map((team) => ({ text: String(count(t.turnovers, team)), confidence: t.possession?.confidence || 0 }))],
    ['PPDA', ...per('ppda', 1, '')],
    ['Formation', ...per('formation', 0, '')],
    ['Compactness', ...per('compactness', 1, ' m')],
    ['Line height', ...per('lineHeight', 1, ' m')],
    ['Back-line width', ...per('backLineWidth', 1, ' m')],
    ['Space control', ...share(t.pitchControl, 100)],
  ];
}

export function eventRows(report) {
  return [...(report?.events || [])].sort((a, b) => a.t_video - b.t_video).map((event) => ({
    ...event, name: eventName(event.type), level: confidenceLabel(event.confidence || 0),
  }));
}

const clock = (seconds) => `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((child) => child != null));
  return node;
}

export function createReportPanel({ host, apiBase, onSeek, onSelectTrack, onRecalibrate, onCalibrationStart, onCalibrationChange, teamName }) {
  const state = { jobId: null, report: null, token: 0, points: [], calibrating: false, frameTime: 0 };
  const status = el('div', { className: 'pop-note rp-status', textContent: 'Open a match video. A report is built when analysis finishes.' });
  const body = el('div', { className: 'rp-body' });

  const landmark = el('select', { className: 'sel' }, ...LANDMARK_OPTIONS.map(([value, label]) => el('option', { value, textContent: label })));
  const camera = el('select', { className: 'sel', title: 'Moving covers broadcast or hand-held footage; it is followed until the next camera cut.' },
    el('option', { value: 'moving', textContent: 'Moving camera' }), el('option', { value: 'fixed', textContent: 'Fixed camera' }));
  const pointList = el('div', { className: 'pop-note' });
  const startButton = el('button', { type: 'button', className: 'btn btn-sm', textContent: 'Calibrate pitch' });
  const runButton = el('button', { type: 'button', className: 'btn btn-sm btn-accent', textContent: 'Re-analyse with pitch', disabled: true });
  const calibration = el('details', { className: 'rp-sec' }, el('summary', { textContent: 'Pitch calibration (needed for km, speeds, offside)' }),
    el('div', { className: 'rp-row' }, startButton, camera), el('div', { className: 'rp-row' }, landmark), pointList, el('div', { className: 'rp-row' }, runButton));

  const history = el('select', { className: 'sel', title: 'Reopen an earlier report; review decisions are kept.' });
  const historyRow = el('div', { className: 'rp-row' }, history);
  host.replaceChildren(status, calibration, historyRow, body);

  function calibrationChanged() {
    pointList.textContent = state.calibrating
      ? `Pause on a clear view, pick a landmark, click it on the video. ${state.points.length} placed, 4 needed (spread out, not in a line).`
      : (state.points.length ? `${state.points.length} points placed.` : '');
    runButton.disabled = !calibrationPayload(state.points, camera.value);
    onCalibrationChange?.();
  }
  startButton.addEventListener('click', () => {
    state.calibrating = !state.calibrating;
    if (state.calibrating) { state.points = []; onCalibrationStart?.(); }
    startButton.textContent = state.calibrating ? 'Stop placing points' : 'Calibrate pitch';
    calibrationChanged();
  });
  runButton.addEventListener('click', () => {
    const payload = calibrationPayload(state.points, camera.value);
    if (!payload) return;
    state.calibrating = false; startButton.textContent = 'Calibrate pitch';
    calibrationChanged();
    onRecalibrate?.(payload, state.frameTime);
  });
  history.addEventListener('change', () => { if (history.value) void watch(history.value); });

  const api = async (path, options) => {
    const response = await fetch(`${apiBase}${path}`, { cache: 'no-store', ...options });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `server error ${response.status}`);
    return data;
  };

  async function listHistory() {
    try {
      const jobs = (await api('/api/jobs')).filter((job) => job.reportStatus === 'done').sort((a, b) => b.createdAt - a.createdAt).slice(0, 20);
      history.replaceChildren(el('option', { value: '', textContent: 'Earlier reports…' }),
        ...jobs.map((job) => el('option', { value: job.id, textContent: `${job.videoName} · ${new Date(job.createdAt * 1000).toLocaleString()}` })));
      historyRow.hidden = !jobs.length;
    } catch { historyRow.hidden = true; }
  }

  async function watch(jobId) {
    const token = ++state.token;
    state.jobId = jobId; state.report = null; body.replaceChildren();
    for (;;) {
      let job;
      try { job = await api(`/api/jobs/${jobId}`); } catch (err) { if (token === state.token) status.textContent = `Report unavailable: ${err.message}`; return null; }
      if (token !== state.token) return null;
      if (job.reportStatus === 'done') break;
      if (job.reportStatus === 'failed' || job.status === 'failed' || job.status === 'cancelled') {
        status.textContent = `No report: ${String(job.reportError || job.error || job.status).trim().split('\n').pop()}`;
        return null;
      }
      status.textContent = job.status === 'completed' ? 'Building the match report…'
        : `Analysing… ${job.framesProcessed || 0}/${job.targetFrames || '?'} frames${job.etaSeconds ? ` · about ${clock(job.etaSeconds)} left` : ''}`;
      await new Promise((resolve) => setTimeout(resolve, 2000));
    }
    try {
      const report = await api(`/api/jobs/${jobId}/report`);
      if (token !== state.token) return null;
      state.report = report;
      render();
      void listHistory();
      return report;
    } catch (err) {
      status.textContent = `Report unavailable: ${err.message}`;
      return null;
    }
  }

  async function review(event, action, changes) {
    try {
      const updated = await api(`/api/jobs/${state.jobId}/review`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ eventId: event.id, action, changes }),
      });
      state.report.events = state.report.events.map((item) => (item.id === updated.id ? updated : item));
      render();
    } catch (err) { status.textContent = `Review not saved: ${err.message}`; }
  }

  function editRow(event) {
    const type = el('select', { className: 'sel' }, ...[...new Set([event.type, ...Object.keys(EVENT_NAMES)])].map((value) => el('option', { value, textContent: eventName(value), selected: value === event.type })));
    const team = el('select', { className: 'sel' }, ...[['', 'No team'], ['team-a', teamName('team-a')], ['team-b', teamName('team-b')]]
      .map(([value, label]) => el('option', { value, textContent: label, selected: value === (event.team || '') })));
    const save = el('button', { type: 'button', className: 'btn btn-sm btn-accent', textContent: 'Save' });
    save.addEventListener('click', () => {
      const changes = {};
      if (type.value !== event.type) changes.type = type.value;
      if ((team.value || null) !== (event.team || null)) changes.team = team.value || null;
      if (Object.keys(changes).length) void review(event, 'edit', changes); else render();
    });
    return el('div', { className: 'rp-row' }, type, team, save);
  }

  const section = (title, ...children) => el('details', { className: 'rp-sec', open: true }, el('summary', { textContent: title }), ...children);

  function render() {
    const report = state.report;
    const names = report.match?.teams || {};
    status.textContent = `${clock(report.match?.durationSeconds || 0)} analysed · ${report.match?.calibrated ? 'pitch calibrated' : 'no pitch calibration'} · every number is an estimate`;

    const players = paceRows(report).slice(0, 30);
    const pace = players.length
      ? el('table', { className: 'rp-table' }, el('tr', {}, ...['Player', 'Distance', 'Top km/h', 'Sprints', 'Conf.'].map((h) => el('th', { textContent: h }))),
        ...players.map((p) => {
          const row = el('tr', { className: p.team || '', title: `${p.minutes.toFixed(1)} min tracked · high-speed ${show(p.hsrDistanceM)} m · ± ${show(p.distanceSigmaM)} m` },
            ...[`${p.id}${p.role && p.role !== 'player' ? ` (${p.role})` : ''}`, distanceText(p.distanceM), show(p.topSpeedKmh, 1), String(p.sprints), confidenceLabel(p.confidence)].map((t) => el('td', { textContent: t })));
          row.addEventListener('click', () => onSelectTrack?.(p.id));
          return row;
        }))
      : el('div', { className: 'pop-note', textContent: report.pace?.reason || 'No metric data.' });

    const metrics = metricRows(report);
    const tactics = metrics.length
      ? el('table', { className: 'rp-table' }, el('tr', {}, el('th'), el('th', { textContent: names['team-a'] || 'A' }), el('th', { textContent: names['team-b'] || 'B' })),
        ...metrics.map(([label, ...cells]) => el('tr', {}, el('td', { textContent: label }),
          ...cells.map((c) => el('td', { textContent: c.text, title: `confidence ${confidenceLabel(c.confidence)} (${c.confidence.toFixed(2)})`, className: c.confidence < 0.4 ? 'rp-low' : '' })))))
      : el('div', { className: 'pop-note', textContent: 'Tactical metrics need a pitch calibration and a visible ball.' });

    const events = eventRows(report);
    const list = el('ol', { className: 'rp-events' }, ...events.slice(0, 300).map((event) => {
      const label = el('button', { type: 'button', className: 'rp-link', textContent: `${clock(event.t_video)} ${event.name}${event.team ? ` · ${names[event.team] || event.team}` : ''}` });
      label.addEventListener('click', () => onSeek?.(event.t_video));
      const actions = [['✓', 'confirm', 'Confirm'], ['✗', 'dismiss', 'Dismiss']].map(([icon, action, title]) => {
        const button = el('button', { type: 'button', className: 'btn btn-sm', textContent: icon, title });
        button.addEventListener('click', () => void review(event, action));
        return button;
      });
      const edit = el('button', { type: 'button', className: 'btn btn-sm', textContent: '✎', title: 'Edit' });
      const item = el('li', { className: `rp-event ${event.status}` }, label,
        el('span', { className: 'rp-meta', textContent: `${event.status} · ${event.level} ${Math.round((event.confidence || 0) * 100)}%` }),
        el('span', { className: 'rp-actions' }, ...actions, edit));
      edit.addEventListener('click', () => { edit.disabled = true; item.append(editRow(event)); });
      return item;
    }));
    if (!events.length) list.append(el('li', { className: 'pop-note', textContent: 'No events detected.' }));

    const link = (href, text) => el('a', { className: 'btn btn-sm', href, textContent: text });
    const downloads = el('div', { className: 'rp-row rp-wrap' },
      ...(report.exportFiles || []).map((name) => link(`${apiBase}/api/jobs/${state.jobId}/export/${encodeURIComponent(name)}`, name)),
      link(`${apiBase}/api/jobs/${state.jobId}/dataset`, 'labelled dataset'));

    body.replaceChildren(
      section('Physical (per player)', pace), section('Tactics', tactics),
      section(`Events to review (${events.length})`, list), section('Downloads', downloads),
      section('What not to trust', el('ul', { className: 'rp-notes' }, ...(report.uncertainty || []).map((t) => el('li', { textContent: t })))),
    );
  }

  void listHistory();
  return {
    watch,
    reset() { state.token += 1; state.jobId = null; state.report = null; state.points = []; state.calibrating = false; startButton.textContent = 'Calibrate pitch'; body.replaceChildren(); status.textContent = 'Waiting for analysis…'; calibrationChanged(); },
    isCalibrating: () => state.calibrating,
    points: () => state.points,
    handleOverlayClick(x, y, time) {
      if (!state.calibrating) return false;
      if (!state.points.length) state.frameTime = time;
      state.points = state.points.filter((p) => p.landmark !== landmark.value);
      state.points.push({ landmark: landmark.value, x, y });
      const unused = LANDMARK_OPTIONS.find(([value]) => !state.points.some((p) => p.landmark === value));
      if (unused) landmark.value = unused[0];
      calibrationChanged();
      return true;
    },
  };
}
