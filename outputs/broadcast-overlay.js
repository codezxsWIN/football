/**
 * Canvas 2D sports broadcast tactical overlay & live 2D radar renderer.
 * Styled to match the Kestrel (Awwwards) + 21st.dev sports telemetry system:
 * - Live ON-CAMERA movement arrows, km/h speed pills, ground ellipses, pitch trail ribbon,
 *   and dashed distance connectors with metre badges directly on the playing video.
 * - Runs smoothly at 25+ FPS with interactive player hit targets.
 */

import { displayPitchY } from './tracking.js';

export const TEAM_PALETTE = {
  'team-a': { fill: 'rgba(239, 83, 80, 0.28)', stroke: '#ef5350', dot: '#ef5350', text: '#ffffff' },
  home: { fill: 'rgba(239, 83, 80, 0.28)', stroke: '#ef5350', dot: '#ef5350', text: '#ffffff' },
  'team-b': { fill: 'rgba(86, 204, 242, 0.24)', stroke: '#56ccf2', dot: '#56ccf2', text: '#081216' },
  away: { fill: 'rgba(86, 204, 242, 0.24)', stroke: '#56ccf2', dot: '#56ccf2', text: '#081216' },
  goalkeeper: { fill: 'rgba(245, 166, 35, 0.28)', stroke: '#f5a623', dot: '#f5a623', text: '#111416' },
  referee: { fill: 'rgba(180, 190, 196, 0.22)', stroke: '#b4bec4', dot: '#b4bec4', text: '#0a0c0d' },
  unknown: { fill: 'rgba(226, 232, 236, 0.20)', stroke: '#d7e0e5', dot: '#d7e0e5', text: '#0a0c0d' },
};

function drawRoundedRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function drawArrow(ctx, x1, y1, x2, y2, color, lineWidth, headSize) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  const angle = Math.atan2(y2 - y1, x2 - x1);
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - headSize * Math.cos(angle - Math.PI / 6), y2 - headSize * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(x2 - headSize * Math.cos(angle + Math.PI / 6), y2 - headSize * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

/**
 * Draw sports broadcast tactical overlay on video Canvas 2D:
 * - Ground ellipses under players' feet
 * - Live on-camera movement arrows for moving players
 * - Live on-camera speed pills (km/h) for selected + fastest moving players
 * - Live on-camera running trail ribbon behind the selected player
 * - Dashed distance connectors with metre badges
 * Returns clickable player hit targets in video pixel space.
 */
export function drawBroadcastVideoOverlay(ctx, width, height, observations, metrics, {
  overlayStyle = 'broadcast',
  highlightedTrackId = null,
  showHudBar = false,
  showConfidenceWarnings = true,
  pitchOrigin = 'top-left',
  showEllipses = true,
  showConnectors = true,
  showLabels = true,
  showLiveSpeeds = true,
  selectedPixelTrail = null,
} = {}) {
  const hitTargets = [];
  if (!ctx || !width || !height) return { hitTargets };
  const list = Array.isArray(observations) ? observations : [];

  if (overlayStyle === 'boxes') {
    const fontPx = Math.max(14, Math.round(width / 82));
    ctx.font = `600 ${fontPx}px "JetBrains Mono", monospace`;
    for (const det of list) {
      const palette = TEAM_PALETTE[det.team] || TEAM_PALETTE.unknown;
      const isBall = det.class === 'sports ball' || det.class === 'ball';
      const isSelected = highlightedTrackId && (det.id === highlightedTrackId || String(det.trackId) === String(highlightedTrackId));
      ctx.strokeStyle = isSelected ? '#4ce384' : (isBall ? '#ffffff' : palette.stroke);
      ctx.lineWidth = Math.max(isSelected ? 3.4 : 2.0, width / (isSelected ? 460 : 720));
      ctx.strokeRect(...det.box);
      const [bx, by, bw, bh] = det.box;
      if (!isBall && (det.id || det.trackId)) {
        hitTargets.push({ id: det.id || String(det.trackId), cx: bx + bw / 2, cy: by + bh * 0.72, rx: Math.max(24, bw * 0.9), ry: Math.max(24, bh * 0.6) });
      }
      const label = det.displayName || det.id || det.trackId;
      if (showLabels && label != null) {
        const kin = metrics?.playerKinematics?.[det.id];
        const spdTxt = showLiveSpeeds && kin && Number.isFinite(kin.speedKmh) ? ` ${kin.speedKmh.toFixed(0)} km/h` : '';
        ctx.fillStyle = ctx.strokeStyle;
        ctx.fillText(`${label}${spdTxt}`, bx, Math.max(fontPx + 4, by - 6));
      }
    }
    return { hitTargets };
  }

  const kinematics = metrics?.playerKinematics || {};
  const hasKinematics = Object.keys(kinematics).length > 0;
  let activeHighlight = highlightedTrackId;
  if (!activeHighlight && hasKinematics) {
    activeHighlight = Object.keys(kinematics).reduce((best, id) => ((kinematics[id]?.speedKmh || 0) > (kinematics[best]?.speedKmh || 0) ? id : best));
  }

  // 0. Live on-camera running trail ribbon behind the selected player
  if (Array.isArray(selectedPixelTrail) && selectedPixelTrail.length >= 2) {
    for (let i = 1; i < selectedPixelTrail.length; i += 1) {
      const alpha = (i / selectedPixelTrail.length) * 0.78;
      ctx.save();
      ctx.strokeStyle = '#4ce384';
      ctx.globalAlpha = alpha;
      ctx.lineWidth = Math.max(2.2, width / 640);
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(selectedPixelTrail[i - 1][0], selectedPixelTrail[i - 1][1]);
      ctx.lineTo(selectedPixelTrail[i][0], selectedPixelTrail[i][1]);
      ctx.stroke();
      ctx.restore();
    }
  }

  // 1. Ground ellipses + live movement arrows for ALL moving players
  const movingCandidates = [];
  for (const det of list) {
    const [bx, by, bw, bh] = det.box;
    const cx = bx + bw / 2;
    const cy = by + bh;
    const isBall = det.class === 'sports ball' || det.class === 'ball';
    if (isBall) {
      const bcx = bx + bw / 2;
      const bcy = by + bh / 2;
      const br = Math.max(8, bw * 0.58);
      const isPred = det.trackState === 'kalman-predicted';
      ctx.save();
      ctx.beginPath();
      ctx.arc(bcx, bcy, br + 6, 0, Math.PI * 2);
      ctx.strokeStyle = isPred ? 'rgba(245, 166, 35, 0.72)' : 'rgba(255, 255, 255, 0.85)';
      ctx.lineWidth = Math.max(1.8, width / 760);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(bcx, bcy, br, 0, Math.PI * 2);
      ctx.fillStyle = isPred ? 'rgba(245, 166, 35, 0.55)' : 'rgba(255, 255, 255, 0.78)';
      ctx.fill();
      ctx.strokeStyle = '#0a0c0d';
      ctx.lineWidth = Math.max(1.5, width / 900);
      ctx.stroke();
      if (showLabels) {
        const bSpd = Number.isFinite(metrics?.ballSpeedKmh) ? ` ${Math.round(metrics.ballSpeedKmh)} km/h` : '';
        const bTxt = `BALL${bSpd}`;
        const bFont = Math.max(12, Math.round(width / 108));
        ctx.font = `700 ${bFont}px "JetBrains Mono", monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const tw = ctx.measureText(bTxt).width + 14;
        const bhBox = Math.max(20, bFont * 1.55);
        drawRoundedRect(ctx, bcx - tw / 2, Math.max(8, bcy - br - bhBox - 8), tw, bhBox, 5);
        ctx.fillStyle = 'rgba(10, 12, 13, 0.90)';
        ctx.fill();
        ctx.strokeStyle = isPred ? '#f5a623' : '#ffffff';
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.fillStyle = isPred ? '#f5a623' : '#ffffff';
        ctx.fillText(bTxt, bcx, Math.max(8, bcy - br - bhBox - 8) + bhBox / 2 + 0.5);
      }
      ctx.restore();
      continue;
    }

    const pid = det.id || (det.trackId != null ? String(det.trackId) : null);
    const isSelected = Boolean(activeHighlight && pid && pid === String(activeHighlight));
    const palette = TEAM_PALETTE[det.team] || TEAM_PALETTE.unknown;
    const rx = Math.max(15, bw * (isSelected ? 0.80 : 0.62));
    const ry = Math.max(6, rx * 0.35);

    if (pid) {
      hitTargets.push({
        id: pid,
        cx,
        cy: by + bh * 0.72,
        rx: Math.max(rx * 1.65, width * 0.018),
        ry: Math.max(bh * 0.80, height * 0.055),
      });
    }

    // Live movement arrow on grass for every moving player (>= 2.2 km/h)
    const kin = pid ? kinematics[pid] : null;
    if (showLiveSpeeds && kin && Number.isFinite(kin.speedKmh)) {
      const spdMps = Math.hypot(kin.vx || 0, kin.vy || 0);
      if (spdMps >= 0.6) {
        const ux = kin.vx / spdMps;
        const uy = (pitchOrigin === 'bottom-left' ? -kin.vy : kin.vy) / spdMps;
        const maxLen = isSelected ? width * 0.11 : width * 0.055;
        const minLen = isSelected ? width * 0.032 : width * 0.016;
        const len = Math.min(maxLen, Math.max(minLen, spdMps * (width / (isSelected ? 75 : 135))));
        const ex = cx + ux * len;
        const ey = cy + uy * len * 0.52;
        drawArrow(
          ctx, cx, cy, ex, ey,
          isSelected ? '#ffffff' : palette.stroke,
          Math.max(isSelected ? 2.4 : 1.5, width / (isSelected ? 580 : 980)),
          Math.max(isSelected ? 9 : 6, width / (isSelected ? 135 : 220)),
        );
      }
      if (!isSelected && kin.speedKmh >= 4.0) {
        movingCandidates.push({ det, pid, speedKmh: kin.speedKmh, palette, cx, by });
      }
    }

    if (showEllipses || isSelected) {
      ctx.save();
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.fillStyle = isSelected ? 'rgba(76, 227, 132, 0.24)' : palette.fill;
      ctx.fill();
      ctx.strokeStyle = isSelected ? '#4ce384' : palette.stroke;
      ctx.lineWidth = Math.max(isSelected ? 3.0 : 2.0, width / (isSelected ? 460 : 760));
      ctx.stroke();
      ctx.restore();
    }

    // Uncalibrated clips have no speed pills, so tag each marked player with its track number.
    if (showLabels && !hasKinematics && pid && !isSelected) {
      ctx.save();
      ctx.font = `700 ${Math.max(11, Math.round(width / 130))}px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.lineWidth = 3;
      ctx.strokeStyle = 'rgba(10, 12, 13, 0.9)';
      ctx.fillStyle = palette.stroke;
      const tag = det.displayName || pid.replace(/^P0*/, '');
      ctx.strokeText(tag, cx, cy + ry + 2);
      ctx.fillText(tag, cx, cy + ry + 2);
      ctx.restore();
    }
  }

  // 2. Dashed distance connectors + crisp dark metre badges
  const placedBoxes = [];
  const primaryTeamShape = metrics?.teamB || metrics?.teamA || null;
  if (showConnectors && primaryTeamShape?.backLineConnectors?.length) {
    const badgeFontPx = Math.max(13, Math.round(width / 96));
    ctx.save();
    ctx.font = `600 ${badgeFontPx}px "JetBrains Mono", monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const conn of primaryTeamShape.backLineConnectors) {
      if (!conn.fromPixel || !conn.toPixel) continue;
      const [x1, y1] = conn.fromPixel;
      const [x2, y2] = conn.toPixel;
      ctx.save();
      ctx.setLineDash([Math.max(7, width / 160), Math.max(6, width / 180)]);
      ctx.strokeStyle = 'rgba(232, 244, 248, 0.78)';
      ctx.lineWidth = Math.max(1.8, width / 740);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.restore();

      const mx = (x1 + x2) / 2;
      let my = (y1 + y2) / 2;
      const label = `${Math.round(conn.distanceMetres)} m`;
      const tw = ctx.measureText(label).width;
      const padX = Math.max(9, badgeFontPx * 0.6);
      const pillW = tw + padX * 2;
      const pillH = Math.max(22, badgeFontPx * 1.65);
      for (const prev of placedBoxes) {
        if (Math.abs(mx - prev.x) < (pillW + prev.w) * 0.52 && Math.abs(my - prev.y) < (pillH + prev.h) * 0.58) {
          my -= pillH + 6;
        }
      }
      placedBoxes.push({ x: mx, y: my, w: pillW, h: pillH });
      drawRoundedRect(ctx, mx - pillW / 2, my - pillH / 2, pillW, pillH, 6);
      ctx.fillStyle = 'rgba(10, 12, 13, 0.90)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(76, 227, 132, 0.45)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.fillStyle = '#4ce384';
      ctx.fillText(label, mx, my + 0.5);
    }
    ctx.restore();
  }

  // 3. Selected player pill (Name + live km/h speed right on camera!)
  if (activeHighlight && showLabels) {
    const target = list.find((d) => d.id === activeHighlight || String(d.trackId) === String(activeHighlight));
    if (target) {
      const name = target.displayName || target.id || `T${target.trackId}`;
      const kin = kinematics[target.id];
      const spdPart = showLiveSpeeds && kin && Number.isFinite(kin.speedKmh) ? ` · ${kin.speedKmh.toFixed(1)} km/h` : '';
      const fullLabel = `${name}${spdPart}`;
      const [bx, by, bw] = target.box;
      const cx = bx + bw / 2;
      const pillFontPx = Math.max(14, Math.round(width / 86));
      ctx.save();
      ctx.font = `700 ${pillFontPx}px "Space Grotesk", system-ui, sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const tw = ctx.measureText(fullLabel).width;
      const padX = Math.max(12, pillFontPx * 0.72);
      const pillW = tw + padX * 2;
      const pillH = Math.max(28, pillFontPx * 1.75);
      const pillY = Math.max(10, by - pillH - 10);
      placedBoxes.push({ x: cx, y: pillY + pillH / 2, w: pillW, h: pillH });
      drawRoundedRect(ctx, cx - pillW / 2, pillY, pillW, pillH, 6);
      ctx.fillStyle = 'rgba(10, 12, 13, 0.94)';
      ctx.fill();
      ctx.strokeStyle = '#4ce384';
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.fillStyle = '#f2f6f4';
      ctx.fillText(fullLabel, cx, pillY + pillH / 2 + 0.5);
      ctx.restore();
    }
  }

  // 4. Live ON-CAMERA speed tags on the top 6 fastest moving players (non-overlapping!)
  if (showLiveSpeeds && showLabels && movingCandidates.length) {
    movingCandidates.sort((a, b) => b.speedKmh - a.speedKmh);
    const fontPx = Math.max(12, Math.round(width / 108));
    ctx.save();
    ctx.font = `600 ${fontPx}px "JetBrains Mono", monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    let drawn = 0;
    for (const c of movingCandidates) {
      if (drawn >= 6) break;
      const txt = `${c.speedKmh.toFixed(0)} km/h`;
      const tw = ctx.measureText(txt).width;
      const padX = Math.max(8, fontPx * 0.55);
      const pillW = tw + padX * 2;
      const pillH = Math.max(20, fontPx * 1.55);
      const py = Math.max(10, c.by - pillH - 6);
      const cyMid = py + pillH / 2;
      const overlaps = placedBoxes.some((b) => Math.abs(c.cx - b.x) < (pillW + b.w) * 0.54 && Math.abs(cyMid - b.y) < (pillH + b.h) * 0.62);
      if (overlaps) continue;
      placedBoxes.push({ x: c.cx, y: cyMid, w: pillW, h: pillH });
      drawRoundedRect(ctx, c.cx - pillW / 2, py, pillW, pillH, 5);
      ctx.fillStyle = 'rgba(10, 12, 13, 0.86)';
      ctx.fill();
      ctx.strokeStyle = c.speedKmh >= 20 ? '#f5a623' : c.palette.stroke;
      ctx.lineWidth = 1.1;
      ctx.stroke();
      ctx.fillStyle = c.speedKmh >= 20 ? '#f5a623' : '#eef3f1';
      ctx.fillText(txt, c.cx, cyMid + 0.5);
      drawn += 1;
    }
    ctx.restore();
  }

  if (showHudBar) {
    const barH = Math.max(48, Math.round(height * 0.08));
    ctx.save();
    ctx.fillStyle = 'rgba(10, 12, 13, 0.88)';
    ctx.fillRect(0, 0, width, barH);
    ctx.fillStyle = '#f2f6f4';
    ctx.font = `600 ${Math.round(barH * 0.36)}px "Space Grotesk", system-ui, sans-serif`;
    ctx.textBaseline = 'middle';
    const lh = primaryTeamShape ? `${primaryTeamShape.lineHeightMetres.toFixed(1)} m` : 'n/a';
    const flag = showConfidenceWarnings && metrics?.confidence === 'low' ? ' *' : '';
    ctx.fillText(`LINE HEIGHT ${lh}${flag}`, 24, barH / 2);
    ctx.restore();
  }

  return { hitTargets };
}

/**
 * Draw Kestrel-inspired dark slate tactical 2D radar pitch (#111618).
 */
export function drawRadarPitchCanvas(canvas, {
  pitch = [105, 68],
  origin = 'top-left',
  markers = [],
  references = [],
  trailSegments = [],
  selectedTrackId = null,
  offsideLineX = null,
} = {}) {
  if (!canvas) return [];
  const ctx = canvas.getContext('2d');
  if (!ctx) return [];
  const W = canvas.width;
  const H = canvas.height;
  const padX = Math.round(W * 0.032);
  const padY = Math.round(H * 0.048);
  const pw = W - padX * 2;
  const ph = H - padY * 2;
  const toX = (mx) => padX + (mx / pitch[0]) * pw;
  const toY = (my) => padY + (displayPitchY(my, pitch[1], origin) / pitch[1]) * ph;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#111618';
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = 'rgba(76, 227, 132, 0.024)';
  const stripeW = pw / 10;
  for (let i = 0; i < 10; i += 2) ctx.fillRect(padX + i * stripeW, padY, stripeW, ph);

  ctx.strokeStyle = 'rgba(220, 232, 228, 0.24)';
  ctx.lineWidth = Math.max(1.2, W / 540);
  ctx.strokeRect(padX, padY, pw, ph);
  ctx.beginPath();
  ctx.moveTo(padX + pw / 2, padY);
  ctx.lineTo(padX + pw / 2, padY + ph);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(padX + pw / 2, padY + ph / 2, (9.15 / pitch[1]) * ph, 0, Math.PI * 2);
  ctx.stroke();

  const penW = (16.5 / pitch[0]) * pw;
  const penH = (40.3 / pitch[1]) * ph;
  const sixW = (5.5 / pitch[0]) * pw;
  const sixH = (18.3 / pitch[1]) * ph;
  ctx.strokeRect(padX, padY + (ph - penH) / 2, penW, penH);
  ctx.strokeRect(padX, padY + (ph - sixH) / 2, sixW, sixH);
  ctx.strokeRect(padX + pw - penW, padY + (ph - penH) / 2, penW, penH);
  ctx.strokeRect(padX + pw - sixW, padY + (ph - sixH) / 2, sixW, sixH);

  if (Number.isFinite(offsideLineX)) {
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = 'rgba(76, 227, 132, 0.72)';
    ctx.lineWidth = 1.4;
    const ox = toX(offsideLineX);
    ctx.beginPath();
    ctx.moveTo(ox, padY);
    ctx.lineTo(ox, padY + ph);
    ctx.stroke();
    ctx.restore();
  }

  for (const seg of trailSegments) {
    if (!seg.points || seg.points.length < 2) continue;
    const pts = seg.points;
    for (let i = 1; i < pts.length; i += 1) {
      const alpha = (i / pts.length) * (seg.isSelected ? 0.72 : 0.30);
      ctx.save();
      ctx.strokeStyle = seg.color || '#4ce384';
      ctx.globalAlpha = alpha;
      ctx.lineWidth = seg.isSelected ? 2.0 : 1.2;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(toX(pts[i - 1][1]), toY(pts[i - 1][2]));
      ctx.lineTo(toX(pts[i][1]), toY(pts[i][2]));
      ctx.stroke();
      ctx.restore();
    }
  }

  for (const ref of references) {
    const cx = toX(ref.x);
    const cy = toY(ref.y);
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, Math.max(6.5, W / 96), 0, Math.PI * 2);
    ctx.strokeStyle = ref.team === 'home' ? 'rgba(86, 204, 242, 0.45)' : 'rgba(239, 83, 80, 0.50)';
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.restore();
  }

  const hitTargets = [];
  for (const m of markers) {
    const cx = toX(m.x);
    const cy = toY(m.y);
    const isSelected = Boolean(selectedTrackId && m.id === selectedTrackId);
    const r = m.isBall ? Math.max(4, W / 170) : Math.max(isSelected ? 8.5 : 6.5, W / (isSelected ? 76 : 98));
    const palette = TEAM_PALETTE[m.team] || TEAM_PALETTE.unknown;

    ctx.save();
    if (isSelected) {
      ctx.beginPath();
      ctx.arc(cx, cy, r + 4.5, 0, Math.PI * 2);
      ctx.strokeStyle = '#4ce384';
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = m.isBall ? '#ffffff' : palette.dot;
    ctx.fill();
    ctx.strokeStyle = '#0a0c0d';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();

    if (m.label) {
      ctx.save();
      ctx.font = `700 ${Math.max(8, Math.round(r * 0.95))}px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = m.isBall ? '#0a0c0d' : palette.text;
      ctx.fillText(String(m.label), cx, cy + 0.5);
      ctx.restore();
    }
    if (!m.isBall && m.id) hitTargets.push({ id: m.id, cx, cy, r: Math.max(14, r + 8) });
  }
  return hitTargets;
}

/**
 * Draw 21st.dev Hover-Trace style telemetry bar chart on Canvas 2D.
 * Downsamples cleanly when a sequence has hundreds of frames (e.g. 375-frame 15s clip).
 */
export function drawTelemetryChart(canvas, points, {
  currentIndex = -1,
  minValue = 0,
  maxValue = null,
  accent = '#4ce384',
  unit = '',
} = {}) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const valid = (Array.isArray(points) ? points : []).filter((p) => Number.isFinite(p?.value));
  if (!valid.length) {
    ctx.fillStyle = '#6c777e';
    ctx.font = '500 11px "Space Grotesk", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Awaiting projected frames', W / 2, H / 2);
    return;
  }

  // Downsample into at most 64 crisp bars for long clips so bars stay sharp & readable
  const maxBars = 64;
  let displayPts = valid;
  if (valid.length > maxBars) {
    const step = valid.length / maxBars;
    displayPts = [];
    for (let b = 0; b < maxBars; b += 1) {
      const start = Math.floor(b * step);
      const end = Math.max(start + 1, Math.floor((b + 1) * step));
      const slice = valid.slice(start, end);
      const avg = slice.reduce((acc, s) => acc + s.value, 0) / slice.length;
      displayPts.push({ frameIndex: slice[Math.floor(slice.length / 2)].frameIndex, startFrame: slice[0].frameIndex, endFrame: slice[slice.length - 1].frameIndex, value: avg });
    }
  }

  const padL = 8, padR = 8, padT = 10, padB = 8;
  const cw = W - padL - padR;
  const ch = H - padT - padB;
  const vals = displayPts.map((p) => p.value);
  const lo = Math.min(minValue, ...vals);
  const hi = Math.max(maxValue ?? (Math.max(...vals) * 1.15), lo + 1);
  const slotW = cw / Math.max(1, displayPts.length);
  const barW = Math.max(3, Math.min(18, slotW * 0.66));

  let activePt = displayPts[0];
  let activeX = padL;
  let activeY = padT + ch;
  let bestDist = Infinity;

  displayPts.forEach((pt, idx) => {
    const x = padL + idx * slotW + (slotW - barW) / 2;
    const norm = Math.max(0.06, (pt.value - lo) / (hi - lo));
    const bh = norm * ch;
    const y = padT + ch - bh;
    const d = pt.startFrame != null
      ? (currentIndex >= pt.startFrame && currentIndex <= pt.endFrame ? 0 : Math.abs(pt.frameIndex - currentIndex))
      : Math.abs(pt.frameIndex - currentIndex);
    if (d < bestDist) {
      bestDist = d;
      activePt = pt;
      activeX = x + barW / 2;
      activeY = y;
    }
    const isCurrent = d === 0 || (currentIndex >= 0 && pt === activePt && d <= 2);
    ctx.fillStyle = isCurrent ? accent : 'rgba(76, 227, 132, 0.22)';
    drawRoundedRect(ctx, x, y, barW, bh, 2);
    ctx.fill();
  });

  if (currentIndex >= 0 && activePt) {
    // Re-highlight active bar crisply
    const idx = displayPts.indexOf(activePt);
    if (idx >= 0) {
      const x = padL + idx * slotW + (slotW - barW) / 2;
      const norm = Math.max(0.06, (activePt.value - lo) / (hi - lo));
      const bh = norm * ch;
      const y = padT + ch - bh;
      ctx.fillStyle = accent;
      drawRoundedRect(ctx, x, y, barW, bh, 2);
      ctx.fill();
      activeX = x + barW / 2;
      activeY = y;
    }

    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(76, 227, 132, 0.55)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, activeY);
    ctx.lineTo(W - padR, activeY);
    ctx.stroke();
    ctx.restore();

    const lbl = `${activePt.value.toFixed(1)} ${unit}`.trim();
    ctx.save();
    ctx.font = '600 10px "JetBrains Mono", monospace';
    const tw = ctx.measureText(lbl).width + 12;
    const bx = Math.min(W - padR - tw, Math.max(padL, activeX - tw / 2));
    const by = Math.max(2, activeY - 18);
    drawRoundedRect(ctx, bx, by, tw, 15, 4);
    ctx.fillStyle = accent;
    ctx.fill();
    ctx.fillStyle = '#0a0c0d';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(lbl, bx + tw / 2, by + 8);
    ctx.restore();
  }
}
