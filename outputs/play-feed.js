// Play-by-play: match stats, momentum and commentary from analysed frames plus the user's own tags.

export const TEAMS = ['team-a', 'team-b'];
export const TAG_TYPES = {
  goal: { label: 'Goal', key: 'g' },
  shot: { label: 'Shot', key: 's' },
  corner: { label: 'Corner', key: 'c' },
  foul: { label: 'Foul', key: 'f' },
  yellow: { label: 'Yellow', key: 'y' },
  red: { label: 'Red', key: 'r' },
};

export function createFeed() {
  return { count: 0, held: [[0], [0]], events: [] };
}

/** Read frames added since the last call. `held[team][n]` is frames of possession within the first n frames. */
export function extendFeed(feed, frames) {
  for (; feed.count < frames.length; feed.count += 1) {
    const frame = frames[feed.count];
    TEAMS.forEach((team, i) => feed.held[i].push(feed.held[i][feed.count] + (frame.possession === team ? 1 : 0)));
    for (const event of frame.events || []) feed.events.push(event);
  }
  return feed;
}

const pair = () => [0, 0];

export function matchStats(feed, tags, frameIndex) {
  const upto = Math.max(0, Math.min(feed.count, frameIndex + 1));
  const held = TEAMS.map((_, i) => feed.held[i][upto]);
  const total = held[0] + held[1];
  const stats = { possession: total ? [Math.round((100 * held[0]) / total), 100 - Math.round((100 * held[0]) / total)] : null, passes: pair(), wins: pair(), score: pair() };
  for (const type of Object.keys(TAG_TYPES)) stats[type] = pair();
  for (const event of feed.events) {
    const side = TEAMS.indexOf(event.team);
    if (side < 0 || event.frame > frameIndex) continue;
    if (event.type === 'pass') stats.passes[side] += 1;
    if (event.type === 'turnover') stats.wins[side] += 1;
  }
  for (const tag of tags) {
    const side = TEAMS.indexOf(tag.team);
    if (side >= 0 && tag.frame <= frameIndex && stats[tag.type]) stats[tag.type][side] += 1;
  }
  stats.score = stats.goal.slice();
  return stats;
}

/** Everything worth a line of commentary up to `frameIndex`, newest first. Ordinary short passes only count in the stats. */
export function timeline(feed, tags, frameIndex) {
  const automatic = feed.events.filter((e) => e.frame <= frameIndex && (e.type !== 'pass' || e.long));
  return [...automatic, ...tags.filter((t) => t.frame <= frameIndex).map((t) => ({ ...t, tagged: true }))]
    .sort((a, b) => b.frame - a.frame || Number(Boolean(b.tagged)) - Number(Boolean(a.tagged)));
}

const pick = (lines, seed) => lines[Math.abs(seed) % lines.length];

/** Short label saying how far to trust a line: tags are the viewer's own, the rest are candidates. */
export function certainty(item) {
  if (item.tagged) return 'tagged by you';
  return item.confidence == null ? 'candidate' : `candidate · ${Math.round(item.confidence * 100)}%`;
}

export function commentary(item, names, tags = []) {
  const side = TEAMS.indexOf(item.team);
  const team = names[side] ?? 'Unknown';
  const other = names[1 - side] ?? 'Unknown';
  switch (item.type) {
    case 'goal': {
      const score = TEAMS.map((t) => tags.filter((g) => g.type === 'goal' && g.team === t && g.frame <= item.frame).length);
      return { icon: '⚽', text: `GOAL! ${team} score. ${names[0]} ${score[0]}–${score[1]} ${names[1]}` };
    }
    case 'shot': return { icon: '🎯', text: `Shot by ${team}` };
    case 'corner': return { icon: '🚩', text: `Corner to ${team}` };
    case 'foul': return { icon: '✋', text: `Foul by ${team}` };
    case 'yellow': return { icon: '🟨', text: `Yellow card for ${team}` };
    case 'red': return { icon: '🟥', text: `Red card for ${team}` };
    case 'turnover': return { icon: '🔁', text: pick([`${team} win the ball`, `${team} take over from ${other}`, `${other} lose it, ${team} pounce`], item.frame) };
    case 'pass': return { icon: '↗', text: pick([`Long ball from ${team}`, `${team} go long`, `${team} move it a long way upfield or across`], item.frame) };
    case 'move': return { icon: '🔗', text: `${team} string together ${item.passes} passes` };
    case 'roar': return { icon: '📣', text: item.rise >= 10 ? 'The crowd erupts!' : 'The noise rises around the ground' };
    default: return { icon: '•', text: item.type };
  }
}

/** One value per time bucket, +1 all first team and -1 all second team, over the whole clip so far. */
export function momentum(feed, frameIndex, buckets) {
  const upto = Math.max(0, Math.min(feed.count, frameIndex + 1));
  const size = Math.max(1, Math.ceil(upto / buckets));
  const values = [];
  for (let start = 0; start < upto; start += size) {
    const end = Math.min(upto, start + size);
    const [a, b] = TEAMS.map((_, i) => feed.held[i][end] - feed.held[i][start]);
    values.push((a - b) / (end - start));
  }
  return values;
}
