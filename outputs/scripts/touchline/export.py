"""Exports: JSON, CSV, Parquet, kloppy (Metrica raw CSV), floodlight XY arrays and a PDF report.

Positions are metres on the 105 x 68 pitch, origin bottom-left. Automatic events are candidates
until reviewed. Missing report sections and unprojected matches are reported, never filled in.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterator
from xml.sax.saxutils import escape

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from reportlab.graphics.shapes import Drawing, Line, Rect
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .schema import PITCH_LENGTH, PITCH_WIDTH, TEAMS, Frame, Match, match_clock

CHUNK_ROWS = 50_000
METRICA_FPS = 25  # kloppy assumes this rate for Metrica CSV, whatever the Time column says
SIDES = {"team-a": "Home", "team-b": "Away"}

TRACKING_SCHEMA = pa.schema([
    ("period", pa.int16()), ("frame", pa.int64()), ("time", pa.float64()), ("id", pa.string()),
    ("team", pa.string()), ("role", pa.string()), ("x", pa.float64()), ("y", pa.float64()),
    ("sigma", pa.float64()), ("confidence", pa.float64()), ("observed", pa.bool_()),
    ("shot", pa.string()), ("live", pa.bool_()),
])
EVENT_SCHEMA = pa.schema([
    ("id", pa.string()), ("type", pa.string()), ("frame", pa.int64()), ("t_video", pa.float64()),
    ("t_match", pa.string()), ("team", pa.string()), ("player_id", pa.string()), ("confidence", pa.float64()),
    ("status", pa.string()), ("review_action", pa.string()), ("reviewer", pa.string()),
    ("reviewed_at", pa.string()), ("review_note", pa.string()), ("original", pa.string()),
    ("sources", pa.string()), ("evidence", pa.string()), ("created_at", pa.string()),
])
STAT_KEYS = (
    "minutes", "distanceM", "distanceSigmaM", "topSpeedKmh", "meanSpeedKmh", "sprints", "sprintDistanceM",
    "hsrDistanceM", "accelerations", "decelerations", "coverage", "gapSeconds", "invalidSamples", "confidence",
)


class ExportSkipped(Exception):
    """A format cannot be produced from this input; the message is the reason."""


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(data, path: Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(_json_safe(data), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return path


def export_report_json(report: dict, path: Path) -> Path:
    return _write_json(report, path)


# --- tracking CSV / Parquet -------------------------------------------------------------------

def _tracking_rows(match: Match) -> Iterator[tuple]:
    for f in match.frames:
        for p in f.players:
            x, y = p.xy if p.xy is not None else (None, None)
            yield (f.period, f.index, f.time, p.id, p.team, p.role, x, y, p.sigma, p.confidence, p.observed,
                   f.shot, f.live)
        ball = f.ball
        if ball is not None:
            x, y = ball.xy if ball.xy is not None else (None, None)
            yield (f.period, f.index, f.time, "ball", None, "ball", x, y, ball.sigma, ball.confidence,
                   ball.state == "observed", f.shot, f.live)


def _arrow_table(columns, schema: pa.Schema) -> pa.Table:
    arrays = [pa.array(column, type=field.type, from_pandas=True) for column, field in zip(columns, schema)]
    return pa.Table.from_arrays(arrays, schema=schema)


def export_tracking(match: Match, csv_path: Path, parquet_path: Path, chunk_rows: int = CHUNK_ROWS) -> list[Path]:
    """One row per player or ball per frame, streamed in chunks to both files."""
    rows = _tracking_rows(match)
    options = pacsv.WriteOptions(quoting_header="none")
    with pq.ParquetWriter(str(parquet_path), TRACKING_SCHEMA, compression="zstd") as parquet, \
            pacsv.CSVWriter(str(csv_path), TRACKING_SCHEMA, write_options=options) as text:
        while chunk := list(itertools.islice(rows, chunk_rows)):
            table = _arrow_table(zip(*chunk), TRACKING_SCHEMA)
            parquet.write_table(table)
            text.write_table(table)
    return [Path(csv_path), Path(parquet_path)]


# --- events and players -----------------------------------------------------------------------

def _text(value) -> str | None:
    return None if value is None else str(value)


def _event_row(event: dict) -> tuple:
    review = event.get("review") or {}
    original = review.get("original")
    return (
        _text(event.get("id")), _text(event.get("type")), event.get("frame"), event.get("t_video"),
        _text(event.get("t_match")), _text(event.get("team")), _text(event.get("player_id")),
        event.get("confidence"), _text(event.get("status")), _text(review.get("action")),
        _text(review.get("reviewer")), _text(review.get("decided_at")), _text(review.get("note")),
        json.dumps(_json_safe(original)) if original else None,
        ";".join(str(s) for s in event.get("sources") or []),
        json.dumps(_json_safe(event.get("evidence") or {})), _text(event.get("created_at")),
    )


def export_events(events: list[dict], csv_path: Path, parquet_path: Path) -> list[Path]:
    columns = list(zip(*map(_event_row, events))) or [()] * len(EVENT_SCHEMA)
    table = _arrow_table(columns, EVENT_SCHEMA)
    pq.write_table(table, str(parquet_path), compression="zstd")
    pacsv.write_csv(table, str(csv_path), pacsv.WriteOptions(quoting_header="none"))
    return [Path(csv_path), Path(parquet_path)]


def _unavailable(section, name: str) -> str | None:
    if not section:
        return f"the report has no {name} section"
    if section.get("available") is False:
        return section.get("reason") or "no reason given"
    return None


def export_players(report: dict, path: Path) -> Path:
    """Whole-match pace statistics, one row per player (periods and blocks stay in report.json)."""
    pace = report.get("pace")
    reason = _unavailable(pace, "pace") or (None if pace.get("players") else "the pace section lists no players")
    if reason:
        raise ExportSkipped(reason)
    players = pace["players"]
    bands = list(dict.fromkeys(k for p in players for k in (p.get("overall") or {}).get("speedBandsSeconds") or {}))
    zones = ("defensive", "middle", "attacking")
    header = ["id", "team", "role", "jerseyNumber", "jerseyConfidence", "name", *STAT_KEYS, *(f"speedBandSeconds_{b}" for b in bands),
              *(f"zoneDistanceM_{z}" for z in zones),
              "fatigueTrendPercentPer15Min", "fatigueConfidence", "fatigueNote"]
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for p in players:
            stats, fatigue = p.get("overall") or {}, p.get("fatigue") or {}
            writer.writerow(_json_safe([
                p.get("id"), p.get("team"), p.get("role"), p.get("jerseyNumber"), p.get("jerseyConfidence"), p.get("name"),
                *(stats.get(k) for k in STAT_KEYS),
                *((stats.get("speedBandsSeconds") or {}).get(b) for b in bands),
                *((stats.get("zoneDistanceM") or {}).get(z) for z in zones),
                fatigue.get("trendPercentPer15Min"), fatigue.get("confidence"), fatigue.get("note"),
            ]))
    return path


# --- kloppy and floodlight --------------------------------------------------------------------

def _roster(match: Match) -> tuple[dict[str, list[str]], int]:
    """Projected team players, each track id under its most frequent team. Also the excluded id count."""
    labels: dict[str, Counter] = {}
    projected: set[str] = set()
    for frame in match.frames:
        for p in frame.players:
            labels.setdefault(p.id, Counter())[p.team if p.team in TEAMS and p.on_field else None] += 1
            if p.xy is not None:
                projected.add(p.id)
    roster: dict[str, list[str]] = {team: [] for team in TEAMS}
    for player_id, counts in labels.items():
        team = max(counts, key=lambda label: (counts[label], label is not None))
        if team and player_id in projected:
            roster[team].append(player_id)
    return roster, len(labels) - sum(map(len, roster.values()))


def _positions_roster(match: Match) -> tuple[dict[str, list[str]], int]:
    if not match.frames:
        raise ExportSkipped("the match has no frames")
    if not match.calibrated:
        raise ExportSkipped("the match is not calibrated, so there are no pitch positions")
    roster, excluded = _roster(match)
    if not any(roster.values()):
        raise ExportSkipped("no team player has a projected pitch position")
    return roster, excluded


def _metrica_timeline(match: Match) -> Iterator[tuple[int, int, Frame]]:
    """(period, frame number, source frame) on a 25 Hz clock, using the nearest source frame."""
    tolerance = 0.5 / (match.fps or METRICA_FPS) + 1e-6
    last = 0
    for period, group in itertools.groupby(match.frames, key=lambda f: f.period):
        frames = list(group)
        first = round(frames[0].time * METRICA_FPS)
        shift = max(0, last - first)  # frame numbers must keep increasing across periods
        cursor = 0
        for tick in range(first, round(frames[-1].time * METRICA_FPS) + 1):
            moment = tick / METRICA_FPS
            while cursor + 1 < len(frames) and abs(frames[cursor + 1].time - moment) <= abs(frames[cursor].time - moment):
                cursor += 1
            if abs(frames[cursor].time - moment) <= tolerance:  # leave real gaps out
                last = tick + 1 + shift
                yield period, last, frames[cursor]


def _metrica_header(side: str, jerseys: list[int]) -> str:
    names = [cell for _ in jerseys for cell in (side, "")]
    numbers = [cell for j in jerseys for cell in (str(j), "")]
    labels = [cell for j in jerseys for cell in (f"Player{j}", "")]
    rows = (
        ["", "", "", *names, "", ""] if names else ["", "", "", side, ""],  # kloppy reads column 4
        ["", "", "", *numbers, "", ""],
        ["Period", "Frame", "Time [s]", *labels, "Ball", ""],
    )
    return "".join(",".join(row) + "\n" for row in rows)


def _metrica_xy(xy) -> tuple[str, str]:
    if xy is None:
        return "NaN", "NaN"
    return f"{xy[0] / PITCH_LENGTH:.5f}", f"{1 - xy[1] / PITCH_WIDTH:.5f}"


def export_kloppy(match: Match, out_dir: Path) -> list[Path]:
    """Metrica Sports raw tracking CSV (Home and Away), loadable with kloppy.metrica.load_tracking_csv."""
    roster, excluded = _positions_roster(match)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jerseys, slots, start = {}, {}, 1
    for team in TEAMS:
        jerseys[team] = list(range(start, start + len(roster[team])))
        slots.update({player_id: (team, slot) for slot, player_id in enumerate(roster[team])})
        start += len(roster[team])
    paths = {team: out_dir / f"kloppy_metrica_{SIDES[team].lower()}.csv" for team in TEAMS}
    samples, interpolated, confidence = Counter(), Counter(), Counter()
    with paths["team-a"].open("w", encoding="ascii", newline="") as home, \
            paths["team-b"].open("w", encoding="ascii", newline="") as away:
        handles = {"team-a": home, "team-b": away}
        for team, handle in handles.items():
            handle.write(_metrica_header(SIDES[team], jerseys[team]))
        for period, number, frame in _metrica_timeline(match):
            cells = {team: ["NaN"] * (2 * len(roster[team])) for team in TEAMS}
            for p in frame.players:
                if p.xy is None or p.id not in slots:
                    continue
                team, slot = slots[p.id]
                cells[team][2 * slot:2 * slot + 2] = _metrica_xy(p.xy)
                samples[p.id] += 1
                interpolated[p.id] += not p.observed
                confidence[p.id] += p.confidence
            head = [str(period), str(number), f"{number / METRICA_FPS:.2f}"]
            ball = _metrica_xy(frame.ball.xy if frame.ball else None)
            for team, handle in handles.items():
                handle.write(",".join([*head, *cells[team], *ball]) + "\n")
    info = _write_json({
        "format": "Metrica Sports raw tracking CSV",
        "load": "kloppy.metrica.load_tracking_csv(home_data=..., away_data=...)",
        "frameRate": METRICA_FPS, "sourceFrameRate": match.fps,
        "resampled": abs(match.fps - METRICA_FPS) > 1e-3,
        "coordinates": "normalised 0..1, y from the top: x_m = x * 105, y_m = (1 - y) * 68 (origin bottom-left)",
        "kloppyNote": "kloppy flips y when loading Metrica CSV, so on loaded data use x_m = x * 105 and "
                      "y_m = y * 68. kloppy labels that axis top-to-bottom, so converting to another kloppy "
                      "coordinate system mirrors the pitch width.",
        "teams": {SIDES[team]: match.team_names.get(team, team) for team in TEAMS},
        "players": [
            {"team": team, "side": SIDES[team], "playerId": player_id, "jersey": jersey,
             "kloppyId": f"{SIDES[team].lower()}_{jersey}", "samples": samples[player_id],
             "interpolatedSamples": interpolated[player_id],
             "meanConfidence": round(confidence[player_id] / samples[player_id], 3) if samples[player_id] else None}
            for team in TEAMS for player_id, jersey in zip(roster[team], jerseys[team])
        ],
        "excludedTrackIds": excluded,
        "notes": [
            "Jersey numbers are synthetic column numbers, not shirt numbers.",
            "Per-sample confidence, uncertainty and the interpolated flag are only in tracking.csv/parquet.",
            "Referees, staff and players without a team are not included.",
            "Frame numbers follow a 25 Hz clock: video seconds are about (Frame - 1) / 25.",
        ],
    }, out_dir / "kloppy_metrica_info.json")
    return [paths["team-a"], paths["team-b"], info]


FLOODLIGHT_README = """# floodlight XY export

Checked by loading it with floodlight 1.2.0 (pitch, XY and DistanceModel).

`floodlight_xy.npz` holds, for each period N:

| key | shape | content |
| --- | --- | --- |
| `team-a_pN`, `team-b_pN` | (frames, 2 * players) | x0, y0, x1, y1, ... in metres, NaN when missing |
| `ball_pN` | (frames, 2) | ball x, y |
| `<object>_pN_confidence`, `<team>_pN_sigma` | (frames, players) | detection confidence, 1-sigma position error (m) |
| `frame_pN`, `time_pN` | (frames,) | source frame index and video time (s) |

Column order follows `teamsheet` in `floodlight_meta.json`. Origin is bottom-left, x along the 105 m length.
Player ids are tracker ids and may split or swap. Positions include interpolated samples.

Building floodlight objects:

```python
import json
import numpy as np
from floodlight.core.pitch import Pitch
from floodlight.core.xy import XY

meta = json.load(open("floodlight_meta.json", encoding="utf-8"))
data = np.load("floodlight_xy.npz")
pitch = Pitch(xlim=(0, 105), ylim=(0, 68), unit="m", boundaries="fixed", length=105, width=68, sport="football")
home = XY(xy=data["team-a_p1"], framerate=meta["framerate"])
away = XY(xy=data["team-b_p1"], framerate=meta["framerate"])
ball = XY(xy=data["ball_p1"], framerate=meta["framerate"])
```

`framerate` assumes consecutive rows are 1 / framerate apart; check `time_pN` for gaps.
"""


def export_floodlight(match: Match, out_dir: Path) -> list[Path]:
    """floodlight's XY layout as numpy arrays, with pitch, frame rate and player order in JSON."""
    roster, excluded = _positions_roster(match)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slots = {player_id: (team, slot) for team in TEAMS for slot, player_id in enumerate(roster[team])}
    arrays = {}
    for period in match.periods():
        frames = [f for f in match.frames if f.period == period]
        count = len(frames)
        xy = {t: np.full((count, 2 * len(roster[t])), np.nan, np.float32) for t in TEAMS}
        conf = {t: np.full((count, len(roster[t])), np.nan, np.float32) for t in TEAMS}
        sigma = {t: np.full((count, len(roster[t])), np.nan, np.float32) for t in TEAMS}
        ball = np.full((count, 2), np.nan, np.float32)
        ball_conf = np.full((count, 1), np.nan, np.float32)
        for row, frame in enumerate(frames):
            for p in frame.players:
                if p.xy is None or p.id not in slots:
                    continue
                team, slot = slots[p.id]
                xy[team][row, 2 * slot:2 * slot + 2] = p.xy
                conf[team][row, slot] = p.confidence
                if p.sigma is not None:
                    sigma[team][row, slot] = p.sigma
            if frame.ball is not None and frame.ball.xy is not None:
                ball[row] = frame.ball.xy
                ball_conf[row] = frame.ball.confidence
        for team in TEAMS:
            arrays.update({f"{team}_p{period}": xy[team], f"{team}_p{period}_confidence": conf[team],
                           f"{team}_p{period}_sigma": sigma[team]})
        arrays.update({
            f"ball_p{period}": ball, f"ball_p{period}_confidence": ball_conf,
            f"frame_p{period}": np.array([f.index for f in frames], np.int64),
            f"time_p{period}": np.array([f.time for f in frames], np.float64),
        })
    data_path = out_dir / "floodlight_xy.npz"
    np.savez_compressed(data_path, **arrays)

    def direction(team: str, period: int) -> dict:
        sign, confidence = match.attack_direction(team, period)
        return {"direction": "lr" if sign > 0 else "rl", "confidence": round(confidence, 3)}

    meta_path = _write_json({
        "verifiedWithFloodlight": "1.2.0",
        "pitch": {"xlim": [0, PITCH_LENGTH], "ylim": [0, PITCH_WIDTH], "unit": "m",
                  "length": PITCH_LENGTH, "width": PITCH_WIDTH, "origin": "bottom-left"},
        "framerate": match.fps,
        "periods": match.periods(),
        "teamsheet": {
            team: {"name": match.team_names.get(team, team),
                   "players": [{"xID": slot, "playerId": player_id} for slot, player_id in enumerate(roster[team])]}
            for team in TEAMS
        },
        "attackDirection": {team: {f"p{p}": direction(team, p) for p in match.periods()} for team in TEAMS},
        "excludedTrackIds": excluded,
    }, out_dir / "floodlight_meta.json")
    readme = out_dir / "floodlight_README.md"
    readme.write_text(FLOODLIGHT_README, encoding="utf-8")
    return [data_path, meta_path, readme]


# --- PDF report -------------------------------------------------------------------------------

def _styles() -> dict:
    base = getSampleStyleSheet()
    cell = ParagraphStyle("cell", parent=base["BodyText"], fontSize=7.5, leading=9, spaceBefore=0)
    return {"title": base["Title"], "h1": base["Heading2"], "h2": base["Heading3"], "body": base["BodyText"],
            "bullet": ParagraphStyle("bulleted", parent=base["BodyText"], leftIndent=10, bulletIndent=0),
            "cell": cell, "head": ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold")}


def _para(text, style) -> Paragraph:
    return Paragraph(escape(str(text)), style)


def _table(rows: list[list], widths: list[int], styles: dict) -> Table:
    body = [[_para(value, styles["head" if i == 0 else "cell"]) for value in row] for i, row in enumerate(rows)]
    table = Table(body, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ecf2")),
    ]))
    return table


def _fmt(value, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}" if math.isfinite(value) else "n/a"
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_fmt(v, digits)}" for k, v in value.items()) or "n/a"
    if isinstance(value, (list, tuple)):
        return ", ".join(_fmt(v, digits) for v in value) or "n/a"
    return str(value)


def _percent(value) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100 if value <= 1 else value:.0f}%"


def _player_label(player: dict) -> str:
    number = f"#{player['jerseyNumber']}" if player.get("jerseyNumber") else ""
    who = " ".join(part for part in (number, player.get("name")) if part)
    return f"{who} ({player.get('id')})" if who else str(player.get("id"))


def _pace_story(report: dict, names: dict, styles: dict, max_players: int) -> list:
    pace = report.get("pace")
    reason = _unavailable(pace, "pace")
    if reason:
        return [_para(f"Pace metrics unavailable: {reason}", styles["body"])]
    story = []
    header = ["Player", "Role", "Min", "Distance (m)", "± m", "Top km/h", "Sprints", "HSR (m)", "Coverage", "Conf."]
    for team in TEAMS:
        story.append(_para(names[team], styles["h2"]))
        total = (pace.get("teams") or {}).get(team)
        if total:
            story.append(_para(
                f"Team total: {_fmt(total.get('distanceM'), 0)} m (± {_fmt(total.get('distanceSigmaM'), 0)} m), "
                f"top speed {_fmt(total.get('topSpeedKmh'))} km/h, sprints {_fmt(total.get('sprints'), 0)}, "
                f"coverage {_percent(total.get('coverage'))}, confidence {_fmt(total.get('confidence'), 2)}.",
                styles["body"]))
        players = sorted((p for p in pace.get("players") or [] if p.get("team") == team),
                         key=lambda p: -((p.get("overall") or {}).get("distanceM") or 0))
        if not players:
            story.append(_para("No player pace data for this team.", styles["body"]))
            continue
        rows = [header]
        for p in players[:max_players]:
            s = p.get("overall") or {}
            rows.append([_player_label(p), p.get("role"), _fmt(s.get("minutes")), _fmt(s.get("distanceM"), 0),
                         _fmt(s.get("distanceSigmaM"), 0), _fmt(s.get("topSpeedKmh")), _fmt(s.get("sprints"), 0),
                         _fmt(s.get("hsrDistanceM"), 0), _percent(s.get("coverage")), _fmt(s.get("confidence"), 2)])
        story.append(_table(rows, [90, 52, 34, 56, 36, 45, 40, 46, 48, 36], styles))
        if len(players) > max_players:
            story.append(_para(f"Top {max_players} of {len(players)} tracked ids by distance; "
                               "all are listed in players.csv.", styles["cell"]))
        story += _intensity_story(players[:max_players], styles)
        story += _heatmap_story(players, names[team], styles)
    story += _block_story(pace, names, styles)
    return story


def _intensity_story(players: list[dict], styles: dict) -> list:
    """Accelerations, time in each speed band and distance by pitch third."""
    header = ["Player", "Acc", "Dec", "Stand s", "Walk s", "Jog s", "Run s", "High s", "Sprint s",
              "Def m", "Mid m", "Att m", "Fatigue"]
    rows = [header]
    for p in players:
        s = p.get("overall") or {}
        bands, zones = s.get("speedBandsSeconds") or {}, s.get("zoneDistanceM") or {}
        trend = (p.get("fatigue") or {}).get("trendPercentPer15Min")
        rows.append([_player_label(p), _fmt(s.get("accelerations"), 0), _fmt(s.get("decelerations"), 0),
                     *(_fmt(bands.get(k), 0) for k in ("standing", "walking", "jogging", "running", "highSpeed", "sprinting")),
                     *(_fmt(zones.get(k), 0) for k in ("defensive", "middle", "attacking")),
                     "n/a" if trend is None else f"{trend:+.0f}%"])
    return [Spacer(1, 4), _table(rows, [78, 26, 26, 40, 40, 36, 36, 36, 40, 38, 38, 38, 44], styles),
            _para("Fatigue: change in high-speed metres per observed minute, per 15 minutes; n/a when too little was tracked.",
                  styles["cell"])]


def _heatmap_story(players: list[dict], name: str, styles: dict) -> list:
    """Where the team's tracked players spent their time, oriented to attack towards the right."""
    grids = [np.asarray(p["heatmap"]["seconds"], float) for p in players if (p.get("heatmap") or {}).get("seconds")]
    if not grids:
        return []
    total = np.sum(grids, axis=0)
    if total.max() <= 0:
        return []
    width, height = 260.0, 260.0 * PITCH_WIDTH / PITCH_LENGTH
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=colors.HexColor("#1d6b3c"), strokeColor=colors.white))
    rows, columns = total.shape
    for r, c in zip(*np.nonzero(total)):
        share = float(total[r, c] / total.max())
        drawing.add(Rect(c * width / columns, r * height / rows, width / columns, height / rows, strokeColor=None,
                         fillColor=colors.Color(0.96, 0.65, 0.14, alpha=0.2 + 0.8 * share)))
    drawing.add(Line(width / 2, 0, width / 2, height, strokeColor=colors.white))
    return [_para(f"{name} heatmap (attacking to the right)", styles["cell"]), drawing]


def _block_story(pace: dict, names: dict, styles: dict) -> list:
    rows = [["Team", "Block", "Distance (m)", "HSR (m)", "Sprints", "Acc", "Dec", "Coverage", "Conf."]]
    for team in TEAMS:
        for block in (pace.get("teamBlocks") or {}).get(team) or []:
            s = block.get("stats") or {}
            rows.append([names[team], f"H{block.get('period')} {block.get('startMinute')}'", _fmt(s.get("distanceM"), 0),
                         _fmt(s.get("hsrDistanceM"), 0), _fmt(s.get("sprints"), 0), _fmt(s.get("accelerations"), 0),
                         _fmt(s.get("decelerations"), 0), _percent(s.get("coverage")), _fmt(s.get("confidence"), 2)])
    if len(rows) == 1:
        return []
    return [_para("Team totals per 15 minutes", styles["h2"]), _table(rows, [110, 50, 64, 50, 44, 34, 34, 52, 36], styles)]


def _status(event: dict) -> str:
    status = event.get("status") or "candidate"
    return f"{status} (edited)" if status == "confirmed" and (event.get("review") or {}).get("changes") else status


def _event_story(report: dict, names: dict, styles: dict, max_events: int) -> list:
    events = report.get("events")
    if events is None:
        return [_para("Event timeline unavailable: the report has no events section.", styles["body"])]
    if not events:
        return [_para("No events were detected.", styles["body"])]
    counts = Counter(e.get("status") or "candidate" for e in events)
    story = [_para(f"{len(events)} events: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))
                   + ". Candidates are unreviewed automatic detections.", styles["body"])]
    shown = events
    if len(events) > max_events:
        rank = {"confirmed": 0, "candidate": 1, "dismissed": 2}
        shown = sorted(events, key=lambda e: (rank.get(e.get("status"), 1), -(e.get("confidence") or 0)))[:max_events]
        story.append(_para(f"Showing {max_events} of {len(events)} events (confirmed first, then highest "
                           "confidence). The full list is in events.csv.", styles["body"]))
    rows = [["Time", "Type", "Team", "Player", "Confidence", "Review status"]]
    for e in sorted(shown, key=lambda e: e.get("t_video") or 0):
        clock = e.get("t_match") or (match_clock(e["t_video"]) if e.get("t_video") is not None else "n/a")
        rows.append([clock, e.get("type"), names.get(e.get("team"), e.get("team") or "-"),
                     e.get("player_id") or "-", _fmt(e.get("confidence"), 2), _status(e)])
    story.append(_table(rows, [50, 120, 110, 90, 60, 90], styles))
    return story


def _tactics_story(report: dict, names: dict, styles: dict) -> list:
    tactics = report.get("tactics")
    reason = _unavailable(tactics, "tactics")
    if reason:
        return [_para(f"Tactical summary unavailable: {reason}", styles["body"])]

    def cell(value: str, confidence) -> str:
        return value if value == "n/a" else f"{value} (confidence {_fmt(confidence, 2)})"

    rows = [["Metric", names["team-a"], names["team-b"]]]
    possession = tactics.get("possession") or {}
    shares = possession.get("value") or {}
    rows.append(["Possession", *(cell(_percent(shares.get(t)), possession.get("confidence")) for t in TEAMS)])
    for key, label in (("passes", "Detected passes (candidates)"), ("turnovers", "Detected turnovers (candidates)")):
        items = tactics.get(key)
        values = []
        for team in TEAMS:
            own = [i for i in items or [] if i.get("team") == team]
            scores = [i["confidence"] for i in own if i.get("confidence") is not None]
            text = "n/a" if items is None else str(len(own))
            values.append(f"{text} (mean confidence {np.mean(scores):.2f})" if scores else text)
        rows.append([label, *values])
    for key, label in (("ppda", "PPDA"), ("formation", "Formation"), ("compactness", "Compactness"),
                       ("lineHeight", "Defensive line height"), ("backLineWidth", "Back-line width")):
        data = tactics.get(key) or {}
        rows.append([label, *(cell(_fmt((data.get(t) or {}).get("value")), (data.get(t) or {}).get("confidence"))
                              for t in TEAMS)])
    control = tactics.get("pitchControl") or {}
    shares = control.get("value") or {}
    rows.append(["Pitch control", *(cell(_percent(shares.get(t)), control.get("confidence")) for t in TEAMS)])
    story = [_table(rows, [130, 195, 195], styles)]
    for team in TEAMS:
        note = ((tactics.get("ppda") or {}).get(team) or {}).get("note")
        if note:
            story.append(_para(f"PPDA, {names[team]}: {note}", styles["cell"]))
    return story


def _uncertainty_story(match: Match, report: dict, calibrated: bool, styles: dict) -> list:
    notes = list(report.get("uncertainty") or [])
    for name in ("pace", "tactics"):
        notes += (report.get(name) or {}).get("notes") or []
    if not calibrated:
        notes.append("The video is not calibrated, so there are no reliable pitch positions.")
    notes += [
        "Automatic events are candidates until a reviewer confirms or dismisses them.",
        "Positions, distances and speeds are estimated from video and are affected by calibration error, "
        "occlusion, camera cuts and tracking gaps.",
        "Player ids are tracker ids, not verified identities; they can split or swap, and team assignment "
        "can be wrong.",
        "Confidence values are heuristic scores, not calibrated probabilities.",
        "Not validated: this report has not been checked against GPS, optical tracking or manually annotated "
        "ground truth for this match.",
    ]
    return [Paragraph(escape(str(n)), styles["bullet"], bulletText="•") for n in dict.fromkeys(notes)]


def export_pdf(match: Match, report: dict, path: Path, *, max_events: int = 150, max_players: int = 16,
               compress: bool = True) -> Path:
    styles = _styles()
    info = report.get("match") or {}
    names = {**match.team_names, **(info.get("teams") or {})}
    names = {team: str(names.get(team) or team) for team in TEAMS}
    calibrated = info.get("calibrated", match.calibrated)
    source = info.get("source") or match.meta.get("source") or {}
    duration = info.get("durationSeconds", match.duration)
    facts = [
        ["Item", "Value"],
        ["Teams", f"{names['team-a']} (team-a), {names['team-b']} (team-b)"],
        ["Source file", source.get("filename") or source.get("name") or source.get("path") or "not recorded"],
        ["Source SHA-256", source.get("sha256") or "not recorded"],
        ["Duration analysed", match_clock(duration) if duration is not None else "n/a"],
        ["Frame rate", f"{_fmt(info.get('fps', match.fps), 2)} fps"],
        ["Calibration", "Calibrated: positions in metres" if calibrated
         else "Not calibrated: pitch positions and metric distances are unavailable"],
    ]
    story = [
        _para(f"Match report: {names['team-a']} v {names['team-b']}", styles["title"]),
        _para("Automated video analysis. Treat figures as estimates and unreviewed events as candidates.",
              styles["body"]),
        _table(facts, [110, 410], styles),
        _para("Pace", styles["h1"]), *_pace_story(report, names, styles, max_players),
        _para("Event timeline", styles["h1"]), *_event_story(report, names, styles, max_events),
        _para("Tactical summary", styles["h1"]), *_tactics_story(report, names, styles),
        _para("Uncertainty notes and limits", styles["h1"]),
        *_uncertainty_story(match, report, calibrated, styles),
        Spacer(1, 6),
    ]

    def footer(canvas, document):
        canvas.setFont("Helvetica", 7)
        canvas.drawRightString(A4[0] - 36, 20, f"Page {document.page}")

    path = Path(path)
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36,
                      title="Match report", pageCompression=int(compress)).build(
        story, onFirstPage=footer, onLaterPages=footer)
    return path


# --- everything -------------------------------------------------------------------------------

def export_all(match: Match, report: dict, out_dir: Path) -> dict:
    """Write every format into out_dir; returns {"files": [...], "skipped": {format: reason}}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    skipped: dict[str, str] = {}

    def events() -> list[Path]:
        if report.get("events") is None:
            raise ExportSkipped("the report has no events section")
        return export_events(report["events"], out_dir / "events.csv", out_dir / "events.parquet")

    steps = {
        "json": lambda: [export_report_json(report, out_dir / "report.json")],
        "tracking": lambda: export_tracking(match, out_dir / "tracking.csv", out_dir / "tracking.parquet"),
        "events": events,
        "players": lambda: [export_players(report, out_dir / "players.csv")],
        "kloppy": lambda: export_kloppy(match, out_dir),
        "floodlight": lambda: export_floodlight(match, out_dir),
        "pdf": lambda: [export_pdf(match, report, out_dir / "match_report.pdf")],
    }
    for name, step in steps.items():
        try:
            files.extend(str(path) for path in step())
        except ExportSkipped as reason:
            skipped[name] = str(reason)
    return {"files": files, "skipped": skipped}
