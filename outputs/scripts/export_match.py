#!/usr/bin/env python3
"""Export Touchline tracking & tactical analytics to CSV, Parquet, kloppy, floodlight, and PDF reports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from tactical_metrics import compute_match_tactical_analytics


def load_analysis_frames(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load metadata and frame records from either analysis.json or analysis.ndjson."""
    if path.suffix.lower() in {".ndjson", ".jsonl"}:
        frames: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            first = json.loads(handle.readline())
            metadata = first["analysis"]
            for line in handle:
                if line.strip():
                    frames.append(json.loads(line))
        return metadata, frames
    doc = json.loads(path.read_text(encoding="utf-8"))
    frames = list(doc.get("frames", []))
    return doc, frames


def _flatten_tracking_rows(frames: list[dict[str, Any]], metrics: dict[str, Any]) -> list[dict[str, Any]]:
    frame_metric_map = {fm["frameIndex"]: fm for fm in metrics.get("frames", [])}
    rows: list[dict[str, Any]] = []
    for frame in frames:
        f_idx = int(frame["frameIndex"])
        t = float(frame["timeSeconds"])
        fm = frame_metric_map.get(f_idx, {})
        kin_map = fm.get("playerKinematics", {})
        for obs in frame.get("observations", []):
            proj = obs.get("projection") or {}
            pt = proj.get("pitchPointMetres") or {}
            tid = obs.get("id")
            kin = kin_map.get(tid, {}) if tid else {}
            rows.append({
                "frame_index": f_idx,
                "time_seconds": round(t, 4),
                "track_id": tid or "",
                "display_name": obs.get("displayName") or "",
                "class": obs.get("class") or "",
                "team": obs.get("teamCluster") or "unknown",
                "track_state": obs.get("trackState") or "",
                "confidence": round(float(obs.get("confidence", 0.0)), 4),
                "projection_status": proj.get("status") or "",
                "x_metres": pt.get("x"),
                "y_metres": pt.get("y"),
                "speed_kmh": kin.get("speedKmh"),
                "vx_mps": kin.get("vx"),
                "vy_mps": kin.get("vy"),
                "frame_confidence": fm.get("confidence", "low"),
            })
    return rows


def export_csv(rows: list[dict[str, Any]], player_stats: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    frames_csv = output_dir / "tracking_frames.csv"
    fieldnames = [
        "frame_index", "time_seconds", "track_id", "display_name", "class", "team",
        "track_state", "confidence", "projection_status", "x_metres", "y_metres",
        "speed_kmh", "vx_mps", "vy_mps", "frame_confidence",
    ]
    with frames_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    written.append(frames_csv)

    players_csv = output_dir / "player_stats.csv"
    p_fields = ["id", "displayName", "team", "samples", "distanceMetres", "sprintCount", "peakSpeedKmh", "avgSpeedKmh", "speedOutliersCapped"]
    with players_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=p_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(player_stats)
    written.append(players_csv)
    return written


def export_parquet(rows: list[dict[str, Any]], player_stats: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    frames_pq = output_dir / "tracking_frames.parquet"
    table = pa.Table.from_pylist(rows) if rows else pa.table({"frame_index": pa.array([], type=pa.int64())})
    pq.write_table(table, frames_pq)
    written.append(frames_pq)

    players_pq = output_dir / "player_stats.parquet"
    p_rows = [{k: v for k, v in p.items() if k != "avgPositionMetres"} for p in player_stats]
    ptable = pa.Table.from_pylist(p_rows) if p_rows else pa.table({"id": pa.array([], type=pa.string())})
    pq.write_table(ptable, players_pq)
    written.append(players_pq)
    return written


def export_kloppy_compatible(metadata: dict[str, Any], frames: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    """Export kloppy-compatible metadata JSON + wide CSV tracking table."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fps = float(metadata.get("source", {}).get("fps", 25.0))
    pitch = metadata.get("pitch", {})
    length = float(pitch.get("lengthMetres", 105.0))
    width = float(pitch.get("widthMetres", 68.0))

    # Discover distinct person track IDs grouped by team
    track_teams: dict[str, str] = {}
    for frame in frames:
        for obs in frame.get("observations", []):
            if obs.get("class") == "person" and obs.get("id"):
                track_teams[str(obs["id"])] = obs.get("teamCluster") or "unknown"

    track_ids = sorted(track_teams.keys())
    kloppy_meta = {
        "schema": "kloppy-compatible-touchline-1.0",
        "provider": "touchline-video",
        "frame_rate": fps,
        "pitch_dimensions": {
            "x_dim": {"min": 0.0, "max": length},
            "y_dim": {"min": 0.0, "max": width},
            "unit": "METERS",
            "origin": pitch.get("origin", "top-left"),
        },
        "periods": [{"id": 1, "start_timestamp": 0.0, "end_timestamp": float(frames[-1]["timeSeconds"]) if frames else 0.0}],
        "teams": [
            {"team_id": "team-a", "ground": "home", "players": [{"player_id": tid} for tid in track_ids if track_teams[tid] == "team-a"]},
            {"team_id": "team-b", "ground": "away", "players": [{"player_id": tid} for tid in track_ids if track_teams[tid] == "team-b"]},
        ],
    }
    meta_path = output_dir / "kloppy_metadata.json"
    meta_path.write_text(json.dumps(kloppy_meta, indent=2) + "\n", encoding="utf-8")

    csv_path = output_dir / "kloppy_tracking.csv"
    header = ["period_id", "timestamp", "frame_id", "ball_x", "ball_y"]
    for tid in track_ids:
        header.extend([f"{tid}_x", f"{tid}_y"])
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for frame in frames:
            pos_by_id: dict[str, tuple[float, float]] = {}
            ball_xy = ("", "")
            for obs in frame.get("observations", []):
                proj = obs.get("projection") or {}
                pt = proj.get("pitchPointMetres")
                if proj.get("status") != "projected" or not isinstance(pt, dict):
                    continue
                if obs.get("class") == "ball":
                    ball_xy = (round(float(pt["x"]), 3), round(float(pt["y"]), 3))
                elif obs.get("id"):
                    pos_by_id[str(obs["id"])] = (round(float(pt["x"]), 3), round(float(pt["y"]), 3))
            row: list[Any] = [1, round(float(frame["timeSeconds"]), 4), int(frame["frameIndex"]), ball_xy[0], ball_xy[1]]
            for tid in track_ids:
                xy = pos_by_id.get(tid)
                row.extend([xy[0], xy[1]] if xy else ["", ""])
            writer.writerow(row)
    return [meta_path, csv_path]


def export_floodlight_compatible(metadata: dict[str, Any], frames: list[dict[str, Any]], output_dir: Path) -> Path:
    """Export floodlight-compatible XY structure (`xy` matrices per team + ball + pitch metadata)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fps = float(metadata.get("source", {}).get("fps", 25.0))
    teams: dict[str, list[str]] = {"Home": [], "Away": []}
    seen: dict[str, str] = {}
    for frame in frames:
        for obs in frame.get("observations", []):
            if obs.get("class") == "person" and obs.get("id"):
                tid = str(obs["id"])
                if tid not in seen:
                    seen[tid] = obs.get("teamCluster") or "unknown"
                    if seen[tid] == "team-a":
                        teams["Home"].append(tid)
                    elif seen[tid] == "team-b":
                        teams["Away"].append(tid)

    def build_matrix(ids: list[str]) -> list[list[float | None]]:
        mat: list[list[float | None]] = []
        for frame in frames:
            lookup = {
                str(obs["id"]): obs["projection"]["pitchPointMetres"]
                for obs in frame.get("observations", [])
                if obs.get("id") and (obs.get("projection") or {}).get("status") == "projected"
                and isinstance((obs.get("projection") or {}).get("pitchPointMetres"), dict)
            }
            row: list[float | None] = []
            for tid in ids:
                pt = lookup.get(tid)
                row.extend([round(float(pt["x"]), 3), round(float(pt["y"]), 3)] if pt else [None, None])
            mat.append(row)
        return mat

    ball_mat: list[list[float | None]] = []
    for frame in frames:
        bpt = next(
            (
                obs["projection"]["pitchPointMetres"]
                for obs in frame.get("observations", [])
                if obs.get("class") == "ball" and (obs.get("projection") or {}).get("status") == "projected"
                and isinstance((obs.get("projection") or {}).get("pitchPointMetres"), dict)
            ),
            None,
        )
        ball_mat.append([round(float(bpt["x"]), 3), round(float(bpt["y"]), 3)] if bpt else [None, None])

    payload = {
        "schema": "floodlight-compatible-xy-1.0",
        "framerate": fps,
        "pitch": {
            "xlim": [0.0, float(metadata.get("pitch", {}).get("lengthMetres", 105.0))],
            "ylim": [0.0, float(metadata.get("pitch", {}).get("widthMetres", 68.0))],
            "unit": "m",
            "sport": "football",
        },
        "links": teams,
        "xy": {
            "Home": build_matrix(teams["Home"]),
            "Away": build_matrix(teams["Away"]),
            "Ball": ball_mat,
        },
    }
    out_path = output_dir / "floodlight_xy.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def export_pdf_report(metadata: dict[str, Any], metrics: dict[str, Any], output_path: Path) -> Path:
    """Generate a clean per-team and per-player PDF match report with ReportLab."""
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.shapes import Drawing
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, title="Touchline Match Tracking Report")
    styles = getSampleStyleSheet()
    story: list[Any] = []

    src = metadata.get("source", {})
    proc = metadata.get("processing", {})
    summary = metrics.get("summary", {})
    poss = summary.get("possessionShare", {})

    story.append(Paragraph("Touchline — Match & Player Tracking Report", styles["Title"]))
    story.append(Paragraph(
        f"Source: {src.get('filename', 'unknown')} | Frames: {summary.get('frames', 0)} | "
        f"Model: {proc.get('model', 'unknown')} + {proc.get('tracker', 'unknown')} | "
        f"Smoothing: {metrics.get('smoothing', {}).get('method', 'n/a')}",
        styles["Normal"],
    ))
    story.append(Spacer(1, 12))

    # Per-team tactical summary table
    story.append(Paragraph("Per-Team Summary", styles["Heading2"]))
    team_rows = [
        ["Metric", "Team A", "Team B"],
        [
            "Possession Share",
            f"{poss['teamA'] * 100:.1f}%" if poss.get("teamA") is not None else "n/a",
            f"{poss['teamB'] * 100:.1f}%" if poss.get("teamB") is not None else "n/a",
        ],
        [
            "PPDA Estimate",
            str(summary.get("ppdaEstimate", {}).get("teamA") or "n/a"),
            str(summary.get("ppdaEstimate", {}).get("teamB") or "n/a"),
        ],
        [
            "Detected Passes (Total)",
            str(summary.get("passCount", 0)),
            f"Avg pressing opponents: {summary.get('avgPressingOpponentsNearBall') or 'n/a'}",
        ],
    ]
    t_table = Table(team_rows, colWidths=[180, 150, 180])
    t_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#19231e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#88998c")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t_table)
    story.append(Spacer(1, 14))

    # Line height chart over time (when enough frames exist)
    lh_series = [
        (float(fm["timeSeconds"]), float(fm["teamA"]["lineHeightMetres"]))
        for fm in metrics.get("frames", [])
        if fm.get("teamA") and fm["teamA"].get("lineHeightMetres") is not None
    ]
    if len(lh_series) >= 2:
        story.append(Paragraph("Defensive Line Height Over Time (Team A, metres)", styles["Heading2"]))
        drawing = Drawing(480, 140)
        plot = LinePlot()
        plot.x, plot.y, plot.width, plot.height = 40, 20, 420, 100
        plot.data = [lh_series]
        plot.lines[0].strokeColor = colors.HexColor("#3a7d44")
        plot.lines[0].strokeWidth = 1.5
        drawing.add(plot)
        story.append(drawing)
        story.append(Spacer(1, 12))

    # Per-player summary table
    story.append(Paragraph("Per-Player Physical & Movement Summary (Top 25 by Distance)", styles["Heading2"]))
    p_rows = [["Track / Name", "Team", "Samples", "Distance (m)", "Sprints", "Peak km/h", "Avg km/h"]]
    for p in metrics.get("players", [])[:25]:
        label = f"{p.get('displayName')} ({p['id']})" if p.get("displayName") else p["id"]
        p_rows.append([
            label,
            p.get("team", "unknown"),
            str(p.get("samples", 0)),
            f"{p.get('distanceMetres', 0.0):.1f}",
            str(p.get("sprintCount", 0)),
            f"{p.get('peakSpeedKmh', 0.0):.1f}",
            f"{p.get('avgSpeedKmh', 0.0):.1f}",
        ])
    p_table = Table(p_rows, colWidths=[120, 68, 52, 74, 48, 68, 68])
    p_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#19231e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#eef2ef")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa89e")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(p_table)
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Provenance notice: Video-derived speed, line height, possession, and pass indicators are estimates from projected tracks; "
        "low-confidence frames and capped speed outliers are tracked explicitly. Do not claim official optical tracking or verified roster identity unless a lineup is mapped.",
        styles["Italic"],
    ))
    doc.build(story)
    return output_path


def export_all(analysis_path: Path, output_dir: Path) -> dict[str, Any]:
    metadata, frames = load_analysis_frames(analysis_path)
    metrics = compute_match_tactical_analytics(frames)
    rows = _flatten_tracking_rows(frames, metrics)
    written: list[str] = []

    for p in export_csv(rows, metrics["players"], output_dir):
        written.append(str(p))
    for p in export_parquet(rows, metrics["players"], output_dir):
        written.append(str(p))
    for p in export_kloppy_compatible(metadata, frames, output_dir):
        written.append(str(p))
    written.append(str(export_floodlight_compatible(metadata, frames, output_dir)))
    written.append(str(export_pdf_report(metadata, metrics, output_dir / "match_report.pdf")))

    metrics_path = output_dir / "tactical_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    written.append(str(metrics_path))
    return {"files": written, "frames": len(frames), "players": len(metrics["players"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path, help="Touchline analysis.json or analysis.ndjson")
    parser.add_argument("--output", type=Path, required=True, help="Directory for exported CSV, Parquet, kloppy, floodlight, and PDF report")
    args = parser.parse_args()
    result = export_all(args.analysis.resolve(), args.output.resolve())
    print(f"Exported {len(result['files'])} files for {result['frames']} frames ({result['players']} players) to {args.output}")


if __name__ == "__main__":
    main()
