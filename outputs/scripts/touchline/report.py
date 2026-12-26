#!/usr/bin/env python3
"""Turn a finished tracking run into the match report: identity, ball, roles, shots, live/dead,
physical metrics, tactics, events and exports.

    python -m touchline.report ANALYSIS_DIR [--video clip.mp4] [--no-graphics]   (run from scripts/)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import ball as ball_tools
from . import identity, roles as role_tools, shots
from . import jersey as jersey_tools
from .schema import TEAMS, make_event, match_clock, match_from_records

_SLIM = ("className", "imageGroundPoint")
MAX_GRAPHICS_READS = 600  # about one read every 4.5 s over a half
GRAPHICS_PROBES = 10


def read_analysis(path: Path) -> tuple[dict, list[dict]]:
    with path.open(encoding="utf-8") as handle:
        metadata = json.loads(handle.readline())["analysis"]
        records = []
        for line in handle:
            record = json.loads(line)
            for observation in record.get("observations", []):
                for key in _SLIM:  # keeps a 90-minute match within memory
                    observation.pop(key, None)
                (observation.get("projection") or {}).pop("cameraModel", None)
            records.append(record)
    return metadata, records


def _read_graphics(video: Path, records: list[dict], fps: float, team_names: dict, sample_seconds: float) -> tuple[list, list[dict], object, str | None]:
    """OCR a frame every `sample_seconds`; returns per-record overlay flags, events, reader, note."""
    import cv2

    from .events.graphics import BroadcastGraphicsReader

    reader = BroadcastGraphicsReader(team_names)
    if not reader.ensure_engine():
        return [None] * len(records), [], None, "Broadcast graphics not read: OCR engine unavailable."
    capture = cv2.VideoCapture(str(video))
    step = max(1, round(sample_seconds * fps), len(records) // MAX_GRAPHICS_READS)
    start = records[0].get("sourceFrameIndex", 0) if records else 0
    overlay: list = [None] * len(records)

    def frame_at(index: int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, start + index)
        ok, frame = capture.read()
        return frame if ok else None

    # Footage with no scoreboard at all (a training camera, a fan's phone) is not worth minutes of OCR.
    probes = sorted({int(i) for i in np.linspace(0, len(records) - 1, GRAPHICS_PROBES)})
    if not any(reader.overlay_present(frame).present for index in probes if (frame := frame_at(index)) is not None):
        capture.release()
        return overlay, [], None, "No scoreboard or match clock seen on screen, so broadcast graphics were not read."
    for index in range(0, len(records), step):
        frame = frame_at(index)
        if frame is None:
            break
        reader.read(frame, records[index]["timeSeconds"])
        present = reader.overlay_present(frame)
        for j in range(index, min(len(records), index + step)):
            overlay[j] = present.present
    capture.release()
    return overlay, reader.events(fps), reader, None


def _play_events(records: list[dict]) -> list[dict]:
    """Possession changes, passes and crowd moments found while the video was analysed."""
    found = []
    for record in records:
        for event in record.get("events", []):
            frame, t = event.get("frame", record["frameIndex"]), record["timeSeconds"]
            if event["type"] == "roar":
                found.append(make_event("crowd_roar", frame, event["time"], confidence=min(0.6, 0.3 + event.get("rise", 6) / 40),
                                        evidence={"riseDb": event.get("rise"), "seconds": round(event["end"] - event["time"], 1)}, sources=["audio_loudness"]))
            elif event["type"] in ("pass", "turnover"):
                players = event.get("players", [None, None])
                found.append(make_event(event["type"], frame, t, team=event.get("team"), player_id=players[-1], confidence=event.get("confidence", 0.35),
                                        evidence={"from": players[0], "to": players[-1], "basis": "pixel proximity, no calibration"}, sources=["play_by_play"]))
    return found


def build_events(match, records, metadata, video: Path | None, graphics_events: list[dict], whistles: list[dict], tactics_result: dict,
                 spot_model: Path | None, notes: list[str]) -> list[dict]:
    from .events import cards, fouls, fusion, offside, restarts, spotting

    events = list(whistles) + list(graphics_events)
    events += [e for e in tactics_result.get("events", [])] if match.calibrated and tactics_result.get("available") else _play_events(records)
    if match.calibrated:
        events += [e for e in _play_events(records) if e["type"] == "crowd_roar"]
        skipped: list = []
        offside_flags, unplayed = offside.involved_only(offside.detect_offside(match, tactics_result.get("passes", []), skipped=skipped))
        events += offside_flags
        if unplayed:
            notes.append(f"At {unplayed} passes a team-mate stood offside but did not get the ball; not listed (no offence unless involved).")
        if skipped:
            notes.append(f"Offside not judged for {len(skipped)} passes (too few visible players or no attack direction).")
        events += restarts.detect_restarts(match)
        notes.append("Shots, corners, throw-ins and goals come from the ball's path and are missed whenever the ball is not seen; "
                     "goal kicks and free kicks are not detected.")
    else:
        notes.append("Offside, shots, corners, throw-ins and goals not judged: the video has no pitch calibration.")
    # Contact and stoppage alone matched none of 42 labelled fouls (docs/ACCURACY.md), so a whistle is required.
    events += [e for e in fouls.suggest_fouls(match, whistles) if "whistle" in e["evidence"]]
    if not whistles:
        notes.append("No whistle was heard, so no fouls are suggested.")
    spotter = spotting.ActionSpotter(spot_model)
    if spotter.available and video:
        events += spotter.spot(video, fps=match.fps)
    elif spot_model:
        notes.append(f"Action spotting model not used: {getattr(spotter, 'reason', 'unavailable')}.")
    events = fusion.fuse(cards.apply_second_yellow(events))
    events.sort(key=lambda e: (e["frame"], e["type"]))
    seen: Counter = Counter()
    for event in events:  # stable, unique ids so review decisions survive a re-run
        key = f"{event['type']}-{event['frame']}-{event.get('team') or 'na'}"
        seen[key] += 1
        event["id"] = key if seen[key] == 1 else f"{key}-{seen[key]}"
    return events


def _roster_file(out_dir: Path) -> dict | None:
    path = out_dir / "roster.json"
    if not path.is_file():
        return None
    return jersey_tools.validate_roster(json.loads(path.read_text(encoding="utf-8")))


def export_reviewed(out_dir: Path, report: dict | None = None, match=None) -> dict:
    """(Re)write exports with the latest review decisions and roster applied."""
    from .export import export_all
    from .review import ReviewStore

    if report is None:
        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    if match is None:
        metadata, records = read_analysis(out_dir / "analysis.final.ndjson")
        match = match_from_records(metadata, records)
    reviewed = {**report, "events": ReviewStore(out_dir / "reviews.jsonl").apply(report.get("events", []))}
    jersey_tools.apply_roster(reviewed, _roster_file(out_dir))
    return export_all(match, reviewed, out_dir / "exports")


def finalize(analysis: Path, out_dir: Path | None = None, *, video: Path | None = None, graphics: bool = True,
             graphics_seconds: float = 2.0, exports: bool = True, spot_model: Path | None = None, jerseys: bool = True,
             progress=lambda stage: None) -> dict:
    """Post-process an analysis and write analysis.final.ndjson, report.json and exports/."""
    started = time.perf_counter()
    analysis = Path(analysis)
    out_dir = Path(out_dir or analysis.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    metadata, records = read_analysis(analysis)
    fps = float(metadata["source"]["fps"])

    progress("identity")
    id_map, links = identity.relink(records, metadata.get("tracks"), fps)
    identity.apply_id_map(records, id_map)
    ball_stats = ball_tools.smooth_and_fill(records, fps)
    frame_size = (metadata["source"].get("width", 1920), metadata["source"].get("height", 1080))
    classified = role_tools.classify(records, metadata.get("tracks"), fps, frame_size)
    role_tools.apply_roles(records, classified)

    if video and not Path(video).is_file():
        notes.append("Source video not found: whistles and broadcast graphics were not read.")
        video = None

    progress("broadcast graphics")
    overlay, graphics_events, reader = [None] * len(records), [], None
    if video and graphics:
        try:
            team_names = {t: metadata.get("teamNames", {}).get(t) or metadata.get("kits", {}).get(t) for t in TEAMS}
            overlay, graphics_events, reader, note = _read_graphics(Path(video), records, fps, team_names, graphics_seconds)
            if note:
                notes.append(note)
        except Exception as error:  # noqa: BLE001 - OCR is optional; report and carry on
            notes.append(f"Broadcast graphics not read: {type(error).__name__}: {error}")
    replays = shots.mark_replays(records, overlay, fps)

    progress("audio")
    whistles = []
    if video:
        try:
            from .events.whistle import whistle_events

            start = metadata["source"].get("startFrame", 0)
            whistles = [w for w in whistle_events(video, fps, start) if 0 <= w["frame"] < len(records)]
        except Exception as error:  # noqa: BLE001
            notes.append(f"Whistles not detected: {type(error).__name__}: {error}")
    live_counts = shots.live_states(records, fps, [w["t_video"] for w in whistles])

    progress("metrics")
    from . import pace, tactics

    match = match_from_records(metadata, records)
    jersey_numbers: dict = {}
    if video and jerseys:
        progress("jersey numbers")
        try:
            jersey_numbers = jersey_tools.resolve_conflicts(jersey_tools.read_numbers(Path(video), records, fps), records)
        except ImportError:
            notes.append("Jersey numbers not read: OCR engine unavailable.")
        except Exception as error:  # noqa: BLE001 - optional
            notes.append(f"Jersey numbers not read: {type(error).__name__}: {error}")
        if jersey_numbers:
            notes.append(f"Shirt numbers were read for {len(jersey_numbers)} tracks; treat them as candidates.")
    pace_result = pace.analyse(match)
    tactics_result = tactics.analyse(match)

    progress("events")
    events = build_events(match, records, metadata, Path(video) if video else None, graphics_events, whistles, tactics_result, spot_model, notes)
    if reader:
        for event in events:
            clock = reader.clock_at(event["t_video"])
            event["t_match"] = clock or event.get("t_match")

    shot_counts = Counter(r.get("shotType", "unknown") for r in records)
    shot_scores = {kind: round(float(np.mean([r.get("shotConfidence", 0.0) for r in records if r.get("shotType", "unknown") == kind])), 2) for kind in shot_counts}
    detection = {
        "ball": ball_stats, "identityLinks": links, "roles": dict(Counter(v["role"] for v in classified.values())), "jerseys": jersey_numbers,
        "roleDetails": classified, "shots": dict(shot_counts), "shotConfidence": shot_scores, "replays": replays, "liveDead": live_counts,
    }
    if not match.calibrated:
        notes.append("No pitch calibration: distances, speeds, offside and metre-based tactics are unavailable.")
    elif metadata.get("calibration", {}).get("camera") == "moving":
        notes.append("Moving-camera calibration is propagated by optical flow; error grows until the next camera cut.")
    notes += [
        f"Ball seen in {ball_stats['observedShare']:.0%} of frames ({ball_stats['coveredShare']:.0%} with flagged gap filling).",
        "Goalkeeper, referee and staff labels are rules over kit colour and position, not a trained classifier.",
        "Track IDs can still swap when players cross or leave the view.",
        "Broadcast-graphics reading, whistle and foul detection are not validated on real match footage.",
    ]
    if match.calibrated:
        notes.append("Distances are estimates; top speeds and sprint counts from video are indicative only "
                     "(on labelled test footage the top speed read 32 km/h against 25 km/h, see docs/ACCURACY.md).")
    if ball_stats["motionlessShare"] > 0.5:
        notes.append(f"{ball_stats['motionlessShare']:.0%} of ball sightings did not move: it may be a spare ball or a marking, not the match ball.")
    report = {
        "schema": "touchline-report-1.0",
        "match": {"fps": fps, "durationSeconds": round(len(records) / fps, 2), "calibrated": match.calibrated,
                  "teams": match.team_names, "source": metadata.get("source", {}), "clockStart": match_clock(records[0]["timeSeconds"]) if records else None},
        "detection": detection, "pace": pace_result, "tactics": {k: v for k, v in tactics_result.items() if k != "events"},
        "events": events, "uncertainty": notes, "processingSeconds": round(time.perf_counter() - started, 1),
    }

    jersey_tools.apply_roster(report, _roster_file(out_dir))
    progress("saving")
    with (out_dir / "analysis.final.ndjson").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps({"recordType": "metadata", "analysis": metadata}, separators=(",", ":")) + "\n")
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    if exports:
        progress("exports")
        result = export_reviewed(out_dir, report, match)
        report["exports"] = {**result, "files": [Path(f).name for f in result.get("files", [])]}  # no local paths in the report
    (out_dir / "report.json").write_text(json.dumps(report, separators=(",", ":")), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="folder holding analysis.ndjson")
    parser.add_argument("--video", type=Path, help="source video, for whistles and broadcast graphics")
    parser.add_argument("--no-graphics", action="store_true", help="skip OCR of the scoreboard")
    parser.add_argument("--graphics-seconds", type=float, default=2.0, help="seconds between scoreboard reads")
    parser.add_argument("--spot-model", type=Path, help="optional ONNX action-spotting model")
    parser.add_argument("--no-jerseys", action="store_true", help="skip reading shirt numbers")
    parser.add_argument("--roster", type=Path, help="JSON {\"team-a\": {\"10\": \"Name\"}, ...} to name players")
    parser.add_argument("--exports-only", action="store_true", help="rewrite exports from an existing report (after reviews)")
    args = parser.parse_args()
    if args.roster:
        roster = jersey_tools.validate_roster(json.loads(args.roster.read_text(encoding="utf-8")))
        (args.directory / "roster.json").write_text(json.dumps(roster), encoding="utf-8")
    if args.exports_only:
        print(export_reviewed(args.directory))
        return 0
    report = finalize(args.directory / "analysis.ndjson", video=args.video, graphics=not args.no_graphics, jerseys=not args.no_jerseys,
                      graphics_seconds=args.graphics_seconds, spot_model=args.spot_model, progress=lambda stage: print(f"Report: {stage}", flush=True))
    print(f"Report written: {len(report['events'])} events, {report['processingSeconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
