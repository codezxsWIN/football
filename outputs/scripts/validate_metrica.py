#!/usr/bin/env python3
"""Event and metric logic measured against Metrica Sports' public sample matches (tracked positions
plus hand-labelled events). Positions are given, so this measures the logic on good tracking data, not
the video pipeline: detection, identity and calibration errors are not included.

Data (not stored in the repository): data/Sample_Game_{1,2} from
https://github.com/metrica-sports/sample-data (commit e706dd506b360d69d9d123d5b8026e7294b13996),
downloaded flat into one folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from touchline import pace, shots, tactics
from touchline.events import fouls, offside, restarts
from touchline.schema import Ball, Frame, Match, Player

FPS = 25.0
TEAM_IDS = {"Home": "team-a", "Away": "team-b"}


def read_tracking(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(column names, [frames x (period, frame, time)], [frames x columns x 2] metres)."""
    with path.open(encoding="utf-8") as handle:
        rows = csv.reader(handle)
        next(rows), next(rows)
        header = next(rows)
        names = [header[i] for i in range(3, len(header), 2)]
        data = np.array([[float(v) if v not in ("", "NaN") else np.nan for v in row[: 3 + 2 * len(names)]] for row in rows])
    xy = data[:, 3:].reshape(len(data), len(names), 2)
    xy = np.stack([xy[..., 0] * 105.0, (1.0 - xy[..., 1]) * 68.0], axis=-1)  # file y runs down from the top
    return names, data[:, :3], xy


def build_match(folder: Path, game: int) -> Match:
    teams = {}
    for side, team in TEAM_IDS.items():
        names, clock, xy = read_tracking(folder / f"Sample_Game_{game}_RawTrackingData_{side}_Team.csv")
        ball = xy[:, names.index("Ball")]
        players = [(n, i) for i, n in enumerate(names) if n != "Ball"]
        teams[team] = (players, xy)
    periods = clock[:, 0].astype(int)
    keepers = set()
    for team, (players, xy) in teams.items():
        for period in (1, 2):
            rows = periods == period
            present = [(np.nanmean(np.abs(xy[rows, i, 0] - 52.5)), n) for n, i in players if np.mean(~np.isnan(xy[rows, i, 0])) > 0.5]
            keepers.add((period, max(present)[1]))
    frames = []
    for index in range(len(clock)):
        period = int(periods[index])
        people = []
        for team, (players, xy) in teams.items():
            for name, column in players:
                x, y = xy[index, column]
                if not np.isnan(x):
                    people.append(Player(id=name, team=team, role="goalkeeper" if (period, name) in keepers else "player",
                                         role_confidence=0.9, xy=(float(x), float(y)), sigma=0.3))
        x, y = ball[index]
        frames.append(Frame(index=index, time=float(clock[index, 2]), players=people, period=period, shot="wide",
                            ball=None if np.isnan(x) else Ball(xy=(float(x), float(y)), sigma=0.3)))
    return Match(fps=FPS, frames=frames, calibrated=True)


def read_events(folder: Path, game: int) -> list[dict]:
    with (folder / f"Sample_Game_{game}_RawEventsData.csv").open(encoding="utf-8") as handle:
        events = list(csv.DictReader(handle))
    for event in events:
        event["start"], event["end"] = int(event["Start Frame"]) - 1, int(float(event["End Frame"] or 0)) - 1
        event["team"] = TEAM_IDS.get(event["Team"])
    return events


def live_truth(events: list[dict], count: int) -> np.ndarray:
    """True from each restart until the ball goes out, a foul, a card or a goal."""
    changes = []
    for event in events:
        if event["Type"] == "SET PIECE":
            changes.append((event["start"], 1, True))
        elif event["Type"] == "BALL OUT":
            changes.append((max(event["start"], event["end"]), 0, False))
        elif event["Type"] in ("FAULT RECEIVED", "CARD"):
            changes.append((event["start"], 0, False))
        elif event["Type"] == "SHOT" and "GOAL" in (event["Subtype"] or "").split("-"):
            changes.append((max(event["start"], event["end"]), 0, False))
    live = np.zeros(count, bool)
    state, last = False, 0
    for frame, _, value in sorted(changes):
        live[last:frame] = state
        state, last = value, max(0, frame)
    live[last:] = state
    return live


def match_events(predicted: list[tuple], truth: list[tuple], tolerance: float) -> dict:
    """predicted/truth are (time, team); greedy one-to-one matching within `tolerance` seconds."""
    used = [False] * len(truth)
    hits = 0
    for t, team in sorted(predicted):
        best = None
        for i, (other, other_team) in enumerate(truth):
            if not used[i] and other_team == team and abs(other - t) <= tolerance and (best is None or abs(other - t) < abs(truth[best][0] - t)):
                best = i
        if best is not None:
            used[best] = True
            hits += 1
    precision, recall = hits / max(1, len(predicted)), hits / max(1, len(truth))
    return {"predicted": len(predicted), "labelled": len(truth), "matched": hits, "precision": round(precision, 3),
            "recall": round(recall, 3), "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3)}


def restart_scores(match: Match, events: list[dict], at) -> dict:
    """Throw-ins, corners, shots and goals from the ball path against the labels (time only)."""
    labelled = {
        "throw_in": lambda e: e["Type"] == "SET PIECE" and e["Subtype"] == "THROW IN",
        "corner": lambda e: e["Type"] == "SET PIECE" and e["Subtype"] == "CORNER KICK",
        "shot": lambda e: e["Type"] == "SHOT",
        "goal": lambda e: e["Type"] == "SHOT" and "GOAL" in (e["Subtype"] or "").split("-"),
    }
    found = restarts.detect_restarts(match)
    return {kind: match_events([(e["t_video"], None) for e in found if e["type"] == kind],
                               [(at(e["start"]), None) for e in events if is_kind(e)], 2.0 if kind == "shot" else 5.0)
            for kind, is_kind in labelled.items()}


def evaluate(folder: Path, game: int) -> dict:
    started = time.perf_counter()
    match = build_match(folder, game)
    events = read_events(folder, game)
    at = lambda frame: match.frames[min(len(match.frames) - 1, max(0, frame))].time

    records = []
    for frame in match.frames:
        observations = []
        if frame.ball:
            observations.append({"class": "ball", "boxXYXY": [0, 0, 1, 1],
                                 "projection": {"status": "projected", "pitchPointMetres": {"x": frame.ball.xy[0], "y": frame.ball.xy[1]}}})
        records.append({"shotType": "wide", "timeSeconds": frame.time, "observations": observations})
    shots.live_states(records, FPS)
    for frame, record in zip(match.frames, records):
        frame.live, frame.live_confidence = record["live"], record["liveConfidence"]
    truth_live = live_truth(events, len(match.frames))
    said_dead = np.array([r["live"] is False for r in records])
    dead = ~truth_live

    result = tactics.analyse(match)
    labelled_passes = [e for e in events if e["Type"] == "PASS"]
    turnovers_truth = [(at(e["start"]), e["team"]) for e in events if e["Type"] == "RECOVERY"]
    passes_pred = [(match.frames[p["startFrame"]].time, p["team"]) for p in result["passes"]]
    turnover_pred = [(match.frames[t["frame"]].time, t["team"]) for t in result["turnovers"]]

    by_frame = {(round(match.frames[p["startFrame"]].time), p["team"]): p for p in result["passes"]}
    senders = [by_frame[key]["from"] == e["From"] for e in labelled_passes
               if (key := (round(at(e["start"])), e["team"])) in by_frame]

    owner, last = [], None
    changes = {e["start"]: e["team"] for e in events if e["Type"] in ("PASS", "RECOVERY", "SET PIECE", "SHOT")}
    for i in range(len(match.frames)):
        last = changes.get(i, last)
        owner.append(last if truth_live[i] else None)
    home = owner.count("team-a") / max(1, owner.count("team-a") + owner.count("team-b"))

    skipped: list = []
    oracle = [{"team": e["team"], "from": e["From"], "to": e["To"], "startFrame": e["start"], "kind": (e["Subtype"] or "").lower().replace(" ", "_")}
              for e in labelled_passes]
    flags_from_labels, unplayed = offside.involved_only(offside.detect_offside(match, oracle, skipped=skipped))
    flags_from_detected, _ = offside.involved_only(offside.detect_offside(match, result["passes"]))
    offsides = []  # the pass that reached a player later ruled offside
    for event in events:
        if "OFFSIDE" in (event["Subtype"] or ""):
            offsides.append(next((p for p in reversed(labelled_passes) if p["To"] == event["From"] and 0 <= event["start"] - p["start"] <= 5 * FPS), None))
    offsides = [p for p in offsides if p]
    caught = lambda flags: sum(any(abs(f["frame"] - p["start"]) <= FPS and f["player_id"] == p["To"] for f in flags) for p in offsides)
    fouls_found = fouls.suggest_fouls(match, [])
    foul_truth = [(at(e["start"]), None) for e in events if e["Type"] == "FAULT RECEIVED"]

    physical = pace.analyse(match)
    full = [p["overall"] for p in physical["players"] if p["overall"]["minutes"] > 80]
    return {
        "game": game,
        "minutes": round(len(match.frames) / FPS / 60, 1),
        "seconds": round(time.perf_counter() - started, 1),
        "liveDead": {
            "labelledDeadShare": round(float(dead.mean()), 3),
            "deadPrecision": round(float((said_dead & dead).sum() / max(1, said_dead.sum())), 3),
            "deadRecall": round(float((said_dead & dead).sum() / max(1, dead.sum())), 3),
        },
        "passes": match_events(passes_pred, [(at(e["start"]), e["team"]) for e in labelled_passes], 1.0),
        "passSenderCorrect": round(float(np.mean(senders)), 3) if senders else None,
        "turnovers": match_events(turnover_pred, turnovers_truth, 2.0),
        "possessionTeamA": {"predicted": result["possession"]["value"]["team-a"] if result["possession"]["value"] else None,
                            "labelled": round(100 * home, 1)},
        "offside": {
            "labelledOffsidesWithAPass": len(offsides), "caughtFromLabelledPasses": caught(flags_from_labels),
            "caughtFromDetectedPasses": caught(flags_from_detected),
            "flagsOnLabelledPasses": len(flags_from_labels), "labelledCompletedPasses": len(labelled_passes),
            "flagsOnDetectedPasses": len(flags_from_detected), "passesWithOnlyNonReceiversOffside": unplayed, "notJudged": len(skipped),
        },
        "foulsWithoutWhistle": match_events([(f["t_video"], None) for f in fouls_found], foul_truth, 3.0),
        "restarts": restart_scores(match, events, at),
        "pace": {
            "fullMatchPlayers": len(full),
            "distanceKm": [round(min(p["distanceM"] for p in full) / 1000, 2), round(float(np.median([p["distanceM"] for p in full])) / 1000, 2),
                           round(max(p["distanceM"] for p in full) / 1000, 2)] if full else None,
            "topSpeedKmhMax": max(p["overall"]["topSpeedKmh"] for p in physical["players"]),
            "medianSprints": float(np.median([p["sprints"] for p in full])) if full else None,
            "invalidSamples": sum(p["overall"]["invalidSamples"] for p in physical["players"]),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--games", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    results = []
    for game in args.games:
        results.append(evaluate(args.data, game))
        print(json.dumps(results[-1], indent=2), flush=True)
    if args.work:
        args.work.mkdir(parents=True, exist_ok=True)
        (args.work / "metrica.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
