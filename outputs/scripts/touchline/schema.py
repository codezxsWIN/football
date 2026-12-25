"""The shared match model that every metric, event detector and export reads.

Coordinates are metres on a 105 x 68 pitch with the origin at the bottom-left corner (x along the
length). Positions are None when the video is not calibrated; pixel boxes are always kept.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
TEAMS = ("team-a", "team-b")
ROLES = ("player", "goalkeeper", "referee", "staff", "other")
SHOTS = ("panorama", "wide", "tight", "replay", "graphics", "unknown")
TRACKABLE_SHOTS = ("panorama", "wide", "unknown")


@dataclass
class Player:
    id: str
    team: str = "unknown"  # team-a | team-b | unknown
    role: str = "player"
    role_confidence: float = 0.5
    xy: tuple[float, float] | None = None
    sigma: float | None = None  # 1-sigma position uncertainty, metres
    box: tuple[float, float, float, float] | None = None  # pixels x1, y1, x2, y2
    confidence: float = 1.0
    observed: bool = True  # False when interpolated across a gap

    @property
    def on_field(self) -> bool:
        return self.role in ("player", "goalkeeper")


@dataclass
class Ball:
    xy: tuple[float, float] | None = None
    box: tuple[float, float, float, float] | None = None
    confidence: float = 1.0
    state: str = "observed"  # observed | interpolated
    sigma: float | None = None


@dataclass
class Frame:
    index: int
    time: float  # seconds from the start of the video
    players: list[Player] = field(default_factory=list)
    ball: Ball | None = None
    period: int = 1
    shot: str = "unknown"
    live: bool | None = None  # ball in play; None when unknown
    live_confidence: float = 0.0


@dataclass
class Match:
    fps: float
    frames: list[Frame]
    calibrated: bool = False
    team_names: dict = field(default_factory=lambda: {"team-a": "Team A", "team-b": "Team B"})
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return len(self.frames) / self.fps if self.fps else 0.0

    def periods(self) -> list[int]:
        return sorted({f.period for f in self.frames})

    def attack_direction(self, team: str, period: int = 1) -> tuple[int, float]:
        """(+1 if `team` attacks towards x = 105, else -1; confidence).

        A goalkeeper's position is the strongest clue; otherwise the team whose players sit deeper.
        """
        keeper_x: dict[str, list[float]] = {t: [] for t in TEAMS}
        mean_x: dict[str, list[float]] = {t: [] for t in TEAMS}
        for frame in self.frames[:: max(1, int(self.fps))]:
            if frame.period != period:
                continue
            for p in frame.players:
                if p.xy is None or p.team not in TEAMS:
                    continue
                mean_x[p.team].append(p.xy[0])
                if p.role == "goalkeeper":
                    keeper_x[p.team].append(p.xy[0])
        other = TEAMS[1] if team == TEAMS[0] else TEAMS[0]
        if keeper_x[team]:
            x = sorted(keeper_x[team])[len(keeper_x[team]) // 2]
            return (1 if x < PITCH_LENGTH / 2 else -1), min(0.95, 0.5 + abs(x - PITCH_LENGTH / 2) / PITCH_LENGTH)
        if keeper_x[other]:
            x = sorted(keeper_x[other])[len(keeper_x[other]) // 2]
            return (-1 if x < PITCH_LENGTH / 2 else 1), min(0.85, 0.45 + abs(x - PITCH_LENGTH / 2) / PITCH_LENGTH)
        if mean_x[team] and mean_x[other]:
            gap = sum(mean_x[other]) / len(mean_x[other]) - sum(mean_x[team]) / len(mean_x[team])
            return (1 if gap > 0 else -1), min(0.6, 0.3 + abs(gap) / 30)
        return (1 if team == TEAMS[0] else -1), 0.0


def match_clock(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def make_event(kind: str, frame: int, t_video: float, *, team: str | None = None, player_id: str | None = None,
               confidence: float, evidence: dict | None = None, sources: Iterable[str] = (), t_match: str | None = None,
               event_id: str | None = None) -> dict:
    """The common event record. Automatic detections are always candidates."""
    return {
        "id": event_id or f"{kind}-{int(frame)}-{team or 'na'}-{player_id or 'na'}",
        "type": kind, "frame": int(frame), "t_video": round(float(t_video), 3), "t_match": t_match,
        "team": team, "player_id": player_id,
        "confidence": round(float(min(1.0, max(0.0, confidence))), 3),
        "status": "candidate", "evidence": evidence or {}, "sources": list(sources),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _point(observation: dict) -> tuple[tuple[float, float] | None, float | None]:
    projection = observation.get("projection") or {}
    point = projection.get("pitchPointMetres") if projection.get("status") == "projected" else None
    return ((float(point["x"]), float(point["y"])) if point else None), projection.get("sigmaMetres")


def match_from_records(metadata: dict, records: list[dict], period: int = 1) -> Match:
    """Build a Match from Touchline frame records (analysis.ndjson or analysis.json)."""
    frames = []
    for record in records:
        players, ball = [], None
        for observation in record.get("observations", []):
            box = observation.get("boxXYXY")
            xy, sigma = _point(observation)
            interpolated = observation.get("trackState") == "interpolated"
            if observation.get("class") == "ball":
                ball = Ball(xy=xy, box=tuple(box) if box else None, confidence=float(observation.get("confidence", 1.0)),
                            state="interpolated" if interpolated else "observed", sigma=sigma)
            elif observation.get("id"):
                players.append(Player(
                    id=str(observation["id"]), team=observation.get("teamCluster") or "unknown",
                    role=observation.get("role", "player"), role_confidence=float(observation.get("roleConfidence", 0.5)),
                    xy=xy, sigma=sigma, box=tuple(box) if box else None,
                    confidence=float(observation.get("confidence", 1.0)), observed=not interpolated,
                ))
        frames.append(Frame(
            index=int(record["frameIndex"]), time=float(record["timeSeconds"]), players=players, ball=ball,
            period=int(record.get("period", period)), shot=record.get("shotType", "unknown"),
            live=record.get("live"), live_confidence=float(record.get("liveConfidence", 0.0)),
        ))
    source = metadata.get("source", {})
    calibrated = any(p.xy is not None for f in frames[:: max(1, len(frames) // 50)] for p in f.players)
    names = {team: metadata.get("kits", {}).get(team) or default for team, default in zip(TEAMS, ("Team A", "Team B"))}
    names.update(metadata.get("teamNames", {}))
    return Match(fps=float(source.get("fps", 25.0)), frames=frames, calibrated=calibrated, team_names=names, meta=metadata)


def load_analysis(path: Path, period: int = 1) -> Match:
    """Read analysis.ndjson (header line + one frame per line) or analysis.json."""
    path = Path(path)
    if path.suffix.lower() in (".ndjson", ".jsonl"):
        with path.open("r", encoding="utf-8") as handle:
            metadata = json.loads(handle.readline())["analysis"]
            records = [json.loads(line) for line in handle if line.strip()]
    else:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        records = metadata.pop("frames", [])
    return match_from_records(metadata, records, period)


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
