#!/usr/bin/env python3
"""Play-by-play events from tracked players and the ball.

Everything here is measured in pixels, scaled by player height, because uploaded clips have no pitch
calibration. Possession, passes and turnovers are estimates: they depend on seeing the ball.
"""
from __future__ import annotations

import numpy as np

TEAMS = ("team-a", "team-b")


class PlayByPlay:
    def __init__(self, fps: float):
        self.fps = fps
        self.holder: tuple[str, str] | None = None  # (team, player id) with confirmed control
        self.holder_point: np.ndarray | None = None
        self.candidate: tuple[str, str, int] | None = None  # (team, player id, frame first seen)
        self.streak = 0
        self.ball_seen = -10**9
        self.last_turnover = -10**9
        self.pan = np.zeros(2)

    def camera_moved(self, shift: tuple[float, float]) -> None:
        self.pan += shift

    def cut(self) -> None:
        """A new camera shot: positions no longer compare, so forget who had the ball."""
        self.holder, self.holder_point, self.candidate, self.streak, self.ball_seen = None, None, None, 0, -10**9

    @property
    def possession(self) -> str | None:
        return self.holder[0] if self.holder else None

    def update(self, frame: int, ball: np.ndarray | None, players: list[tuple[str, str, list[int]]]) -> list[dict]:
        """`ball` is its box; `players` are (id, team, box). Returns the events confirmed on this frame."""
        if frame - self.ball_seen > 3 * self.fps:  # unseen for too long to claim anyone still has it
            self.holder, self.holder_point, self.streak = None, None, 0
        if ball is None:
            return []
        self.ball_seen = frame
        centre = np.array([(ball[0] + ball[2]) / 2, (ball[1] + ball[3]) / 2])
        touch = self._touching(centre, players)
        if touch is None:
            return []
        team, player, height = touch
        if self.holder and self.holder[1] == player:
            self.holder = (team, player)
            self.holder_point, self.candidate = centre - self.pan, None
            return []
        # Control needs two touches by the same team inside 0.6 s, so a ball passing by is ignored.
        if self.candidate is None or self.candidate[0] != team or frame - self.candidate[2] > 0.6 * self.fps:
            self.candidate = (team, player, frame)
            return []
        if frame == self.candidate[2]:
            return []
        self.candidate = None
        return self._take_control(frame, team, player, centre - self.pan, height)

    def _touching(self, ball: np.ndarray, players: list[tuple[str, str, list[int]]]) -> tuple[str, str, float] | None:
        best = None
        for player, team, (x1, y1, x2, y2) in players:
            height = max(1, y2 - y1)
            distance = float(np.hypot(ball[0] - (x1 + x2) / 2, ball[1] - (y2 - 0.1 * height))) / height
            if team in TEAMS and distance < 0.65 and (best is None or distance < best[0]):
                best = (distance, team, player, height)
        return best[1:] if best else None

    def _take_control(self, frame: int, team: str, player: str, point: np.ndarray, height: float) -> list[dict]:
        previous, previous_point = self.holder, self.holder_point
        self.holder, self.holder_point = (team, player), point
        if previous is None:
            self.streak = 0
            return []
        travel = float(np.linalg.norm(point - previous_point)) / height
        event = {"frame": frame, "team": team, "players": [previous[1], player], "confidence": 0.35}
        if previous[0] != team:
            self.streak = 0
            if frame - self.last_turnover < 1.5 * self.fps:  # a scramble, not a string of turnovers
                return []
            self.last_turnover = frame
            return [{**event, "type": "turnover"}]
        if travel < 1.2:  # same spot: most likely one player given two IDs
            return []
        self.streak += 1
        events = [{**event, "type": "pass", "long": travel >= 7}]
        if self.streak in (4, 7, 10, 15, 20):
            events.append({**event, "type": "move", "passes": self.streak, "confidence": 0.3})
        return events
