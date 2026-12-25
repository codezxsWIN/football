"""Player tracking: a constant-velocity Kalman filter per person, matched on overlap, distance and kit colour.

Settings were chosen on the first minute of SoccerTrack v2 match 118575 and checked on the rest of that
match and on match 117093 (docs/ACCURACY.md). Distances are in units of the player's box height.
"""
from __future__ import annotations

import lap
import numpy as np

from .motmetrics import iou

GATE = 0.45             # how far from its predicted spot a player may be found
YOUNG_GATE = 1.2        # a brand-new track has no velocity yet
GATE_IOU = 0.2
LOST_GROWTH = 0.105     # the gate widens by this share of GATE per missed frame, for up to 10 frames
BUFFER = 0.1            # boxes are grown before measuring overlap
DISTANCE_WEIGHT = 1.2
COLOUR_WEIGHT = 0.2
COLOUR_GAP = 30.0       # weighted Lab distance; twice this is never the same player
AGE_COST = 0.02         # prefer the track seen most recently
POSITION_NOISE, VELOCITY_NOISE, MEASUREMENT_NOISE = 0.03, 0.008, 0.3
COLOUR_MEMORY = 0.1
_NEVER = 1e6


class _Person:
    def __init__(self, box: np.ndarray, colour: np.ndarray | None, strong: bool):
        height = max(box[3] - box[1], 1.0)
        self.number: int | None = None
        self.strong = strong
        self.state = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 0.0, 0.0])
        self.spread = np.diag([(0.2 * height) ** 2] * 2 + [(0.1 * height) ** 2] * 2)
        self.size = np.array([box[2] - box[0], height], np.float64)
        self.colour = None if colour is None else np.asarray(colour, np.float64)
        self.hits, self.missed = 1, 0

    def predict(self, shift: tuple[float, float]) -> None:
        step = np.eye(4)
        step[0, 2] = step[1, 3] = 1.0
        self.state = step @ self.state
        self.state[:2] += shift
        height = self.size[1]
        noise = np.diag([(POSITION_NOISE * height) ** 2] * 2 + [(VELOCITY_NOISE * height) ** 2] * 2)
        self.spread = step @ self.spread @ step.T + noise

    def box(self) -> np.ndarray:
        centre = self.state[:2]
        return np.concatenate([centre - self.size / 2, centre + self.size / 2])

    def update(self, box: np.ndarray, colour: np.ndarray | None) -> None:
        height = max(box[3] - box[1], 1.0)
        measured = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        observe = np.eye(2, 4)
        total = observe @ self.spread @ observe.T + np.eye(2) * (MEASUREMENT_NOISE * height) ** 2
        gain = self.spread @ observe.T @ np.linalg.inv(total)
        self.state = self.state + gain @ (measured - observe @ self.state)
        self.spread = (np.eye(4) - gain @ observe) @ self.spread
        self.size = 0.8 * self.size + 0.2 * np.array([box[2] - box[0], height])
        if colour is not None:
            colour = np.asarray(colour, np.float64)
            self.colour = colour if self.colour is None else (1 - COLOUR_MEMORY) * self.colour + COLOUR_MEMORY * colour
        self.hits, self.missed = self.hits + 1, 0


class PlayerTracker:
    """`update` returns one track number (or None) per detection, in the order given.

    Detections scoring under `new_score` can continue a track. One scoring at least `weak_score` may also
    start one, which is numbered only after `weak_hits` sightings (small, far players score low). Tracks
    seen at least `confirm` times are matched first and are kept for `max_missed` frames out of sight.
    """

    def __init__(self, fps: float = 25.0, high_score: float = 0.25, new_score: float = 0.5, weak_score: float = 0.3, weak_hits: int | None = None):
        self.high_score = high_score
        self.new_score = new_score
        self.weak_score = min(weak_score, new_score)
        self.confirm = max(2, round(fps / 5))
        self.weak_hits = weak_hits or max(3, round(fps / 2.5))
        self.max_missed = max(10, round(3 * fps))
        self._people: list[_Person] = []
        self._next = 1

    def drop_tracks(self) -> None:
        """Forget every track without reusing numbers (used at camera cuts)."""
        self._people = []

    def _cost(self, people: list[_Person], boxes: np.ndarray, colours: list) -> np.ndarray:
        predicted = np.array([p.box() for p in people])

        def grown(b: np.ndarray) -> np.ndarray:
            pad = (b[:, 2:4] - b[:, :2]) * BUFFER
            return np.concatenate([b[:, :2] - pad, b[:, 2:4] + pad], axis=1)

        overlap = iou(grown(predicted), grown(boxes))
        heights = np.array([max(p.size[1], 1.0) for p in people])[:, None]
        centres = (boxes[:, :2] + boxes[:, 2:4]) / 2
        distance = np.linalg.norm((predicted[:, :2] + predicted[:, 2:4])[:, None] / 2 - centres[None], axis=2) / heights
        ratio = (boxes[:, 3] - boxes[:, 1])[None] / heights
        missed = np.array([p.missed for p in people])
        reach = np.array([YOUNG_GATE if p.hits < 2 else GATE for p in people]) * (1 + LOST_GROWTH * np.minimum(missed, 10))
        allowed = ((overlap >= GATE_IOU) | (distance <= reach[:, None])) & (ratio > 0.55) & (ratio < 1.8)

        blank = np.full(3, np.nan)
        kits = np.array([blank if p.colour is None else p.colour for p in people])
        seen = np.array([blank if c is None else c for c in colours], np.float64)
        apart = np.nan_to_num(np.linalg.norm(kits[:, None] - seen[None], axis=2))  # unknown kit: no penalty
        allowed &= apart <= 2 * COLOUR_GAP

        cost = (1 - overlap) + DISTANCE_WEIGHT * np.minimum(distance, 3) + COLOUR_WEIGHT * np.minimum(apart / COLOUR_GAP, 1.5)
        cost += AGE_COST * np.minimum(missed, 25)[:, None]
        return np.where(allowed, cost, _NEVER)

    def update(self, boxes: np.ndarray, scores: np.ndarray, shift: tuple[float, float] = (0.0, 0.0),
               colours: list[np.ndarray | None] | None = None) -> list[int | None]:
        """`shift` is the camera motion in pixels since the previous frame."""
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        colours = colours if colours is not None else [None] * len(boxes)
        numbers: list[int | None] = [None] * len(boxes)
        for person in self._people:
            person.predict(shift)
        unseen = set(range(len(self._people)))
        unused = set(range(len(boxes)))

        def match(people_index: list[int], detections: list[int]) -> None:
            if not people_index or not detections:
                return
            cost = self._cost([self._people[i] for i in people_index], boxes[detections], [colours[j] for j in detections])
            _, assigned, _ = lap.lapjv(cost, extend_cost=True, cost_limit=_NEVER / 10)
            for row, column in enumerate(assigned):
                if column >= 0 and cost[row, column] < _NEVER / 10:
                    i, j = people_index[row], detections[column]
                    person = self._people[i]
                    person.update(boxes[j], colours[j])
                    numbers[j] = self._number(person)
                    unseen.discard(i)
                    unused.discard(j)

        strong = [j for j in range(len(boxes)) if scores[j] >= self.high_score]
        confirmed = [i for i, p in enumerate(self._people) if p.hits >= self.confirm]
        match(confirmed, strong)
        match([i for i in confirmed if i in unseen], [j for j in unused if scores[j] < self.high_score])
        match([i for i, p in enumerate(self._people) if p.hits < self.confirm], [j for j in strong if j in unused])

        for i in unseen:
            self._people[i].missed += 1
        self._people = [p for p in self._people if p.missed <= (self.max_missed if p.hits >= self.confirm else 2)]
        for j in sorted(unused):
            if scores[j] >= self.weak_score:
                person = _Person(boxes[j], colours[j], strong=scores[j] >= self.new_score)
                self._people.append(person)
                numbers[j] = self._number(person)
        return numbers

    def _number(self, person: _Person) -> int | None:
        """Give a track its number once it has earned one."""
        if person.number is None and (person.strong or person.hits >= self.weak_hits):
            person.number, self._next = self._next, self._next + 1
        return person.number
