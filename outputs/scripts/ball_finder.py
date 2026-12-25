#!/usr/bin/env python3
"""Ball tracking for live analysis.

The ball is a few pixels wide, so whole-frame detection mostly misses it. This looks at enlarged crops
instead: a small window around where the ball should be, plus one pitch tile per frame while it is lost.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from openvino_detector import _iou_matrix

INPUT = 640
BALL = 32
# A panorama's far-side ball is about 5 px wide. It is only found when a crop is enlarged, not shrunk.
PANORAMA_WINDOW = 384
PANORAMA_TILE = 480


class BallFinder:
    def __init__(self, model_dir: Path, frame_size: tuple[int, int], fps: float, device: str, detector_class: type):
        width, height = frame_size
        self.detector = detector_class(model_dir, (INPUT, INPUT), INPUT, device)
        self.requests = [[self.detector.compiled.create_infer_request() for _ in range(2)] for _ in range(2)]
        self.slot = 0
        self.fps = fps
        self.panorama = width / height >= 2.2
        self.window = min(height, PANORAMA_WINDOW if self.panorama else max(160, width // 6))
        self.tile = min(height, PANORAMA_TILE if self.panorama else max(320, width // 3))
        self.tiles_per_frame = 2 if self.panorama else 1
        self.company = 1.2 if self.panorama else 2.0  # player heights within which someone "has" the ball
        self.next_tile = 0
        self.position: np.ndarray | None = None
        self.velocity = np.zeros(2)
        self.missed = 0
        self.tentative: tuple[np.ndarray, int] | None = None
        self.still_since = 0
        self.alone_since = 0
        self.still_point: np.ndarray | None = None
        self.ignored: list[np.ndarray] = []  # fixed objects mistaken for a ball, in camera-stabilised pixels
        self.spots: list[list] = []  # [point, first seen, last seen, sightings] of candidates nobody is near
        self.samples: list[np.ndarray] = []  # half-size grey frames, for a fixed camera's background
        self.background: np.ndarray | None = None
        self.sampled = 0
        self.frame = 0
        self.pan = np.zeros(2)
        self.size = (width, height)

    @property
    def tracking(self) -> bool:
        return self.position is not None and self.missed <= self.fps

    def submit(self, frame: np.ndarray, region: tuple[int, int, int, int] | None = None) -> list[tuple[object, int, int, float]]:
        """Start inference on this frame's crops; `region` is where the pitch is. Returns what `collect` needs."""
        anchor = None
        if self.tracking:
            anchor = self.position + self.velocity * min(self.missed + 1, 5)
        elif self.tentative is not None and self.tentative[1] <= 6:
            anchor = self.tentative[0]  # look again straight away instead of waiting for the next tile
        crops = []
        if anchor is not None:
            x = int(np.clip(anchor[0] - self.window / 2, 0, self.size[0] - self.window))
            y = int(np.clip(anchor[1] - self.window / 2, 0, self.size[1] - self.window))
            crops.append((x, y, self.window))
        if not self.tracking or self.missed > 3:
            tiles = self._tiles(region or (0, 0, *self.size))
            for _ in range(self.tiles_per_frame if not crops else 1):
                x, y = tiles[self.next_tile % len(tiles)]
                self.next_tile += 1
                crops.append((x, y, self.tile))
        jobs = []
        for request, (x, y, side) in zip(self.requests[self.slot], crops):
            image = cv2.resize(frame[y : y + side, x : x + side], (INPUT, INPUT), interpolation=cv2.INTER_LINEAR)
            request.start_async({0: image[None]})
            jobs.append((request, x, y, side / INPUT))
        self.slot = 1 - self.slot
        return jobs

    def _tiles(self, region: tuple[int, int, int, int]) -> list[tuple[int, int]]:
        x1, y1, x2, y2 = region
        headroom = self.tile // 8  # a ball in the air is above the grass
        columns = self._positions(x1, x2, self.size[0])
        rows = self._positions(y1 - headroom, y2, self.size[1])
        return [(x, y) for y in rows for x in columns]

    def _positions(self, low: int, high: int, limit: int) -> list[int]:
        """Tile origins that cover low..high with a little overlap, kept inside 0..limit."""
        low, high = max(0, low), min(limit, high)
        span = high - low
        if span <= self.tile:
            return [int(np.clip((low + high - self.tile) // 2, 0, limit - self.tile))]
        count = int(np.ceil((span - self.tile) / (self.tile * 0.85))) + 1
        return [low + round(i * (span - self.tile) / (count - 1)) for i in range(count)]

    def collect(self, jobs: list[tuple[object, int, int, float]]) -> list[tuple[np.ndarray, float]]:
        candidates = []
        for request, x, y, scale in jobs:
            request.wait()
            boxes, classes, scores = self.detector.decode(request.get_output_tensor(0).data, 2.0, 0.08)
            for box, kind, score in zip(boxes, classes, scores):
                if kind == BALL:
                    candidates.append((box * scale + [x, y, x, y], float(score)))
        if len(candidates) > 1:  # the window and a tile can both see the same ball
            candidates.sort(key=lambda item: -item[1])
            overlap = _iou_matrix(np.asarray([c[0] for c in candidates]), np.asarray([c[0] for c in candidates]))
            candidates = [c for i, c in enumerate(candidates) if not (overlap[i, :i] > 0.3).any()]
        return candidates

    def choose(self, candidates: list[tuple[np.ndarray, float]], people: np.ndarray, shift: tuple[float, float] = (0.0, 0.0), on_pitch=None, off_pitch=None,
               frame: np.ndarray | None = None) -> tuple[np.ndarray, float] | None:
        """Pick this frame's ball from the candidates. `on_pitch(box)` gates where a new track may start;
        an existing one may leave the grass, because the ball does fly. With a calibration,
        `off_pitch(box, margin_metres)` says whether the spot under a box is outside the pitch lines."""
        height = float(np.median(people[:, 3] - people[:, 1])) if len(people) else self.size[1] / 15
        shift = np.asarray(shift)
        self.pan = self.pan + shift
        self.frame += 1
        if self.position is not None:
            self.position = self.position + shift
        if self.tentative is not None:
            self.tentative = (self.tentative[0] + shift, self.tentative[1] + 1)
        grey = None
        if self.panorama and frame is not None and (candidates or self.frame % max(1, round(2 * self.fps)) == 0):
            grey = cv2.cvtColor(cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            self._learn_background(grey)
        plausible = []
        for box, score in candidates:
            centre = (box[:2] + box[2:]) / 2
            fixed_object = any(np.linalg.norm(centre - self.pan - p) < 0.25 * height for p in self.ignored)
            if fixed_object and self.panorama:  # a resting ball comes back once a player reaches it
                fixed_object = not self._has_company(centre, people, height)
            fixed_object = fixed_object or (grey is not None and self._part_of_background(box, grey))
            if max(box[2] - box[0], box[3] - box[1]) <= max(14.0, 0.5 * height) and not self._held_high(centre, people) and not fixed_object and not self._too_big(box, centre, people):
                plausible.append((centre, box, score))
        self._remember(plausible, people, height)

        reach = max(30.0, 1.2 * height)
        if self.tracking:
            predicted = self.position + self.velocity * min(self.missed + 1, 5)
            gate = reach * (1 + 0.3 * min(self.missed, 12))
            near = [p for p in plausible if np.linalg.norm(p[0] - predicted) <= gate]
            if near:
                centre, box, score = max(near, key=lambda p: p[2] - 0.3 * np.linalg.norm(p[0] - predicted) / gate)
                self._accept(centre)
                off = off_pitch is not None and off_pitch(box, 0.5)
                if self._is_fixed_object(centre, people, height, off):
                    return None
                if self.panorama and self.still_since >= self.fps and self.alone_since >= self.fps:
                    self.ignored.append(centre - self.pan)  # a mark or bottle holding the track
                    self.position = None
                    return None
                return box, score
        self.missed += 1
        if on_pitch is not None:
            plausible = [p for p in plausible if on_pitch(p[1])]
        if off_pitch is not None:  # spare balls beside the pitch must not start a track
            plausible = [p for p in plausible if not off_pitch(p[1], 2.5)]
        if not plausible:
            return None
        centre, box, score = max(plausible, key=lambda p: p[2])
        # A new track needs two sightings close together, so a single false detection is ignored.
        if self.tentative is not None and self.tentative[1] <= 12 and np.linalg.norm(centre - self.tentative[0]) <= reach * (1 + 0.2 * self.tentative[1]):
            # On a panorama, static marks outnumber the ball: it must also move or have someone next to it.
            moved = np.linalg.norm(centre - self.tentative[0]) > 0.3 * height  # more than detection jitter
            if not self.panorama or moved or self._has_company(centre, people, height):
                self.position, self.velocity, self.missed, self.tentative = centre, np.zeros(2), 0, None
                return box, score
        self.tentative = (centre, 0)
        if self.position is not None and not self.tracking:
            self.position = None
        return None

    def _has_company(self, centre: np.ndarray, people: np.ndarray, height: float) -> bool:
        return bool(len(people)) and np.min(np.linalg.norm((people[:, :2] + people[:, 2:4]) / 2 - centre, axis=1)) < self.company * height

    def _remember(self, plausible: list, people: np.ndarray, height: float) -> None:
        """A candidate seen at one spot for 4 s with nobody near is a fixed object, even while the ball is lost."""
        self.spots = [s for s in self.spots if self.frame - s[2] <= 3 * self.fps]
        for centre, _, _ in plausible:
            stable = centre - self.pan
            distant = [s for s in self.spots if np.linalg.norm(s[0] - stable) > 0.15 * height]
            if self._has_company(centre, people, height):
                self.spots = distant
                continue
            index = next((i for i, s in enumerate(self.spots) if np.linalg.norm(s[0] - stable) <= 0.15 * height), None)
            if index is None:
                self.spots.append([stable, self.frame, self.frame, 1])
                continue
            spot = self.spots[index]
            spot[2], spot[3] = self.frame, spot[3] + 1
            if self.frame - spot[1] >= 4 * self.fps and spot[3] >= 4:
                self.ignored.append(spot[0])
                del self.spots[index]

    def _too_big(self, box: np.ndarray, centre: np.ndarray, people: np.ndarray) -> bool:
        """A ball is about an eighth of a player's height; a flag or a bib at that depth is bigger.
        Judged on the short side, so motion blur does not count. Panorama only, where depth varies widely."""
        if not self.panorama or len(people) < 3:
            return False
        nearest = people[np.argsort(np.abs(people[:, 3] - centre[1]))[:3]]
        local = float(np.median(nearest[:, 3] - nearest[:, 1]))
        return min(box[2] - box[0], box[3] - box[1]) > max(9.0, 0.18 * local)

    def _learn_background(self, grey: np.ndarray) -> None:
        """Median of frames two seconds apart, over the last minute: whatever is always there."""
        if self.frame % max(1, round(2 * self.fps)):
            return
        self.samples.append(grey)
        del self.samples[:-30]
        self.sampled += 1
        if len(self.samples) >= 5 and (self.background is None or self.sampled % 5 == 0):
            self.background = np.median(np.stack(self.samples), axis=0).astype(np.uint8)

    def _part_of_background(self, box: np.ndarray, grey: np.ndarray) -> bool:
        if self.background is None:
            return False
        x1, y1, x2, y2 = (box / 2).astype(int)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        window = np.s_[max(0, cy - 16): cy + 16, max(0, cx - 16): cx + 16]
        change = cv2.absdiff(grey[window], self.background[window]).astype(np.int16)
        inner = cv2.absdiff(grey[max(0, y1): y2 + 1, max(0, x1): x2 + 1], self.background[max(0, y1): y2 + 1, max(0, x1): x2 + 1])
        if not inner.size:
            return False
        return float(inner.max()) - float(np.median(change)) < 25  # lighting shifts the whole window alike

    def _is_fixed_object(self, centre: np.ndarray, people: np.ndarray, height: float, off: bool = False) -> bool:
        """Not the match ball: motionless off the pitch for 1 s, on it for 6 s with nobody near, or for 15 s."""
        stable = centre - self.pan
        if self.still_point is None or np.linalg.norm(stable - self.still_point) > 0.2 * height:
            self.still_point, self.still_since, self.alone_since = stable, 0, 0
            return False
        near_player = self._has_company(centre, people, height)
        self.still_since += 1
        self.alone_since = 0 if near_player else self.alone_since + 1
        if not ((off and self.still_since >= self.fps) or self.alone_since >= 6 * self.fps or self.still_since >= 15 * self.fps):
            return False
        self.ignored.append(stable)
        self.position, self.tentative, self.still_point = None, None, None
        return True

    def _accept(self, centre: np.ndarray) -> None:
        step = (centre - self.position) / (self.missed + 1)
        self.velocity = 0.6 * step + 0.4 * self.velocity
        self.position, self.missed, self.tentative = centre, 0, None

    @staticmethod
    def _held_high(centre: np.ndarray, people: np.ndarray) -> bool:
        """Inside someone's head-to-hip area: a flag, a shirt badge or a sock top rather than the ball."""
        if not len(people):
            return False
        width, height = people[:, 2] - people[:, 0], people[:, 3] - people[:, 1]
        inside_x = (centre[0] >= people[:, 0] - 0.5 * width) & (centre[0] <= people[:, 2] + 0.5 * width)
        inside_y = (centre[1] >= people[:, 1]) & (centre[1] <= people[:, 1] + 0.62 * height)
        return bool((inside_x & inside_y).any())

    def reset(self) -> None:
        self.spots = []
        self.position, self.velocity, self.missed, self.tentative = None, np.zeros(2), 0, None
