#!/usr/bin/env python3
"""Detection recall and precision on hand-labelled football frames.

Data: github.com/skaczylo/Football-Image-Dataset (CC BY 4.0; classes 0 ball, 1 player, 2 referee),
kept outside this repository. Video-game frames are excluded.

    python validate_images.py --data PATH_TO_DATASET --work OUTPUT_FOLDER

Frames are judged one at a time, so tracking over time (which the live pipeline adds) is not measured.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from analyze_live import (BALL, PERSON, Detector, PlayerDetector, TeamClassifier, largest_patch, pitch_mask,
                          resolve_model, shirt_feature, stands_on_grass)
from ball_finder import BallFinder
from touchline.motmetrics import iou


def source_of(name: str) -> tuple[str, str]:
    """(kind, match) for a frame file name."""
    if name.startswith("PES"):
        return "video game", "PES"
    camera = re.match(r"(2025\d{4}_\d{6})", name)
    if camera:
        return "camera", camera.group(1)[:8]
    return "tv broadcast", name.split("_mp4")[0]


def load_labels(path: Path, width: int, height: int) -> list[tuple[int, np.ndarray]]:
    rows = []
    for line in path.read_text().splitlines():
        cls, cx, cy, w, h = (float(v) for v in line.split()[:5])
        rows.append((int(cls), np.array([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])))
    return rows


def match_people(truth: np.ndarray, found: np.ndarray, limit: float = 0.5) -> dict[int, int]:
    """Greedy one-to-one matching, best overlap first: {detection: truth}."""
    matched: dict[int, int] = {}
    if len(truth) and len(found):
        overlap = iou(found, truth)
        for flat in np.argsort(-overlap, axis=None):
            d, t = divmod(int(flat), len(truth))
            if overlap[d, t] < limit:
                break
            if d not in matched and t not in matched.values():
                matched[d] = t
    return matched


class Tally:
    def __init__(self):
        self.counts = Counter()

    def add(self, **values: int) -> None:
        self.counts.update(values)

    def rates(self) -> dict:
        c = self.counts
        ratio = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
        return {
            "frames": c["frames"],
            "peopleLabelled": c["people"], "peopleRecall": ratio(c["people_found"], c["people"]), "peoplePrecision": ratio(c["people_found"], c["people_reported"]),
            "ballsLabelled": c["balls"], "ballRecall": ratio(c["ball_found"], c["balls"]), "ballPrecision": ratio(c["ball_found"], c["ball_reported"]),
            "playersGivenATeam": ratio(c["player_teamed"], c["player_total"]), "refereesLeftOutOfTeams": ratio(c["referee_unknown"], c["referee_total"]),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--ball-model", default="yolo26s.pt")
    parser.add_argument("--limit", type=int, default=0, help="first N frames only, for a quick check")
    parser.add_argument("--kind", choices=["tv broadcast", "camera"], help="only frames of this kind")
    args = parser.parse_args(argv)

    images = sorted(args.data.glob("images/*/*.jpg"), key=lambda p: p.name)
    images = [p for p in images if source_of(p.name)[0] != "video game" and args.kind in (None, source_of(p.name)[0])]
    if args.limit:
        images = images[: args.limit]
    if not images:
        print("No frames found.", file=sys.stderr)
        return 1

    tallies: dict[str, Tally] = defaultdict(Tally)
    shirts: dict[tuple[str, str], list] = defaultdict(list)  # per match: (truth class, shirt colour)
    detectors: dict[tuple[int, int], tuple] = {}
    for number, path in enumerate(images, 1):
        frame = cv2.imread(str(path))
        height, width = frame.shape[:2]
        if (width, height) not in detectors:
            detectors[width, height] = (
                PlayerDetector(resolve_model(args.model), (width, height), 1280, None),
                BallFinder(resolve_model(args.ball_model), (width, height), 25.0, "GPU", Detector),
            )
        players, finder = detectors[width, height]
        truth = load_labels(path.parent.parent.parent / "labels" / path.parent.name / f"{path.stem}.txt", width, height)

        boxes, classes, scores = players.finish(players.start(frame), 0.25, 0.15)
        scale = 640 / width
        grass = pitch_mask(cv2.resize(frame, (640, round(height * scale)), interpolation=cv2.INTER_AREA))
        people = boxes[classes == PERSON]
        if grass is not None:
            people = people[[stands_on_grass(grass, b, scale) for b in people]] if len(people) else people

        truth_people = [(c, b) for c, b in truth if c in (1, 2)]
        truth_boxes = np.asarray([b for _, b in truth_people]).reshape(-1, 4)
        matched = match_people(truth_boxes, people)

        finder.reset()
        finder.next_tile = 0
        region = largest_patch(grass, scale) if grass is not None else None
        candidates = [(boxes[i], float(scores[i])) for i in np.flatnonzero(classes == BALL)]
        for _ in range(len(finder._tiles(region or (0, 0, width, height)))):
            candidates += finder.collect(finder.submit(frame, region))
        size = float(np.median(people[:, 3] - people[:, 1])) if len(people) else height / 15
        plausible = [
            (box, score) for box, score in candidates
            if max(box[2] - box[0], box[3] - box[1]) <= max(14.0, 0.5 * size)
            and not finder._held_high((box[:2] + box[2:]) / 2, people)
            and (grass is None or stands_on_grass(grass, box, scale))
        ]
        ball = max(plausible, key=lambda item: item[1])[0] if plausible else None
        truth_balls = [b for c, b in truth if c == 0]
        ball_hit = ball is not None and any(
            np.linalg.norm((ball[:2] + ball[2:]) / 2 - (t[:2] + t[2:]) / 2) <= max(12.0, np.linalg.norm(t[2:] - t[:2])) for t in truth_balls
        )

        kind, match = source_of(path.name)
        for key in (kind, "all"):
            tallies[key].add(frames=1, people=len(truth_people), people_found=len(matched), people_reported=len(people),
                             balls=len(truth_balls), ball_found=int(ball_hit), ball_reported=int(ball is not None))
        for detection, index in matched.items():
            colour = shirt_feature(frame, people[detection])
            if colour is not None:
                shirts[kind, match].append((truth_people[index][0], colour))
        if number % 100 == 0:
            print(f"{number}/{len(images)}", flush=True)

    # Kit colours are learned per match from all its players, without using the labels.
    for (kind, match), rows in shirts.items():
        teams = TeamClassifier()
        for index, (_, colour) in enumerate(rows):
            teams.add(str(index), colour)
        teams.fit(force=True)
        for cls, colour in rows:
            label = teams.classify(colour)
            for key in (kind, "all"):
                if cls == 1:
                    tallies[key].add(player_total=1, player_teamed=int(label != "unknown"))
                else:
                    tallies[key].add(referee_total=1, referee_unknown=int(label == "unknown"))

    result = {key: tally.rates() for key, tally in sorted(tallies.items())}
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "images.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
