"""Optional jersey numbers: OCR a few large back crops per track and vote.

A number needs two agreeing reads to be accepted; a single very confident read is kept as a weak
candidate. Numbers can be matched to player names with a roster: {"team-a": {"10": "Name"}}.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .schema import TEAMS, TRACKABLE_SHOTS

MIN_BOX_PX = 70  # numbers on smaller players are a few pixels tall
CROP_HEIGHT_PX = 64  # the recogniser's input height
MIN_SCORE = 0.95
SINGLE_SCORE = 0.99
MAX_PER_TRACK = 8
MAX_READS = 1200


def pick_samples(records: list[dict], fps: float, max_per_track: int = MAX_PER_TRACK, max_reads: int = MAX_READS) -> list[tuple]:
    """(record index, track id, box): each track's largest on-field boxes, at least 1 s apart."""
    boxes: dict[str, list] = defaultdict(list)
    for index, record in enumerate(records):
        if record.get("shotType", "unknown") not in TRACKABLE_SHOTS:
            continue
        for o in record.get("observations", []):
            if o.get("class") != "person" or o.get("role", "player") not in ("player", "goalkeeper") or not o.get("id"):
                continue
            x1, y1, x2, y2 = o["boxXYXY"]
            if y2 - y1 >= MIN_BOX_PX:
                boxes[o["id"]].append((y2 - y1, index, (x1, y1, x2, y2)))
    chosen: list[list] = []
    for track_id, found in boxes.items():
        picked: list[tuple] = []
        for height, index, box in sorted(found, reverse=True):
            if all(abs(index - other) >= fps for _, other, _ in picked):
                picked.append((height, index, box))
            if len(picked) == max_per_track:
                break
        chosen.append([(index, track_id, box) for _, index, box in picked])
    # Spread the reading budget over tracks, longest-seen first.
    chosen.sort(key=lambda samples: -len(boxes[samples[0][1]]))
    queue = [sample for rank in range(max_per_track) for samples in chosen if rank < len(samples) for sample in [samples[rank]]]
    return sorted(queue[:max_reads])


def back_crop(frame: np.ndarray, box: tuple) -> np.ndarray | None:
    """The upper back, where the number is printed, scaled for text recognition."""
    import cv2

    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    crop = frame[y1 + int(0.2 * h): y1 + int(0.45 * h), x1 + int(0.2 * w): x2 - int(0.2 * w)]
    if min(crop.shape[:2], default=0) < 8:
        return None
    scale = CROP_HEIGHT_PX / crop.shape[0]
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


class RapidNumberReader:
    """Text recognition only: the crop is already the number's area, and detection is 30x slower."""

    def __init__(self):
        from rapidocr import RapidOCR

        self._ocr = RapidOCR(params={"Global.log_level": "critical"})

    def __call__(self, image: np.ndarray) -> tuple[str, float] | None:
        result = self._ocr(image, use_det=False, use_cls=False)
        found = [(t.strip(), float(s)) for t, s in zip(result.txts or [], result.scores or [])
                 if t.strip().isdigit() and 1 <= len(t.strip()) <= 2 and int(t) > 0 and float(s) >= MIN_SCORE]
        return max(found, key=lambda item: item[1]) if found else None


def vote(reads: list[tuple[str, float]]) -> dict | None:
    """The track's number from its reads, or None."""
    if not reads:
        return None
    number, count = Counter(n for n, _ in reads).most_common(1)[0]
    share = count / len(reads)
    score = float(np.mean([s for n, s in reads if n == number]))
    if count >= 2 and share >= 0.6:
        confidence = min(0.9, share * score * (1 - 0.5 ** count))
    elif len(reads) == 1 and score >= SINGLE_SCORE:
        confidence = 0.3
    else:
        return None
    return {"number": str(int(number)), "confidence": round(confidence, 2), "reads": len(reads), "agreeing": count}


def read_numbers(video: Path, records: list[dict], fps: float, reader=None, **limits) -> dict[str, dict]:
    """{track id: vote} from crops read out of the source video."""
    import cv2

    samples = pick_samples(records, fps, **limits)
    if not samples:
        return {}
    reader = reader or RapidNumberReader()
    capture = cv2.VideoCapture(str(video))
    start = records[0].get("sourceFrameIndex", 0)
    reads: dict[str, list] = defaultdict(list)
    position, frame = -1, None
    for index, track_id, box in samples:
        wanted = start + index
        if wanted != position:
            if not 0 < wanted - position <= 50:  # seeking is slow and imprecise; step over short gaps
                capture.set(cv2.CAP_PROP_POS_FRAMES, wanted)
            else:
                for _ in range(wanted - position - 1):
                    capture.grab()
            ok, frame = capture.read()
            position = wanted
            if not ok:
                frame = None
        crop = None if frame is None else back_crop(frame, box)
        if crop is not None and (found := reader(crop)):
            reads[track_id].append(found)
    capture.release()
    return {track_id: result for track_id, found in reads.items() if (result := vote(found))}


def resolve_conflicts(numbers: dict[str, dict], records: list[dict]) -> dict[str, dict]:
    """Two team-mates on screen at the same time cannot share a number: the weaker claim is dropped."""
    seen: dict[str, set] = defaultdict(set)
    teams: dict[str, Counter] = defaultdict(Counter)
    for index, record in enumerate(records):
        for o in record.get("observations", []):
            if o.get("id") in numbers:
                seen[o["id"]].add(index)
                teams[o["id"]][o.get("teamCluster")] += 1
    kept: dict[str, dict] = {}
    for track_id, entry in sorted(numbers.items(), key=lambda item: -item[1]["confidence"]):
        team = teams[track_id].most_common(1)[0][0] if teams[track_id] else None
        if any(kept_entry["number"] == entry["number"] and kept_entry["team"] == team and seen[other] & seen[track_id]
               for other, kept_entry in kept.items()):
            continue
        kept[track_id] = {**entry, "team": team if team in TEAMS else None}
    return kept


def validate_roster(data) -> dict:
    """Clean {"team-a": {"10": "Name"}, ...}; raises ValueError."""
    if not isinstance(data, dict) or set(data) - set(TEAMS):
        raise ValueError("A roster is {\"team-a\": {number: name}, \"team-b\": {...}}")
    cleaned = {}
    for team, players in data.items():
        if not isinstance(players, dict) or len(players) > 60:
            raise ValueError("Each team maps shirt numbers to names")
        for number, name in players.items():
            if not str(number).isdigit() or not 0 < int(number) < 100 or not isinstance(name, str) or len(name) > 60:
                raise ValueError(f"Bad roster entry: {number!r}")
        cleaned[team] = {str(int(n)): name.strip() for n, name in players.items() if name.strip()}
    return cleaned


def apply_roster(report: dict, roster: dict | None) -> dict:
    """Attach each tracked player's number and roster name to the pace entries (in place)."""
    numbers = (report.get("detection") or {}).get("jerseys") or {}
    for player in (report.get("pace") or {}).get("players") or []:
        entry = numbers.get(player.get("id"))
        player.pop("name", None)
        if not entry:
            continue
        player["jerseyNumber"], player["jerseyConfidence"] = entry["number"], entry["confidence"]
        name = ((roster or {}).get(player.get("team")) or {}).get(entry["number"])
        if name:
            player["name"] = name
    return report
