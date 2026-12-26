"""Match clock, score and banners read from broadcast graphics with RapidOCR (ONNX Runtime).

The scoreboard is searched in the top band of the frame and banners in the lower third (and top
band). OCR makes mistakes, so nothing is accepted from a single read: the clock, score and banners
must repeat consistently, and the match clock is never allowed to run backwards (except for the
usual restart at 45:00 / 90:00 / 105:00).

If RapidOCR or its models cannot be loaded, the reader reports `available = False` with a reason,
reads nothing and returns no events. Events are candidates; confidences are heuristic.
"""
from __future__ import annotations

import logging
import os
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..schema import TEAMS, make_event

log = logging.getLogger(__name__)

SOURCE = "broadcast_graphics"
TOP_BAND = 0.18  # fraction of the frame height searched for the scoreboard
LOWER_THIRD = 0.66  # banners are searched below this fraction of the height
SCORE_LOOKBACK_S = 60.0  # the scoreboard updates this long (at most, typically) after a goal
GRAPHIC_DELAY_S = 30.0  # same idea for card and offside graphics

_STOPPAGE_TIMER = re.compile(r"(?<![\d:])(45|90|105|120)(?::00)?\s*\+\s*(\d{1,2}):([0-5]\d)(?!\d)")
_CLOCK = re.compile(r"(?<![\d:+])(\d{1,3}):([0-5]\d)(?![\d:])")
_MINUTE_STOPPAGE = re.compile(r"(?<![\d:])(45|90|105|120)\s*\+\s*(\d{1,2})(?![\d:])")
_HYPHEN_SCORE = re.compile(r"(?<![\d:.+/\-–—])(\d{1,2})\s*[-–—]\s*(\d{1,2})(?![\d:.+/\-–—])")
_CODES_SCORE = re.compile(r"(?<![A-Z])([A-Z]{2,4})\s*(\d{1,2})(?:\s*:\s*(?=\d(?!\d))|\s+)(\d{1,2})\s*([A-Z]{2,4})(?![A-Z])")
_STACKED_ROW = re.compile(r"^([A-Z]{2,4})\s+(\d{1,2})$")
_LABEL = re.compile(r"[A-Z][A-Z .'&]*")
_NOT_TEAMS = {"VAR", "SUB", "SUBS", "GOAL", "HT", "FT", "ET", "IN", "OUT", "MIN", "LIVE", "HD"}
_BANNERS = {
    "var": re.compile(r"\bVAR\b|VARCHECK|VARREVIEW|VIDEO\s*ASSISTANT"),
    "substitution": re.compile(r"SUBSTITUTION|\bSUBS?\b"),
    "yellow_card": re.compile(r"YELLOW\s*CARD"),
    "red_card": re.compile(r"RED\s*CARD|SENT\s*OFF"),
    "offside": re.compile(r"\bOFF\s?SIDE\b"),
    "goal": re.compile(r"\bGOAL\b(?!\s*(?:KICK|LINE|KEEPER))"),
}
_JERSEY = re.compile(r"(?<![\d:+\-.])\b(\d{1,2})\b(?![\d:+\-.']|\s*(?:ST|ND|RD|TH|MIN))")


@dataclass
class OverlayPresence:
    """Whether the scoreboard is on screen. `present` is None when it cannot be judged."""

    present: bool | None
    confidence: float

    def __bool__(self) -> bool:
        return self.present is True


@dataclass
class TextBox:
    text: str
    score: float
    box: tuple[float, float, float, float]


class RapidOcrEngine:
    """Callable: BGR image -> list[TextBox]."""

    def __init__(self):
        from rapidocr import RapidOCR

        # Detection is capped on the long side; the default upscales thin bands and is many times slower.
        # ONNX Runtime's default of one thread per core is markedly slower on hybrid Intel CPUs.
        self._ocr = RapidOCR(params={"Global.log_level": "critical", "Global.use_cls": False,
                                     "Det.limit_type": "max", "Det.limit_side_len": 1280,
                                     "EngineConfig.onnxruntime.intra_op_num_threads": min(8, os.cpu_count() or 1)})

    def __call__(self, image: np.ndarray) -> list[TextBox]:
        result = self._ocr(image)
        texts, boxes, scores = (getattr(result, key, None) for key in ("txts", "boxes", "scores"))
        if texts is None or boxes is None:
            return []
        found = []
        for text, box, score in zip(texts, boxes, scores):
            points = np.asarray(box, dtype=float).reshape(-1, 2)
            found.append(TextBox(str(text), float(score), (*points.min(0), *points.max(0))))
        return found


def _normalise(text: str) -> str:
    text = text.upper().replace("：", ":").replace("＋", "+")
    text = re.sub(r"(?<=\d)[.;](?=\d{2}(?!\d))", ":", text)
    return re.sub(r"(?<=\d)O|O(?=\d)", "0", text)


def format_clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def parse_clock(text: str) -> dict | None:
    """Parse "12:34", "45:00 +02:13" (stoppage timer) or "45+2" into seconds of match time."""
    text = _normalise(text)
    if found := _STOPPAGE_TIMER.search(text):
        base, minutes, seconds = map(int, found.groups())
        total = (base + minutes) * 60 + seconds
        return {"seconds": total, "display": format_clock(total), "minuteOnly": False}
    if found := _CLOCK.search(text):
        minutes, seconds = map(int, found.groups())
        if minutes <= 130:
            total = minutes * 60 + seconds
            return {"seconds": total, "display": format_clock(total), "minuteOnly": False}
    if found := _MINUTE_STOPPAGE.search(text):
        base, extra = map(int, found.groups())
        return {"seconds": (base + extra) * 60, "display": f"{base}+{extra}", "minuteOnly": True}
    return None


def _strip_clocks(text: str) -> str:
    for pattern in (_STOPPAGE_TIMER, _CLOCK, _MINUTE_STOPPAGE):
        text = pattern.sub(" | ", text)
    return text


def _label(fragment: str, last: bool) -> str:
    labels = [found.strip(" .") for found in _LABEL.findall(fragment)]
    labels = [value for value in labels if value and value not in _NOT_TEAMS]
    return (labels[-1] if last else labels[0]) if labels else ""


def parse_score(text: str) -> tuple[tuple[int, int], tuple[str, str]] | None:
    """((left, right), (left label, right label)) from a scoreboard row such as "BAR 2 - 1 RMA"."""
    text = _strip_clocks(_normalise(text))
    if found := _HYPHEN_SCORE.search(text):
        score = (int(found.group(1)), int(found.group(2)))
        labels = (_label(text[:found.start()].split("|")[-1], True), _label(text[found.end():].split("|")[0], False))
    elif (found := _CODES_SCORE.search(text)) and not {found.group(1), found.group(4)} & _NOT_TEAMS:
        score = (int(found.group(2)), int(found.group(3)))
        labels = (found.group(1), found.group(4))
    else:
        return None
    return (score, labels) if max(score) <= 20 else None


def team_matches(label: str, name: str) -> bool:
    """Whether a scoreboard label ("BAR", "RMA", "Real Madrid") can stand for a team name."""
    code = re.sub(r"[^A-Z0-9]", "", label.upper())
    words = re.findall(r"[A-Z0-9]+", name.upper())
    compact = "".join(words)
    if len(code) < 2 or not compact or re.fullmatch(r"TEAM[AB]", compact):
        return False
    if code == compact or (len(code) >= 3 and compact.startswith(code)):
        return True
    if len(words) < 2:
        return False
    if code == "".join(word[0] for word in words):
        return True
    remaining = iter(compact)
    return (len(code) >= 3 and code[0] == compact[0] and all(letter in remaining for letter in code)
            and any(word[0] in code[1:] for word in words[1:]))


def _rows(boxes: list[TextBox]) -> list[tuple[str, list[TextBox]]]:
    """Group text boxes into horizontal runs (same line, no wide gap)."""
    lines: list[list[TextBox]] = []
    for box in sorted(boxes, key=lambda b: b.box[1] + b.box[3]):
        centre, height = (box.box[1] + box.box[3]) / 2, box.box[3] - box.box[1]
        for line in lines:
            other = line[0].box
            if abs(centre - (other[1] + other[3]) / 2) <= 0.5 * max(height, other[3] - other[1]):
                line.append(box)
                break
        else:
            lines.append([box])
    rows = []
    for line in lines:
        line.sort(key=lambda b: b.box[0])
        run = [line[0]]
        for box in line[1:]:
            if box.box[0] - run[-1].box[2] > 4 * (run[-1].box[3] - run[-1].box[1]):
                rows.append(run)
                run = []
            run.append(box)
        rows.append(run)
    return [(" ".join(b.text for b in run), run) for run in rows]


def _union(boxes: list[TextBox]) -> tuple[int, int, int, int]:
    values = np.array([b.box for b in boxes])
    return (int(values[:, 0].min()) - 4, int(values[:, 1].min()) - 4,
            int(values[:, 2].max()) + 4, int(values[:, 3].max()) + 4)


def _consistent(first, second, tolerance: float = 1.5) -> bool:
    """Two (t_video, clock) reads that can both be right: not backwards, at most real time."""
    elapsed = second[0] - first[0]
    advanced = second[1]["seconds"] - first[1]["seconds"]
    if elapsed < 0 or advanced < 0:
        return False
    if first[1]["minuteOnly"] or second[1]["minuteOnly"]:
        return advanced <= elapsed + 60 + tolerance
    frozen = advanced == 0 and first[1]["seconds"] % 2700 in (0, 900)
    return frozen or abs(advanced - elapsed) <= tolerance


def _may_follow(last, new) -> bool:
    """Whether a new confirmed run may follow the previous one without breaking monotonicity."""
    if new[1]["seconds"] >= last[1]["seconds"] - 1:
        return True
    return new[0] - last[0] >= 10 and any(
        start <= new[1]["seconds"] <= start + 600 <= last[1]["seconds"] + 600 for start in (2700, 5400, 6300))


def _clock_segments(observations: list, needed: int) -> list[list]:
    segments: list[list] = []
    pending: list = []
    for observation in observations:
        if segments and _consistent(segments[-1][-1], observation):
            segments[-1].append(observation)
            pending = []
            continue
        if pending and not _consistent(pending[-1], observation):
            pending = []
        pending.append(observation)
        if len(pending) < needed:
            continue
        first = pending[0]
        if not segments or _may_follow(segments[-1][-1], first):
            segments.append(pending)
            pending = []
            continue
        contradicted = sum(c["seconds"] > first[1]["seconds"] for s in segments for _, c in s)
        if len(pending) >= max(6, 3 * needed) and len(pending) > contradicted:  # the earlier lock was wrong
            segments = [[o for o in s if o[1]["seconds"] <= first[1]["seconds"]] for s in segments]
            segments = [s for s in segments if s] + [pending]
            pending = []
    return segments


class BroadcastGraphicsReader:
    """Accumulates OCR reads of sampled frames; `events()` and `clock_at()` interpret them."""

    def __init__(self, team_names: dict | None = None, *, team_codes: dict | None = None, min_consistent: int = 2,
                 score_consistent: int = 3, banner_gap_s: float = 8.0, ocr=None):
        self.team_names = dict(team_names or {})
        self.team_codes = {team: code.upper() for team, code in (team_codes or {}).items()}
        self.min_consistent = max(1, min_consistent)
        self.score_consistent = max(1, score_consistent)
        self.banner_gap_s = banner_gap_s
        self.available = True
        self.reason: str | None = None
        self.fps: float | None = None
        self.failed_reads = 0
        self._ocr = ocr
        self._reads: list[dict] = []
        self._boards: list[tuple[tuple, np.ndarray]] = []  # (scoreboard box, grey top band)

    # ------------------------------------------------------------------ reading
    def ensure_engine(self) -> bool:
        if self._ocr is None and self.available:
            try:
                import cv2

                engine = RapidOcrEngine()
                image = np.zeros((64, 240, 3), np.uint8)
                cv2.putText(image, "12:34", (20, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2)
                engine(image)  # models load lazily; fail here rather than mid-match
                self._ocr = engine
            except Exception as error:
                self.available = False
                self.reason = f"OCR unavailable: {type(error).__name__}: {error}"
                log.warning(self.reason)
        return self.available

    def read(self, frame_bgr: np.ndarray, t_video: float) -> dict | None:
        """OCR one frame. Returns what was read (unconfirmed), or None if nothing could be read."""
        if frame_bgr is None or frame_bgr.size == 0 or not self.ensure_engine():
            return None
        height = frame_bgr.shape[0]
        top_edge, lower_edge = int(height * TOP_BAND), int(height * LOWER_THIRD)
        try:
            top = self._ocr(frame_bgr[:top_edge])
            lower = [TextBox(b.text, b.score, (b.box[0], b.box[1] + lower_edge, b.box[2], b.box[3] + lower_edge))
                     for b in self._ocr(frame_bgr[lower_edge:])]
        except Exception as error:
            self.failed_reads += 1
            log.warning("OCR failed at %.2fs: %s", t_video, error)
            return None
        record = self._interpret(top, lower, float(t_video))
        self._reads.append(record)
        if record["board"] and record["score"] and len(self._boards) < 12:
            import cv2

            self._boards.append((record["board"], cv2.cvtColor(frame_bgr[:top_edge], cv2.COLOR_BGR2GRAY)))
        return record

    def _interpret(self, top: list[TextBox], lower: list[TextBox], t_video: float) -> dict:
        record = {"t": t_video, "clock": None, "score": None, "labels": ("", ""), "banners": {}, "board": None,
                  "text": [b.text for b in top + lower]}
        top_rows, board = _rows(top), []
        stacked = []
        for text, boxes in top_rows:
            if record["score"] is None and (parsed := parse_score(text)):
                record["score"], record["labels"] = parsed
                board += boxes
            if found := _STACKED_ROW.match(_normalise(text).strip()):
                stacked.append((found.group(1), int(found.group(2)), boxes))
        if record["score"] is None and len(stacked) == 2 and not {stacked[0][0], stacked[1][0]} & _NOT_TEAMS:
            record["score"] = (stacked[0][1], stacked[1][1])
            record["labels"] = (stacked[0][0], stacked[1][0])
            board += stacked[0][2] + stacked[1][2]
        for text, boxes in top_rows:
            if record["clock"] is None and (clock := parse_clock(text)):
                record["clock"] = clock
                board += boxes
        if board:
            record["board"] = _union(board)
        for text, boxes in top_rows + _rows(lower):
            upper = _normalise(text)
            for kind, pattern in _BANNERS.items():
                if not pattern.search(upper) or (kind == "goal" and re.search(r"NO\s*GOAL", upper)):
                    continue
                numbers = _JERSEY.findall(_strip_clocks(upper))
                record["banners"].setdefault(kind, {
                    "text": text, "ocrScore": round(float(np.mean([b.score for b in boxes])), 3),
                    "jerseyNumber": int(numbers[0]) if len(numbers) == 1 else None,
                    "team": self._team_in_text(upper), "noGoal": bool(re.search(r"NO\s*GOAL", upper)),
                    "secondYellow": bool(re.search(r"(SECOND|2ND)\s*YELLOW", upper)),
                })
        return record

    # ------------------------------------------------------------------ teams
    def _team_for(self, label: str) -> str | None:
        hits = [team for team in TEAMS if label and (label.upper() == self.team_codes.get(team)
                                                     or team_matches(label, str(self.team_names.get(team, ""))))]
        return hits[0] if len(hits) == 1 else None

    def _team_for_side(self, side: int, labels: tuple[str, str]) -> str | None:
        own, other = self._team_for(labels[side]), self._team_for(labels[1 - side])
        if own:
            return own if own != other else None
        return (TEAMS[1] if other == TEAMS[0] else TEAMS[0]) if other else None

    def _team_in_text(self, text: str) -> str | None:
        words = re.findall(r"[A-Z]+", text)
        hits = set()
        for team in TEAMS:
            name = str(self.team_names.get(team, "")).upper()
            if name and not re.fullmatch(r"TEAM [AB]", name) and re.search(rf"\b{re.escape(name)}\b", text):
                hits.add(team)
            elif self.team_codes.get(team) in words or any(len(w) == 3 and team_matches(w, name) for w in words
                                                           if w not in _NOT_TEAMS | {"RED", "CARD", "FOR"}):
                hits.add(team)
        return hits.pop() if len(hits) == 1 else None

    def _board_codes(self) -> dict[str, str]:
        """Three-letter codes on the scoreboard mapped to teams, for banners that only give the code."""
        codes: dict[str, str] = {}
        for read in self._sorted_reads():
            labels = read["labels"]
            for side in (0, 1):
                if labels[side] and (team := self._team_for_side(side, labels)):
                    codes[labels[side].upper()] = team
        return codes

    # ------------------------------------------------------------------ interpretation
    def _sorted_reads(self) -> list[dict]:
        return sorted(self._reads, key=lambda r: r["t"])

    def clock_at(self, t_video: float, max_extrapolation_s: float = 30.0) -> str | None:
        """Match clock at a video time, or None when no confirmed reading is close enough."""
        observations = [(r["t"], r["clock"]) for r in self._sorted_reads() if r["clock"]]
        best = None
        for segment in _clock_segments(observations, self.min_consistent):
            distance = max(segment[0][0] - t_video, t_video - segment[-1][0], 0.0)
            if distance <= max_extrapolation_s and (best is None or distance <= best[0]):
                best = (distance, segment)
        if best is None:
            return None
        segment = best[1]
        index = max(0, sum(t <= t_video + 1e-6 for t, _ in segment) - 1)
        clock = segment[index][1]
        if clock["minuteOnly"]:
            return clock["display"]
        local = [(t, c["seconds"]) for t, c in segment[max(0, index - 2):index + 3] if not c["minuteOnly"]]
        same = [t for t, seconds in local if seconds == clock["seconds"]]
        if len(same) >= 3 and max(same) - min(same) >= 2:  # the clock is stopped on screen
            return clock["display"]
        offset = float(np.median([seconds - t for t, seconds in local]))
        return format_clock(round(offset + t_video))

    def score_timeline(self) -> tuple[tuple[int, int] | None, list[dict]]:
        """(current confirmed score, confirmed changes)."""
        accepted = pending = last_old = None
        run: list[dict] = []
        changes: list[dict] = []
        for read in self._sorted_reads():
            score = read["score"]
            if score is None:
                continue
            if score == accepted:
                pending, run, last_old = None, [], read["t"]
                continue
            if score != pending:
                pending, run = score, []
            run.append(read)
            if len(run) >= self.score_consistent:
                if accepted is not None:
                    labels = tuple(Counter(r["labels"][side] for r in run).most_common(1)[0][0] for side in (0, 1))
                    changes.append({"t": run[0]["t"], "from": accepted, "to": score, "labels": labels,
                                    "reads": len(run), "lastOldT": last_old})
                accepted, last_old, pending, run = score, run[-1]["t"], None, []
        return accepted, changes

    def _appearances(self, kind: str) -> list[list[dict]]:
        groups: list[list[tuple[int, dict]]] = []
        for index, read in enumerate(self._sorted_reads()):
            if kind not in read["banners"]:
                continue
            if groups and read["t"] - groups[-1][-1][1]["t"] <= self.banner_gap_s:
                groups[-1].append((index, read))
            else:
                groups.append([(index, read)])
        confirmed = []
        for group in groups:
            run = longest = 1
            for (first, _), (second, _) in zip(group, group[1:]):
                run = run + 1 if second == first + 1 else 1
                longest = max(longest, run)
            if longest >= self.min_consistent:
                confirmed.append([read for _, read in group])
        return confirmed

    def events(self, fps: float | None = None) -> list[dict]:
        fps = float(fps or self.fps or 25.0)
        events: list[dict] = []

        def emit(kind, t, confidence, evidence, team=None):
            events.append(make_event(kind, int(round(t * fps)), t, team=team, confidence=confidence,
                                     evidence=evidence, sources=[SOURCE], t_match=self.clock_at(t)))

        for change in self.score_timeline()[1]:
            old, new, labels = change["from"], change["to"], change["labels"]
            delta = (new[0] - old[0], new[1] - old[1])
            changed = [side for side in (0, 1) if delta[side]]
            clean = len(changed) == 1 and abs(delta[changed[0]]) == 1
            side = changed[0] if len(changed) == 1 else None
            team = None if side is None else self._team_for_side(side, labels)
            direction = "increase" if min(delta) >= 0 else "decrease" if max(delta) <= 0 else "mixed"
            evidence = {"from": f"{old[0]}-{old[1]}", "to": f"{new[0]}-{new[1]}", "direction": direction,
                        "side": None if side is None else ("left", "right")[side], "reads": change["reads"],
                        "teamLabel": None if side is None else labels[side] or None,
                        "lastOldScoreT": change["lastOldT"], "lookbackS": SCORE_LOOKBACK_S}
            confidence = (0.9 if direction == "increase" else 0.75) if clean else 0.5
            emit("score_change", change["t"], confidence, evidence, team)
            for scorer in (0, 1):
                if delta[scorer] > 0:
                    emit("goal", change["t"], 0.85 if clean else 0.4,
                         {**evidence, "side": ("left", "right")[scorer], "teamLabel": labels[scorer] or None,
                          "note": "The scoreboard updates after the goal; the goal happened before this time."},
                         self._team_for_side(scorer, labels))

        kinds = {"var": "var_check", "substitution": "substitution", "yellow_card": "card", "red_card": "card",
                 "offside": "offside_flag", "goal": "goal"}
        for banner, kind in kinds.items():
            for group in self._appearances(banner):
                infos = [read["banners"][banner] for read in group]
                t = group[0]["t"]
                extra = min(3, len(group) - self.min_consistent + 1)
                confidence = min(0.9, float(np.mean([i["ocrScore"] for i in infos])) * (0.6 + 0.1 * extra))
                if banner == "yellow_card" and any("red_card" in r["banners"] for r in group):
                    continue  # one "second yellow / red card" graphic, reported as the red card
                evidence = {"bannerText": infos[0]["text"], "reads": len(group), "bannerUntilT": group[-1]["t"]}
                numbers = Counter(i["jerseyNumber"] for i in infos if i["jerseyNumber"] is not None)
                if numbers:
                    evidence["jerseyNumber"] = numbers.most_common(1)[0][0]
                if kind == "card":
                    evidence["colour"] = "red" if banner == "red_card" else "yellow"
                    if any(i["secondYellow"] for i in infos):
                        evidence["secondYellow"] = True
                if banner == "var" and any(i["noGoal"] for i in infos):
                    evidence["noGoal"] = True
                if banner in ("yellow_card", "red_card", "offside"):
                    evidence["lookbackS"] = GRAPHIC_DELAY_S  # these graphics follow the action
                team = next((i["team"] for i in infos if i["team"]), None)
                if team is None:
                    codes = self._board_codes()
                    named = {codes[w] for i in infos for w in re.findall(r"[A-Z]+", i["text"].upper()) if w in codes}
                    team = named.pop() if len(named) == 1 else None
                if banner == "goal":
                    scored = [e for e in events if e["type"] == "goal" and abs(e["t_video"] - t) <= SCORE_LOOKBACK_S
                              and (team is None or e["team"] in (None, team))]
                    if scored:
                        scored[0]["evidence"]["goalBanner"] = evidence["bannerText"]
                        continue
                    confidence *= 0.7
                    evidence["lookbackS"] = SCORE_LOOKBACK_S
                emit(kind, t, confidence, evidence, team)
        return sorted(events, key=lambda e: e["t_video"])

    # ------------------------------------------------------------------ overlay presence
    def overlay_present(self, frame_bgr: np.ndarray) -> OverlayPresence:
        """Is the scoreboard visible? Its disappearance is a cue for replays and cutaways."""
        if frame_bgr is None or frame_bgr.size == 0:
            return OverlayPresence(None, 0.0)
        similarity = self._board_similarity(frame_bgr)
        if similarity is not None:
            present = similarity >= 0.6
            margin = (similarity - 0.6) / 0.4 if present else (0.6 - similarity) / 0.6
            return OverlayPresence(present, round(float(0.5 + 0.45 * np.clip(margin, 0, 1)), 3))
        if not self.ensure_engine():
            return OverlayPresence(None, 0.0)
        try:
            rows = _rows(self._ocr(frame_bgr[:int(frame_bgr.shape[0] * TOP_BAND)]))
        except Exception as error:
            log.warning("OCR failed: %s", error)
            return OverlayPresence(None, 0.0)
        found = any(parse_clock(text) or parse_score(text) for text, _ in rows)
        return OverlayPresence(found, 0.7 if found else 0.4)

    def _board_similarity(self, frame_bgr: np.ndarray) -> float | None:
        """Correlation with the pixels of the scoreboard that stayed constant across reads."""
        if len(self._boards) < 2:
            return None
        import cv2

        x1, y1, x2, y2 = (int(v) for v in np.median(np.array([box for box, _ in self._boards]), axis=0))
        band_shape = self._boards[0][1].shape
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(band_shape[1], x2), min(band_shape[0], y2)
        crops = [band[y1:y2, x1:x2] for _, band in self._boards if band.shape == band_shape]
        if x2 - x1 < 8 or y2 - y1 < 8 or len(crops) < 2:
            return None
        stack = np.stack(crops).astype(np.float32)
        stable = stack.std(axis=0) < 15
        if stable.mean() < 0.15:
            return None
        scale = band_shape[1] / frame_bgr.shape[1]
        if abs(scale - 1) > 1e-3:
            frame_bgr = cv2.resize(frame_bgr, None, fx=scale, fy=scale)
        grey = cv2.cvtColor(frame_bgr[:band_shape[0]], cv2.COLOR_BGR2GRAY)[y1:y2, x1:x2].astype(np.float32)
        if grey.shape != stable.shape:
            return None
        expected, seen = stack.mean(axis=0)[stable], grey[stable]
        if expected.std() < 8:
            return float(np.clip(1 - np.abs(expected - seen).mean() / 60, 0, 1))
        if seen.std() < 1:
            return 0.0
        return float(np.corrcoef(expected, seen)[0, 1])


def read_video(path, fps_sample: float = 1.0, team_names: dict | None = None, *,
               reader: BroadcastGraphicsReader | None = None, max_seconds: float | None = None) -> BroadcastGraphicsReader:
    """OCR `fps_sample` frames per second of a video. Returns the reader; problems are in `reader.reason`."""
    reader = reader or BroadcastGraphicsReader(team_names)
    if fps_sample <= 0 or not reader.ensure_engine():
        return reader
    try:
        import av

        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            rate = stream.average_rate or stream.guessed_rate
            reader.fps = float(rate) if rate else None
            start = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
            step, due = 1.0 / fps_sample, 0.0
            for frame in container.decode(stream):
                if frame.time is None:
                    continue
                t = float(frame.time) - start
                if max_seconds is not None and t > max_seconds:
                    break
                if t + 1e-3 < due:
                    continue
                reader.read(frame.to_ndarray(format="bgr24"), t)
                while due <= t + 1e-3:
                    due += step
    except Exception as error:
        reader.reason = f"could not read video: {type(error).__name__}: {error}"
        log.warning(reader.reason)
    return reader
