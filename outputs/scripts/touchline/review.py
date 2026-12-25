"""Human review of detected events: an append-only decision log and a labelled-dataset export.

The status of an event comes from its latest decision. Corrections are cumulative: a later edit
overrides them field by field, a later confirm accepts the corrected event, and dismiss rejects it.
"""
from __future__ import annotations

import copy
import json
import math
import numbers
import os
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .schema import TEAMS

ACTIONS = ("confirm", "dismiss", "edit")
EDITABLE = ("type", "team", "player_id", "frame", "t_video")
ORIGINAL_FIELDS = (*EDITABLE, "t_match", "status")
DETECTOR_FIELDS = (*EDITABLE, "confidence", "sources", "evidence")
LOCK_TIMEOUT = 30.0


@contextmanager
def _locked(lock_path: Path):
    """Exclusive lock across processes (O_APPEND alone is not atomic between processes on Windows)."""
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if os.name == "nt":
            import msvcrt

            deadline = time.monotonic() + LOCK_TIMEOUT
            while True:
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"review log is locked: {lock_path}")
                    time.sleep(0.005)
            try:
                yield
            finally:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)  # released on close
            yield
    finally:
        os.close(fd)


def _clean_changes(changes: dict) -> dict:
    if not isinstance(changes, dict) or not changes:
        raise ValueError("an edit needs a non-empty changes dict")
    unknown = set(changes) - set(EDITABLE)
    if unknown:
        raise ValueError(f"cannot edit {sorted(unknown)}; editable fields are {list(EDITABLE)}")
    clean = dict(changes)
    if "type" in clean and not (isinstance(clean["type"], str) and clean["type"].strip()):
        raise ValueError("type must be a non-empty string")
    if "team" in clean and clean["team"] not in (*TEAMS, None):
        raise ValueError(f"team must be one of {TEAMS} or None")
    if "player_id" in clean and not (clean["player_id"] is None or isinstance(clean["player_id"], str)):
        raise ValueError("player_id must be a string or None")
    if "frame" in clean:
        value = clean["frame"]
        if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < 0:
            raise ValueError("frame must be a non-negative integer")
        clean["frame"] = int(value)
    if "t_video" in clean:
        value = clean["t_video"]
        if not isinstance(value, numbers.Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError("t_video must be a non-negative number of seconds")
        clean["t_video"] = float(value)
    return clean


def _original(event: dict) -> dict:
    """The detector's version of an event, undoing any review already applied to it."""
    base = copy.deepcopy(event)
    review = base.pop("review", None)
    if isinstance(review, dict) and isinstance(review.get("original"), dict):
        base.update(review["original"])
    return base


def _effective_changes(history: list[dict]) -> dict:
    if history[-1]["action"] == "dismiss":
        return {}
    changes: dict = {}
    for record in history:
        if record["action"] == "edit":
            changes.update(record.get("changes") or {})
    return changes


def _reviewed(event: dict, history: list[dict]) -> dict:
    if not history:
        return copy.deepcopy(event)
    latest, result = history[-1], _original(event)
    original = {key: result.get(key) for key in ORIGINAL_FIELDS}
    changes = _effective_changes(history)
    result.update(changes)
    if any(key in changes and changes[key] != original[key] for key in ("frame", "t_video")):
        result["t_match"] = None  # the old match clock no longer describes the corrected moment
    result["status"] = "dismissed" if latest["action"] == "dismiss" else "confirmed"
    result["review"] = {
        "action": latest["action"], "reviewer": latest.get("reviewer"), "note": latest.get("note"),
        "decided_at": latest.get("decided_at"), "record_id": latest.get("record_id"),
        "changes": changes, "original": original, "decisions": len(history),
    }
    return result


class ReviewStore:
    """Decisions stored one JSON object per line. History is only ever appended to."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def decide(self, event_id: str, action: str, changes: dict | None = None, reviewer: str | None = None,
               note: str | None = None) -> dict:
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("event_id is required")
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}")
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError("reviewer is required")
        if action == "edit":
            changes = _clean_changes(changes)
        elif changes:
            raise ValueError(f"changes are only allowed with 'edit', not '{action}'")
        else:
            changes = None
        record = {
            "record_id": uuid.uuid4().hex, "event_id": event_id, "action": action, "changes": changes,
            "reviewer": reviewer.strip(), "note": note,
            "decided_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        }
        self._append(record)
        return record

    def _append(self, record: dict) -> None:
        data = (json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
        with _locked(self.path.with_name(self.path.name + ".lock")):
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o644)
            try:
                size = os.fstat(fd).st_size
                if size:
                    os.lseek(fd, size - 1, os.SEEK_SET)
                    if os.read(fd, 1) != b"\n":
                        data = b"\n" + data  # never glue a record onto a line cut short by a crash
                if os.write(fd, data) != len(data):
                    raise OSError(f"incomplete write to review log: {self.path}")
                os.fsync(fd)
            finally:
                os.close(fd)

    def _records(self) -> list[dict]:
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return []
        records = []
        for line in raw.split(b"\n"):
            try:
                record = json.loads(line)
            except ValueError:  # blank or partial line
                continue
            if isinstance(record, dict) and record.get("action") in ACTIONS and isinstance(record.get("event_id"), str):
                records.append(record)
        return records

    def _by_event(self) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = {}
        for record in self._records():
            grouped.setdefault(record["event_id"], []).append(record)
        return grouped

    def history(self, event_id: str) -> list[dict]:
        return self._by_event().get(event_id, [])

    def apply(self, events: list[dict]) -> list[dict]:
        """Copies of `events` with decisions applied; detector values stay in review["original"]."""
        grouped = self._by_event()
        return [_reviewed(event, grouped.get(event.get("id"), [])) for event in events]

    def export_dataset(self, events: list[dict], out_path: Path, include_unreviewed: bool = False) -> dict:
        """Write one labelled JSON object per event, for later training."""
        grouped = self._by_event()
        rows, skipped, seen = [], 0, set()
        for event in events:
            history = grouped.get(event.get("id"), [])
            seen.add(event.get("id"))
            if not history and not include_unreviewed:
                skipped += 1
                continue
            detector = _original(event)
            final = _reviewed(event, history) if history else None
            latest = history[-1] if history else {}
            label = final["status"] if final else "unreviewed"
            rows.append({
                "event_id": event.get("id"),
                "label": label,
                "detector": {key: detector.get(key) for key in DETECTOR_FIELDS},
                "corrected": final["review"]["changes"] if final else {},
                "final": {key: final.get(key) for key in EDITABLE} if label == "confirmed" else None,
                "reviewer": latest.get("reviewer"),
                "note": latest.get("note"),
                "detected_at": detector.get("created_at"),
                "reviewed_at": latest.get("decided_at"),
                "decisions": len(history),
            })
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        partial = out_path.with_name(out_path.name + ".partial")
        with partial.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                # Round trip turns any NaN or infinity into null so every line is strict JSON.
                safe = json.loads(json.dumps(row), parse_constant=lambda _: None)
                handle.write(json.dumps(safe, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(partial, out_path)
        return {"path": str(out_path), "rows": len(rows), "labels": dict(Counter(r["label"] for r in rows)),
                "unreviewed_skipped": skipped, "unmatched_decided_events": len(set(grouped) - seen)}
