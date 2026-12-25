"""Card ledger and simple card-colour cues.

Colour detection on footage is weak evidence (kits, boards and bibs are also yellow or red), so the
vision cues stay at low confidence until a banner or a reviewer supports them.
"""
from __future__ import annotations

import numpy as np

from ..schema import make_event

SECOND_YELLOW_SOURCE = "card_ledger"
RAISED_SOURCE = "raised_card_vision"
SAME_CARD_GAP_S = 60.0  # repeated graphics / gestures for one booking


def card_colour(event: dict) -> str | None:
    if event.get("type") in ("yellow_card", "red_card"):
        return event["type"].split("_")[0]
    if event.get("type") != "card":
        return None
    evidence = event.get("evidence") or {}
    colour = evidence.get("colour") or evidence.get("color")
    return str(colour).lower() if colour else None


def _identities(event: dict) -> list[tuple]:
    keys = []
    if event.get("player_id"):
        keys.append(("player", event.get("team"), str(event["player_id"])))
    number = (event.get("evidence") or {}).get("jerseyNumber")
    if number is not None and event.get("team"):  # both teams have a number 5
        keys.append(("jersey", event["team"], int(number)))
    return keys


def _same_player(first: dict, second: dict) -> bool:
    teams = {first.get("team"), second.get("team")} - {None}
    if len(teams) > 1:
        return False
    if first.get("player_id") and second.get("player_id"):
        return str(first["player_id"]) == str(second["player_id"])
    return bool({k for k in _identities(first) if k[0] == "jersey"} & set(_identities(second)))


def apply_second_yellow(events: list[dict], same_card_gap_s: float = SAME_CARD_GAP_S) -> list[dict]:
    """Return `events` plus a "red_card" candidate for every second yellow of the same player.

    Yellows for one player closer together than `same_card_gap_s` are one booking seen twice.
    Cards without a player id or a (team, jersey number) cannot be attributed and are left alone.
    Events with status "dismissed" are ignored.
    """
    ordered = sorted(events, key=lambda e: e.get("t_video", 0.0))
    live = [e for e in ordered if e.get("status") != "dismissed"]
    bookings: list[list[dict]] = []
    added: list[dict] = []
    for event in live:
        if card_colour(event) != "yellow" or not _identities(event):
            continue
        history = next((b for b in bookings if _same_player(b[-1], event)), None)
        if history is None:
            bookings.append([event])
            continue
        if event["t_video"] - history[-1]["t_video"] < same_card_gap_s:
            continue
        history.append(event)
        if len(history) != 2:
            continue
        first = history[0]
        if any(card_colour(e) == "red" and _same_player(e, event)
               and abs(e["t_video"] - event["t_video"]) < same_card_gap_s for e in live):
            continue  # the red card is already in the list
        number = (event.get("evidence") or {}).get("jerseyNumber", (first.get("evidence") or {}).get("jerseyNumber"))
        evidence = {"colour": "red", "secondYellow": True, "yellowCardIds": [first["id"], event["id"]],
                    "yellowCardTimes": [first["t_video"], event["t_video"]]}
        if number is not None:
            evidence["jerseyNumber"] = number
        added.append(make_event(
            "red_card", event["frame"], event["t_video"], team=event.get("team") or first.get("team"),
            player_id=event.get("player_id") or first.get("player_id"),
            confidence=first["confidence"] * event["confidence"],  # both bookings must be right
            evidence=evidence, sources=sorted({SECOND_YELLOW_SOURCE, *first["sources"], *event["sources"]}),
            t_match=event.get("t_match"), event_id=f"red_card-second-yellow-{event['id']}"))
    return sorted(ordered + added, key=lambda e: e.get("t_video", 0.0))


def _colour_masks(bgr: np.ndarray, min_saturation: int = 120) -> dict[str, np.ndarray]:
    import cv2

    hue, saturation, value = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    vivid = saturation >= min_saturation
    return {
        "yellow": (vivid & (value >= 120) & (hue >= 19) & (hue <= 35)).astype(np.uint8),
        "red": (vivid & (value >= 90) & ((hue <= 7) | (hue >= 170))).astype(np.uint8),
    }


def detect_card_colour(crop_bgr: np.ndarray) -> tuple[str | None, float]:
    """Colour of a crop that is expected to show a card: ("yellow"|"red"|None, confidence)."""
    if crop_bgr is None or crop_bgr.ndim != 3 or crop_bgr.size == 0:
        return None, 0.0
    fractions = {name: float(mask.mean()) for name, mask in _colour_masks(crop_bgr).items()}
    colour = max(fractions, key=fractions.get)
    other = min(fractions.values())
    if fractions[colour] < 0.25 or fractions[colour] < 2 * other:
        return None, 0.0
    return colour, round(min(0.9, 0.3 + 0.7 * (fractions[colour] - other)), 3)


def detect_raised_cards(frame_bgr: np.ndarray, referee_boxes: list) -> list[dict]:
    """Small saturated yellow/red rectangles above a referee's head or raised arm.

    Returns [{"colour", "confidence" (<= 0.4), "box", "refereeBox"}].
    """
    import cv2

    if frame_bgr is None or frame_bgr.size == 0:
        return []
    height, width = frame_bgr.shape[:2]
    found = []
    for referee in referee_boxes or []:
        x1, y1, x2, y2 = (float(v) for v in referee)
        box_w, box_h = x2 - x1, y2 - y1
        if box_w < 4 or box_h < 16:
            continue
        left, right = max(0, int(x1 - 0.6 * box_w)), min(width, int(x2 + 0.6 * box_w))
        top, bottom = max(0, int(y1 - 0.4 * box_h)), min(height, int(y1 + 0.22 * box_h))
        if right - left < 3 or bottom - top < 3:
            continue
        torso = frame_bgr[max(0, int(y1 + 0.2 * box_h)):min(height, int(y1 + 0.55 * box_h)),
                          max(0, int(x1 + 0.2 * box_w)):min(width, int(x2 - 0.2 * box_w))]
        kit = {name: float(mask.mean()) if mask.size else 0.0 for name, mask in _colour_masks(torso).items()} \
            if torso.size else {"yellow": 0.0, "red": 0.0}
        for colour, mask in _colour_masks(frame_bgr[top:bottom, left:right], 150).items():
            if kit[colour] > 0.25:
                continue  # the referee wears this colour; a card cannot be told apart
            count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for index in range(1, count):
                x, y, w, h, area = (int(v) for v in stats[index])
                share = area / (box_w * box_h)
                extent = area / float(w * h)
                touches_edge = x == 0 or y == 0 or x + w >= mask.shape[1]
                if area < 12 or not 0.002 <= share <= 0.05 or not 0.7 <= h / w <= 2.6 or extent < 0.7 or touches_edge:
                    continue
                confidence = 0.15 + 0.15 * min(1.0, (extent - 0.7) / 0.25) + (0.1 if top + y + h <= y1 + 0.05 * box_h else 0.0)
                found.append({"colour": colour, "confidence": round(min(0.4, confidence), 3),
                              "box": [left + x, top + y, left + x + w, top + y + h],
                              "refereeBox": [x1, y1, x2, y2]})
    return found


def raised_card_events(frame_bgr: np.ndarray, referee_boxes: list, frame_index: int, t_video: float) -> list[dict]:
    """`detect_raised_cards` as "card" candidate events (player and team unknown)."""
    return [make_event("card", frame_index, t_video, confidence=hit["confidence"],
                       evidence={"colour": hit["colour"], "cardBox": hit["box"], "refereeBox": hit["refereeBox"]},
                       sources=[RAISED_SOURCE], event_id=f"card-{frame_index}-raised-{number}")
            for number, hit in enumerate(detect_raised_cards(frame_bgr, referee_boxes))]
