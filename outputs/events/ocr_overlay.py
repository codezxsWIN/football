#!/usr/bin/env python3
"""
ocr_overlay.py — OCR of match clock, score, card icons, and VAR/substitution banners.

Run standalone:
    python -m scripts.events.ocr_overlay --help

Extracts text from broadcast graphics overlays using OpenCV + pytesseract.
Key functions:
- Clock mapping: use detected clock value to map video time → match time
- Score extraction: read current score (e.g., "1-0")
- Card icons: detect yellow/red card symbols
- VAR/substitution banners: identify on-screen graphics
- Monotonic-time filter: tolerate OCR errors by maintaining strictly increasing video→match time mapping

Common event schema (NDJSON, one object per line):
  id, type, frame, t_video, t_match (nullable), team, player_id (nullable),
  confidence (0 to 1), status (candidate | confirmed | dismissed),
  evidence (dict of the signals that fired), sources (list of detectors),
  created_at
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# OCR configuration
# ---------------------------------------------------------------------------
# Default pytesseract PSM modes for different graphic element types
PSM_CLOCK = 7      # single line of digits
PSM_SCORE = 7      # single line, digits only
PSM_SMALL = 13     # small text
PSM_SINGLE = 7     # single word

# Confidence thresholds
OCR_CONFIDENCE_THRESHOLD = 0.6
CLOCK_SCORE_CONFIDENCE_MIN = 0.5

# Time mapping: typical broadcast clock format "00:45.2" = minutes:seconds.frames
# We treat the clock as monotonic non-increasing as video plays
CLOCK_DIGIT_WIDTH = 7   # approximate pixel width per digit
CLOCK_DIGIT_HEIGHT = 14  # approximate pixel height per digit


# ---------------------------------------------------------------------------
# Helper: extract text region from a graphic banner
# ---------------------------------------------------------------------------

def extract_text_region(
    frame: np.ndarray,
    box_xyxy: list[int],
    margin_pct: float = 0.1,
) -> np.ndarray | None:
    """
    Extract a text region from a bounding box with margin,
    suitable for OCR preprocessing.

    Args:
        frame: Input BGR frame.
        box_xyxy: [x1, y1, x2, y2] in pixel coordinates.
        margin_pct: Fractional margin to add around the text area.

    Returns:
        Preprocessed grayscale image ready for OCR, or None if box too small.
    """
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    w, h = max(1, x2 - x1), max(1, y2 - y1)

    # Add margin
    mx = int(w * margin_pct)
    my = int(h * margin_pct)
    x1_m = max(0, x1 - mx)
    y1_m = max(0, y1 - my)
    x2_m = min(frame.shape[1], x2 + mx)
    y2_m = min(frame.shape[0], y2 + my)

    if x2_m - x1_m < 10 or y2_m - y1_m < 10:
        return None

    crop = frame[y1_m:y2_m, x1_m:x2_m]
    if crop.size == 0:
        return None

    # Convert to grayscale and threshold for clean text
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Invert if text is light on dark background
    # Assume dark text on light background (typical broadcast graphics)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


# ---------------------------------------------------------------------------
# Helper: clock face extraction
# ---------------------------------------------------------------------------

def extract_clock(
    frame: np.ndarray,
    clock_box: list[int],
) -> Optional[Dict[str, Any]]:
    """
    Extract clock value from a broadcast clock graphic.

    Returns dict with "text" (raw OCR string) and "confidence" (0-1),
    or None if no clock detected.
    """
    region = extract_text_region(frame, clock_box)
    if region is None:
        return None

    # Apply preprocessing: dilate to connect broken digits, erode noise
    kernel = np.ones((3, 3), np.uint8)
    region = cv2.dilate(region, kernel, iterations=1)
    region = cv2.erode(region, kernel, iterations=1)

    # Resize for better OCR (scale up 2x with interpolation)
    region = cv2.resize(region, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    # OCR: single line of digits
    text = pytesseract.image_to_string(
        region, config="--psm 7 -c tessedit_char_whitelist=0123456789:"
    ).strip()

    digits = "".join(ch for ch in text if ch.isdigit() or ch == ":")
    confidence = 1.0  # placeholder; pytesseract doesn't give easy raw confidence

    if not digits or digits == ":":
        return None

    return {
        "text": digits,
        "confidence": round(min(1.0, confidence), 3),
    }


# ---------------------------------------------------------------------------
# Helper: score extraction
# ---------------------------------------------------------------------------

def extract_score(
    frame: np.ndarray,
    score_box: list[int],
) -> Optional[Dict[str, Any]]:
    """
    Extract score from a broadcast score graphic (e.g., "1-0", "2-2", "0-0").

    Returns dict with "home", "away" goal counts and "confidence", or None.
    """
    region = extract_text_region(frame, score_box)
    if region is None:
        return None

    # Threshold cleanup
    kernel = np.ones((3, 3), np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, kernel)

    # OCR: allow digits and hyphen
    text = pytesseract.image_to_string(
        region, config="--psm 7 -c tessedit_char_whitelist=0123456789-"
    ).strip()

    # Parse "X-Y" format
    if "-" in text:
        parts = text.split("-")
        try:
            home = int(parts[0]) if parts[0].strip() else None
            away = int(parts[1]) if parts[1].strip() else None
            if home is not None and away is not None:
                return {
                    "home": home,
                    "away": away,
                    "text": text,
                    "confidence": round(min(1.0, 0.8), 3),  # heuristic confidence
                }
        except ValueError:
            pass

    # Try single number (e.g., "1" for one team's score)
    try:
        val = int(text)
        return {
            "home": val,
            "away": None,  # unknown format
            "text": text,
            "confidence": round(min(1.0, 0.7), 3),
        }
    except ValueError:
        pass

    return None


# ---------------------------------------------------------------------------
# Helper: card icon detection
# ---------------------------------------------------------------------------

def detect_card_icon(
    frame: np.ndarray,
    card_box: list[int],
) -> Optional[Dict[str, Any]]:
    """
    Detect card color (yellow/red) from a close-up graphic.

    Returns dict with "color" ("yellow" or "red") and "confidence", or None.
    """
    region = extract_text_region(frame, card_box, margin_pct=0.2)
    if region is None:
        return None

    # Convert to HSV for color analysis
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

    # Yellow card: typical BGR ~ (0, 165, 255) in HSV: low-mid H, high S, high V
    # Red card: typical BGR ~ (0, 0, 255) in HSV: low H, mid S, high V
    lower_yellow = np.array([20, 100, 100], dtype=np.uint8)
    upper_yellow = np.array([40, 255, 255], dtype=np.uint8)
    lower_red1 = np.array([0, 100, 100], dtype=np.uint8)
    upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([170, 100, 100], dtype=np.uint8)
    upper_red2 = np.array([180, 255, 255], dtype=np.uint8)

    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)

    yellow_px = int(mask_yellow.sum())
    red_px = int(mask_red.sum())
    total_px = region.shape[0] * region.shape[1]

    if yellow_px > red_px and yellow_px > total_px * 0.05:
        return {"color": "yellow", "confidence": round(min(1.0, yellow_px / total_px), 3)}
    elif red_px > yellow_px and red_px > total_px * 0.05:
        return {"color": "red", "confidence": round(min(1.0, red_px / total_px), 3)}
    return None


# ---------------------------------------------------------------------------
# Helper: VAR/substitution banner detection
# ---------------------------------------------------------------------------

def detect_banner_text(
    frame: np.ndarray,
    banner_box: list[int],
    keyword_filters: List[str] | None = None,
) -> Optional[Dict[str, Any]]:
    """
    Detect text from VAR/substitution banners.

    Args:
        frame: Input BGR frame.
        banner_box: [x1, y1, x2, y2] banner bounding box.
        keyword_filters: Optional list of keywords to look for (e.g., ["VAR", "sub"]).

    Returns dict with "text" and "keywords_matched", or None.
    """
    region = extract_text_region(frame, banner_box)
    if region is None:
        return None

    # Upscale for OCR
    region = cv2.resize(region, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    # OCR: full page, PSM 6 (assumed text, variable size)
    text = pytesseract.image_to_string(
        region, config="--psm 6 -c tessedit_char_whitelist=a-zA-Z0-9 :-/|()"
    ).strip()

    if not text:
        return None

    # Filter by keywords if provided
    keywords_matched: List[str] = []
    if keyword_filters:
        text_upper = text.upper()
        for kw in keyword_filters:
            if kw.upper() in text_upper:
                keywords_matched.append(kw)

    # Only return if we have meaningful text or matched keywords
    if text and len(text.strip()) >= 2:
        return {
            "text": text,
            "keywords_matched": keywords_matched,
        }
    elif keywords_matched:
        return {
            "text": text or " ".join(keywords_matched),
            "keywords_matched": keywords_matched,
        }
    return None


# ---------------------------------------------------------------------------
# Time mapping from clock OCR
# ---------------------------------------------------------------------------

def update_time_mapping(
    mapping: Dict[float, float],  # video_frame_idx -> match_minutes
    video_frame: float,
    clock_minutes: float,
) -> Dict[float, float]:
    """
    Update the video→match time mapping with a new clock reading.

    The mapping enforces monotonicity: match time must not decrease
    as video frames progress. If the new clock reading would violate
    monotonicity, we keep the previous mapping.

    Returns updated mapping dict.
    """
    if video_frame in mapping:
        # Already have a mapping for this frame; update if monotonic
        prev_match_minutes = mapping[video_frame]
        if clock_minutes >= prev_match_minutes:
            # Monotonic non-decreasing: update to new reading
            mapping[video_frame] = clock_minutes
        # else: keep previous, do nothing
    else:
        # New frame: add mapping
        # Enforce monotonicity against existing entries
        for existing_frame, existing_minutes in mapping.items():
            if video_frame > existing_frame and clock_minutes <= existing_minutes:
                # Would violate monotonicity; skip this entry
                return mapping
        mapping[video_frame] = clock_minutes

    return mapping


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Touchline OCR overlay")
    parser.add_argument(
        "--frame", type=int, required=True, help="Frame index to process",
    )
    parser.add_argument(
      "--clock-box", type=str, default=None,
      help="JSON: [x1, y1, x2, y2] clock region bounding box",
    )
    parser.add_argument(
      "--score-box", type=str, default=None,
      help="JSON: [x1, y1, x2, y2] score region bounding box",
    )
    parser.add_argument(
      "--card-box", type=str, default=None,
      help="JSON: [x1, y1, x2, y2] card region bounding box",
    )
    parser.add_argument(
      "--banner-box", type=str, default=None,
      help="JSON: [x1, y1, x2, y2] VAR/sub banner region bounding box",
    )
    parser.add_argument(
      "--keywords", type=str, nargs="+", default=None,
      help="Keyword filters for banner text (e.g. VAR sub)",
    )
    parser.add_argument(
      "--fps", type=float, required=True, help="Video frame rate",
    )
    parser.add_argument(
      "--output", type=str, help="Path to write NDJSON OCR events",
    )
    args = parser.parse_args(argv)

    # For now, generate synthetic broadcast graphics frame for demonstration
    import numpy as np
    import pytesseract

    # Create a synthetic frame with graphic regions
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Draw clock region (top-left)
    clock_box = [100, 100, 400, 150]
    # Write "45:00" in the clock region
    cv2.putText(frame, "45:00", (120, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

    # Draw score region (top-center)
    score_box = [600, 100, 800, 150]
    cv2.putText(frame, "1-0", (700, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

    # Draw card region (top-right)
    card_box = [1500, 100, 1700, 150]
    # Yellow card icon (simple rectangle)
    cv2.rectangle(frame, (1520, 110), (1680, 140), (0, 165, 255), -1)

    # Draw VAR banner (bottom)
    banner_box = [400, 900, 1200, 970]
    cv2.putText(frame, "VAR CHECK", (500, 955), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Parse boxes
    clock_box_parsed = json.loads(args.clock_box) if args.clock_box else clock_box
    score_box_parsed = json.loads(args.score_box) if args.score_box else score_box
    card_box_parsed = json.loads(args.card_box) if args.card_box else card_box
    banner_box_parsed = json.loads(args.banner_box) if args.banner_box else banner_box

    events: list[Dict[str, Any]] = []

    # 1. Clock extraction
    if args.clock_box:
        clock = extract_clock(frame, clock_box_parsed)
        if clock:
            # Map clock "45:00" to minutes: 45.0
            try:
                # Parse "MM:SS" or just minutes
                clock_text = clock["text"]
                if ":" in clock_text:
                    parts = clock_text.split(":")
                    mins = float(parts[0])
                else:
                    mins = float(clock_text)
                # Update time mapping
                mapping: Dict[float, float] = {}
                mapping = update_time_mapping(mapping, args.frame, mins)
                event = {
                    "id": f"ocr-clock-{args.frame}",
                    "type": "clock",
                    "frame": args.frame,
                    "t_video": args.frame / args.fps,
                    "t_match": mapping.get(args.frame),
                    "team": None,
                    "player_id": None,
                    "confidence": clock["confidence"],
                    "status": "confirmed",
                    "evidence": {"clock_text": clock["text"], "ocr_confidence": clock["confidence"]},
                    "sources": ["ocr_overlay"],
                    "created_at": "",
                }
                events.append(event)

            except (ValueError, IndexError):
                pass

    # 2. Score extraction
    if args.score_box:
        score = extract_score(frame, score_box_parsed)
        if score:
            event = {
                "id": f"ocr-score-{args.frame}",
                "type": "score",
                "frame": args.frame,
                "t_video": args.frame / args.fps,
                "t_match": None,
                "team": None,
                "player_id": None,
                "confidence": score["confidence"],
                "status": "confirmed",
                "evidence": {"score_text": score["text"], "home": score["home"], "away": score["away"]},
                "sources": ["ocr_overlay"],
                "created_at": "",
            }
            events.append(event)

    # 3. Card icon detection
    if args.card_box:
        card = detect_card_icon(frame, card_box_parsed)
        if card:
            event = {
                "id": f"ocr-card-{args.frame}",
                "type": "card",
                "frame": args.frame,
                "t_video": args.frame / args.fps,
                "t_match": None,
                "team": None,
                "player_id": None,
                "confidence": card["confidence"],
                "status": "confirmed",
                "evidence": {"card_color": card["color"]},
                "sources": ["ocr_overlay"],
                "created_at": "",
            }
            events.append(event)

    # 4. Banner text detection
    if args.banner_box:
        keywords = args.keywords or []
        banner = detect_banner_text(frame, banner_box_parsed, keyword_filters=keywords)
        if banner:
            event = {
                "id": f"ocr-banner-{args.frame}",
                "type": "banner",
                "frame": args.frame,
                "t_video": args.frame / args.fps,
                "t_match": None,
                "team": None,
                "player_id": None,
                "confidence": 0.8,  # heuristic
                "status": "confirmed",
                "evidence": {"banner_text": banner["text"], "keywords_matched": banner["keywords_matched"]},
                "sources": ["ocr_overlay"],
                "created_at": "",
            }
            events.append(event)

    # Output
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        print(f"Wrote {len(events)} OCR events to {args.output}", file=sys.stderr)
    else:
        for ev in events:
            print(json.dumps(ev, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())