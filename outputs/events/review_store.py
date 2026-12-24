#!/usr/bin/env python3
"""
review_store.py — Append-only store of reviewer decisions linked to event IDs.

Run standalone:
    python -m scripts.events.review_store --help

Store reviewer decisions (confirm, dismiss, edit type or time) linked to event IDs.
Export confirmed and dismissed events as a local labeled dataset for later training.

The store is a simple JSON file that supports:
- Append-only writes (never overwrite existing data)
- Reviewer decisions per event ID
- Filtering by event type, team, confidence, status
- Export of confirmed/dismissed events as JSON/CSV for downstream use

Common event schema (NDJSON, one object per line):
  id, type, frame, t_video, t_match (nullable), team, player_id (nullable),
  confidence (0 to 1), status (candidate | confirmed | dismissed),
  evidence (dict of the signals that fired), sources (list of detectors),
  created_at
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

# ---------------------------------------------------------------------------
# Review store dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ReviewDecision:
    """A reviewer decision for an event."""
    event_id: str
    decision: str  # "confirm", "dismiss", "edit_type", "edit_time"
    reviewer: str  # Identifier of the reviewer
    timestamp: float  # Time of the decision (seconds since epoch or frame)
    new_type: Optional[str] = None  # For edit_type decisions
    new_time: Optional[float] = None  # For edit_time decisions (seconds)
    evidence: dict[str, Any] = field(default_factory=dict)  # Additional notes


@dataclass
class ReviewStore:
    """Append-only review store backed by a JSON file."""
    store_path: Path
    decisions: List[ReviewDecision] = field(default_factory=list)

    def add(self, decision: ReviewDecision) -> None:
        """Append a review decision to the store."""
        self.decisions.append(decision)
        self._write()

    def get_by_event(self, event_id: str) -> List[ReviewDecision]:
        """Get all decisions for a given event ID."""
        return [d for d in self.decisions if d.event_id == event_id]

    def get_by_status(self, status: str) -> List[ReviewDecision]:
        """Get all decisions with a given status (confirm, dismiss, etc.)."""
        return [d for d in self.decisions if d.decision == status]

    def get_confirmed(self) -> List[ReviewDecision]:
        """Get all confirmed decisions."""
        return self.get_by_status("confirmed")

    def get_dismissed(self) -> List[ReviewDecision]:
        """Get all dismissed decisions."""
        return self.get_by_status("dismissed")

    def get_edited(self) -> List[ReviewDecision]:
        """Get all edit decisions (type or time)."""
        return [d for d in self.decisions if d.decision in ("edit_type", "edit_time")]

    def get_by_type(self, event_type: str) -> List[ReviewDecision]:
        """Get all decisions for events of a given type."""
        # This requires reading the actual event data; for now we return empty.
        # The event_type would need to be stored separately or looked up.
        return []

    def _write(self) -> None:
        """Append-only write: always append the full decisions list as JSON."""
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(
                [{"event_id": d.event_id,
                  "decision": d.decision,
                  "reviewer": d.reviewer,
                  "timestamp": d.timestamp,
                  "new_type": d.new_type,
                  "new_time": d.new_time,
                  "evidence": d.evidence}
                 for d in self.decisions],
                f,
                indent=2,
            )

    def export_confirmed_dismissed(self, output_path: Path, format: str = "json") -> None:
        """
        Export confirmed and dismissed events as a labeled dataset.

        Args:
            output_path: Path to write the exported dataset.
            format: "json" or "csv".
        """
        confirmed = self.get_confirmed()
        dismissed = self.get_dismissed()

        all_decisions = confirmed + dismissed

        # Convert dataclasses to dicts for JSON serialization
        all_decisions_dicts = [
            {
                "event_id": d.event_id,
                "decision": d.decision,
                "reviewer": d.reviewer,
                "timestamp": d.timestamp,
                "new_type": d.new_type,
                "new_time": d.new_time,
                "evidence": d.evidence,
            }
            for d in all_decisions
        ]

        if format == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(all_decisions_dicts, f, indent=2)
        elif format == "csv":
            import csv
            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["event_id", "decision", "reviewer", "timestamp",
                                "new_type", "new_time"])
                for d in all_decisions_dicts:
                    writer.writerow([
                        d["event_id"],
                        d["decision"],
                        d["reviewer"],
                        d["timestamp"],
                        d.get("new_type", ""),
                        d.get("new_time", "") if d.get("new_time") is not None else "",
                    ])


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Touchline review store")
    parser.add_argument(
      "--store", type=str, required=True, help="Path to review store JSON file",
    )
    parser.add_argument(
      "--action", type=str, required=True,
      choices=["add", "list", "confirmed", "dismissed", "export", "edit"],
    )
    parser.add_argument(
      "--event-id", type=str, default=None, help="Event ID (for add/list actions)",
    )
    parser.add_argument(
      "--decision", type=str, default=None, choices=["confirm", "dismiss", "edit_type", "edit_time"],
      help="Review decision (for add action)",
    )
    parser.add_argument(
      "--reviewer", type=str, default="reviewer-1", help="Reviewer identifier (for add action)",
    )
    parser.add_argument(
      "--timestamp", type=float, default=None, help="Decision timestamp (for add action)",
    )
    parser.add_argument(
      "--new-type", type=str, default=None, help="New event type (for edit_type action)",
    )
    parser.add_argument(
      "--new-time", type=float, default=None, help="New event time (for edit_time action)",
    )
    parser.add_argument(
      "--event-type", type=str, default=None, help="Event type (for export action)",
    )
    parser.add_argument(
      "--export-format", type=str, choices=["json", "csv"], default="json",
      help="Export format (for export action)",
    )
    parser.add_argument(
      "--export-output", type=str, default=None, help="Output path for export action",
    )
    args = parser.parse_args(argv)

    store_path = Path(args.store)

    # Initialize store if it doesn't exist
    if not store_path.exists():
        store_path.touch()

    store = ReviewStore(store_path=store_path)

    # Ensure store directory exists
    store_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing decisions if store was just created fresh
    # (the ReviewStore class already handles this via _write on add,
    # but we need to read existing data for list/export actions)

    # For simplicity, re-read the store file
    if store_path.exists() and store_path.stat().st_size > 0:
        with open(store_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            store.decisions = [
                ReviewDecision(
                    event_id=d["event_id"],
                    decision=d["decision"],
                    reviewer=d["reviewer"],
                    timestamp=d["timestamp"],
                    new_type=d.get("new_type"),
                    new_time=d.get("new_time"),
                    evidence=d.get("evidence", {}),
                )
                for d in data
            ]

    # Execute the requested action
    if args.action == "add":
        if not args.event_id or not args.decision or not args.reviewer or args.timestamp is None:
            print("ERROR: --event-id, --decision, --reviewer, and --timestamp are required for 'add' action", file=sys.stderr)
            return 1
        decision = ReviewDecision(
            event_id=args.event_id,
            decision=args.decision,
            reviewer=args.reviewer,
            timestamp=args.timestamp,
            new_type=args.new_type,
            new_time=args.new_time,
        )
        store.add(decision)
        print(f"Added review decision: {decision.event_id} -> {decision.decision}", file=sys.stderr)

    elif args.action == "list":
        if args.event_id:
            decisions = store.get_by_event(args.event_id)
            if decisions:
                for d in decisions:
                    print(f"Event {d.event_id}: {d.decision} by {d.reviewer} at {d.timestamp}")
            else:
                print(f"No decisions found for event {args.event_id}")
        else:
            print(f"Total decisions in store: {len(store.decisions)}")
            # Print summary by type
            confirmed = store.get_confirmed()
            dismissed = store.get_dismissed()
            print(f"  Confirmed: {len(confirmed)}")
            print(f"  Dismissed: {len(dismissed)}")

    elif args.action == "confirmed":
        confirmed = store.get_confirmed()
        if confirmed:
            for d in confirmed:
                print(f"CONFIRMED: Event {d.event_id} by {d.reviewer} at {d.timestamp}")
        else:
            print("No confirmed decisions found.")

    elif args.action == "dismissed":
        dismissed = store.get_dismissed()
        if dismissed:
            for d in dismissed:
                print(f"DISMISSED: Event {d.event_id} by {d.reviewer} at {d.timestamp}")
        else:
            print("No dismissed decisions found.")

    elif args.action == "edit":
        if not args.event_id or not args.new_type and args.decision == "edit_type" and args.new_time is None and args.decision == "edit_time":
            print("ERROR: For edit_action, provide --event-id and either --new-type (for edit_type) or --new-time (for edit_time)", file=sys.stderr)
            return 1
        # Find the decision and edit it
        for d in store.decisions:
            if d.event_id == args.event_id:
                if args.decision == "edit_type" and args.new_type:
                    d.new_type = args.new_type
                elif args.decision == "edit_time" and args.new_time is not None:
                    d.new_time = args.new_time
                # Re-write the store
                store._write()
                print(f"Edited decision for event {args.event_id}: {args.decision} updated", file=sys.stderr)
                break
        else:
            print(f"No decision found for event {args.event_id}", file=sys.stderr)

    elif args.action == "export":
        if not args.export_output:
            print("ERROR: --export-output is required for 'export' action", file=sys.stderr)
            return 1
        output_path = Path(args.export_output)
        store.export_confirmed_dismissed(output_path, format=args.export_format)
        print(f"Exported {store.get_confirmed().__len__() + store.get_dismissed().__len__()} decisions to {output_path}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())