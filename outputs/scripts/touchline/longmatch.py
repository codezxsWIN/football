"""Long matches as resumable chunked jobs.

Each half is processed in chunks by separate analyzer processes. Finished chunks are recorded in
state.json, so a crash or reboot resumes at the first unfinished chunk. Each chunk warms up on the
last seconds of the one before, track IDs are carried across and team colours come from the first
chunk, so the merged analysis.ndjson is one continuous timeline.

    python -m touchline.longmatch first_half.mp4 [second_half.mp4] --output run1 -- --calibration c.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
WARMUP_SECONDS = 4.0


def _video_info(video: Path) -> tuple[float, int]:
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video}")
    fps, frames = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if not fps or frames <= 0:
        raise ValueError(f"Video has no readable frame count: {video}")
    return float(fps), frames


def _write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def plan(videos: list[Path], chunk_seconds: float, max_frames: int = 0, start_frame: int = 0) -> list[dict]:
    """Each chunk after the first also re-analyses the last seconds of the one before it. Those warm-up
    frames are thrown away: they give the tracker a running start and link its ids to the previous chunk."""
    chunks = []
    for period, video in enumerate(videos, start=1):
        fps, total = _video_info(video)
        end = min(total, start_frame + max_frames) if max_frames else total
        size = max(1, round(chunk_seconds * fps))
        for begin in range(start_frame, end, size):
            warmup = min(round(WARMUP_SECONDS * fps), size, begin - start_frame)
            keep = min(size, end - begin)
            chunks.append({"index": len(chunks), "period": period, "video": str(video), "start": begin - warmup,
                           "warmup": warmup, "keep": keep, "frames": warmup + keep, "fps": fps})
    return chunks


def analyze_chunk(chunk: dict, directory: Path, extra: list[str], team_colours: Path | None, log) -> None:
    command = [sys.executable, "-u", str(SCRIPTS / "analyze_live.py"), chunk["video"], "--output", str(directory),
               "--start-frame", str(chunk["start"]), "--max-frames", str(chunk["frames"]), "--period", str(chunk["period"]), *extra]
    if team_colours:
        command += ["--team-colours", str(team_colours)]
    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)


def _read(path: Path) -> tuple[dict, list[dict]]:
    with path.open(encoding="utf-8") as handle:
        return json.loads(handle.readline())["analysis"], [json.loads(line) for line in handle]


def _match_ids(previous: list[dict], current: list[dict]) -> dict[str, str]:
    """Map current chunk ids to previous ids using box overlap in the shared frames."""
    from .motmetrics import match_frame

    votes: dict[tuple[str, str], int] = {}
    for a, b in zip(previous, current):
        boxes_a = {o["id"]: o["boxXYXY"] for o in a["observations"] if o["class"] == "person"}
        boxes_b = {o["id"]: o["boxXYXY"] for o in b["observations"] if o["class"] == "person"}
        for old, new, _ in match_frame(boxes_a, boxes_b, 0.3):
            votes[new, old] = votes.get((new, old), 0) + 1
    mapping: dict[str, str] = {}
    taken: set[str] = set()
    for (new, old), _ in sorted(votes.items(), key=lambda item: -item[1]):
        if new not in mapping and old not in taken:
            mapping[new] = old
            taken.add(old)
    return mapping


def merge(chunks: list[dict], directories: list[Path], output: Path) -> dict:
    """Join chunk results into one analysis.ndjson with continuous frame numbers and track ids."""
    merged_metadata: dict = {}
    tracks: dict[str, dict] = {}
    next_track = 0
    offset, shot_count, time_offset = 0, 0, 0.0
    tail: list[dict] = []
    stream = output / ".merged.ndjson"
    with stream.open("w", encoding="utf-8", newline="\n") as handle:
        for position_in_run, (chunk, directory) in enumerate(zip(chunks, directories)):
            metadata, records = _read(directory / "analysis.ndjson")
            if not merged_metadata:
                merged_metadata = metadata
            previous = chunks[position_in_run - 1] if position_in_run else None
            continues = bool(tail) and previous is not None and previous["period"] == chunk["period"]
            if previous is not None and previous["period"] != chunk["period"]:
                time_offset += (previous["start"] + previous["frames"]) / previous["fps"]  # one timeline across halves
            warmup, keep = records[: chunk["warmup"]], records[chunk["warmup"]:]
            carried = _match_ids(tail[-len(warmup):], warmup) if continues and warmup else {}
            local: dict[str, str] = {}

            def global_id(name: str) -> str:
                nonlocal next_track
                if name not in local:
                    if name in carried:
                        local[name] = carried[name]
                    else:
                        next_track += 1
                        local[name] = f"P{next_track:05d}"
                return local[name]

            for record in keep:
                for observation in record["observations"]:
                    if observation["class"] == "person":
                        observation["id"] = global_id(observation["id"])
                for event in record.get("events", []):
                    if "players" in event:
                        event["players"] = [global_id(p) for p in event["players"]]
            for track_id, info in metadata.get("tracks", {}).items():
                if track_id in local:
                    tracks.setdefault(local[track_id], info)
            # A shot that runs across the boundary keeps its number.
            shot = lambda record: int(str(record.get("cameraShotId", "shot-1")).split("-")[-1])
            same_shot = continues and bool(warmup) and bool(keep) and shot(warmup[-1]) == shot(keep[0])
            base = (shot_count - 1 if same_shot else shot_count) - (shot(keep[0]) - 1 if keep else 0)
            for index, record in enumerate(keep):
                record["frameIndex"] = offset + index
                number = base + shot(record)
                shot_count = max(shot_count, number)
                record["cameraShotId"] = f"shot-{number}"
                record["period"] = chunk["period"]
                if time_offset:
                    record["timeSeconds"] += time_offset
                for event in record.get("events", []):
                    event["frame"] += offset - len(warmup)
                    if "time" in event:
                        event["time"] += time_offset
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
            tail = keep[-round(WARMUP_SECONDS * chunk["fps"]):]
            offset += len(keep)

    merged_metadata.update(frameCountProcessed=offset, targetFrames=offset, tracks=tracks, durationProcessedSeconds=offset / merged_metadata["source"]["fps"],
                           chunks=len(chunks), periods=sorted({c["period"] for c in chunks}))
    with (output / "analysis.ndjson").open("w", encoding="utf-8", newline="\n") as result, stream.open("r", encoding="utf-8") as handle:
        result.write(json.dumps({"recordType": "metadata", "analysis": merged_metadata}, separators=(",", ":")) + "\n")
        for line in handle:
            result.write(line)
    stream.unlink()
    return merged_metadata


def run(videos: list[Path], output: Path, *, chunk_seconds: float = 300.0, extra: list[str] | None = None,
        max_frames: int = 0, start_frame: int = 0, analyze=analyze_chunk, progress=print) -> dict:
    """Process (or resume) a long match and merge it."""
    output = Path(output)
    (output / "chunks").mkdir(parents=True, exist_ok=True)
    state_path = output / "state.json"
    signature = {"videos": [str(Path(v).resolve()) for v in videos], "sizes": [Path(v).stat().st_size for v in videos],
                 "chunkSeconds": chunk_seconds, "warmupSeconds": WARMUP_SECONDS, "args": extra or [], "maxFrames": max_frames, "startFrame": start_frame}
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    if state.get("signature") != signature:  # different inputs: start over rather than mix results
        state = {"signature": signature, "chunks": plan([Path(v).resolve() for v in videos], chunk_seconds, max_frames, start_frame), "done": []}
        _write(state_path, state)
    chunks = state["chunks"]
    total = sum(c["keep"] for c in chunks)
    colours = output / "team_colours.json"
    started, completed_now = time.perf_counter(), 0
    for chunk in chunks:
        directory = output / "chunks" / f"{chunk['index']:04d}"
        if chunk["index"] in state["done"] and (directory / "analysis.ndjson").is_file():
            continue
        with (output / "chunks" / f"{chunk['index']:04d}.log").open("w", encoding="utf-8") as log:
            analyze(chunk, directory, extra or [], colours if colours.is_file() else None, log)
        if not colours.is_file():
            exported = _read(directory / "analysis.ndjson")[0].get("teamColours")
            if exported:
                _write(colours, exported)
        state["done"] = sorted(set(state["done"]) | {chunk["index"]})
        _write(state_path, state)
        completed_now += chunk["keep"]
        processed = sum(c["keep"] for c in chunks if c["index"] in state["done"])
        rate = (time.perf_counter() - started) / max(1, completed_now)
        _write(output / "progress.json", {
            "schema": "touchline-run-progress-1.0", "framesProcessed": processed, "targetFrames": total,
            "secondsPerFrame": round(rate, 5), "estimatedRemainingSeconds": round((total - processed) * rate, 1),
            "chunksDone": len(state["done"]), "chunks": len(chunks),
        })
        progress(f"Processed frame {processed}/{total}")
    metadata = merge(chunks, [output / "chunks" / f"{c['index']:04d}" for c in chunks], output)
    return {"frames": metadata["frameCountProcessed"], "chunks": len(chunks)}


def main() -> int:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="+", type=Path, help="one file per half, in order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-seconds", type=float, default=300.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    args = parser.parse_args(argv)
    result = run(args.videos, args.output, chunk_seconds=args.chunk_seconds, extra=extra, max_frames=args.max_frames, start_frame=args.start_frame)
    print(f"Merged {result['frames']} frames from {result['chunks']} chunks into {args.output / 'analysis.ndjson'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
