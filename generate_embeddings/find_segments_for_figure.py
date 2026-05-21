#!/usr/bin/env python3
"""Find MECCANO action segments well suited to illustrate the four
frame-selection strategies in a figure.

For each segment we:
  1. Build the per-frame catalog of active-object class sets.
  2. Simulate the four selection strategies and record which 4 frames
     each one selects.
  3. Score the segment by how much the four strategies disagree
     and by how many distinct object sets the segment exhibits.

Top candidates are printed so a good example can be chosen.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from embed_action_segments import (
    FRAME_SELECTION_CHOICES,
    build_annotation_index,
    build_video_frame_catalog,
    load_segments,
    select_segment_frames,
)


def disagreement_score(selections: dict[str, list[int]]) -> int:
    """Number of distinct frame indices selected across all strategies.

    Max value (16) means the four strategies share no frames at all.
    Min value (4) means they all selected the same four frames.
    """
    union: set[int] = set()
    for frames in selections.values():
        union.update(frames)
    return len(union)


def diversity_score(catalog_segment: list[dict]) -> int:
    """Number of distinct (sorted) object sets within the segment."""
    sigs = {tuple(sorted(f["class_names"])) for f in catalog_segment}
    return len(sigs)


def transitions_count(catalog_segment: list[dict]) -> int:
    """Number of consecutive frames whose object set differs from the previous."""
    count = 0
    prev = None
    for f in catalog_segment:
        sig = tuple(sorted(f["class_names"]))
        if prev is not None and sig != prev:
            count += 1
        prev = sig
    return count


def render_timeline(catalog_segment: list[dict], selections: dict[str, list[int]],
                    max_frames: int = 60) -> str:
    """ASCII visualisation of the segment timeline and per-strategy selections."""
    if not catalog_segment:
        return "(empty segment)"
    if len(catalog_segment) > max_frames:
        return f"(segment too long for ASCII preview: {len(catalog_segment)} frames)"

    frames = [int(f["frame_number"]) for f in catalog_segment]
    sigs = [",".join(sorted(f["class_names"])) or "{}" for f in catalog_segment]
    width = max(len(s) for s in sigs) + 2

    lines = []
    header = "frame: " + " ".join(f"{fr:>{width}}" for fr in frames)
    objs = "objs:  " + " ".join(f"{s:>{width}}" for s in sigs)
    lines.append(header)
    lines.append(objs)

    for strategy, picked in selections.items():
        marks = []
        for fr in frames:
            marks.append(f"{'***' if fr in picked else '   ':>{width}}")
        lines.append(f"{strategy[:20]:>20}: " + " ".join(marks))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann-path", type=Path,
                        default=Path("/datasets/MECCANO_active_objects_annotations/instances_meccano_test.json"))
    parser.add_argument("--actions-csv", type=Path,
                        default=Path("/datasets/MECCANO_action_annotations/MECCANO_test_actions.csv"))
    parser.add_argument("--top", type=int, default=15,
                        help="Number of best candidates to print")
    parser.add_argument("--min-length", type=int, default=8,
                        help="Skip segments shorter than this (frames)")
    parser.add_argument("--max-length", type=int, default=40,
                        help="Skip segments longer than this (keeps figure readable)")
    parser.add_argument("--show-timeline", action="store_true",
                        help="Print an ASCII timeline for each candidate")
    args = parser.parse_args()

    print(f"Loading annotations from {args.ann_path}")
    categories, image_lookup, anns_by_image, _ = build_annotation_index(args.ann_path)
    frame_catalog = build_video_frame_catalog(image_lookup, anns_by_image, categories)

    print(f"Loading segments from {args.actions_csv}")
    segments_by_video = load_segments(args.actions_csv)

    candidates = []
    for vid, segs in segments_by_video.items():
        catalog = frame_catalog.get(vid, [])
        if not catalog:
            continue
        for seg in segs:
            length = seg["end_frame"] - seg["start_frame"] + 1
            if length < args.min_length or length > args.max_length:
                continue

            cat_segment = [f for f in catalog
                           if seg["start_frame"] <= int(f["frame_number"]) <= seg["end_frame"]]
            if len(cat_segment) < 4:
                continue

            selections = {}
            for strategy in FRAME_SELECTION_CHOICES:
                selected = select_segment_frames(
                    seg["start_frame"], seg["end_frame"], strategy, catalog
                )
                selections[strategy] = [int(s["frame_number"]) for s in selected]

            disagree = disagreement_score(selections)
            diversity = diversity_score(cat_segment)
            transitions = transitions_count(cat_segment)

            candidates.append({
                "video_id": vid,
                "action_name": seg["action_name"],
                "start_frame": seg["start_frame"],
                "end_frame": seg["end_frame"],
                "length": length,
                "disagreement": disagree,
                "diversity": diversity,
                "transitions": transitions,
                "selections": selections,
                "catalog_segment": cat_segment,
            })

    if not candidates:
        print("No candidates found.")
        return

    candidates.sort(key=lambda c: (c["disagreement"], c["diversity"], c["transitions"]), reverse=True)

    print(f"\nTotal candidates considered: {len(candidates)}")
    print(f"Showing top {min(args.top, len(candidates))} ranked by "
          f"(disagreement, diversity, transitions):\n")

    for i, c in enumerate(candidates[:args.top], start=1):
        print(f"#{i:2d}  video={c['video_id']}  action={c['action_name']!r}  "
              f"frames={c['start_frame']}-{c['end_frame']} (len={c['length']})")
        print(f"     disagreement={c['disagreement']}/16   "
              f"distinct_sets={c['diversity']}   "
              f"transitions={c['transitions']}")
        for strategy, picked in c["selections"].items():
            print(f"     {strategy:>22}: {picked}")
        if args.show_timeline:
            print(render_timeline(c["catalog_segment"], c["selections"]))
        print()


if __name__ == "__main__":
    main()
