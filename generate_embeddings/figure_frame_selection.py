#!/usr/bin/env python3
"""Render a clean schematic comparing the four frame-selection
strategies on a single MECCANO action segment.

Layout (top to bottom):
  * A horizontal band with the per-frame active-object set,
    each distinct set rendered as a coloured region labelled
    with a single capital letter (A, B, C, ...).
  * Four rows (one per strategy) with markers at the selected frames.

The mapping letter -> set is printed to stdout so it can be pasted
into the LaTeX caption. The figure itself is intentionally minimal
to keep the message readable.
"""
from __future__ import annotations

import argparse
import string
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from embed_action_segments import (
    FRAME_SELECTION_CHOICES,
    build_annotation_index,
    build_video_frame_catalog,
    select_segment_frames,
)
from utils import normalize_video_id


STRATEGY_LABELS = {
    "uniform_sampling":      "Uniform sampling",
    "high_variability":      "High variability",
    "progressive_discovery": "Progressive discovery",
    "maximize_transitions":  "Maximize transitions",
}


def signature(class_names: list[str]) -> tuple[str, ...]:
    return tuple(sorted(class_names))


def collect_segment(catalog: list[dict], start: int, end: int) -> list[dict]:
    return [f for f in catalog if start <= int(f["frame_number"]) <= end]


def group_consecutive_sets(catalog_segment: list[dict]) -> list[dict]:
    if not catalog_segment:
        return []
    groups: list[dict] = []
    cur_sig = signature(catalog_segment[0]["class_names"])
    cur_start = int(catalog_segment[0]["frame_number"])
    cur_end = cur_start
    for f in catalog_segment[1:]:
        sig = signature(f["class_names"])
        fn = int(f["frame_number"])
        if sig == cur_sig and fn == cur_end + 1:
            cur_end = fn
        else:
            groups.append({"start": cur_start, "end": cur_end, "classes": cur_sig})
            cur_sig = sig
            cur_start = fn
            cur_end = fn
    groups.append({"start": cur_start, "end": cur_end, "classes": cur_sig})
    return groups


def assign_letters(groups: list[dict]) -> tuple[dict[tuple[str, ...], str], list[tuple[str, ...]]]:
    order: list[tuple[str, ...]] = []
    for g in groups:
        if g["classes"] not in order:
            order.append(g["classes"])
    letters = list(string.ascii_uppercase)
    if len(order) > len(letters):
        raise SystemExit(f"Too many distinct sets ({len(order)}) — pick a shorter segment")
    return {sig: letters[i] for i, sig in enumerate(order)}, order


def format_classes(classes: tuple[str, ...]) -> str:
    if not classes:
        return r"$\varnothing$"
    return "{" + ", ".join(classes) + "}"


def render(video_id: str, start: int, end: int,
           catalog_segment: list[dict],
           selections: dict[str, list[int]],
           output_path: Path) -> dict[tuple[str, ...], str]:
    groups = group_consecutive_sets(catalog_segment)
    letter_for, order = assign_letters(groups)

    palette = plt.get_cmap("Pastel1").colors + plt.get_cmap("Pastel2").colors
    color_for = {sig: palette[i % len(palette)] for i, sig in enumerate(order)}

    n_strategies = len(FRAME_SELECTION_CHOICES)
    fig, ax = plt.subplots(figsize=(12, 0.6 * n_strategies + 1.6))

    band_y = n_strategies + 0.3
    band_h = 0.9
    for g in groups:
        x = g["start"] - 0.5
        w = g["end"] - g["start"] + 1
        rect = mpatches.Rectangle(
            (x, band_y), w, band_h,
            facecolor=color_for[g["classes"]],
            edgecolor="black", linewidth=0.8,
        )
        ax.add_patch(rect)
        if w >= 2:
            ax.text(x + w / 2, band_y + band_h / 2,
                    letter_for[g["classes"]],
                    ha="center", va="center",
                    fontsize=14, fontweight="bold")

    for g in groups[1:]:
        ax.axvline(g["start"] - 0.5, color="black",
                   linewidth=0.6, alpha=0.25, zorder=0)

    for i, strategy in enumerate(FRAME_SELECTION_CHOICES):
        row_y = n_strategies - 1 - i + 0.5
        ax.hlines(row_y, start - 0.5, end + 0.5,
                  colors="lightgray", linewidth=0.7, zorder=1)
        ax.text(start - (end - start) * 0.025, row_y,
                STRATEGY_LABELS[strategy],
                ha="right", va="center", fontsize=11)
        for fr in selections[strategy]:
            ax.plot(fr, row_y, "o",
                    color="black", markersize=9, zorder=3)

    ax.text(start - (end - start) * 0.025, band_y + band_h / 2,
            "Active\nobjects",
            ha="right", va="center", fontsize=11, fontweight="bold")

    ax.set_xlim(start - (end - start) * 0.06, end + (end - start) * 0.02)
    ax.set_ylim(-0.3, band_y + band_h + 0.3)

    tick_frames = sorted({start, end, *(fr for sel in selections.values() for fr in sel)})
    ax.set_xticks(tick_frames)
    ax.set_xticklabels([str(f) for f in tick_frames], fontsize=8, rotation=45)

    ax.set_yticks([])
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_position(("outward", 6))
    ax.tick_params(axis="x", length=3, pad=2)
    ax.set_xlabel("Frame index", fontsize=10)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure to {output_path}\n")

    return letter_for


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann-path", type=Path,
                        default=Path("/datasets/MECCANO_active_objects_annotations/instances_meccano_test.json"))
    parser.add_argument("--video-id", type=str, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("frame_selection_figure.pdf"))
    args = parser.parse_args()

    print(f"Loading annotations from {args.ann_path}")
    categories, image_lookup, anns_by_image, _ = build_annotation_index(args.ann_path)
    frame_catalog = build_video_frame_catalog(image_lookup, anns_by_image, categories)

    vid = normalize_video_id(args.video_id)
    catalog = frame_catalog.get(vid, [])
    if not catalog:
        raise SystemExit(f"No frames found for video {vid}")

    catalog_segment = collect_segment(catalog, args.start, args.end)
    if not catalog_segment:
        raise SystemExit(f"No annotated frames in [{args.start}, {args.end}] for video {vid}")

    selections = {}
    for strategy in FRAME_SELECTION_CHOICES:
        chosen = select_segment_frames(args.start, args.end, strategy, catalog)
        selections[strategy] = [int(s["frame_number"]) for s in chosen]

    print("Selections:")
    for s, frs in selections.items():
        print(f"  {s:>22}: {frs}")

    letter_for = render(vid, args.start, args.end,
                        catalog_segment, selections, args.output)

    print("Letter -> object set mapping (paste into caption):")
    for sig, letter in sorted(letter_for.items(), key=lambda kv: kv[1]):
        print(f"  {letter}: {format_classes(sig)}")


if __name__ == "__main__":
    main()
