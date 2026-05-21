#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import embed_texts, load_pickle, load_text_model, normalize_video_id, parse_frame_number, save_pickle

DEFAULT_ANNOTATIONS_PATH = Path("/datasets/MECCANO_active_objects_annotations/instances_meccano_test.json")
DEFAULT_ACTIONS_CSV = Path("/datasets/MECCANO_action_annotations/MECCANO_test_actions.csv")
DEFAULT_BATCH_SIZE = 64
FRAME_OFFSETS = (0, 4, 8, 12)
NUM_SELECTED_FRAMES = 4
FRAME_SELECTION_CHOICES = ("uniform_sampling", "high_variability", "progressive_discovery", "maximize_transitions")


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate object embeddings for each action segment.")
    parser.add_argument("--ann-path", type=Path, default=DEFAULT_ANNOTATIONS_PATH)
    parser.add_argument("--actions-csv", type=Path, default=DEFAULT_ACTIONS_CSV)
    parser.add_argument("--crops-dir", type=Path, default=repo_root / "generate_embeddings" / "output" / "crops")
    parser.add_argument("--embeddings-dir", type=Path, default=repo_root / "generate_embeddings" / "output" / "embeddings")
    parser.add_argument("--affordances-dir", type=Path, default=None,
                        help="Directory with per-video affordance pickles from generate_gemini_affordance_samples.py")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--video-id", type=str, default=None)
    parser.add_argument("--visual-model", default="google/vit-base-patch16-224")
    parser.add_argument("--text-model", default="distilbert-base-uncased")
    parser.add_argument("--frames", choices=FRAME_SELECTION_CHOICES, default="uniform_sampling")
    parser.add_argument("--output-suffix", default=None)
    parser.add_argument("--append-existing", action="store_true")
    return parser


def build_output_suffix(frames_strategy: str, requested: str | None) -> str:
    if requested is not None:
        return requested
    return "_segments" if frames_strategy == "uniform_sampling" else f"_segments_{frames_strategy}"


def pad_selected_frames(frame_numbers: list[int]) -> list[dict]:
    selected = [{"frame_number": n, "source_frame_number": n, "is_padding": False} for n in frame_numbers[:NUM_SELECTED_FRAMES]]
    last = selected[-1]["source_frame_number"]
    while len(selected) < NUM_SELECTED_FRAMES:
        selected.append({"frame_number": last, "source_frame_number": last, "is_padding": True})
    return selected


def select_frames_uniform_sampling(start: int, end: int) -> list[dict]:
    window = list(range(start, min(end, start + 15) + 1))
    chosen = [window[o] for o in FRAME_OFFSETS if o < len(window)]
    return pad_selected_frames(chosen)


def select_frames_high_variability(start: int, end: int, candidates: list[dict]) -> list[dict]:
    if not candidates:
        return select_frames_uniform_sampling(start, end)
    chosen, prev_sig = [], None
    for f in candidates:
        sig = tuple(sorted(str(n) for n in f["class_names"]))
        if sig != prev_sig:
            chosen.append(int(f["frame_number"]))
            prev_sig = sig
        if len(chosen) == NUM_SELECTED_FRAMES:
            break
    return pad_selected_frames(chosen or [int(candidates[0]["frame_number"])])


def select_frames_progressive_discovery(start: int, end: int, candidates: list[dict]) -> list[dict]:
    if not candidates:
        return select_frames_uniform_sampling(start, end)
    seen: set[str] = set()
    scored = []
    for f in candidates:
        cls = {str(n) for n in f["class_set"]}
        scored.append((len(cls - seen), int(f["object_count"]), int(f["frame_number"])))
        seen.update(cls)
    chosen = sorted(
        [fn for _, _, fn in sorted(scored, key=lambda x: (-x[0], -x[1], x[2]))[:NUM_SELECTED_FRAMES]]
    )
    return pad_selected_frames(chosen or [int(candidates[0]["frame_number"])])


def select_frames_maximize_transitions(start: int, end: int, candidates: list[dict]) -> list[dict]:
    if not candidates:
        return select_frames_uniform_sampling(start, end)
    scored, prev_cls = [], None
    for f in candidates:
        cls = {str(n) for n in f["class_set"]}
        score = len(cls) if prev_cls is None else len(cls.symmetric_difference(prev_cls))
        scored.append((score, int(f["object_count"]), int(f["frame_number"])))
        prev_cls = cls
    chosen = sorted(
        [fn for _, _, fn in sorted(scored, key=lambda x: (-x[0], -x[1], x[2]))[:NUM_SELECTED_FRAMES]]
    )
    return pad_selected_frames(chosen or [int(candidates[0]["frame_number"])])


def select_segment_frames(start: int, end: int, strategy: str, catalog: list[dict]) -> list[dict]:
    if strategy == "uniform_sampling":
        return select_frames_uniform_sampling(start, end)
    candidates = [f for f in catalog if start <= int(f["frame_number"]) <= end]
    if strategy == "high_variability":
        return select_frames_high_variability(start, end, candidates)
    if strategy == "progressive_discovery":
        return select_frames_progressive_discovery(start, end, candidates)
    if strategy == "maximize_transitions":
        return select_frames_maximize_transitions(start, end, candidates)
    raise ValueError(f"Unsupported frame strategy: {strategy}")


def chunks(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def load_visual_model(model_name: str, device: torch.device):
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return processor, model


def embed_images(paths: list[Path], processor, model, device: torch.device) -> list[torch.Tensor]:
    images = []
    for p in paths:
        with Image.open(p) as img:
            images.append(img.convert("RGB"))
    inputs = processor(images=images, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    return [t.cpu() for t in out.last_hidden_state[:, 0, :]]


def build_annotation_index(ann_path: Path):
    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    categories = {str(cat["id"]): cat["name"] for cat in data.get("categories", [])}
    image_lookup: dict[tuple[str, int], dict] = {}
    video_id_aliases: dict[str, str] = {}

    for img in data.get("images", []):
        file_name = img.get("file_name", "")
        stem = Path(file_name).stem
        if "_" not in stem:
            continue
        raw_vid, raw_frame = stem.split("_", maxsplit=1)
        vid = normalize_video_id(raw_vid)
        frame = parse_frame_number(raw_frame)
        image_lookup[(vid, frame)] = img
        video_id_aliases.setdefault(vid, raw_vid)

    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in data.get("annotations", []):
        if "image_id" in ann:
            annotations_by_image[int(ann["image_id"])].append(ann)

    return categories, image_lookup, annotations_by_image, video_id_aliases


def build_video_frame_catalog(image_lookup, annotations_by_image, categories):
    catalog: dict[str, list[dict]] = defaultdict(list)
    for (vid, frame), img in image_lookup.items():
        anns = annotations_by_image.get(int(img["id"]), [])
        names = [categories.get(str(a.get("category_id")), "unknown") for a in anns]
        catalog[vid].append({
            "frame_number": frame,
            "object_count": len(names),
            "class_names": names,
            "class_set": set(names),
        })
    for entries in catalog.values():
        entries.sort(key=lambda e: e["frame_number"])
    return catalog


def load_segments(actions_csv: Path, video_id_filter: str | None = None) -> dict[str, list[dict]]:
    segments: dict[str, list[dict]] = defaultdict(list)
    norm_filter = normalize_video_id(video_id_filter) if video_id_filter else None
    valid_idx = 0

    with actions_csv.open("r", encoding="utf-8", newline="") as f:
        for row_idx, row in enumerate(csv.reader(f), start=1):
            if not row or len(row) < 5:
                continue
            raw_vid, action_id, action_name, start_name, end_name = row[:5]
            try:
                vid = normalize_video_id(raw_vid)
            except ValueError:
                if row_idx == 1:
                    print(f"Skipping header row")
                continue
            if norm_filter and vid != norm_filter:
                continue
            try:
                start = parse_frame_number(start_name)
                end = parse_frame_number(end_name)
            except ValueError as e:
                print(f"Skipping row {row_idx}: {e}")
                continue
            if end < start:
                continue
            segments[vid].append({
                "row_index": valid_idx, "csv_row_index": row_idx,
                "video_id_csv": raw_vid, "video_id": vid,
                "action_id": action_id, "action_name": action_name,
                "start_frame": start, "end_frame": end,
            })
            valid_idx += 1

    return segments


def build_position_text(bbox: list[float], width: int | None, height: int | None) -> str:
    x, y, w, h = bbox
    if width and height:
        return (
            f"bounding box left {x/width:.4f} top {y/height:.4f} "
            f"right {(x+w)/width:.4f} bottom {(y+h)/height:.4f} "
            f"width {w/width:.4f} height {h/height:.4f} "
            f"center_x {(x+w/2)/width:.4f} center_y {(y+h/2)/height:.4f}"
        )
    return f"bounding box x {x:.1f} y {y:.1f} width {w:.1f} height {h:.1f}"


def load_affordance_store(affordances_dir: Path | None, video_dir: str) -> dict:
    if affordances_dir is None:
        return {}
    path = affordances_dir / f"{video_dir}.pkl"
    if not path.exists():
        return {}
    store = load_pickle(path)
    return store if isinstance(store, dict) else {}


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.output_suffix = build_output_suffix(args.frames, args.output_suffix)

    if not args.crops_dir.exists():
        raise FileNotFoundError(f"Crops directory not found: {args.crops_dir}")

    print(f"Annotations: {args.ann_path}")
    print(f"Actions CSV: {args.actions_csv}")
    print(f"Crops dir: {args.crops_dir}")
    print(f"Affordances dir: {args.affordances_dir}")
    print(f"Frame strategy: {args.frames}")

    categories, image_lookup, annotations_by_image, video_id_aliases = build_annotation_index(args.ann_path)
    segments_by_video = load_segments(args.actions_csv, args.video_id)
    frame_catalog = build_video_frame_catalog(image_lookup, annotations_by_image, categories)

    for vid, segs in segments_by_video.items():
        catalog = frame_catalog.get(vid, [])
        for seg in segs:
            seg["selected_frames"] = select_segment_frames(seg["start_frame"], seg["end_frame"], args.frames, catalog)

    if not segments_by_video:
        print("No segments found.")
        return

    total_segs = sum(len(v) for v in segments_by_video.values())
    print(f"Indexed {len(image_lookup)} frames, {total_segs} segments across {len(segments_by_video)} video(s).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Loading models...")
    visual_processor, visual_model = load_visual_model(args.visual_model, device)
    text_tokenizer, text_model = load_text_model(args.text_model, device)

    total_segs_saved = 0
    total_objs_saved = 0

    for vid in sorted(segments_by_video, key=lambda v: int(v)):
        segments = segments_by_video[vid]
        video_dir = video_id_aliases.get(vid, vid.zfill(2))
        store_path = args.embeddings_dir / f"{video_dir}{args.output_suffix}.pkl"

        store = load_pickle(store_path) if (args.append_existing and store_path.exists()) else {}
        affordance_store = load_affordance_store(args.affordances_dir, video_dir)
        print(f"\n[{video_dir}] Preparing {len(segments)} segment(s)...")

        # Collect unique frames needed across all segments
        image_requests: dict[tuple[int, int], dict] = {}
        missing_frames = 0
        for seg in segments:
            for slot in seg["selected_frames"]:
                fn = int(slot["source_frame_number"])
                img = image_lookup.get((vid, fn))
                if img is None:
                    missing_frames += 1
                else:
                    image_requests[(int(img["id"]), fn)] = img

        # Build list of object requests (one per annotation per frame)
        object_requests: list[dict] = []
        for (image_id, frame_number), img_meta in sorted(image_requests.items()):
            for ann in annotations_by_image.get(image_id, []):
                bbox = ann.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                class_name = categories.get(str(ann.get("category_id")), "unknown")
                crop_path = args.crops_dir / video_dir / f"{image_id}_{ann['id']}_{class_name}.jpg"
                if not crop_path.exists():
                    continue
                object_requests.append({
                    "object_key": f"{image_id}_{ann['id']}_{class_name}",
                    "frame_number": frame_number,
                    "crop_path": crop_path,
                    "image_meta": img_meta,
                    "annotation": ann,
                    "class_name": class_name,
                    "position_text": build_position_text(bbox, img_meta.get("width"), img_meta.get("height")),
                })

        print(f"[{video_dir}] {len(image_requests)} frame(s), {len(object_requests)} object(s)")

        # Embed in batches
        object_records: dict[str, dict] = {}
        n_batches = (len(object_requests) + args.batch_size - 1) // args.batch_size
        missing_affordances = 0

        for bi, batch in enumerate(chunks(object_requests, args.batch_size), start=1):
            if bi == 1 or bi == n_batches or bi % 10 == 0:
                print(f"[{video_dir}] Batch {bi}/{n_batches} ({len(batch)} objects)")

            visual_embs = embed_images([it["crop_path"] for it in batch], visual_processor, visual_model, device)
            text_embs = embed_texts([it["class_name"] for it in batch], text_tokenizer, text_model, device)
            pos_embs = embed_texts([it["position_text"] for it in batch], text_tokenizer, text_model, device)

            for it, vis, txt, pos in zip(batch, visual_embs, text_embs, pos_embs):
                aff_entry = affordance_store.get(it["object_key"], {})
                aff_embs = aff_entry.get("affordances", {})
                if not aff_embs and args.affordances_dir is not None:
                    missing_affordances += 1
                bbox = it["annotation"].get("bbox", [])
                record = {
                    "visual": vis, "text": txt, "position": pos,
                    "meta": {
                        "source_image": it["crop_path"].name,
                        "crop_path": str(it["crop_path"]),
                        "image_id": it["image_meta"].get("id"),
                        "annotation_id": it["annotation"].get("id"),
                        "class_name": it["class_name"],
                        "bbox": bbox,
                        "frame_number": it["frame_number"],
                        "frame_file_name": it["image_meta"].get("file_name"),
                        "width": it["image_meta"].get("width"),
                        "height": it["image_meta"].get("height"),
                        "position_text": it["position_text"],
                    },
                }
                if aff_embs:
                    record["affordances"] = aff_embs
                object_records[it["object_key"]] = record

        # Group objects by frame for segment assembly
        objects_by_frame: dict[int, list[dict]] = defaultdict(list)
        for rec in object_records.values():
            objects_by_frame[int(rec["meta"]["frame_number"])].append(rec)

        # Build per-segment store
        video_store: dict[str, dict] = {}
        for seg in segments:
            frame_slots = []
            for slot_i, slot in enumerate(seg["selected_frames"]):
                src_fn = int(slot["source_frame_number"])
                img = image_lookup.get((vid, src_fn))
                frame_slots.append({
                    "slot_index": slot_i,
                    "frame_number": int(slot["frame_number"]),
                    "source_frame_number": src_fn,
                    "is_padding": bool(slot["is_padding"]),
                    "frame_file_name": img.get("file_name") if img else None,
                    "image_id": int(img["id"]) if img else None,
                    "num_objects": len(objects_by_frame.get(src_fn, [])),
                    "objects": objects_by_frame.get(src_fn, []),
                })

            seg_key = (
                f"row{seg['row_index']:05d}_{seg['action_id']}_{seg['action_name']}_"
                f"{seg['start_frame']:05d}_{seg['end_frame']:05d}"
            )
            video_store[seg_key] = {
                "meta": {
                    "row_index": seg["row_index"], "csv_row_index": seg["csv_row_index"],
                    "video_id_csv": seg["video_id_csv"], "video_id": vid, "video_dir": video_dir,
                    "action_id": seg["action_id"], "action_name": seg["action_name"],
                    "start_frame": seg["start_frame"], "end_frame": seg["end_frame"],
                    "frame_selection_strategy": args.frames,
                    "selected_frame_numbers": [int(f["frame_number"]) for f in seg["selected_frames"]],
                    "padded_slots": [i for i, f in enumerate(seg["selected_frames"]) if f["is_padding"]],
                },
                "frames": frame_slots,
            }

        store.update(video_store)
        save_pickle(store, store_path)
        total_segs_saved += len(video_store)
        total_objs_saved += len(object_records)
        print(
            f"[{video_dir}] segments={len(video_store)} unique_objects={len(object_records)} "
            f"missing_frames={missing_frames} missing_affordances={missing_affordances} -> {store_path.name}"
        )

    print(f"Done. {total_segs_saved} segments, {total_objs_saved} unique objects.")


if __name__ == "__main__":
    main()
