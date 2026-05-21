#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import threading
import time
from pathlib import Path

import torch
from google import genai
from PIL import Image, ImageDraw

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import (
    canonical_video_dir, embed_texts, load_text_model, load_pickle,
    normalize_video_id, save_pickle_atomic, VIDEO_SPLITS,
)

OBJECT_CLASSES = [
    "instruction booklet", "gray_angled_perforated_bar", "partial_model",
    "white_angled_perforated_bar", "wrench", "screwdriver", "gray_perforated_bar",
    "wheels_axle", "red_angled_perforated_bar", "red_perforated_bar", "rod",
    "handlebar", "screw", "tire", "rim", "washer", "red_perforated_junction_bar",
    "red_4_perforated_junction_bar", "bolt", "roller",
]
ALLOWED_VERBS = [
    "take", "put", "check", "browse", "plug", "pull",
    "align", "screw", "unscrew", "tighten", "loosen", "fit",
]
AFFORDANCE_VARIANTS = (
    "text_only",
    "text_plus_crop",
    "text_plus_full_frame_only",
    "text_plus_full_frame_and_crop",
)
DEFAULT_MODEL = "gemini-3.1-flash-lite-preview"
DEFAULT_TEXT_MODEL = "distilbert-base-uncased"
CROP_NAME_PATTERN = re.compile(r"^(?P<image_id>\d+)_(?P<ann_id>\d+)_(?P<class_name>[^.]+)\.jpg$")
OBJECT_NAME_ALIASES = {"booklet": "instruction booklet"}


def load_local_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Generate DistilBERT affordance embeddings for MECCANO object crops using Gemini prompts."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--text-model", default=DEFAULT_TEXT_MODEL)
    parser.add_argument("--annotations-dir", type=Path, default=Path("/datasets/MECCANO_active_objects_annotations"))
    parser.add_argument("--frames-dir", type=Path, default=Path("/datasets/MECCANO_active_object_frames/active_object_frames"))
    parser.add_argument("--crops-dir", type=Path, default=repo_root / "generate_embeddings" / "output" / "crops")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "affordances" / "output" / "embeddings")
    parser.add_argument("--crop-path", type=Path, action="append", default=[],
                        help="Explicit crop path(s) relative to crops-dir or absolute.")
    parser.add_argument("--video-id", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--append-existing", action="store_true")
    parser.add_argument("--overwrite-existing", action="store_true")
    parser.add_argument("--gemini-max-retries", type=int, default=8)
    parser.add_argument("--gemini-backoff-base", type=float, default=2.0)
    parser.add_argument("--gemini-backoff-max", type=float, default=30.0)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--save-every", type=int, default=100)
    return parser


def canonicalize_object_name(name: str) -> str:
    return OBJECT_NAME_ALIASES.get(name, name)


def normalize_label(label: str) -> str:
    return canonicalize_object_name(label.strip()).replace(" ", "_")


def parse_crop_name(crop_path: Path) -> dict[str, str]:
    match = CROP_NAME_PATTERN.match(crop_path.name)
    if not match:
        raise ValueError(f"Crop filename {crop_path.name!r} does not match '<image_id>_<ann_id>_<class_name>.jpg'.")
    return match.groupdict()


def load_annotations(ann_path: Path) -> tuple[dict[int, dict], dict[int, dict], dict[int, str]]:
    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    images_by_id = {int(item["id"]): item for item in data.get("images", [])}
    annotations_by_id = {int(item["id"]): item for item in data.get("annotations", [])}
    categories = {int(item["id"]): item["name"] for item in data.get("categories", [])}
    return images_by_id, annotations_by_id, categories


def load_annotation_stores(annotations_dir: Path) -> dict[str, tuple]:
    return {
        split: load_annotations(annotations_dir / f"instances_meccano_{split}.json")
        for split in ("train", "val", "test")
    }


def resolve_split_for_video(video_dir_name: str) -> str:
    return VIDEO_SPLITS.get(canonical_video_dir(video_dir_name), "train")


def resolve_frame_path(frames_dir: Path, image_meta: dict) -> Path:
    file_name = image_meta.get("file_name")
    if not file_name:
        raise ValueError(f"Image metadata missing file_name: {image_meta}")
    frame_path = frames_dir / file_name
    if not frame_path.exists():
        raise FileNotFoundError(f"Frame not found: {frame_path}")
    return frame_path


def select_crop_paths(crops_dir: Path, crop_paths: list[Path], video_id: str | None, limit: int | None) -> list[Path]:
    if crop_paths:
        selected = sorted(
            p if p.is_absolute() else (crops_dir / p).resolve()
            for p in crop_paths
        )
    else:
        if not crops_dir.exists():
            raise FileNotFoundError(f"Crops directory not found: {crops_dir}")
        selected = sorted(crops_dir.rglob("*.jpg"))
        if video_id is not None:
            nid = normalize_video_id(video_id)
            candidates = {str(int(nid)), nid.zfill(2), nid.zfill(4)}
            selected = [p for p in selected if p.parent.name in candidates]

    if not selected:
        raise FileNotFoundError("No crop images found.")
    if limit is not None:
        selected = selected[:limit]
    return selected


def build_boxed_frame_image(frame_path: Path, bbox: list[float]) -> Image.Image:
    with Image.open(frame_path) as image:
        canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    x, y, bw, bh = bbox
    left   = max(0, min(w - 1, int(round(x))))
    top    = max(0, min(h - 1, int(round(y))))
    right  = max(left + 1, min(w, int(round(x + bw))))
    bottom = max(top + 1, min(h, int(round(y + bh))))
    draw.rectangle((left, top, right, bottom), outline=(255, 0, 0), width=6)
    return canvas


def build_text_only_prompt(object_name: str) -> str:
    return (
        f"You are an expert AI system analyzing the MECCANO multimodal egocentric dataset. "
        f"The dataset features a first-person view of a human assembling a toy motorbike.\n"
        f"Object classes: [{', '.join(OBJECT_CLASSES)}].\n"
        f"Allowed verbs: [{', '.join(ALLOWED_VERBS)}].\n"
        f"Given the target object: \"{object_name}\"\n"
        f"Predict the most likely affordances as short action phrases using ONLY the allowed verbs and object classes.\n"
        f"Output ONLY a comma-separated list. No explanations.\n"
        f"Example: take the {object_name}, align the {object_name} to the partial_model, put the {object_name}"
    )


def build_text_crop_prompt(object_name: str) -> str:
    return (
        f"You are an expert AI system analyzing the MECCANO multimodal egocentric dataset.\n"
        f"Object classes: [{', '.join(OBJECT_CLASSES)}].\n"
        f"Allowed verbs: [{', '.join(ALLOWED_VERBS)}].\n"
        f"You are given a cropped image of: \"{object_name}\".\n"
        f"Analyze its visual state and predict its immediate affordances as short action phrases.\n"
        f"Use ONLY the allowed verbs and object classes. Output ONLY a comma-separated list."
    )


def build_text_full_frame_only_prompt(object_name: str) -> str:
    return (
        f"You are an expert AI system analyzing the MECCANO multimodal egocentric dataset.\n"
        f"Object classes: [{', '.join(OBJECT_CLASSES)}].\n"
        f"Allowed verbs: [{', '.join(ALLOWED_VERBS)}].\n"
        f"You are given an egocentric frame with the target object enclosed in a RED bounding box.\n"
        f"Target object: \"{object_name}\".\n"
        f"Analyze the scene and predict the immediate affordances. "
        f"Use ONLY the allowed verbs and object classes. Output ONLY a comma-separated list."
    )


def build_text_full_frame_and_crop_prompt(object_name: str) -> str:
    return (
        f"You are an expert AI system analyzing the MECCANO multimodal egocentric dataset.\n"
        f"Object classes: [{', '.join(OBJECT_CLASSES)}].\n"
        f"Allowed verbs: [{', '.join(ALLOWED_VERBS)}].\n"
        f"You are given two images: a full frame (target in RED box) and a close-up crop.\n"
        f"Target object: \"{object_name}\".\n"
        f"Analyze the full scene context and the crop details to predict the immediate affordances. "
        f"Use ONLY the allowed verbs and object classes. Output ONLY a comma-separated list."
    )


def build_client() -> genai.Client:
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/workspace/affordances/credenciales.json"
    
    return genai.Client(
        vertexai=True,
        project="brave-cubist-494716-u7"
    )

def is_retryable_gemini_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code in {429, 500, 502, 503, 504}:
        return True
    msg = str(exc).upper()
    return any(tok in msg for tok in ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED"))


def call_gemini(client: genai.Client, model: str, contents: list, temperature: float,
                max_retries: int, backoff_base: float, backoff_max: float) -> str:
    for attempt in range(1, max_retries + 2):
        try:
            response = client.models.generate_content(
                model=model, contents=contents, config={"temperature": temperature}
            )
            return (response.text or "").strip()
        except Exception as exc:
            if attempt > max_retries or not is_retryable_gemini_error(exc):
                raise
            delay = min(backoff_max, backoff_base * (2 ** (attempt - 1)))
            print(f"[WARN] Gemini error attempt {attempt}/{max_retries}: {exc}. Retrying in {delay:.1f}s...")
            time.sleep(delay)


def resolve_object_identity(crop_path: Path) -> tuple[str, str]:
    info = parse_crop_name(crop_path)
    video_dir = crop_path.parent.name
    object_key = f"{int(info['image_id'])}_{int(info['ann_id'])}_{info['class_name']}"
    return video_dir, object_key


def load_existing_stores(output_dir: Path) -> dict[str, dict]:
    stores: dict[str, dict] = {}
    if not output_dir.exists():
        return stores
    for pkl_path in sorted(output_dir.glob("*.pkl")):
        try:
            loaded = load_pickle(pkl_path)
        except (EOFError, Exception):
            print(f"[WARN] Skipping unreadable pickle: {pkl_path}")
            continue
        if isinstance(loaded, dict):
            stores[pkl_path.stem] = loaded
    return stores


def run_sample(
    client: genai.Client,
    model: str,
    temperature: float,
    gemini_max_retries: int,
    gemini_backoff_base: float,
    gemini_backoff_max: float,
    crop_path: Path,
    frames_dir: Path,
    annotation_stores: dict,
    text_only_cache: dict[str, str],
    text_only_cache_lock: threading.Lock,
) -> tuple[str, str, dict, dict[str, str]]:
    info = parse_crop_name(crop_path)
    image_id = int(info["image_id"])
    ann_id = int(info["ann_id"])
    class_name_from_crop = info["class_name"]
    video_dir_name = crop_path.parent.name
    split = resolve_split_for_video(video_dir_name)
    images_by_id, annotations_by_id, categories = annotation_stores[split]

    annotation = annotations_by_id.get(ann_id)
    if annotation is None:
        raise KeyError(f"Annotation id {ann_id} not found in split {split} for {crop_path}")
    if int(annotation["image_id"]) != image_id:
        raise ValueError(f"image_id mismatch for {crop_path.name}")

    image_meta = images_by_id.get(image_id)
    if image_meta is None:
        raise KeyError(f"Image id {image_id} not found in split {split}")

    annotation_class_name = canonicalize_object_name(categories.get(int(annotation["category_id"]), class_name_from_crop))
    if normalize_label(annotation_class_name) != normalize_label(class_name_from_crop):
        raise ValueError(f"Class mismatch for {crop_path.name}: crop={class_name_from_crop!r}, annotation={annotation_class_name!r}")

    object_name = annotation_class_name
    frame_path = resolve_frame_path(frames_dir, image_meta)
    boxed_frame = build_boxed_frame_image(frame_path, annotation["bbox"])

    gemini_kwargs = dict(client=client, model=model, temperature=temperature,
                         max_retries=gemini_max_retries, backoff_base=gemini_backoff_base, backoff_max=gemini_backoff_max)

    with Image.open(crop_path) as crop_image:
        crop_rgb = crop_image.convert("RGB")

        with text_only_cache_lock:
            text_only_raw = text_only_cache.get(object_name)
        if text_only_raw is None:
            text_only_raw = call_gemini(contents=[build_text_only_prompt(object_name)], **gemini_kwargs)
            with text_only_cache_lock:
                text_only_cache.setdefault(object_name, text_only_raw)

        raw_texts = {
            "text_only": text_only_raw,
            "text_plus_crop": call_gemini(contents=[build_text_crop_prompt(object_name), crop_rgb], **gemini_kwargs),
            "text_plus_full_frame_only": call_gemini(contents=[build_text_full_frame_only_prompt(object_name), boxed_frame], **gemini_kwargs),
            "text_plus_full_frame_and_crop": call_gemini(contents=[build_text_full_frame_and_crop_prompt(object_name), boxed_frame, crop_rgb], **gemini_kwargs),
        }

    boxed_frame.close()

    payload = {
        "meta": {
            "video_id": video_dir_name, "split": split,
            "image_id": image_id, "annotation_id": ann_id,
            "class_name": class_name_from_crop, "canonical_class_name": object_name,
            "frame_file_name": image_meta.get("file_name"),
        },
        "affordances": {},
    }
    object_key = f"{image_id}_{ann_id}_{class_name_from_crop}"
    return video_dir_name, object_key, payload, raw_texts


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        raise ValueError(f"--limit must be > 0, got {args.limit}")
    if args.workers <= 0:
        raise ValueError(f"--workers must be > 0, got {args.workers}")
    if args.save_every <= 0:
        raise ValueError(f"--save-every must be > 0, got {args.save_every}")

    annotation_stores = load_annotation_stores(args.annotations_dir)
    crop_paths = select_crop_paths(args.crops_dir, args.crop_path, args.video_id, args.limit)
    print(f"Selected {len(crop_paths)} crop(s)")

    print(f"Loading Gemini client and text model {args.text_model}...")
    client = build_client()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_tokenizer, text_model = load_text_model(args.text_model, device)
    print(f"Device: {device} | Workers: {args.workers}")

    stores_by_video: dict[str, dict] = load_existing_stores(args.output_dir) if (
        args.append_existing or not args.overwrite_existing
    ) else {}
    text_only_cache: dict[str, str] = {}
    text_only_cache_lock = threading.Lock()
    skipped = 0
    failed = 0
    completed = 0
    unsaved_counts: dict[str, int] = {}

    pending_crops: list[tuple[int, Path]] = []
    for i, crop_path in enumerate(crop_paths, start=1):
        video_dir, object_key = resolve_object_identity(crop_path)
        if not args.overwrite_existing and object_key in stores_by_video.get(video_dir, {}):
            skipped += 1
            continue
        pending_crops.append((i, crop_path))

    print(f"Pending: {len(pending_crops)} | Skipped (existing): {skipped}")

    future_to_meta: dict[concurrent.futures.Future, tuple[int, Path]] = {}
    pending_iter = iter(pending_crops)

    def submit_next(executor: concurrent.futures.ThreadPoolExecutor) -> bool:
        try:
            idx, crop_path = next(pending_iter)
        except StopIteration:
            return False
        f = executor.submit(
            run_sample, client, args.model, args.temperature,
            args.gemini_max_retries, args.gemini_backoff_base, args.gemini_backoff_max,
            crop_path, args.frames_dir, annotation_stores, text_only_cache, text_only_cache_lock,
        )
        future_to_meta[f] = (idx, crop_path)
        print(f"[{idx}/{len(crop_paths)}] Submitted {crop_path.name}")
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for _ in range(min(args.workers, len(pending_crops))):
            if not submit_next(executor):
                break

        while future_to_meta:
            done, _ = concurrent.futures.wait(future_to_meta.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                idx, crop_path = future_to_meta.pop(future)
                try:
                    video_dir, object_key, payload, raw_texts = future.result()
                except Exception as exc:
                    failed += 1
                    print(f"[ERROR] {crop_path} (idx={idx}, failed={failed}): {exc}")
                    if args.fail_fast:
                        raise
                    submit_next(executor)
                    continue

                t0 = time.perf_counter()
                embeddings = embed_texts(
                    [raw_texts[v] for v in AFFORDANCE_VARIANTS],
                    text_tokenizer, text_model, device,
                )
                embed_ms = (time.perf_counter() - t0) * 1000
                payload["affordances"] = {v: e for v, e in zip(AFFORDANCE_VARIANTS, embeddings)}

                stores_by_video.setdefault(video_dir, {})[object_key] = payload
                unsaved_counts[video_dir] = unsaved_counts.get(video_dir, 0) + 1
                completed += 1

                output_path = args.output_dir / f"{video_dir}.pkl"
                saved_now = False
                if unsaved_counts[video_dir] >= args.save_every:
                    save_pickle_atomic(stores_by_video[video_dir], output_path)
                    unsaved_counts[video_dir] = 0
                    saved_now = True

                print(
                    f"[{idx}/{len(crop_paths)}] {object_key} "
                    f"(completed={completed}, embed={embed_ms:.0f}ms, saved_now={saved_now})"
                )
                submit_next(executor)

    for video_dir, store in sorted(stores_by_video.items(), key=lambda kv: int(kv[0])):
        out_path = args.output_dir / f"{video_dir}.pkl"
        save_pickle_atomic(store, out_path)
        print(f"[{video_dir}] saved {len(store)} entries -> {out_path.name}")

    print(
        f"Done. videos={len(stores_by_video)} "
        f"text_only_cached={len(text_only_cache)} skipped={skipped} failed={failed} completed={completed}"
    )


if __name__ == "__main__":
    main()
