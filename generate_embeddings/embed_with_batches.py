#!/usr/bin/env python3

from __future__ import annotations
import pickle
import re
from collections import defaultdict
from pathlib import Path
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
import torch
from PIL import Image

CROP_PATTERN = re.compile(
    r"^(?P<image_id>\d+)_(?P<ann_id>\d+)_(?P<class_name>[^.]+)\.jpg$"
)
BATCH_SIZE = 64


def parse_crop_name(filename: str) -> dict[str, str] | None:
    m = CROP_PATTERN.match(filename)
    return m.groupdict() if m else None


def load_visual_model(model_name: str = "google/vit-base-patch16-224"):
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return processor, model


def load_text_model(model_name: str = "distilbert-base-uncased"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def embed_images_batch(image_paths: list[Path], processor, model) -> list[torch.Tensor]:
    images = [Image.open(p).convert("RGB") for p in image_paths]
    inputs = processor(images=images, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        cls_tokens = outputs.last_hidden_state[:, 0, :]  # [B, 768]
    return list(cls_tokens)


def embed_texts_batch(texts: list[str], tokenizer, model) -> list[torch.Tensor]:
    inputs = tokenizer(texts, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        cls_tokens = outputs.last_hidden_state[:, 0, :]  # [B, 768]
    return list(cls_tokens)


def load_store(pkl_path: Path) -> dict:
    if pkl_path.exists():
        with pkl_path.open("rb") as f:
            return pickle.load(f)
    return {}


def save_store(store: dict, pkl_path: Path) -> None:
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    with pkl_path.open("wb") as f:
        pickle.dump(store, f)


def chunks(lst: list, n: int):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def main() -> None:
    repo_root      = Path(__file__).resolve().parents[1]
    crops_dir      = repo_root / "generate_embeddings" / "output" / "crops"
    embeddings_dir = repo_root / "generate_embeddings" / "output" / "embeddings"

    crop_paths = sorted(p for p in crops_dir.glob("**/*.jpg") if p.is_file())
    if not crop_paths:
        raise FileNotFoundError(f"No crops found in {crops_dir}")

    print(f"Found {len(crop_paths)} crop(s). Loading models …")
    visual_processor, visual_model = load_visual_model()
    text_tokenizer,   text_model   = load_text_model()

    # video_id viene del nombre de la subcarpeta (crops/02/, crops/16/, ...)
    crops_by_video: dict[str, list[Path]] = defaultdict(list)
    for p in crop_paths:
        meta = parse_crop_name(p.name)
        if meta:
            crops_by_video[p.parent.name].append(p)
        else:
            print(f"Skipping {p.name} (doesn't match naming convention)")

    for video_id, paths in crops_by_video.items():
        pkl_path = embeddings_dir / f"{video_id}.pkl"
        store    = load_store(pkl_path)
        print(f"\n[{video_id}] {len(paths)} crops — batch_size={BATCH_SIZE}")

        for batch_paths in chunks(paths, BATCH_SIZE):
            metas = [parse_crop_name(p.name) for p in batch_paths]

            visual_embeddings = embed_images_batch(batch_paths, visual_processor, visual_model)
            text_embeddings   = embed_texts_batch(
                [m["class_name"] for m in metas], text_tokenizer, text_model
            )

            for crop_path, meta, visual_emb, text_emb in zip(
                batch_paths, metas, visual_embeddings, text_embeddings
            ):
                entry_key = f"{meta['image_id']}_{meta['ann_id']}_{meta['class_name']}"
                store[entry_key] = {
                    "visual": visual_emb,
                    "text":   text_emb,
                    "meta": {
                        "source_image": crop_path.name,
                        "video_id":     video_id,
                        "image_id":     meta["image_id"],
                        "ann_id":       meta["ann_id"],
                        "class_name":   meta["class_name"],
                    },
                }

            print(f"Batch of {len(batch_paths)}")

        save_store(store, pkl_path)
        print(f"{pkl_path.name}  ({len(store)} embeddings)")



if __name__ == "__main__":
    main()