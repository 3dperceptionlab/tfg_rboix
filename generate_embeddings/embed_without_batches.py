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
    r"^(?P<video_id>\d+)_(?P<frame_id>\d+)_(?P<class_name>[^.]+)\.jpg$"
)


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


def embed_image(image_path: Path, processor, model):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze(0)


def embed_text(text: str, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze(0)


def load_store(pkl_path: Path) -> dict:
    if pkl_path.exists():
        with pkl_path.open("rb") as f:
            return pickle.load(f)
    return {}


def save_store(store: dict, pkl_path: Path) -> None:
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    with pkl_path.open("wb") as f:
        pickle.dump(store, f)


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

    # Un único store para todos los vídeos
    pkl_path = embeddings_dir / "all_embeddings.pkl"
    store    = load_store(pkl_path)

    crops_by_video: dict[str, list[Path]] = defaultdict(list)
    for p in crop_paths:
        meta = parse_crop_name(p.name)
        if meta:
            crops_by_video[meta["video_id"]].append(p)
        else:
            print(f"Skipping {p.name} (doesn't match naming convention)")

    for video_id, paths in crops_by_video.items():
        for crop_path in paths:
            meta      = parse_crop_name(crop_path.name)
            # Incluimos video_id en la key para evitar colisiones entre vídeos
            entry_key = f"{video_id}_{meta['frame_id']}_{meta['class_name']}"

            print(f"  [{video_id}] {crop_path.name} …", end=" ")
            visual_embedding = embed_image(crop_path, visual_processor, visual_model)
            text_embedding   = embed_text(meta["class_name"], text_tokenizer, text_model)
            print(f"visual={tuple(visual_embedding.shape)}  text={tuple(text_embedding.shape)}")

            store[entry_key] = {
                "visual": visual_embedding,
                "text":   text_embedding,
                "meta": {
                    "source_image": crop_path.name,
                    "video_id":     video_id,
                    "frame_id":     meta["frame_id"],
                    "class_name":   meta["class_name"],
                },
            }

    save_store(store, pkl_path)
    print(f"\n{pkl_path.name}  ({len(store)} embeddings totales)")


if __name__ == "__main__":
    main()