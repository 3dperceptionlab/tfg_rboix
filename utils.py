#!/usr/bin/env python3
"""Shared utilities used across the MECCANO pipeline scripts."""
from __future__ import annotations

import pickle
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

VIDEO_SPLITS = {
    "0007": "val", "0017": "val",
    "0008": "test", "0009": "test", "0010": "test",
    "0011": "test", "0012": "test", "0019": "test", "0020": "test",
}


def normalize_video_id(video_id: str) -> str:
    digits = "".join(ch for ch in str(video_id) if ch.isdigit())
    if not digits:
        raise ValueError(f"Invalid video id: {video_id!r}")
    return str(int(digits))


def canonical_video_dir(video_id: str) -> str:
    return normalize_video_id(video_id).zfill(4)


def parse_frame_number(token: str) -> int:
    digits = "".join(ch for ch in str(token) if ch.isdigit())
    if not digits:
        raise ValueError(f"No digits in frame token: {token!r}")
    return int(digits)


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def save_pickle(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(data, f)


def save_pickle_atomic(data, path: Path) -> None:
    """Write via a temp file then atomically replace, preventing partial writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(data, f)
    tmp.replace(path)


def load_text_model(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model


def embed_texts(texts: list[str], tokenizer, model, device: torch.device) -> list[torch.Tensor]:
    inputs = tokenizer(texts, return_tensors="pt", truncation=True, padding=True)
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    return [t.cpu() for t in out.last_hidden_state[:, 0, :]]
