#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import load_pickle, normalize_video_id, save_pickle, VIDEO_SPLITS

BASE_OBJECT_EMBED_DIM = 2304
AFFORDANCE_EMBED_DIM = 768
AFFORDANCE_TYPES = ("none", "text_only", "text_plus_crop", "text_plus_full_frame_only", "text_plus_full_frame_and_crop")
FRAME_SELECTION_CHOICES = ("uniform_sampling", "high_variability", "progressive_discovery", "maximize_transitions")
REPO_ROOT = Path(__file__).resolve().parents[1]
OBJECT_EMBEDDINGS_DIR = REPO_ROOT / "generate_embeddings" / "output" / "embeddings"
VIDEO_EMBEDDINGS_DIR = REPO_ROOT / "outputs" / "prueba_videos_val" / "embeddings_by_video"
SEGMENT_OBJECTS_DIR = REPO_ROOT / "generate_embeddings" / "output" / "segment_objects_by_video"
FUSION_OUTPUT_ROOT = REPO_ROOT / "outputs" / "fusion"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fuse MECCANO video embeddings with per-segment object embeddings.")
    parser.add_argument("--fusion", choices=["concat", "sum", "average", "product", "weighted_sum", "self_attention"], default="concat")
    parser.add_argument("--frames", choices=FRAME_SELECTION_CHOICES, default="uniform_sampling")
    parser.add_argument("--affordance-type", choices=AFFORDANCE_TYPES, default="none")
    return parser


def object_suffix_for_frames(strategy: str) -> str:
    return "_segments.pkl" if strategy == "uniform_sampling" else f"_segments_{strategy}.pkl"


def object_embed_dim(affordance_type: str) -> int:
    return BASE_OBJECT_EMBED_DIM if affordance_type == "none" else BASE_OBJECT_EMBED_DIM + AFFORDANCE_EMBED_DIM


def get_segment_objects_dir(frames: str, affordance_type: str) -> Path:
    base = SEGMENT_OBJECTS_DIR / frames
    return base if affordance_type == "none" else base / affordance_type


def get_fusion_output_dir(frames: str, affordance_type: str, fusion: str) -> Path:
    base = FUSION_OUTPUT_ROOT / frames
    if affordance_type != "none":
        base = base / affordance_type
    return base / fusion


def to_tensor(value) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float32).flatten()

# Build an (N_objects, D) matrix for a segment by concatenating visual, text, position, and optionally affordance vectors for each object
def build_object_matrix(segment_data: dict, affordance_type: str) -> torch.Tensor:
    vecs = []
    for frame in segment_data.get("frames", []):
        for obj in frame.get("objects", []):
            parts = [to_tensor(obj["visual"]), to_tensor(obj["text"]), to_tensor(obj["position"])]
            if affordance_type != "none":
                aff_val = obj.get("affordances", {}).get(affordance_type) if isinstance(obj.get("affordances"), dict) else None
                parts.append(to_tensor(aff_val) if aff_val is not None else torch.zeros(AFFORDANCE_EMBED_DIM))
            vecs.append(torch.cat(parts))
    if not vecs:
        return torch.zeros((0, object_embed_dim(affordance_type)))
    return torch.stack(vecs)


def mean_pool(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.numel() == 0:
        return torch.zeros(matrix.shape[1] if matrix.ndim == 2 else 0)
    return matrix.mean(dim=0)


# Align a vector to the target dimension
# If the dimension is greater than the target, it compress with average pooling
# If the dimension is less than the target, it repeats the vector as many times as needed
def align_to_dim(vec: torch.Tensor, target: int) -> torch.Tensor:
    n = int(vec.numel())
    if n == target:
        return vec
    if n > target:
        return F.adaptive_avg_pool1d(vec.view(1, 1, -1), target).view(-1)
    return vec.repeat((target + n - 1) // n)[:target]


# Fusion between video and object embeddings
# For "weighted_sum" and "self_attention", we return the separate embeddings for later fusion in a model rather than fusing them here
def fuse(video: torch.Tensor, obj: torch.Tensor, fusion: str) -> torch.Tensor | dict:
    if fusion == "concat":
        return align_to_dim(torch.cat([video, obj]), int(video.numel()))
    if fusion == "sum":
        return video + obj
    if fusion == "average":
        return (video + obj) / 2.0
    if fusion == "product":
        return video * obj
    if fusion in ("weighted_sum", "self_attention"):
        return {"video_embedding": video, "object_embedding": obj}
    raise ValueError(f"Unknown fusion: {fusion}")


def sorted_object_segments(store: dict) -> list[tuple[str, dict]]:
    """Deduplicate segments by (action_id, start, end) keeping the lowest row_index, then sort."""
    deduped: dict[tuple, tuple[str, dict]] = {}
    for key, data in store.items():
        meta = data.get("meta", {})
        sem_key = (str(meta.get("action_id")), int(meta.get("start_frame", -1)), int(meta.get("end_frame", -1)))
        current = deduped.get(sem_key)
        if current is None or int(meta.get("row_index", 10**12)) < int(current[1].get("meta", {}).get("row_index", 10**12)):
            deduped[sem_key] = (key, data)
    return sorted(deduped.values(), key=lambda item: int(item[1].get("meta", {}).get("row_index", 10**12)))


def align_object_segments(video_keys: list, object_segments: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    """Detect a constant row-index offset and realign object segments to match video keys."""
    if not video_keys or not object_segments:
        return object_segments

    offsets = []
    for vk, (_, od) in zip(video_keys, object_segments):
        try:
            offsets.append(int(od["meta"]["row_index"]) - int(vk))
        except (TypeError, ValueError, KeyError):
            continue

    if not offsets or not all(o == offsets[0] for o in offsets):
        return object_segments

    offset = offsets[0]
    if offset == 0:
        return object_segments

    print(f"  Detected row-index offset {offset:+d}; realigning object segments.")
    by_row = {int(d.get("meta", {}).get("row_index", -1)): (k, d) for k, d in object_segments}
    realigned = []
    for vk in video_keys:
        pair = by_row.get(int(vk) + offset)
        if pair is None:
            return object_segments
        realigned.append(pair)
    return realigned


def main() -> None:
    args = build_arg_parser().parse_args()

    seg_obj_dir = get_segment_objects_dir(args.frames, args.affordance_type)
    fused_dir = get_fusion_output_dir(args.frames, args.affordance_type, args.fusion)
    obj_suffix = object_suffix_for_frames(args.frames)

    if not OBJECT_EMBEDDINGS_DIR.exists():
        raise FileNotFoundError(f"Object embeddings dir not found: {OBJECT_EMBEDDINGS_DIR}")
    if not VIDEO_EMBEDDINGS_DIR.exists():
        raise FileNotFoundError(f"Video embeddings dir not found: {VIDEO_EMBEDDINGS_DIR}")

    print(f"Object dir:  {OBJECT_EMBEDDINGS_DIR}")
    print(f"Video dir:   {VIDEO_EMBEDDINGS_DIR}")
    print(f"Fusion:      {args.fusion}")
    print(f"Frames:      {args.frames}")
    print(f"Affordance:  {args.affordance_type}")
    print(f"Fused out:   {fused_dir}")

    video_paths = sorted(VIDEO_EMBEDDINGS_DIR.glob("*.pkl"))
    if not video_paths:
        print("No video embedding files found.")
        return

    total_segs = 0
    total_objs = 0

    for video_path in video_paths:
        vid4 = normalize_video_id(video_path.stem).zfill(4)
        vid2 = f"{int(vid4):02d}"
        obj_path = OBJECT_EMBEDDINGS_DIR / f"{vid2}{obj_suffix}"

        if not obj_path.exists():
            print(f"[{vid4}] Skipping: missing {obj_path.name}")
            continue

        video_store = load_pickle(video_path)
        object_store = load_pickle(obj_path)

        if not isinstance(video_store, dict) or not video_store:
            print(f"[{vid4}] Skipping: empty video embeddings")
            continue
        if not isinstance(object_store, dict) or not object_store:
            print(f"[{vid4}] Skipping: empty object embeddings")
            continue

        video_keys = sorted(video_store.keys(), key=lambda k: (0, int(k)) if str(k).isdigit() else (1, str(k)))
        object_segments = sorted_object_segments(object_store)
        object_segments = align_object_segments(video_keys, object_segments)

        n_pairs = min(len(video_keys), len(object_segments))
        if n_pairs == 0:
            print(f"[{vid4}] Skipping: no segment pairs")
            continue
        if len(video_keys) != len(object_segments):
            print(f"[{vid4}] Warning: {len(video_keys)} video vs {len(object_segments)} object segments; pairing {n_pairs}")

        split = VIDEO_SPLITS.get(vid4, "train")
        seg_obj_store: dict = {}
        fused_store: dict = {}
        video_dim = None

        print(f"\n[{vid4}] Pairing {n_pairs} segment(s)...")

        for i in range(n_pairs):
            vk = video_keys[i]
            ok, obj_seg = object_segments[i]

            video_emb = to_tensor(video_store[vk])
            obj_matrix = build_object_matrix(obj_seg, args.affordance_type)
            obj_mean = mean_pool(obj_matrix)
            obj_aligned = align_to_dim(obj_mean, int(video_emb.numel()))
            obj_tokens_aligned = (
                torch.stack([align_to_dim(t, int(video_emb.numel())) for t in obj_matrix])
                if obj_matrix.shape[0] > 0
                else torch.zeros((0, int(video_emb.numel())))
            )

            fused_emb = fuse(video_emb, obj_aligned, args.fusion)

            if video_dim is None:
                video_dim = int(video_emb.numel())

            seg_obj_store[vk] = {
                "video_id": vid4, "split": split,
                "source_object_segment_key": ok,
                "segment_meta": obj_seg.get("meta", {}),
                "video_embedding": video_emb.numpy(),
                "num_objects": int(obj_matrix.shape[0]),
                "object_matrix": obj_matrix.numpy(),
                "object_mean": obj_mean.numpy(),
                "object_mean_aligned": obj_aligned.numpy(),
                "object_tokens_aligned": obj_tokens_aligned.numpy(),
                "fusion": args.fusion,
                "frame_selection_strategy": args.frames,
                "affordance_type": args.affordance_type,
            }

            if args.fusion == "weighted_sum":
                fused_store[vk] = {
                    "video_embedding": fused_emb["video_embedding"].numpy(),
                    "object_embedding": fused_emb["object_embedding"].numpy(),
                }
            elif args.fusion == "self_attention":
                fused_store[vk] = {
                    "video_embedding": fused_emb["video_embedding"].numpy(),
                    "object_matrix": obj_matrix.numpy(),
                    "object_tokens_aligned": obj_tokens_aligned.numpy(),
                }
            else:
                fused_store[vk] = fused_emb.numpy()

            total_segs += 1
            total_objs += int(obj_matrix.shape[0])

        save_pickle(seg_obj_store, seg_obj_dir / f"{vid4}.pkl")
        save_pickle(fused_store, fused_dir / f"{vid4}.pkl")

        fused_dim = int(fused_emb["video_embedding"].numel()) if isinstance(fused_emb, dict) else int(fused_emb.numel())
        print(f"[{vid4}] video_dim={video_dim} obj_dim={object_embed_dim(args.affordance_type)} fused_dim={fused_dim}")

    print(f"\nDone. {total_segs} fused segments, {total_objs} object vectors.")


if __name__ == "__main__":
    main()
