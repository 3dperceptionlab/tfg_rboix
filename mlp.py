#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
from utils import normalize_video_id, parse_frame_number, VIDEO_SPLITS

REPO_ROOT = Path(__file__).resolve().parents[0]
SEGMENT_OBJECTS_ROOT = REPO_ROOT / "generate_embeddings" / "output" / "segment_objects_by_video" # Cambiar según si se usa affordances o no
CSV_PATHS = [
    Path("/datasets/MECCANO_action_annotations/MECCANO_train_actions.csv"),
    Path("/datasets/MECCANO_action_annotations/MECCANO_val_actions.csv"),
    Path("/datasets/MECCANO_action_annotations/MECCANO_test_actions.csv"),
]

BASE_OBJECT_DIM = 2304
AFFORDANCE_DIM = 768
HIDDEN_DIMS = [512, 256]
FRAME_SELECTION_CHOICES = ("uniform_sampling", "high_variability", "progressive_discovery", "maximize_transitions")
AFFORDANCE_TYPES = ("none", "text_only", "text_plus_crop", "text_plus_full_frame_only", "text_plus_full_frame_and_crop")
BASELINE_METRICS = {"top1": 45.16, "top5": 73.75}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion", choices=["video", "objects", "concat", "sum", "average", "product", "weighted_sum", "self_attention", "none"], default="video")
    parser.add_argument("--frames", choices=FRAME_SELECTION_CHOICES, default="uniform_sampling")
    parser.add_argument("--object-pooling", choices=["mean", "self_attention"], default="mean")
    parser.add_argument("--affordance-type", choices=AFFORDANCE_TYPES, default="none")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--attention-dim", type=int, default=512)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--affordance-proj-dim", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.fusion == "none":
        args.fusion = "video"
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def segment_objects_dir(frames: str, affordance_type: str) -> Path:
    base = SEGMENT_OBJECTS_ROOT / frames
    return base if affordance_type == "none" else base / affordance_type


# Build the classfier MLP based on input dimension, hidden layer sizes, number of classes, and dropout
# in_dim -> 512 -> 256 -> num_classes (61)
def build_mlp(in_dim: int, hidden_dims: list[int], num_classes: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, num_classes))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Single Classifier class — handles all fusion modes and both pooling strategies
# ---------------------------------------------------------------------------

class Classifier(nn.Module):
    """
    Unified classifier supporting all fusion modes (video, objects, concat, sum,
    average, product, weighted_sum, self_attention) and both object pooling
    strategies (mean, self_attention).

    When object_pooling == "self_attention" OR fusion == "self_attention",
    the forward expects (video_x, object_tokens, object_mask).
    Otherwise it expects (video_x, object_x) where object_x is mean-pooled.
    """

    def __init__(self, video_dim: int, object_dim: int, num_classes: int, args: argparse.Namespace):
        super().__init__()
        self.fusion = args.fusion
        self.needs_tokens = args.object_pooling == "self_attention" or args.fusion == "self_attention"
        d = args.attention_dim

        # Affordance projection: compress the affordance slice and concat with base object dims.
        has_aff = args.affordance_type != "none" and object_dim >= BASE_OBJECT_DIM + AFFORDANCE_DIM
        if has_aff:
            self.aff_proj = nn.Sequential(
                nn.Linear(AFFORDANCE_DIM, args.affordance_proj_dim),
                nn.LayerNorm(args.affordance_proj_dim),
                nn.ReLU(),
                nn.Dropout(args.dropout),
            )
            effective_obj_dim = BASE_OBJECT_DIM + args.affordance_proj_dim
        else:
            self.aff_proj = None
            effective_obj_dim = object_dim
        self.has_aff = has_aff

        # self_attention pooling path: project to attention dimension, then intra-object attention + mean pool
        # If fusion is self_attention, also do cross-attention between video and object tokens before final fusion.
        if self.needs_tokens:
            # Project video and objects into a shared attention space.
            self.vid_proj = nn.Sequential(
                nn.Linear(video_dim, d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(args.dropout)
            )
            self.obj_proj = nn.Sequential(
                nn.Linear(effective_obj_dim, d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(args.dropout)
            )
            self.intra_attn = nn.MultiheadAttention(d, args.attention_heads, dropout=args.dropout, batch_first=True)
            self.intra_norm = nn.LayerNorm(d)
            self.no_obj_token = nn.Parameter(torch.zeros(d))

            if args.fusion == "self_attention":
                # Cross-attention between video token and object tokens, then gated residual.
                self.cross_attn = nn.MultiheadAttention(d, args.attention_heads, dropout=args.dropout, batch_first=True)
                self.cross_norm = nn.LayerNorm(d)
                self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())
                mlp_in = d * 3
            else:
                if args.fusion == "concat":
                    self.concat_proj = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(args.dropout))
                if args.fusion == "weighted_sum":
                    self.weight_logits = nn.Parameter(torch.zeros(2))
                mlp_in = d
        else:
            # Mean-pooling path: align objects to video dimension, then fuse.
            self.obj_align = nn.Sequential(
                nn.Linear(effective_obj_dim, video_dim), nn.LayerNorm(video_dim), nn.ReLU(), nn.Dropout(args.dropout)
            )
            if args.fusion == "concat":
                self.concat_proj = nn.Sequential(nn.Linear(video_dim * 2, video_dim), nn.LayerNorm(video_dim), nn.ReLU(), nn.Dropout(args.dropout))
            if args.fusion == "weighted_sum":
                self.weight_logits = nn.Parameter(torch.zeros(2))
            mlp_in = video_dim

        self.net = build_mlp(mlp_in, HIDDEN_DIMS, num_classes, args.dropout)

    def _project_affordances(self, x: torch.Tensor) -> torch.Tensor:
        if not self.has_aff:
            return x
        base = x[..., :BASE_OBJECT_DIM]
        aff = self.aff_proj(x[..., BASE_OBJECT_DIM:BASE_OBJECT_DIM + AFFORDANCE_DIM])
        return torch.cat([base, aff], dim=-1)

    def _pool_objects(self, obj_tokens: torch.Tensor, obj_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Intra-object self-attention, then masked mean pool. Returns (pooled, attended_tokens, safe_mask)."""
        proj = self.obj_proj(self._project_affordances(obj_tokens))
        safe = proj.clone()
        mask = obj_mask.clone()
        empty = mask.sum(1) == 0
        if empty.any():
            safe[empty, 0] = self.no_obj_token
            mask[empty, 0] = True
        attended, _ = self.intra_attn(safe, safe, safe, key_padding_mask=~mask, need_weights=False)
        attended = self.intra_norm(attended + safe)
        pooled = (attended * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return pooled, attended, mask

    def _fuse(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        f = self.fusion
        if f == "video":        return a
        if f == "objects":      return b
        if f == "concat":       return self.concat_proj(torch.cat([a, b], dim=1))
        if f == "sum":          return a + b
        if f == "average":      return (a + b) / 2
        if f == "product":      return a * b
        if f == "weighted_sum":
            w = torch.softmax(self.weight_logits, dim=0)
            return w[0] * a + w[1] * b
        raise ValueError(f"Unknown fusion: {f}")

    def forward(self, video_x: torch.Tensor, second: torch.Tensor, third: torch.Tensor | None = None) -> torch.Tensor:
        if self.needs_tokens:
            obj_tokens, obj_mask = second, third
            vid = self.vid_proj(video_x)
            obj_summary, attended_objs, safe_mask = self._pool_objects(obj_tokens, obj_mask)

            if self.fusion == "self_attention":
                vid_tok = vid.unsqueeze(1)
                seq = torch.cat([vid_tok, attended_objs], dim=1)
                seq_mask = torch.cat([torch.ones(video_x.shape[0], 1, dtype=torch.bool, device=video_x.device), safe_mask], dim=1)
                cross, _ = self.cross_attn(seq, seq, seq, key_padding_mask=~seq_mask, need_weights=False)
                cross = self.cross_norm(cross + seq)
                updated_vid = cross[:, 0]
                gate = self.gate(torch.cat([vid, updated_vid], dim=1))
                fused_vid = gate * updated_vid + (1 - gate) * vid
                return self.net(torch.cat([fused_vid, updated_vid, obj_summary], dim=1))

            return self.net(self._fuse(vid, obj_summary))

        # Mean-pooling path
        obj = self.obj_align(self._project_affordances(second))
        return self.net(self._fuse(video_x, obj))

    def fusion_weights(self) -> torch.Tensor | None:
        if hasattr(self, "weight_logits"):
            return torch.softmax(self.weight_logits, dim=0)
        return None


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@dataclass
class SegmentSample:
    video_id: str
    segment_key: str
    split: str
    label: int
    video_embedding: np.ndarray
    object_embedding: np.ndarray
    object_tokens: np.ndarray
    num_objects: int


def load_action_dataframe() -> pd.DataFrame:
    dfs = []
    for path in CSV_PATHS:
        df = pd.read_csv(path, header=None, names=["video_id", "label", "action", "frame_start", "frame_end"], dtype={"video_id": str})
        df = df[df["video_id"].astype(str).str.strip().str.lower() != "video_id"].copy()
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    df["video_id"] = df["video_id"].str.strip().map(normalize_video_id)
    df["label"] = pd.to_numeric(df["label"], errors="raise")
    df["action_id"] = df["label"].astype(int).astype(str)
    df["frame_start_num"] = df["frame_start"].map(parse_frame_number)
    df["frame_end_num"] = df["frame_end"].map(parse_frame_number)
    df = df.drop_duplicates(subset=["video_id", "label", "action", "frame_start", "frame_end"])
    unique_labels = sorted(df["label"].unique())
    df["label"] = df["label"].map({l: i for i, l in enumerate(unique_labels)}).astype(int)
    return df


def load_segment_samples(df: pd.DataFrame, frames: str, affordance_type: str) -> list[SegmentSample]:
    obj_dir = segment_objects_dir(frames, affordance_type)
    if not obj_dir.exists():
        raise FileNotFoundError(f"Segment objects directory not found: {obj_dir}")

    samples: list[SegmentSample] = []
    csv_ids = set(df["video_id"])

    for pkl_path in sorted(obj_dir.glob("*.pkl")):
        video_id = normalize_video_id(pkl_path.stem)
        if video_id not in csv_ids:
            continue
        with pkl_path.open("rb") as f:
            store = pickle.load(f)
        if not isinstance(store, dict) or not store:
            continue

        # Deduplicate store segments by (action_id, start, end)
        deduped: dict[tuple, tuple[str, dict]] = {}
        for sk, sd in store.items():
            meta = sd.get("segment_meta", {})
            sem = (video_id, str(meta.get("action_id")), int(meta.get("start_frame")), int(meta.get("end_frame")))
            cur = deduped.get(sem)
            if cur is None or int(meta.get("row_index", 10**12)) < int(cur[1].get("segment_meta", {}).get("row_index", 10**12)):
                deduped[sem] = (sk, sd)

        # Build CSV lookup
        df_vid = df[df["video_id"] == video_id].reset_index(drop=True)
        if df_vid.empty:
            continue
        csv_map = {
            (row["video_id"], str(row["action_id"]), int(row["frame_start_num"]), int(row["frame_end_num"])): row
            for _, row in df_vid.iterrows()
        }

        matched = unmatched = 0
        for sk, sd in sorted(deduped.values(), key=lambda x: (int(x[1].get("segment_meta", {}).get("row_index", 10**12)), str(x[0]))):
            meta = sd.get("segment_meta", {})
            key = (video_id, str(meta.get("action_id")), int(meta.get("start_frame")), int(meta.get("end_frame")))
            row = csv_map.get(key)
            if row is None:
                unmatched += 1
                continue
            matched += 1
            split = sd.get("split") or VIDEO_SPLITS.get(video_id, "train")
            samples.append(SegmentSample(
                video_id=video_id,
                segment_key=str(sk),
                split=split,
                label=int(row["label"]),
                video_embedding=np.asarray(sd["video_embedding"], dtype=np.float32).reshape(-1),
                object_embedding=np.asarray(sd.get("object_mean", sd["object_mean_aligned"]), dtype=np.float32).reshape(-1),
                object_tokens=np.asarray(sd.get("object_matrix", sd["object_tokens_aligned"]), dtype=np.float32),
                num_objects=int(sd.get("num_objects", 0)),
            ))

        if unmatched > 0 or matched != len(df_vid):
            print(f"[WARN] {video_id}: matched={matched} csv_rows={len(df_vid)} unmatched={unmatched}")

    if not samples:
        raise RuntimeError("No samples loaded. Run fuse_video_object_embeddings.py first.")
    return samples


def standardize_samples(samples: list[SegmentSample]) -> list[SegmentSample]:
    train = [s for s in samples if s.split == "train"]
    if not train:
        raise RuntimeError("No training samples for scaler fitting.")

    vid_scaler = StandardScaler().fit(np.stack([s.video_embedding for s in train]))
    token_batches = [s.object_tokens for s in train if s.object_tokens.shape[0] > 0]
    obj_scaler = StandardScaler()
    obj_scaler.fit(np.concatenate(token_batches) if token_batches else np.stack([s.object_embedding for s in train]))

    out = []
    for s in samples:
        vid = vid_scaler.transform(s.video_embedding.reshape(1, -1))[0].astype(np.float32)
        obj = obj_scaler.transform(s.object_embedding.reshape(1, -1))[0].astype(np.float32)
        toks = obj_scaler.transform(s.object_tokens).astype(np.float32) if s.object_tokens.shape[0] > 0 else s.object_tokens.astype(np.float32)
        out.append(SegmentSample(s.video_id, s.segment_key, s.split, s.label, vid, obj, toks, s.num_objects))
    return out


def split_samples(samples: list[SegmentSample]) -> dict[str, list[SegmentSample]]:
    groups: dict[str, list[SegmentSample]] = {"train": [], "val": [], "test": []}
    for s in samples:
        groups[s.split].append(s)
    return groups


# ---------------------------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------------------------

class TokenDataset(Dataset):
    def __init__(self, samples: list[SegmentSample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        return torch.tensor(s.video_embedding), torch.tensor(s.object_tokens), torch.tensor(s.label, dtype=torch.long)


def token_collate(batch):
    vids, tokens, labels = zip(*batch)
    vid_batch = torch.stack(vids)
    label_batch = torch.stack(labels)
    max_obj = max(t.shape[0] for t in tokens)
    feat_dim = tokens[0].shape[1] if tokens[0].ndim == 2 else 0
    max_obj = max(max_obj, 1)
    token_batch = torch.zeros(len(batch), max_obj, feat_dim)
    mask_batch = torch.zeros(len(batch), max_obj, dtype=torch.bool)
    for i, t in enumerate(tokens):
        if t.shape[0] > 0:
            token_batch[i, :t.shape[0]] = t
            mask_batch[i, :t.shape[0]] = True
    return vid_batch, token_batch, mask_batch, label_batch


def build_loaders(groups: dict[str, list[SegmentSample]], args: argparse.Namespace) -> tuple[DataLoader, DataLoader, DataLoader]:
    use_tokens = args.object_pooling == "self_attention" or args.fusion == "self_attention"
    loaders = []
    for split, shuffle in [("train", True), ("val", False), ("test", False)]:
        s = groups[split]
        if use_tokens:
            loaders.append(DataLoader(TokenDataset(s), batch_size=args.batch_size, shuffle=shuffle, collate_fn=token_collate, drop_last=shuffle))
        else:
            vids = np.stack([x.video_embedding for x in s])
            objs = np.stack([x.object_embedding for x in s])
            labs = np.array([x.label for x in s], dtype=np.int64)
            ds = TensorDataset(torch.tensor(vids), torch.tensor(objs), torch.tensor(labs))
            loaders.append(DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, drop_last=shuffle))
    return tuple(loaders)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def unpack_batch(batch, use_tokens: bool, device: torch.device):
    if use_tokens:
        vid, toks, mask, labels = batch
        return (vid.to(device), toks.to(device), mask.to(device)), labels.to(device)
    vid, obj, labels = batch
    return (vid.to(device), obj.to(device)), labels.to(device)


def evaluate(model: nn.Module, loader: DataLoader, use_tokens: bool, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            inputs, labels = unpack_batch(batch, use_tokens, device)
            all_logits.append(model(*inputs).cpu())
            all_labels.append(labels.cpu())
    return torch.cat(all_logits).numpy(), torch.cat(all_labels).numpy()


def compute_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    preds = logits.argmax(1)
    top1 = float((preds == labels).mean() * 100)
    k = min(5, logits.shape[1])
    topk = np.argpartition(logits, -k, axis=1)[:, -k:]
    top5 = float(np.mean([labels[i] in topk[i] for i in range(len(labels))]) * 100)
    return {
        "top1": top1,
        "top5": top5,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    use_tokens = args.object_pooling == "self_attention" or args.fusion == "self_attention"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Fusion: {args.fusion} | Object pooling: {args.object_pooling}")
    print(f"[INFO] Frames: {args.frames} | Affordance: {args.affordance_type}")

    df = load_action_dataframe()
    num_classes = int(df["label"].max()) + 1
    samples = standardize_samples(load_segment_samples(df, args.frames, args.affordance_type))
    groups = split_samples(samples)

    print(f"[INFO] Train={len(groups['train'])} Val={len(groups['val'])} Test={len(groups['test'])}")
    video_dim = groups["train"][0].video_embedding.shape[0]
    object_dim = groups["train"][0].object_embedding.shape[0]
    print(f"[INFO] video_dim={video_dim} object_dim={object_dim} classes={num_classes}")

    train_loader, val_loader, test_loader = build_loaders(groups, args)
    model = Classifier(video_dim, object_dim, num_classes, args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    print(f"\nTraining (max {args.epochs} epochs, patience={args.patience})")
    best_val = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = correct = total = 0

        for batch in train_loader:
            inputs, labels = unpack_batch(batch, use_tokens, device)
            optimizer.zero_grad()
            logits = model(*inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.shape[0]

        val_logits, val_labels = evaluate(model, val_loader, use_tokens, device)
        val_acc = compute_metrics(val_logits, val_labels)["top1"]
        train_acc = correct / max(total, 1) * 100

        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

        log = (
            f"Epoch {epoch:>3}/{args.epochs} | loss: {total_loss/max(len(train_loader),1):.4f} "
            f"| train: {train_acc:.1f}% | val: {val_acc:.1f}% | best: {best_val:.1f}%"
        )
        w = model.fusion_weights()
        if w is not None:
            wn = w.detach().cpu().numpy()
            log += f" | w_video: {wn[0]:.3f} | w_obj: {wn[1]:.3f}"
        print(log)

    model.load_state_dict(best_state)
    test_logits, test_labels = evaluate(model, test_loader, use_tokens, device)
    m = compute_metrics(test_logits, test_labels)

    print(f"\n{'='*50}")
    print(f"Best model (val={best_val:.1f}%) | device: {device}")
    print(f"{'='*50}")
    print(f"Top-1 Accuracy: {m['top1']:.2f}%")
    print(f"Top-5 Accuracy: {m['top5']:.2f}%")
    print(f"{'='*50}")

    w = model.fusion_weights()
    if w is not None:
        wn = w.detach().cpu().numpy()
        print(f"Learned weights: video={wn[0]:.4f} | objects={wn[1]:.4f}")

    print(
        f"\n[BASELINE SlowFast RGB] "
        f"Top-1: {BASELINE_METRICS['top1']:.2f}% | Top-5: {BASELINE_METRICS['top5']:.2f}%"
    )


if __name__ == "__main__":
    main()
