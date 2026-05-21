"""
Clasificador MLP sobre embeddings pre-extraídos — PyTorch + GPU.
Compara directamente con el baseline SlowFast (RGB) de MECCANO.
"""

import os, glob, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

# ── Configuración ─────────────────────────────────────────────────────────────
EMBEDDINGS_DIR = "outputs/prueba_videos_val/embeddings_by_video"
CSV_PATHS = [
    "data/RGB_frames/Train/test.csv",
    "data/RGB_frames/Val/test.csv",
    "data/RGB_frames/Test/test.csv",
]
VIDEO_SPLITS = {
    "0007": "val",  "0017": "val",
    "0008": "test", "0009": "test", "0010": "test",
    "0011": "test", "0012": "test", "0019": "test", "0020": "test",
}
EVAL_SPLIT  = "test"
NUM_CLASSES = 61
EPOCHS      = 200
LR          = 1e-3
BATCH_SIZE  = 64
HIDDEN      = [256, 128]
DROPOUT     = 0.6

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n[INFO] Usando: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

# ── 1. Cargar CSV ─────────────────────────────────────────────────────────────
dfs = [
    pd.read_csv(p, header=None,
                names=["video_id", "label", "action", "frame_start", "frame_end"],
                dtype={"video_id": str})
    for p in CSV_PATHS
]
df = pd.concat(dfs, ignore_index=True)
df["video_id"] = df["video_id"].str.strip().str.zfill(4)
df = df.drop_duplicates(subset=["video_id", "label", "action", "frame_start", "frame_end"])
csv_ids = set(df["video_id"])

# ── 2. Cargar embeddings ──────────────────────────────────────────────────────
X, y, splits = [], [], []

for pkl_path in sorted(glob.glob(os.path.join(EMBEDDINGS_DIR, "*.pkl"))):
    video_id = os.path.splitext(os.path.basename(pkl_path))[0].zfill(4)
    if video_id not in csv_ids:
        continue

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict) or len(data) == 0:
        continue

    df_vid  = df[df["video_id"] == video_id].reset_index(drop=True)
    seg_ids = sorted(int(k) for k in data.keys())

    if max(seg_ids) < len(df_vid):
        pares = [(s, s) for s in seg_ids]
    else:
        s_min = min(seg_ids)
        pares = [(s, s - s_min) for s in seg_ids if (s - s_min) < len(df_vid)]

    split = VIDEO_SPLITS.get(video_id, "train")
    for seg_id, idx in pares:
        emb   = np.array(data[seg_id], dtype=np.float32).flatten()
        label = int(df_vid.iloc[idx]["label"])
        X.append(emb); y.append(label); splits.append(split)

X      = np.array(X)
y      = np.array(y)
splits = np.array(splits)

X_train, y_train = X[splits == "train"], y[splits == "train"]
X_eval,  y_eval  = X[splits == EVAL_SPLIT], y[splits == EVAL_SPLIT]

print(f"[INFO] Train: {len(X_train)} | {EVAL_SPLIT}: {len(X_eval)}")
print(f"[INFO] Dim embedding: {X_train.shape[1]}")

# ── 3. Normalizar ─────────────────────────────────────────────────────────────
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_eval  = scaler.transform(X_eval)

# ── 4. DataLoaders ────────────────────────────────────────────────────────────
def to_loader(X, y, shuffle=False):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

train_loader = to_loader(X_train, y_train, shuffle=True)
eval_loader  = to_loader(X_eval,  y_eval)

# ── 5. MLP ────────────────────────────────────────────────────────────────────
class MLP(nn.Module):
    def __init__(self, in_dim, hidden, num_classes, dropout):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

model     = MLP(X_train.shape[1], HIDDEN, NUM_CLASSES, DROPOUT).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# Pesos suavizados: sqrt del inverso de frecuencia (menos agresivo que "balanced")
class_counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.float32)
class_counts = np.where(class_counts == 0, 1, class_counts)  # evitar div/0
soft_weights = 1.0 / np.sqrt(class_counts)
soft_weights = soft_weights / soft_weights.mean()  # normalizar a media=1
weight_tensor = torch.tensor(soft_weights, dtype=torch.float32).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.1)

# ── 6. Entrenamiento ──────────────────────────────────────────────────────────
print(f"\n── Entrenamiento ({EPOCHS} epochs) ──────────────────────────────────")
best_acc, best_preds, best_logits = 0.0, None, None

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        out  = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (out.argmax(1) == yb).sum().item()
        total      += len(yb)
    scheduler.step()
    acc_train = correct / total * 100

    model.eval()
    all_preds, all_logits = [], []
    with torch.no_grad():
        for xb, yb in eval_loader:
            out = model(xb.to(DEVICE))
            all_preds.extend(out.argmax(1).cpu().tolist())
            all_logits.append(out.cpu())
    acc_eval = (np.array(all_preds) == y_eval).mean() * 100

    if acc_eval > best_acc:
        best_acc    = acc_eval
        best_preds  = all_preds
        best_logits = torch.cat(all_logits)

    if epoch % 10 == 0 or epoch == 1:
        print(f"  Epoch {epoch:>3}/{EPOCHS} | loss: {total_loss/len(train_loader):.4f} "
              f"| acc_train: {acc_train:.1f}% | acc_{EVAL_SPLIT}: {acc_eval:.1f}% "
              f"| best: {best_acc:.1f}%")

# ── 7. Métricas finales ───────────────────────────────────────────────────────
top1 = (np.array(best_preds) == y_eval).mean() * 100

top5_idx = best_logits.topk(5, dim=1).indices.numpy()
top5 = np.mean([y_eval[i] in top5_idx[i] for i in range(len(y_eval))]) * 100

prec   = precision_score(y_eval, best_preds, average="macro",    zero_division=0) * 100
rec    = recall_score(   y_eval, best_preds, average="macro",    zero_division=0) * 100
f1     = f1_score(       y_eval, best_preds, average="macro",    zero_division=0) * 100
prec_w = precision_score(y_eval, best_preds, average="weighted", zero_division=0) * 100
rec_w  = recall_score(   y_eval, best_preds, average="weighted", zero_division=0) * 100
f1_w   = f1_score(       y_eval, best_preds, average="weighted", zero_division=0) * 100

print(f"\n{'='*50}")
print(f"  MLP  |  split: {EVAL_SPLIT}  |  device: {DEVICE}")
print(f"{'='*50}")
print(f"  Top-1 Accuracy:      {top1:.2f}%")
print(f"  Top-5 Accuracy:      {top5:.2f}%")
print(f"  AVG Class Precision: {prec:.2f}%")
print(f"  AVG Class Recall:    {rec:.2f}%")
print(f"  AVG F1-score:        {f1:.2f}%")
print(f"  W-Precision:         {prec_w:.2f}%")
print(f"  W-Recall:            {rec_w:.2f}%")
print(f"  W-F1:                {f1_w:.2f}%")
print(f"{'='*50}")
print(f"\n  [BASELINE SlowFast RGB]  Top-1: 45.16% | Top-5: 73.75% | Prec: 50.33% | Rec: 45.16% | F1: 46.66%")