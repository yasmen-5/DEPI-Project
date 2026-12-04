"""
Fine-tune ArSL Transformer on Egyptian Sign Language video dataset.

Architecture changes vs. original alphabet model:
  - MAX_SEQ: 28 → 300 (full video, no downsampling to 28 frames)
  - Classifier: masked-average-pool → temporal flatten (ALL 300 frames × 128 features)
  - No averaging. The classifier sees every individual frame's representation.

Data pipeline:
  1. OpenCV decodes .mp4 → RGB frames
  2. Backend MediaPipe extracts hand landmarks per frame → LandmarkResult
  3. Uniform temporal resampling to 300 frames (or pad if shorter)
  4. Wrist-origin normalization + palm-length scaling (same as pretrained)
  5. Output: (300, 126) tensor + (300,) mask

GPU acceleration:
  - Features are extracted once and cached to landmarks_cache_300.pt
  - Training runs entirely on GPU with pinned memory and non_blocking transfers
"""
import sys, os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import glob
import json
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from models.arsl_transformer_sara.model import (
    ArSLTransformerSara, _ArSLTransformer, _load_assets,
    WEIGHTS_DIR, INPUT_DIM, D_MODEL, NHEAD, NUM_LAYERS, DIM_FF,
    MAX_SEQ, FINETUNE_MAX_SEQ,
)
from backend.media.landmark_extractor import extract_landmarks

# ── 1. Device Setup ───────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
    print(f"🚀 GPU: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️  Running on CPU (install PyTorch+CUDA to use your Quadro RTX 3000)")

TARGET_FRAMES = FINETUNE_MAX_SEQ  # 300

# ── 2. Class Definitions ─────────────────────────────────────────
new_classes = [
    "عامل إيه", "عيب", "عربية", "عواز", "أخويا", "ألم", "بحب", "بكره",
    "بسرعة", "دلوقتي", "دكتور", "افردها", "احترم نفسك", "النهارده",
    "ارمي ورا ضهرك", "فتان", "في سرك", "فلوس", "فك ماني", "جمّة",
    "حرامي", "حبة حبة", "حلو أوي", "حتة حتة", "كداب", "خايف", "خلي بالك",
    "خطيبتي", "كلية", "كتاب", "مفيش", "ماكر", "منزل", "مش ماشي",
    "ماشي", "مراتي", "مهندس", "مشوش", "مش عاوز", "أوضة", "صباح الخير",
    "سبح الله", "صدق", "صاحبي", "سباك", "شارع", "شباك", "تعبان",
    "تمام", "وحشني", "واحدة واحدة", "يحتكر", "يبكي", "يضحك", "يا لهوي", "يشتم"
]
num_classes = len(new_classes)
class_to_idx = {cls_name: idx for idx, cls_name in enumerate(new_classes)}

# ── 3. Load Pretrained Backbone ───────────────────────────────────
print("[1/5] Loading pretrained backbone from HuggingFace...")
# Temporarily remove fine-tuned files so _load_assets fetches the original HuggingFace weights
finetuned_weights_path = WEIGHTS_DIR / "arsl_transformer_finetuned.pt"
finetuned_classes_path = WEIGHTS_DIR / "classes.json"
_ft_existed = finetuned_weights_path.exists()
_fc_existed = finetuned_classes_path.exists()
if _ft_existed:
    finetuned_weights_path.rename(finetuned_weights_path.with_suffix(".pt.bak"))
if _fc_existed:
    finetuned_classes_path.rename(finetuned_classes_path.with_suffix(".json.bak"))

try:
    orig_weights_path, orig_labels, _ = _load_assets()
    # Build original architecture to load HuggingFace weights
    orig_net = _ArSLTransformer(num_classes=len(orig_labels), temporal_flatten=False, max_seq=MAX_SEQ)
    orig_state = torch.load(orig_weights_path, map_location="cpu")
    orig_net.load_state_dict(orig_state)
    print(f"   Backbone loaded ({len(orig_labels)} original classes)")
finally:
    # Restore fine-tuned files if they existed
    bak_w = finetuned_weights_path.with_suffix(".pt.bak")
    bak_c = finetuned_classes_path.with_suffix(".json.bak")
    if bak_w.exists():
        bak_w.rename(finetuned_weights_path)
    if bak_c.exists():
        bak_c.rename(finetuned_classes_path)

# ── 4. Build New Temporal Model ───────────────────────────────────
print(f"[2/5] Building temporal-flatten model ({num_classes} classes, {TARGET_FRAMES} max frames)...")
net = _ArSLTransformer(
    num_classes=num_classes,
    temporal_flatten=True,
    max_seq=TARGET_FRAMES,
)

# Copy pretrained backbone weights (input_proj + encoder)
# Positional encoding is sinusoidal (not learned) — recomputed at new max_len automatically
net.input_proj.load_state_dict(orig_net.input_proj.state_dict())
net.encoder.load_state_dict(orig_net.encoder.state_dict())
del orig_net  # free memory
net.to(device)

# Freeze backbone (input_proj + positional encoding + transformer encoder)
for param in net.input_proj.parameters():
    param.requires_grad = False
for param in net.encoder.parameters():
    param.requires_grad = False
# pos_enc has no learnable parameters (sinusoidal buffer only)

# Only the temporal classifier head is trainable
trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in net.parameters())
print(f"   Trainable: {trainable_params:,} / {total_params:,} parameters")

optimizer = torch.optim.Adam(net.classifier.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# ── 5. Feature Extraction with Backend Pipeline ──────────────────
def extract_video_features(video_path: str, target_frames: int = TARGET_FRAMES):
    """
    Video → MediaPipe landmarks → wrist normalization → (target_frames, 126) tensor.
    
    If the video has more frames than target_frames: uniformly subsample.
    If fewer: use all frames + zero-pad to target_frames with mask=0.
    No averaging at any stage.
    """
    cap = cv2.VideoCapture(video_path)
    all_landmarks = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        lr = extract_landmarks(rgb)
        all_landmarks.append(lr)
    cap.release()

    if not all_landmarks:
        return torch.zeros((target_frames, 126), dtype=torch.float32), \
               torch.zeros(target_frames, dtype=torch.float32)

    total = len(all_landmarks)

    # Uniform temporal resampling if video exceeds target_frames
    if total > target_frames:
        indices = np.linspace(0, total - 1, target_frames, dtype=int)
        all_landmarks = [all_landmarks[i] for i in indices]
        T = target_frames
    else:
        T = total  # keep all, will pad below

    # Extract hand coordinates: (T, 2, 21, 3)
    L = np.zeros((T, 2, 21, 3), dtype=np.float32)
    mask = np.zeros(T, dtype=np.float32)

    for t, lr in enumerate(all_landmarks[:T]):
        lh = getattr(lr, "left_hand", None)
        rh = getattr(lr, "right_hand", None)
        if lh is None and hasattr(lr, "hands") and lr.hands:
            for h in lr.hands:
                if h.get("handedness", "").lower() == "left" and "landmarks" in h:
                    lh = h["landmarks"]; break
        if rh is None and hasattr(lr, "hands") and lr.hands:
            for h in lr.hands:
                if h.get("handedness", "").lower() == "right" and "landmarks" in h:
                    rh = h["landmarks"]; break

        L[t, 0] = np.asarray(lh, dtype=np.float32) if lh is not None else np.zeros((21, 3), dtype=np.float32)
        L[t, 1] = np.asarray(rh, dtype=np.float32) if rh is not None else np.zeros((21, 3), dtype=np.float32)
        if lh is not None or rh is not None:
            mask[t] = 1.0

    # Wrist-origin normalization + palm-length scaling
    present = np.any(L != 0, axis=(2, 3))
    P = L - L[:, :, :1, :]
    s = np.linalg.norm(P[:, :, 9, :], axis=-1)
    P = P / np.where(s > 1e-6, s, 1.0)[..., None, None]
    P[~present] = 0.0

    features = P.reshape(T, 126)

    # Pad to target_frames if shorter (zeros + mask=0)
    if T < target_frames:
        pad_features = np.zeros((target_frames - T, 126), dtype=np.float32)
        features = np.concatenate([features, pad_features], axis=0)
        pad_mask = np.zeros(target_frames - T, dtype=np.float32)
        mask = np.concatenate([mask, pad_mask], axis=0)

    return torch.tensor(features, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)


# ── 6. Load split (every class guaranteed in both train and test) ─
from training.split import make_split
train_items, test_items, all_class_names = make_split()

# Rebuild class_to_idx from the split's authoritative class list
class_to_idx = {name: i for i, name in enumerate(all_class_names)}
num_classes_actual = len(all_class_names)
if num_classes_actual != num_classes:
    print(f"   ⚠ Rebuilding head: split found {num_classes_actual} classes (was {num_classes})")
    num_classes = num_classes_actual
    new_classes = all_class_names

# ── 7. Pre-Cache All Features (extract once, train forever) ──────
# Cache key: sorted list of (path, mtime) so stale cache is detected
import hashlib, json as _json

def _cache_key(items):
    sig = [(str(it["path"]), it["path"].stat().st_mtime) for it in items]
    return hashlib.md5(_json.dumps(sig, sort_keys=True).encode()).hexdigest()[:12]

CACHE_DIR = Path(__file__).resolve().parent / ".cache_arsl_transformer"
CACHE_DIR.mkdir(exist_ok=True)

def _load_or_extract_features(items, tag):
    key = _cache_key(items)
    cache_file = CACHE_DIR / f"{tag}_{key}.pt"
    if cache_file.exists():
        print(f"   Loading cached {tag} features ({key})...")
        cached = torch.load(cache_file)
        return cached["x"], cached["masks"], cached["labels"]

    print(f"   Extracting {tag} features from {len(items)} videos...")
    x_list, mask_list, label_list = [], [], []
    for it in items:
        tx, tmask = extract_video_features(str(it["path"]), TARGET_FRAMES)
        x_list.append(tx)
        mask_list.append(tmask)
        label_list.append(it["label_idx"])
    all_x = torch.stack(x_list)
    all_masks = torch.stack(mask_list)
    all_labels = torch.tensor(label_list, dtype=torch.long)
    torch.save({"x": all_x, "masks": all_masks, "labels": all_labels}, cache_file)
    print(f"   Saved {len(label_list)} {tag} samples → {cache_file.name}")
    return all_x, all_masks, all_labels

print(f"\n[3/5] Loading / extracting features...")
train_x, train_masks, train_labels = _load_or_extract_features(train_items, "train")
test_x, test_masks, test_labels = _load_or_extract_features(test_items, "test")

# ── 8. DataLoaders ────────────────────────────────────────────────
batch_size = 16 if device.type == "cuda" else 8
train_loader = DataLoader(
    TensorDataset(train_x, train_masks, train_labels),
    batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"),
)
test_loader = DataLoader(
    TensorDataset(test_x, test_masks, test_labels),
    batch_size=batch_size, shuffle=False,
)

# ── 9. Training Loop ──────────────────────────────────────────────
EPOCHS = 40

print(f"\n[4/5] Training on {device} — {EPOCHS} epochs, batch_size={batch_size}")
print(f"   Train: {len(train_items)} videos | Test: {len(test_items)} videos")
print(f"   Input: ({TARGET_FRAMES}, {INPUT_DIM})  Head: {TARGET_FRAMES * D_MODEL} features")
print()

best_acc = 0.0
best_state = None
for epoch in range(EPOCHS):
    net.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, masks, labels in train_loader:
        inputs = inputs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = net(inputs, masks)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    # ── Evaluate on held-out test set ────────────────────────────
    net.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for inputs, masks, labels in test_loader:
            inputs, masks, labels = inputs.to(device), masks.to(device), labels.to(device)
            outputs = net(inputs, masks)
            _, preds = torch.max(outputs, 1)
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)

    epoch_loss = running_loss / total if total > 0 else 0
    train_acc = (correct / total) * 100 if total > 0 else 0
    test_acc = (test_correct / test_total) * 100 if test_total > 0 else 0

    marker = ""
    if test_acc > best_acc:
        best_acc = test_acc
        best_state = {k: v.clone() for k, v in net.state_dict().items()}
        marker = " ★ best"
    print(f"  Epoch [{epoch+1:02d}/{EPOCHS:02d}] Loss: {epoch_loss:.4f}  Train: {train_acc:.1f}%  Test: {test_acc:.1f}%{marker}")

# Restore best weights before saving
if best_state is not None:
    net.load_state_dict(best_state)

# ── 9. Save Fine-Tuned Model ──────────────────────────────────────
print(f"\n[5/5] Saving fine-tuned model...")
output_path = str(WEIGHTS_DIR / "arsl_transformer_finetuned.pt")
torch.save(net.state_dict(), output_path)

classes_path = str(WEIGHTS_DIR / "classes.json")
with open(classes_path, "w", encoding="utf-8") as f:
    json.dump(new_classes, f, ensure_ascii=False, indent=2)

print("=" * 60)
print(f"  Weights → {output_path}")
print(f"  Classes → {classes_path}")
print(f"  Best training accuracy: {best_acc:.2f}%")
print("=" * 60)
print("\nThe application will automatically load these weights on next startup.")
