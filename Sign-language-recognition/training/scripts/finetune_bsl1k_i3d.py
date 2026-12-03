"""
Fine-tuning BSL-1K / WLASL Inception-I3D on Egyptian Sign Language (ESL).

Key Advantages of I3D for this task:
  1. Pretrained on 1,064 BSL signs and 2,000 ASL signs (already understands sign language dynamics).
  2. Full-frame RGB video processing [3, 32, 224, 224] — sees hands, face expressions, and body
     relative positioning simultaneously (solves the hand-only landmark limitation).
  3. Feature Caching: Since the backbone is frozen, we extract the 1024-d sign language
     representations once into `bsl1k_embeddings_cache.pt`. Training completes in seconds.
"""
import sys
import os
from pathlib import Path

# Add project root to sys.path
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
import torchvision.transforms as transforms

from models.bsl1k_i3d.i3d import InceptionI3d
from models.bsl1k_i3d.model import WEIGHTS_DIR

# ── 1. Device Setup (NVIDIA Quadro RTX 3000 / CUDA) ───────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
    print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ Running on CPU. (Install PyTorch+CUDA to accelerate with your Quadro RTX 3000)")

TARGET_FRAMES = 32
EMBEDDING_DIM = 1024  # Inception-I3D feature embedding dimension before logits

# ── 2. Class Definitions (56 Egyptian Sign Classes) ───────────────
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

# Video Frame Preprocessing Pipeline: 256x256 -> 224x224 Center Crop -> [-1, 1] normalization
video_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 256)),
    transforms.CenterCrop((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


def load_and_sample_video(video_path: str, target_frames: int = TARGET_FRAMES) -> torch.Tensor:
    """Reads .mp4 video and uniformly samples 32 frames -> [3, 32, 224, 224]"""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        # OpenCV BGR -> RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(rgb)
    cap.release()

    total = len(frames)
    if total == 0:
        return torch.zeros((3, target_frames, 224, 224), dtype=torch.float32)

    # Uniform temporal frame sampling
    indices = np.linspace(0, total - 1, target_frames, dtype=int)
    sampled = [frames[i] for i in indices]

    # Transform each frame: [3, 224, 224]
    tensors = [video_transform(f) for f in sampled]
    # Stack along time axis: [3, target_frames, 224, 224]
    clip = torch.stack(tensors, dim=1)
    return clip


def main():
    print("=" * 65)
    print(" BSL-1K / WLASL I3D SIGN LANGUAGE FINE-TUNER")
    print("=" * 65)

    # ── 3. Build & Load Pretrained I3D Backbone ────────────────────
    print("\n[1/5] Initializing Inception-I3D with Oxford Pretrained Weights...")
    base_ckpt = WEIGHTS_DIR / "wlasl_i3d_pbsl1k.pth.tar"
    if not base_ckpt.exists():
        print(f"❌ Error: Pretrained weights not found at {base_ckpt}")
        return

    # Instantiate base model with 2,000 WLASL classes
    model = InceptionI3d(
        num_classes=2000,
        spatiotemporal_squeeze=True,
        final_endpoint="Logits",
        name="inception_i3d",
        in_channels=3,
        dropout_keep_prob=0.5,
        num_in_frames=TARGET_FRAMES,
    )
    checkpoint = torch.load(base_ckpt, map_location="cpu")
    state = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    clean_state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(clean_state, strict=False)
    print("   ✅ Base weights loaded successfully.")

    # Freeze convolutional backbone
    for param in model.parameters():
        param.requires_grad = False

    model.to(device).eval()

    # ── 4. Feature Extraction & Embedding Caching ─────────────────
    cache_file = PROJECT_ROOT / "data" / "cache" / "bsl1k_embeddings_cache.pt"
    dataset_dir = PROJECT_ROOT / "data" / "videos"

    if cache_file.exists():
        print(f"\n[2/5] Loading pre-extracted 1024-d I3D embeddings from cache: {cache_file.name}")
        cached = torch.load(cache_file)
        all_embeddings = cached["embeddings"]
        all_labels = cached["labels"]
        print(f"   ✅ Loaded {len(all_labels)} sign video samples across {num_classes} classes.")
    else:
        print(f"\n[2/5] Extracting 1024-d I3D sign embeddings from {dataset_dir}...")
        print("      (Extracting full spatio-temporal video features through frozen I3D backbone)")

        # Enable embds output
        model.include_embds = True

        emb_list, label_list = [], []
        for cls_idx, cls_name in enumerate(new_classes):
            cls_folder = dataset_dir / cls_name
            if not cls_folder.is_dir():
                continue
            video_files = sorted(cls_folder.glob("*.mp4"))
            print(f"   [{cls_idx+1:02d}/{num_classes}] Processing '{cls_name}' ({len(video_files)} videos)...")

            for vf in video_files:
                clip = load_and_sample_video(str(vf), TARGET_FRAMES).unsqueeze(0).to(device)
                with torch.no_grad():
                    out = model(clip)
                    # embds shape: [1, 1024, 1, 1, 1] -> [1024]
                    emb = out["embds"].squeeze().cpu()
                emb_list.append(emb)
                label_list.append(cls_idx)

        if not emb_list:
            raise RuntimeError(f"No videos found in {dataset_dir}!")

        all_embeddings = torch.stack(emb_list)
        all_labels = torch.tensor(label_list, dtype=torch.long)

        torch.save({"embeddings": all_embeddings, "labels": all_labels}, cache_file)
        print(f"   ✅ Saved {len(all_labels)} embeddings to {cache_file.name}")

    # ── 5. Stratified per-class train/test split ──────────────────
    # Uses split.py: every class is guaranteed in both train and test.
    # We rebuild embeddings per split rather than splitting the flat tensor,
    # so we know exactly which videos are train vs. test.
    from training.split import make_split
    train_items, test_items, all_class_names = make_split()
    class_to_idx_split = {name: i for i, name in enumerate(all_class_names)}

    # Map each cached embedding back to split membership using label index
    # Build per-label index lists from the cached flat tensors
    label_to_indices = {}
    for flat_idx, lbl_idx in enumerate(all_labels.tolist()):
        label_to_indices.setdefault(lbl_idx, []).append(flat_idx)

    train_emb_list, train_lbl_list = [], []
    test_emb_list, test_lbl_list = [], []

    # Map items to their embedding index via filename -> class label -> position
    # Rebuild per-item: re-extract if cache doesn't align with split
    # Simpler: re-use cached class embeddings in split order
    for it in train_items:
        cls_idx = class_to_idx_split[it["label"]]
        # Find cached embedding for this specific video by position in class order
        # Cache was built in sorted(glob) order; replicate that order
        cls_folder = dataset_dir / it["label"]
        all_vids_sorted = sorted(cls_folder.glob("*.mp4")) if cls_folder.is_dir() else []
        pos_in_class = [str(v) for v in all_vids_sorted].index(str(it["path"])) if str(it["path"]) in [str(v) for v in all_vids_sorted] else -1
        indices_for_class = label_to_indices.get(cls_idx, [])
        if 0 <= pos_in_class < len(indices_for_class):
            flat_idx = indices_for_class[pos_in_class]
            train_emb_list.append(all_embeddings[flat_idx])
            train_lbl_list.append(cls_idx)

    for it in test_items:
        cls_idx = class_to_idx_split[it["label"]]
        cls_folder = dataset_dir / it["label"]
        all_vids_sorted = sorted(cls_folder.glob("*.mp4")) if cls_folder.is_dir() else []
        pos_in_class = [str(v) for v in all_vids_sorted].index(str(it["path"])) if str(it["path"]) in [str(v) for v in all_vids_sorted] else -1
        indices_for_class = label_to_indices.get(cls_idx, [])
        if 0 <= pos_in_class < len(indices_for_class):
            flat_idx = indices_for_class[pos_in_class]
            test_emb_list.append(all_embeddings[flat_idx])
            test_lbl_list.append(cls_idx)

    if not train_emb_list:
        raise RuntimeError("Train split is empty — check that data/videos/ is populated.")
    if not test_emb_list:
        raise RuntimeError("Test split is empty — check split.py.")

    train_embs = torch.stack(train_emb_list)
    train_lbls = torch.tensor(train_lbl_list, dtype=torch.long)
    test_embs  = torch.stack(test_emb_list)
    test_lbls  = torch.tensor(test_lbl_list, dtype=torch.long)

    batch_size = 32 if device.type == "cuda" else 16
    train_loader = DataLoader(TensorDataset(train_embs, train_lbls), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(TensorDataset(test_embs, test_lbls), batch_size=batch_size, shuffle=False)

    print(f"\n[3/5] Split: {len(train_embs)} train, {len(test_embs)} test across {len(all_class_names)} classes.")

    # ── 6. Build 56-Class Head & Train ─────────────────────────────
    # We replace the final logits with a 56-class linear classifier on top of the 1024-d embeddings
    head = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(EMBEDDING_DIM, num_classes)
    ).to(device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)

    EPOCHS = 40
    print(f"\n[4/5] Training 56-class head on {device} ({EPOCHS} Epochs)...")

    best_val_acc = 0.0
    best_head_state = None

    for epoch in range(EPOCHS):
        head.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for embs, targets in train_loader:
            embs, targets = embs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = head(embs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * targets.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == targets).sum().item()
            train_total += targets.size(0)

        scheduler.step()

        # Validation pass
        head.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for embs, targets in val_loader:
                embs, targets = embs.to(device), targets.to(device)
                outputs = head(embs)
                loss = criterion(outputs, targets)

                val_loss += loss.item() * targets.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == targets).sum().item()
                val_total += targets.size(0)

        t_acc = (train_correct / train_total) * 100 if train_total > 0 else 0
        v_acc = (val_correct / val_total) * 100 if val_total > 0 else 0

        star = ""
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_head_state = head.state_dict().copy()
            star = " ★ best"

        if (epoch + 1) % 5 == 0 or epoch == EPOCHS - 1 or star:
            print(f"  Epoch [{epoch+1:02d}/{EPOCHS:02d}] "
                  f"Train Acc: {t_acc:5.1f}% | Val Acc: {v_acc:5.1f}%{star}")

    # ── 7. Merge Head into Full Inception-I3D & Save ───────────────
    print(f"\n[5/5] Merging fine-tuned head into Inception-I3D and saving...")

    # Replace model logits with 56 classes
    model.replace_logits(num_classes)
    # Copy trained head weights into model.logits Unit3D conv layer
    # model.logits.conv3d has weight [56, 1024, 1, 1, 1] and bias [56]
    trained_w = best_head_state["1.weight"].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    trained_b = best_head_state["1.bias"]
    model.logits.conv3d.weight.data.copy_(trained_w)
    model.logits.conv3d.bias.data.copy_(trained_b)
    model.include_embds = False

    output_weights_path = WEIGHTS_DIR / "bsl1k_i3d_finetuned.pt"
    torch.save(model.state_dict(), str(output_weights_path))

    classes_path = WEIGHTS_DIR / "classes.json"
    with open(classes_path, "w", encoding="utf-8") as f:
        json.dump(new_classes, f, ensure_ascii=False, indent=2)

    print("=" * 65)
    print(f"🎉 Model weights saved to: {output_weights_path}")
    print(f"🎉 Class names saved to:   {classes_path}")
    print(f"🎉 Best Validation Accuracy: {best_val_acc:.1f}%")
    print("=" * 65)
    print("The application will now automatically recognize your fine-tuned")
    print("Egyptian Sign Language model under 'bsl1k_i3d'!")


if __name__ == "__main__":
    main()
