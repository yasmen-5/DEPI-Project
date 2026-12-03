"""
Fine-tuning WLASL Inception-I3D on Egyptian Sign Language (ESL).

Architecture: piergiaj/pytorch-i3d (WLASL paper variant)
Base weights : Kinetics-pretrained rgb_imagenet.pt (auto-downloaded)
Strategy     : Freeze I3D backbone → extract 1024-d features via extract_features()
               → cache embeddings → train a small linear classifier head
               → merge head back into full I3D → save single .pt file
Output       : models/wlasl_i3d/weights/wlasl_i3d_finetuned.pt
               models/wlasl_i3d/weights/classes.json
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
from torch.utils.data import TensorDataset, DataLoader, random_split
import torchvision.transforms as transforms
import urllib.request

from models.wlasl_i3d.pytorch_i3d import InceptionI3d
from training.core.checkpoint_utils import resolve_run_seed
from training.core.device_utils import get_best_device
from training.per_model.bsl1k_i3d.dataset import load_augmented_video_clips

WEIGHTS_DIR = Path(PROJECT_ROOT) / "models" / "wlasl_i3d" / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Device Setup (GPU if available, else CPU) ──────────────────
device = get_best_device()
print(f"⚙️  Running on {device}.")

TARGET_FRAMES = 32
EMBEDDING_DIM = 1024  # I3D avg_pool output: [B, 1024, 1, 1, 1]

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

# Video Frame Preprocessing Pipeline: Resize 224x224 → Tensor → [-1, 1]
video_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


def load_and_sample_video(video_path: str, target_frames: int = TARGET_FRAMES) -> torch.Tensor:
    """Reads .mp4 video with signer-centered framing and uniformly samples target_frames → [3, T, 224, 224]"""
    from training.core.dataset_utils import decode_video_rgb
    frames = decode_video_rgb(video_path, max_dim=640, standardize_framing=True)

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


def download_kinetics_weights(dest: Path) -> Path:
    """Download Kinetics-pretrained rgb_imagenet.pt if not present."""
    if dest.exists():
        print(f"   ✅ Kinetics weights already present: {dest.name}")
        return dest
    url = "https://github.com/piergiaj/pytorch-i3d/raw/master/models/rgb_imagenet.pt"
    print(f"   ⬇ Downloading Kinetics I3D weights from {url} ...")
    urllib.request.urlretrieve(url, str(dest))
    print(f"   ✅ Downloaded to {dest}")
    return dest


def main(augment: bool = False, quick_run: bool = False):
    print("=" * 65)
    print(" WLASL I3D SIGN LANGUAGE FINE-TUNER (Egyptian Sign Language)")
    print(f" Augment: {augment} | Quick run: {quick_run}")
    print("=" * 65)

    # ── 3. Build & Load Kinetics-Pretrained I3D Backbone ───────────
    print("\n[1/5] Initializing WLASL Inception-I3D with Kinetics Pretrained Weights...")

    kinetics_weights = WEIGHTS_DIR / "rgb_imagenet.pt"
    download_kinetics_weights(kinetics_weights)

    # Instantiate base model with 400 Kinetics classes
    model = InceptionI3d(
        num_classes=400,
        spatial_squeeze=True,
        final_endpoint="Logits",
        name="inception_i3d",
        in_channels=3,
        dropout_keep_prob=0.5,
    )

    # Load Kinetics-pretrained weights
    state = torch.load(str(kinetics_weights), map_location="cpu")
    model.load_state_dict(state, strict=True)
    print("   ✅ Kinetics-pretrained weights loaded successfully.")

    # Freeze entire backbone
    for param in model.parameters():
        param.requires_grad = False

    model.to(device).eval()

    # ── 4. Feature Extraction & Embedding Caching ─────────────────
    cache_file = PROJECT_ROOT / "data" / "cache" / "wlasl_i3d_embeddings_cache.pt"
    dataset_dir = PROJECT_ROOT / "data" / "videos"

    if augment:
        print("\n[2/5] Augmentation ENABLED: decoding raw videos with per-video geometric transforms...")
        train_loader, val_loader, _ = load_augmented_video_clips(
            dataset_dir=dataset_dir,
            target_frames=TARGET_FRAMES,
            batch_size=8,
            val_split=0.15,
            seed=42,
        )
    elif cache_file.exists():
        print(f"\n[2/5] Loading pre-extracted 1024-d I3D embeddings from cache: {cache_file.name}")
        cached = torch.load(cache_file, map_location="cpu")
        all_embeddings = cached["embeddings"]
        all_labels = cached["labels"]
        print(f"   ✅ Loaded {len(all_labels)} sign video samples across {num_classes} classes.")
    else:
        print(f"\n[2/5] Extracting 1024-d I3D features from {dataset_dir}...")
        print("      (Frozen backbone → extract_features() → avg_pool → 1024-d vector)")

        emb_list, label_list = [], []
        for cls_idx, cls_name in enumerate(new_classes):
            cls_folder = dataset_dir / cls_name
            if not cls_folder.is_dir():
                print(f"   ⚠ Skipping '{cls_name}': folder not found")
                continue
            video_files = sorted(cls_folder.glob("*.mp4"))
            print(f"   [{cls_idx+1:02d}/{num_classes}] Processing '{cls_name}' ({len(video_files)} videos)...")

            for vf in video_files:
                clip = load_and_sample_video(str(vf), TARGET_FRAMES).unsqueeze(0).to(device)
                with torch.no_grad():
                    # extract_features returns avg_pool output: [B, 1024, T', 1, 1]
                    features = model.extract_features(clip)
                    # Global average over all spatial-temporal dims → [1024]
                    emb = features.squeeze()  # [1024, T', 1, 1] or [1024]
                    if emb.dim() > 1:
                        emb = emb.mean(dim=list(range(1, emb.dim())))  # → [1024]
                emb_list.append(emb.cpu())
                label_list.append(cls_idx)

        if not emb_list:
            raise RuntimeError(f"No videos found in {dataset_dir}! "
                               f"Ensure data/videos/ contains Arabic-named subfolders with .mp4 files.")

        all_embeddings = torch.stack(emb_list)
        all_labels = torch.tensor(label_list, dtype=torch.long)

        torch.save({"embeddings": all_embeddings, "labels": all_labels}, cache_file)
        print(f"   ✅ Saved {len(all_labels)} embeddings to {cache_file.name}")

    # ── 5. Train / Validation Split ────────────────────────────────
    finetuned_ckpt = WEIGHTS_DIR / "wlasl_i3d_finetuned.pt"
    run_seed = resolve_run_seed(42, finetuned_ckpt)

    if not augment:
        full_dataset = TensorDataset(all_embeddings, all_labels)
        val_size = max(1, int(0.15 * len(full_dataset)))
        train_size = len(full_dataset) - val_size
        train_ds, val_ds = random_split(
            full_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(run_seed)
        )

        batch_size = 16  # CPU-friendly batch size
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        print(f"\n[3/5] Dataset split: {train_size} training samples, {val_size} validation samples.")

    # ── 6. Build 56-Class Head & Train ─────────────────────────────
    head = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(EMBEDDING_DIM, num_classes)
    ).to(device)

    best_val_acc = 0.0
    best_head_state = None
    if finetuned_ckpt.exists():
        try:
            prev_state = torch.load(finetuned_ckpt, map_location=device, weights_only=False)
            if "state_dict" in prev_state:
                prev_state = prev_state["state_dict"]
            w_key = "logits.conv3d.weight"
            b_key = "logits.conv3d.bias"
            if w_key in prev_state and b_key in prev_state and prev_state[w_key].shape[0] == num_classes:
                head[1].weight.data.copy_(prev_state[w_key].view(num_classes, EMBEDDING_DIM))
                head[1].bias.data.copy_(prev_state[b_key].view(num_classes))
                best_head_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
                print(f"   ✅ Resumed classifier head from {finetuned_ckpt.name}")
        except Exception as e:
            print(f"   ⚠ Could not resume head from {finetuned_ckpt.name}: {e}")

    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)

    EPOCHS = 3 if quick_run else 40
    print(f"\n[4/5] Training 56-class head on {device} ({EPOCHS} Epochs)...")

    for epoch in range(EPOCHS):
        head.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for batch_x, targets in train_loader:
            batch_x, targets = batch_x.to(device), targets.to(device)
            if augment:
                with torch.no_grad():
                    feats = model.extract_features(batch_x)
                    embs = feats.squeeze(-1).squeeze(-1)
                    if embs.dim() > 2:
                        embs = embs.mean(dim=-1)
            else:
                embs = batch_x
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
            for batch_x, targets in val_loader:
                batch_x, targets = batch_x.to(device), targets.to(device)
                if augment:
                    feats = model.extract_features(batch_x)
                    embs = feats.squeeze(-1).squeeze(-1)
                    if embs.dim() > 2:
                        embs = embs.mean(dim=-1)
                else:
                    embs = batch_x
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

    output_weights_path = WEIGHTS_DIR / "wlasl_i3d_finetuned.pt"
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
    print("Egyptian Sign Language model under 'wlasl_i3d'!")


if __name__ == "__main__":
    main()
