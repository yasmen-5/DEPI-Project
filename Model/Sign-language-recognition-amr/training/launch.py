#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Centralized Training Launcher for the Egyptian Sign Language (ESL) Platform.

Usage:
    Interactive:
        python training/launch.py

    Non-interactive CLI:
        python training/launch.py --model custom_esl_classifier --augment yes --mode 2
        python training/launch.py --all --augment no --mode 1 --quick
        python training/launch.py --model custom_esl_lstm --data-dir path/to/class-folders
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.config.storage import (
    PROJECT_ROOT,
    DATASETS_ROOT,
    KARSL_DATASETS_ROOT,
)
DEFAULT_DATA_DIR = DATASETS_ROOT
DEFAULT_KARSL_DATA_DIR = KARSL_DATASETS_ROOT
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.core.landmark_features import MODE_ABSOLUTE, MODE_RELATIVE_DIFF


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    category: str          # "Category A (Custom)" | "Category B (External Pretrained)"
    modality: str          # "rgb" | "landmark"
    supports_mode2: bool   # False if pretrained backbone has fixed 126-d input
    mode_note: str
    checkpoint_path: Path
    prereq_check: Callable[[Path], Tuple[bool, str]]
    supports_data_dir: bool = True


def _check_dataset(data_dir: Path = DEFAULT_DATA_DIR) -> Tuple[bool, str]:
    d = data_dir
    if not d.exists() or not d.is_dir():
        return False, f"Dataset directory missing: {d}"

    if (d / "manifest.json").is_file() and (d / "clips").is_dir():
        return (
            False,
            "This flat clips/manifest.json export is not a class-folder training dataset. "
            "Convert it to <data-dir>/<class>/*.mp4 and provide multiple videos per class; "
            "one video per class cannot provide a held-out train/validation split.",
        )

    try:
        class_dirs = sorted(p for p in d.iterdir() if p.is_dir())
        video_counts = {p.name: len(list(p.glob("*.mp4"))) for p in class_dirs}
    except OSError as exc:
        return False, f"Could not inspect dataset directory {d}: {exc}"
    if not class_dirs or not any(video_counts.values()):
        return (
            False,
            f"No class-folder videos found in {d}. Expected <data-dir>/<class>/*.mp4; "
            "flat clip bundles must be converted before training.",
        )

    no_video_classes = [name for name, count in video_counts.items() if count == 0]
    if no_video_classes:
        return False, f"Class folders contain no direct .mp4 videos in {d}: {no_video_classes}"

    if len(class_dirs) < 2:
        return False, f"At least two class folders are required under {d}; found {len(class_dirs)}."

    one_video_classes = [name for name, count in video_counts.items() if count < 2]
    if one_video_classes:
        return (
            False,
            "At least two videos per class are required for a real train/validation split; "
            f"these classes have fewer: {one_video_classes}",
        )
    return True, "Ready"


def _check_bsl1k_prereq(data_dir: Path = DEFAULT_DATA_DIR) -> Tuple[bool, str]:
    ok, msg = _check_dataset(data_dir)
    if not ok:
        return False, msg
    base = PROJECT_ROOT / "models" / "bsl1k_i3d" / "weights" / "wlasl_i3d_pbsl1k.pth.tar"
    if not base.exists():
        return False, f"Missing pretrained base checkpoint: {base}"
    return True, "Ready"


def _check_signvlm_prereq(data_dir: Path = DEFAULT_DATA_DIR) -> Tuple[bool, str]:
    ok, msg = _check_dataset(data_dir)
    if not ok:
        return False, msg
    clip_ckpt = PROJECT_ROOT / "models" / "signvlm" / "weights" / "ViT-B-16.pt"
    if not clip_ckpt.exists():
        return False, f"Missing CLIP backbone weights: {clip_ckpt}"
    return True, "Ready"


def _check_karsl502_prereq(data_dir: Path = DEFAULT_KARSL_DATA_DIR) -> Tuple[bool, str]:
    ok, msg = _check_dataset(data_dir)
    if not ok:
        return False, msg
    base = PROJECT_ROOT / "models" / "karsl502" / "weights" / "karsl502.onnx"
    if not base.exists():
        return False, f"Missing KArSL base ONNX model: {base}"
    return True, "Ready"


MODEL_REGISTRY: List[ModelSpec] = [
    ModelSpec(
        model_id="karsl502",
        display_name="KArSL-502 ST-Transformer (frozen ONNX + trainable logit adapter)",
        category="Category B (External Pretrained)",
        modality="landmark",
        supports_mode2=False,
        mode_note="Uses the pretrained 50 x 736 KArSL landmark input; the ONNX backbone stays frozen",
        checkpoint_path=PROJECT_ROOT / "models" / "karsl502" / "weights" / "karsl502_adapter.json",
        prereq_check=_check_karsl502_prereq,
    ),
    ModelSpec(
        model_id="bsl1k_i3d",
        display_name="BSL-1K / WLASL Inception-I3D",
        category="Category B (External Pretrained)",
        modality="rgb",
        supports_mode2=False,
        mode_note="RGB video clips [3, 32, 224, 224]",
        checkpoint_path=PROJECT_ROOT / "models" / "bsl1k_i3d" / "weights" / "bsl1k_i3d_finetuned.pt",
        prereq_check=_check_bsl1k_prereq,
    ),
    ModelSpec(
        model_id="wlasl_i3d",
        display_name="WLASL Inception-I3D (Kinetics Base)",
        category="Category B (External Pretrained)",
        modality="rgb",
        supports_mode2=False,
        mode_note="RGB video clips [3, 32, 224, 224]",
        checkpoint_path=PROJECT_ROOT / "models" / "wlasl_i3d" / "weights" / "wlasl_i3d_finetuned.pt",
        prereq_check=_check_dataset,
        supports_data_dir=False,
    ),
    ModelSpec(
        model_id="s3d_wlasl",
        display_name="S3D Video Sign Recognizer",
        category="Category B (External Pretrained)",
        modality="rgb",
        supports_mode2=False,
        mode_note="RGB video clips [3, 32, 224, 224]",
        checkpoint_path=PROJECT_ROOT / "models" / "s3d_wlasl" / "weights" / "s3d_wlasl_finetuned.pt",
        prereq_check=_check_dataset,
    ),
    ModelSpec(
        model_id="arsl_transformer_sara",
        display_name="Arabic Sign Transformer (saraaedan)",
        category="Category B (External Pretrained)",
        modality="landmark",
        supports_mode2=False,
        mode_note="Mode 1 only (pretrained HuggingFace encoder requires 126-d hand coords)",
        checkpoint_path=PROJECT_ROOT / "models" / "arsl_transformer_sara" / "weights" / "arsl_transformer_finetuned.pt",
        prereq_check=_check_dataset,
    ),
    ModelSpec(
        model_id="arsl_ishara_lstm",
        display_name="Ishara Dhad Arabic Sign LSTM",
        category="Category B (External Pretrained)",
        modality="landmark",
        supports_mode2=False,
        mode_note="Mode 1 only (pretrained HuggingFace LSTM requires 126-d hand coords)",
        checkpoint_path=PROJECT_ROOT / "models" / "arsl_ishara_lstm" / "weights" / "arsl_ishara_finetuned.pt",
        prereq_check=_check_dataset,
    ),
    ModelSpec(
        model_id="wlasl_tgcn",
        display_name="WLASL TGCN (Spatial-Temporal GCN)",
        category="Category B (External Adapted)",
        modality="landmark",
        supports_mode2=True,
        mode_note="Supports Mode 1 ([55, 50]) and Mode 2 ([55, 100] pose-relative + deltas)",
        checkpoint_path=PROJECT_ROOT / "models" / "wlasl_tgcn" / "weights" / "wlasl_tgcn_finetuned.pt",
        prereq_check=_check_dataset,
    ),
    ModelSpec(
        model_id="custom_esl_classifier",
        display_name="Custom ESL Classifier (SVM / RF / MLP)",
        category="Category A (In-House Custom)",
        modality="landmark",
        supports_mode2=True,
        mode_note="Supports Mode 1 (126-d pooled) and Mode 2 (258-d pooled relative+diff)",
        checkpoint_path=PROJECT_ROOT / "models" / "custom_esl_classifier" / "weights" / "custom_esl_classifier.joblib",
        prereq_check=_check_dataset,
    ),
    ModelSpec(
        model_id="custom_esl_lstm",
        display_name="Custom ESL BiLSTM + Temporal Attention",
        category="Category A (In-House Custom)",
        modality="landmark",
        supports_mode2=True,
        mode_note="Supports Mode 1 ([T, 126]) and Mode 2 ([T, 258] relative+diff)",
        checkpoint_path=PROJECT_ROOT / "models" / "custom_esl_lstm" / "weights" / "esl_custom_lstm_best.pt",
        prereq_check=_check_dataset,
    ),
    ModelSpec(
        model_id="openhands_stgcn",
        display_name="OpenHands Decoupled ST-GCN (67-Node Pose+Hands)",
        category="Category A (In-House Custom)",
        modality="landmark",
        supports_mode2=True,
        mode_note="67-node body-relative pose+hands+velocity sequence",
        checkpoint_path=PROJECT_ROOT / "models" / "openhands_stgcn" / "weights" / "best_stgcn.pt",
        prereq_check=_check_dataset,
        supports_data_dir=False,
    ),
    ModelSpec(
        model_id="signvlm",
        display_name="SignVLM (CLIP ViT-B/16 + Temporal EVL Decoder)",
        category="Category B (External Pretrained)",
        modality="rgb",
        supports_mode2=False,
        mode_note="RGB video clips [3, 16, 224, 224] with frozen CLIP ViT-B/16 backbone",
        checkpoint_path=PROJECT_ROOT / "models" / "signvlm" / "weights" / "signvlm_finetuned.pt",
        prereq_check=_check_signvlm_prereq,
    ),
    ModelSpec(
        model_id="phonssm",
        display_name="PhonSSM (AGAN + Phonological BiSSM + HPC)",
        category="Category A (In-House Custom)",
        modality="landmark",
        supports_mode2=False,
        mode_note="75-landmark MediaPipe Holistic sequence (33 pose + 21 LH + 21 RH) × 30 frames",
        checkpoint_path=PROJECT_ROOT / "models" / "phonssm" / "weights" / "phonssm_finetuned.pt",
        prereq_check=_check_dataset,
    ),
]

KARSL_FINETUNE_WARNINGS = (
    "The KArSL ONNX backbone is frozen. This trains only a small class-specific output adapter; "
    "it cannot add new signs or update the original ST-Transformer weights.",
    "The exported KArSL bundle has one clip per class and is not a training split. Add at least "
    "two separate videos to every class folder; validation is split by video.",
    "The adapter changes predictions for the selected KArSL classes. Validation metrics are saved, "
    "and an existing adapter is backed up before replacement.",
)


def _confirm_karsl_finetune(acknowledgements: Optional[List[int]] = None) -> bool:
    if acknowledgements:
        if sorted(set(acknowledgements)) != [1, 2, 3]:
            print("KArSL fine-tuning requires acknowledgements for warnings 1, 2, and 3.")
            return False
        for index, warning in enumerate(KARSL_FINETUNE_WARNINGS, 1):
            print(f"\nWARNING {index}/3: {warning}")
        return True

    if not sys.stdin.isatty():
        print(
            "KArSL fine-tuning needs three warning acknowledgements. In a terminal, answer each "
            "prompt, or pass --confirm-karsl-warning 1 --confirm-karsl-warning 2 "
            "--confirm-karsl-warning 3."
        )
        return False

    for index, warning in enumerate(KARSL_FINETUNE_WARNINGS, 1):
        print(f"\nWARNING {index}/3: {warning}")
        if not _prompt_yes_no("Do you understand and accept this warning? (yes/no)"):
            return False
    return True


def _effective_data_dir(spec: ModelSpec, selected_dir: Path, explicit: bool) -> Path:
    if spec.model_id == "karsl502" and not explicit:
        return DEFAULT_KARSL_DATA_DIR
    return selected_dir


def _detect_dataset_class_count(data_dir: Path = DEFAULT_DATA_DIR) -> int:
    d = data_dir
    if not d.exists() or not d.is_dir():
        return 56
    try:
        dirs = [p for p in d.iterdir() if p.is_dir() and any(p.glob("*.mp4"))]
    except OSError:
        return 56
    return len(dirs) if dirs else 56


def _training_cache_path(data_dir: Path, filename: str) -> Path:
    """Keep caches isolated by data root without changing the default cache location."""
    cache_dir = PROJECT_ROOT / "data" / "cache"
    if data_dir.resolve() == DEFAULT_DATA_DIR.resolve():
        return cache_dir / filename

    root_hash = hashlib.sha256(str(data_dir.resolve()).casefold().encode("utf-8")).hexdigest()[:12]
    path = Path(filename)
    return cache_dir / f"{path.stem}_{root_hash}{path.suffix}"


def _describe_model_state(spec: ModelSpec) -> str:
    """
    Distinguish clearly between:
      - ALREADY_TRAINED: canonical ESL checkpoint exists
      - PREIMPLEMENTED_PRETRAINED: external pretrained backbone, not yet fine-tuned on ESL
      - NEW_FROM_SCRATCH: custom architecture with no saved weights yet
    """
    if spec.checkpoint_path.exists():
        return "ALREADY_TRAINED"
    if "External" in spec.category:
        return "PREIMPLEMENTED_PRETRAINED"
    return "NEW_FROM_SCRATCH"


def _prompt_yes_no(prompt: str) -> bool:
    while True:
        ans = input(f"{prompt} ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("Please enter 'yes' or 'no'.")


def _prompt_landmark_mode() -> str:
    print("\nSelect MediaPipe Holistic landmark feature representation:")
    print("  1. Mode 1 — Absolute normalized landmark sequences")
    print("  2. Mode 2 — Relative spatial + temporal-difference representations")
    while True:
        choice = input("Enter choice (1 or 2): ").strip()
        if choice == "1":
            return MODE_ABSOLUTE
        if choice == "2":
            return MODE_RELATIVE_DIFF
        print("Invalid choice. Please enter 1 or 2.")


def _run_single_model(
    spec: ModelSpec,
    augment: bool,
    feature_mode: str,
    classifier_type: str = "svm",
    quick_run: bool = False,
    num_classes: Optional[int] = None,
    resume_existing: bool = True,
    data_dir: Optional[Path] = None,
    karsl_warnings_confirmed: bool = False,
) -> Dict[str, Any]:
    if data_dir is None:
        data_dir = DEFAULT_KARSL_DATA_DIR if spec.model_id == "karsl502" else DEFAULT_DATA_DIR
    ok, reason = spec.prereq_check(data_dir)
    if not ok:
        return {"model_id": spec.model_id, "status": "FAILED", "reason": reason}
    if spec.model_id == "karsl502" and not karsl_warnings_confirmed:
        return {
            "model_id": spec.model_id,
            "status": "FAILED",
            "reason": "Three KArSL fine-tuning warnings were not acknowledged; no training was started.",
        }
    if data_dir.resolve() != DEFAULT_DATA_DIR.resolve() and not spec.supports_data_dir:
        return {
            "model_id": spec.model_id,
            "status": "FAILED",
            "reason": (
                f"{spec.model_id} has a hard-coded dataset path and cannot honor --data-dir yet. "
                "No training was started."
            ),
        }

    effective_mode = feature_mode if spec.supports_mode2 else MODE_ABSOLUTE
    if spec.modality == "landmark" and not spec.supports_mode2 and feature_mode == MODE_RELATIVE_DIFF:
        print(f"[{spec.model_id}] Note: {spec.mode_note}. Using Mode 1.")

    target_classes = num_classes or _detect_dataset_class_count(data_dir)

    try:
        if spec.model_id == "karsl502":
            from training.per_model.karsl502.finetune import finetune_karsl502

            return finetune_karsl502(
                dataset_dir=data_dir,
                quick_run=quick_run,
                warnings_acknowledged=karsl_warnings_confirmed,
            )

        if spec.model_id == "bsl1k_i3d":
            from training.per_model.bsl1k_i3d.config import BSL1KI3DFTConfig
            from training.per_model.bsl1k_i3d.finetune import finetune_bsl1k_i3d

            cfg = BSL1KI3DFTConfig(
                augment=augment,
                num_classes=target_classes,
                dataset_dir=data_dir,
                embeddings_cache=_training_cache_path(data_dir, "bsl1k_embeddings_cache.pt"),
            )
            return finetune_bsl1k_i3d(config=cfg, quick_run=quick_run, resume=resume_existing)

        if spec.model_id == "wlasl_i3d":
            from training.scripts.finetune_wlasl_i3d import main as run_wlasl_i3d

            run_wlasl_i3d(augment=augment, quick_run=quick_run)
            return {"status": "COMPLETED", "checkpoint_path": str(spec.checkpoint_path)}

        if spec.model_id == "s3d_wlasl":
            from training.per_model.s3d_wlasl.config import S3DFTConfig
            from training.per_model.s3d_wlasl.finetune import finetune_s3d

            cfg = S3DFTConfig(augment=augment, num_classes=target_classes, dataset_dir=data_dir)
            return finetune_s3d(config=cfg, quick_run=quick_run)

        if spec.model_id == "arsl_transformer_sara":
            from training.per_model.arsl_transformer_sara.config import ArSLTransformerFTConfig
            from training.per_model.arsl_transformer_sara.finetune import finetune_arsl_transformer

            cfg = ArSLTransformerFTConfig(
                augment=augment,
                num_classes=target_classes,
                dataset_dir=data_dir,
                cache_path=_training_cache_path(data_dir, "raw_hands_cache_300.pt"),
            )
            return finetune_arsl_transformer(config=cfg, quick_run=quick_run)

        if spec.model_id == "arsl_ishara_lstm":
            from training.per_model.arsl_ishara_lstm.config import IsharaLSTMFTConfig
            from training.per_model.arsl_ishara_lstm.finetune import finetune_ishara_lstm

            cfg = IsharaLSTMFTConfig(
                augment=augment,
                num_classes=target_classes,
                dataset_dir=data_dir,
                cache_path=_training_cache_path(data_dir, "raw_hands_cache_300.pt"),
            )
            return finetune_ishara_lstm(config=cfg, quick_run=quick_run)

        if spec.model_id == "wlasl_tgcn":
            from training.scripts.train_wlasl_tgcn import train_wlasl_tgcn

            return train_wlasl_tgcn(
                feature_mode=effective_mode,
                augment=augment,
                quick_run=quick_run,
                resume=resume_existing,
                dataset_dir=data_dir,
            )

        if spec.model_id == "custom_esl_classifier":
            from training.per_model.custom_esl_classifier.config import ESLClassifierConfig
            from training.per_model.custom_esl_classifier.train import train_custom_esl_classifier

            cfg = ESLClassifierConfig(
                classifier_type=classifier_type,
                feature_mode=effective_mode,
                augment=augment,
                dataset_dir=data_dir,
                cache_path=_training_cache_path(data_dir, "raw_hands_cache_300.pt"),
            )
            return train_custom_esl_classifier(config=cfg)

        if spec.model_id == "custom_esl_lstm":
            from training.per_model.custom_esl_lstm.config import ESLLSTMConfig
            from training.per_model.custom_esl_lstm.train import train_custom_esl_lstm

            cfg = ESLLSTMConfig(
                feature_mode=effective_mode,
                augment=augment,
                num_classes=target_classes,
                dataset_dir=data_dir,
                cache_path=_training_cache_path(data_dir, "raw_hands_cache_300.pt"),
            )
            return train_custom_esl_lstm(config=cfg, resume=resume_existing, quick_run=quick_run)

        if spec.model_id == "openhands_stgcn":
            import yaml
            from experiments.openhands_stgcn.preprocessing import run_preprocessing
            from experiments.openhands_stgcn.finetune import train_one_config

            exp_dir = PROJECT_ROOT / "experiments" / "openhands_stgcn"
            with open(exp_dir / "config.yaml", "r", encoding="utf-8") as f:
                st_cfg = yaml.safe_load(f)
            if not (exp_dir / "data" / "landmark_sequences.pt").exists():
                run_preprocessing(PROJECT_ROOT)
            pre_path = spec.checkpoint_path if (resume_existing and spec.checkpoint_path.exists()) else None
            res = train_one_config(st_cfg, embedding_dim=256, pretrained_path=pre_path, use_velocity=True)
            return {"status": "COMPLETED", "best_val_acc": res.get("best_val_acc"), "checkpoint_path": str(spec.checkpoint_path)}

        if spec.model_id == "signvlm":
            from training.per_model.signvlm.config import SignVLMFTConfig
            from training.per_model.signvlm.finetune import finetune_signvlm

            cfg = SignVLMFTConfig(augment=augment, num_classes=target_classes, dataset_dir=data_dir)
            return finetune_signvlm(config=cfg, quick_run=quick_run, resume=resume_existing)

        if spec.model_id == "phonssm":
            from training.per_model.phonssm.config import PhonSSMTrainConfig
            from training.per_model.phonssm.train import train_phonssm

            cfg = PhonSSMTrainConfig(
                augment=augment,
                num_classes=target_classes,
                dataset_dir=data_dir,
                cache_path=_training_cache_path(data_dir, "phonssm_holistic_cache_30.pt"),
            )
            return train_phonssm(config=cfg, quick_run=quick_run, resume=resume_existing)

        return {"status": "FAILED", "reason": f"Unknown model_id '{spec.model_id}'"}
    except Exception as e:
        return {"status": "FAILED", "reason": str(e)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified ESL Model Training Launcher")
    parser.add_argument("--model", type=str, default=None, help="Train a single model by ID")
    parser.add_argument("--all", action="store_true", help="Train all eligible models")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Class-folder video dataset root (default: data/videos; KArSL-502 uses data/karsl502/training)",
    )
    parser.add_argument("--augment", type=str, choices=["yes", "no"], default=None)
    parser.add_argument("--mode", type=str, choices=["1", "2"], default=None)
    parser.add_argument("--classifier", type=str, choices=["svm", "rf", "mlp", "knn"], default="svm")
    parser.add_argument("--num_classes", type=int, default=None, help="Output layer size (defaults to dataset class count)")
    parser.add_argument("--from_scratch", action="store_true", help="Reset weights instead of resuming existing checkpoint")
    parser.add_argument("--force", action="store_true", help="Run even if checkpoint already exists")
    parser.add_argument("--quick", action="store_true", help="Run 2-3 epoch smoke test")
    parser.add_argument(
        "--confirm-karsl-warning",
        action="append",
        type=int,
        choices=(1, 2, 3),
        dest="karsl_warning_acknowledgements",
        help="Acknowledge one KArSL fine-tuning warning; pass all three values to run non-interactively",
    )
    return parser


def main(argv: Optional[List[str]] = None):
    parser = build_parser()
    args = parser.parse_args(argv)
    data_dir_explicit = args.data_dir is not None
    data_dir = (args.data_dir or DEFAULT_DATA_DIR).expanduser()
    if not data_dir.is_absolute():
        data_dir = Path.cwd() / data_dir
    data_dir = data_dir.resolve()

    print("=" * 72)
    print("  EGYPTIAN SIGN LANGUAGE (ESL) — UNIFIED TRAINING LAUNCHER")
    print("=" * 72)
    print(f"  Dataset root: {data_dir}")
    if not data_dir_explicit:
        print(f"  KArSL-502 training root: {DEFAULT_KARSL_DATA_DIR}")

    selected_specs: List[ModelSpec] = []
    classifier_type = args.classifier

    if args.all:
        selected_specs = list(MODEL_REGISTRY)
    elif args.model:
        matches = [m for m in MODEL_REGISTRY if m.model_id == args.model]
        if not matches:
            print(f"ERROR: Unknown model '{args.model}'. Available: {[m.model_id for m in MODEL_REGISTRY]}")
            sys.exit(1)
        selected_specs = matches
    else:
        print("\nChoose an action:")
        print("  1. Train one model")
        print("  2. Train all available models")
        action = input("Enter choice (1 or 2): ").strip()
        if action == "2":
            selected_specs = list(MODEL_REGISTRY)
        elif action == "1":
            print("\nAvailable models:")
            for idx, m in enumerate(MODEL_REGISTRY, 1):
                ok, status_msg = m.prereq_check(
                    _effective_data_dir(m, data_dir, data_dir_explicit)
                )
                state_tag = _describe_model_state(m)
                print(
                    f"  {idx}. {m.model_id:22s} | {m.modality.upper():8s} | "
                    f"{state_tag:25s} | {status_msg}"
                )
            pick = input("\nSelect model number or ID: ").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(MODEL_REGISTRY):
                selected_specs = [MODEL_REGISTRY[int(pick) - 1]]
            else:
                matches = [m for m in MODEL_REGISTRY if m.model_id == pick]
                if not matches:
                    print(f"Invalid selection: '{pick}'")
                    sys.exit(1)
                selected_specs = matches
        else:
            print("Invalid choice.")
            sys.exit(1)

    # Classifier sub-type prompt if custom_esl_classifier is selected interactively
    if (
        not args.model
        and not args.all
        and any(s.model_id == "custom_esl_classifier" for s in selected_specs)
    ):
        c_pick = input("Select classifier type for custom_esl_classifier (svm/rf/mlp/knn) [svm]: ").strip().lower()
        if c_pick in ("svm", "rf", "mlp", "knn"):
            classifier_type = c_pick

    # Augmentation prompt
    if args.augment is not None:
        augment = args.augment == "yes"
    else:
        augment = _prompt_yes_no("\nDo you want to enable data augmentation? (yes/no)")

    # Landmark mode prompt (only if at least one selected model supports Mode 1/2)
    needs_mode_prompt = any(s.modality == "landmark" and s.supports_mode2 for s in selected_specs)
    if args.mode is not None:
        feature_mode = MODE_ABSOLUTE if args.mode == "1" else MODE_RELATIVE_DIFF
    elif needs_mode_prompt:
        feature_mode = _prompt_landmark_mode()
    else:
        feature_mode = MODE_ABSOLUTE

    # Output layer size (num_classes)
    detected_classes = _detect_dataset_class_count(data_dir)
    num_classes = args.num_classes
    if num_classes is None and not args.model and not args.all:
        nc_raw = input(f"\nSpecify output layer size (num_classes) [{detected_classes}]: ").strip()
        num_classes = int(nc_raw) if nc_raw.isdigit() and int(nc_raw) > 1 else detected_classes
    elif num_classes is None:
        num_classes = detected_classes

    # Enforce explicit state check: NEVER silently auto-train already-trained or pre-implemented models
    specs_to_run: List[Tuple[ModelSpec, bool]] = []
    for spec in selected_specs:
        model_classes = 502 if spec.model_id == "karsl502" else num_classes
        state_tag = _describe_model_state(spec)
        if state_tag == "ALREADY_TRAINED":
            print(f"\n[{spec.model_id}] Status: ALREADY_TRAINED (checkpoint: {spec.checkpoint_path})")
            if args.force:
                specs_to_run.append((spec, not args.from_scratch))
            elif args.model or args.all:
                print(f"  Skipping '{spec.model_id}' (already trained; pass --force to retrain/fine-tune).")
            else:
                print("  Choose action:")
                print("    1. Skip (keep existing trained weights)")
                print("    2. Fine-tune / continue training from existing weights")
                print("    3. Train from scratch / reset to base weights")
                c = input("  Enter choice (1, 2, or 3) [1]: ").strip() or "1"
                if c == "2":
                    specs_to_run.append((spec, True))
                elif c == "3":
                    specs_to_run.append((spec, False))
                else:
                    print(f"  Skipped '{spec.model_id}'.")
        elif state_tag == "PREIMPLEMENTED_PRETRAINED":
            print(f"\n[{spec.model_id}] Status: PREIMPLEMENTED_PRETRAINED (ready to fine-tune on ESL, {model_classes} output classes)")
            if args.model or args.all or _prompt_yes_no("  Fine-tune this pre-implemented model on ESL? (yes/no)"):
                specs_to_run.append((spec, True))
        else:
            print(f"\n[{spec.model_id}] Status: NEW_FROM_SCRATCH (no weights yet, {num_classes} output classes)")
            specs_to_run.append((spec, False))

    if not specs_to_run:
        print("\nNo models selected for training. Exiting.")
        sys.exit(0)

    print("\n" + "-" * 72)
    results: List[Dict[str, Any]] = []
    for spec, resume_flag in specs_to_run:
        warnings_confirmed = False
        if spec.model_id == "karsl502":
            warnings_confirmed = _confirm_karsl_finetune(
                args.karsl_warning_acknowledgements
            )
            if not warnings_confirmed:
                results.append({
                    "model_id": spec.model_id,
                    "status": "CANCELLED",
                    "reason": "KArSL fine-tuning did not receive all three warning acknowledgements.",
                })
                continue
        display_classes = 502 if spec.model_id == "karsl502" else num_classes
        print(f"\n>>> Starting: {spec.model_id} ({spec.display_name}) | resume={resume_flag} | classes={display_classes}")
        res = _run_single_model(
            spec=spec,
            augment=augment,
            feature_mode=feature_mode,
            classifier_type=classifier_type,
            quick_run=args.quick,
            num_classes=display_classes,
            resume_existing=resume_flag,
            data_dir=_effective_data_dir(spec, data_dir, data_dir_explicit),
            karsl_warnings_confirmed=warnings_confirmed,
        )
        res["model_id"] = spec.model_id
        results.append(res)
        print(f"<<< Finished {spec.model_id}: {res.get('status')}")

    print("\n" + "=" * 72)
    print("  TRAINING SUMMARY")
    print("=" * 72)
    for r in results:
        mid = r["model_id"]
        st = r.get("status", "UNKNOWN")
        if st == "COMPLETED":
            acc = r.get("best_val_acc", r.get("val_acc"))
            acc_str = f"val_acc={acc*100:.2f}%" if isinstance(acc, (int, float)) else ""
            print(f"  [OK]   {mid:24s} {acc_str} -> {r.get('checkpoint_path', r.get('model_path', ''))}")
        elif st == "CANCELLED":
            print(f"  [CANCELLED] {mid:18s} {r.get('reason', 'Training was cancelled.')}")
        else:
            print(f"  [FAIL] {mid:24s} Reason: {r.get('reason', 'Unknown error')}")


if __name__ == "__main__":
    main()
