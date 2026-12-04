# ArSL Transformer Fine-Tuning Pipeline

## Overview
Fine-tunes the Arabic Sign Language Transformer from HuggingFace (`saraaedan/arsl-alphabet-transformer-loso`) on the 56 Egyptian Sign Language video classes.

## Pretrained Architecture
- **Origin**: KArSL-502 dataset (39 Arabic alphabet gestures).
- **Backbone**: 3-layer Transformer Encoder (d_model=128, nhead=4, dim_feedforward=256).
- **Transfer Strategy**:
  1. Load official weights from HuggingFace.
  2. Retain pretrained `input_proj` and `encoder` parameters.
  3. Expand sequence length from 28 to 300 to capture full video trajectories without truncation.
  4. Swap classification head to a temporal flattening head ($300 \times 128 \to 256 \to 56$).
  5. Freeze encoder layers, train head, and optionally unfreeze top encoder layers with a reduced learning rate.

## Running Fine-Tuning
```bash
python -m fine_tuning.arsl_transformer_sara.finetune
```
Weights are saved directly to `models/arsl_transformer_sara/weights/arsl_transformer_finetuned.pt` and `classes.json`, making them instantly active for inference.

## Live Inference Temporal Contract
- Training uses up to 300 uniformly sampled frames from each complete source video, without normalizing clips to a fixed FPS. Short clips are zero-padded and masked.
- Live inference uses a 2.4-second window at the default 15 FPS (36 source frames), then nearest-index resamples to the checkpoint's fixed 300-frame input. This preserves the checkpoint tensor shape but repeats frames; training does not repeat frames this way.
- The temporal-flatten classifier has a fixed 300-frame architecture. Changing that length requires retraining and a new checkpoint.
- The landmark cache now uses persistent MediaPipe VIDEO tracking and rebuilds older caches. Existing checkpoints should be re-evaluated or retrained against the rebuilt preprocessing before treating their accuracy as comparable.
