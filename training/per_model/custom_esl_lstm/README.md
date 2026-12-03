# Custom Egyptian Sign Language Bidirectional LSTM with Attention

## Overview
This is a custom deep learning sequence architecture developed specifically for Egyptian Sign Language recognition. Unlike external models that require fine-tuning, this model is designed to be trained **from scratch** on continuous hand landmark trajectories.

## Architecture
- **Input Dimension**: 126 features per frame (2 hands × 21 landmarks × (x, y, z)).
- **Spatial Linear Projection**: Dimension reduction with LayerNorm and Dropout (126 → 128).
- **Bidirectional LSTM Backbone**: 2-layer stacked BiLSTM capturing forward and backward temporal dynamics (hidden_dim=128 per direction, total 256).
- **Temporal Self-Attention**: Learnable attention mechanism computing importance weights $\alpha_t$ across all valid frames, effectively pooling temporal information while ignoring zero-padded frames.
- **Classification Head**: Multi-layer perceptron mapping pooled contextual vectors to 56 Egyptian Sign Language classes.

## Training Pipeline
- **Loss Function**: Multi-class Cross-Entropy Loss with gradient norm clipping ($1.0$).
- **Optimizer**: AdamW with weight decay ($10^{-4}$) and ReduceLROnPlateau learning rate scheduler.
- **Dataset**: `fine_tone/dataset_extracted/` containing 477 videos across 56 Arabic sign classes, cached as temporal tensors in `fine_tone/landmarks_cache_300.pt`.
- **Validation**: 80/20 train/validation split with checkpointing of the best validation accuracy.
- **Resume Support**: Automatically resumes from `training/custom_esl_lstm/checkpoints/esl_custom_lstm_best.pt` if interrupted.

## Running Training
```bash
python -m training.custom_esl_lstm.train
```

## Live Inference Temporal Contract
- Training extracts up to 300 uniformly sampled frames per source video, then keeps the first 100 cached frames for this model. Source FPS is not normalized; hand coordinates are wrist-origin and palm-scale normalized.
- Live inference uses the most recent 2.4-second window at the default 15 FPS (36 frames) and no longer expands it to 75 frames. The BiLSTM accepts variable sequence lengths and caps input at the checkpoint's `max_seq_len` (normally 100), so tensor shapes remain checkpoint-compatible.
- The training and live temporal distributions differ in sequence duration, frame rate, and cache sampling. Exact parity requires retraining on live-equivalent 36-frame windows.
- The raw-landmark cache now uses persistent MediaPipe VIDEO tracking and rebuilds older caches; existing checkpoints should be re-evaluated or retrained before making accuracy comparisons.
