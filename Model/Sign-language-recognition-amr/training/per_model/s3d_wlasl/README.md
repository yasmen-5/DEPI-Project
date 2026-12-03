# S3D Spatiotemporal ConvNet Fine-Tuning Pipeline

## Overview
Fine-tunes the PyTorch torchvision S3D model (pre-trained on Kinetics-400) on the 56 Egyptian Sign Language video classes.

## Pretrained Architecture
- **Origin**: PyTorch official torchvision `s3d(weights=S3D_Weights.DEFAULT)`.
- **Architecture**: Separable 3D Convolutional Network (`S3D`) decomposing 3D convolutions into $(1 \times 3 \times 3)$ spatial and $(3 \times 1 \times 1)$ temporal filters.
- **Input Spec**: Spatio-temporal RGB video clip `[B, 3, 32, 224, 224]`.
- **Pretrained Weights**: 400 human action categories.

## Fine-Tuning Strategy
1. **Pretrained Weights Verification**: Loads official PyTorch Kinetics-400 weights.
2. **Backbone Freezing**: Freezes all convolutional and temporal pooling layers so pretrained low-level motion filters are preserved.
3. **Head Replacement**: Replaces the final 400-class 3D convolution layer with a 56-class layer.
4. **Validation & Checkpointing**: Evaluates against held-out validation videos and saves fine-tuned weights directly to `models/s3d_wlasl/weights/s3d_wlasl_finetuned.pt` and `classes.json`.

## Running Fine-Tuning
```bash
python -m fine_tuning.s3d_wlasl.finetune
```
