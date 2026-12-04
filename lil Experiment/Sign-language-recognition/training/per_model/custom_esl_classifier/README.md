# Custom Egyptian Sign Language Feature Classifier

## Overview
A custom machine learning classifier trained **from scratch** on statistical and dynamical hand landmark features extracted across Egyptian Sign Language video sequences.

## Feature Extraction Pipeline
To achieve temporal understanding without 3D convolutions or recurrent nets:
1. **Landmark Normalization**: MediaPipe 2-hand landmarks (126 features).
2. **Temporal Statistics**: Mean and standard deviation across all valid video frames.
3. **Kinematics**: First-order velocity vectors $\Delta P(t) = P(t) - P(t-1)$ and acceleration.
4. **Spatial Magnitudes**: Euclidean norms of hand coordinate triples.
5. **StandardScaler**: Feature normalization to zero mean and unit variance.

## Supported Classifiers
- **Random Forest (`rf`)**: Ensemble of 150 decision trees with feature subsampling.
- **Support Vector Machine (`svm`)**: RBF kernel with calibrated probability estimates.
- **Multi-Layer Perceptron (`mlp`)**: 2-layer neural network with Adam optimizer.

## Running Training
```bash
python -m training.custom_esl_classifier.train
```
Artifacts are saved to `training/custom_esl_classifier/checkpoints/custom_esl_classifier.joblib`.

## Live Inference Temporal Contract
- Training builds statistics from up to 300 uniformly sampled frames per source video. Source FPS is not normalized, and hand coordinates are wrist-origin and palm-scale normalized.
- Live inference uses a 2.4-second window at the default 15 FPS (36 source frames). The classifier receives that sequence directly; its pooled feature vector has a fixed dimension, so no 75-frame expansion is required for checkpoint compatibility.
- Training and live distributions can still differ in clip duration, frame rate, and velocity statistics. Re-evaluate the existing checkpoint and retrain with live-equivalent windows for exact parity.
- The raw-landmark cache now uses persistent MediaPipe VIDEO tracking and rebuilds older caches; existing checkpoints should be re-evaluated or retrained before making accuracy comparisons.
