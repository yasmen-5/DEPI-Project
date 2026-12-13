# BSL-1K / WLASL Inception-I3D Fine-Tuning Pipeline

## Overview
Fine-tunes Oxford's Inception-I3D model pretrained on British Sign Language 1K (1,064 classes) and WLASL (2,000 classes) on the 56 Egyptian Sign Language video classes.

## Pretrained Architecture
- **Origin**: Oxford VGG BSL-1K project (`wlasl_i3d_pbsl1k.pth.tar`, 109.5 MB).
- **Architecture**: Inception-I3D (Inflated 3D ConvNet) taking spatio-temporal video clips `[3, 32, 224, 224]`.
- **Key Advantage**: Native video understanding — directly processes human face, torso, and hand dynamics in continuous RGB space without fragile landmark extraction.

## Fine-Tuning Strategy
1. **Backbone Verification**: Loads Oxford's base checkpoint `models/bsl1k_i3d/weights/wlasl_i3d_pbsl1k.pth.tar`.
2. **Representation Extraction**: Feeds all 477 ESL video clips through the pretrained spatiotemporal backbone to extract 1024-dimensional feature embeddings.
3. **Head Training**: Trains a classification head with batch normalization and dropout on top of the 1024-d sign language representations.
4. **Model Assembly**: Reassembles the full Inception-I3D network with the fine-tuned logits layer and saves it as `models/bsl1k_i3d/weights/bsl1k_i3d_finetuned.pt`.

## Running Fine-Tuning
```bash
python -m fine_tuning.bsl1k_i3d.finetune
```
Weights are saved directly to `models/bsl1k_i3d/weights/bsl1k_i3d_finetuned.pt` and `classes.json`.
