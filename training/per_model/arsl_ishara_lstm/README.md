# Ishara Dhad Arabic Sign LSTM Fine-Tuning Pipeline

## Overview
Fine-tunes the 2-layer Arabic Sign Language LSTM model from HuggingFace (`alanoood494/ishara-dhad-arabic-sign-language`) on the 56 Egyptian Sign Language video classes.

## Pretrained Architecture
- **Origin**: HuggingFace (`alanoood494/ishara-dhad-arabic-sign-language`).
- **Backbone**: 2-layer LSTM with input dimension 126 (2 hands × 21 landmarks × 3 coords), hidden size 128.
- **Original Domain**: 20 everyday Arabic word-level signs.

## Fine-Tuning Strategy
1. **Pretrained Weights Verification**: Downloads and verifies official checkpoint `best_model.pth`.
2. **Selective Layer Freezing**: Freezes the 2-layer LSTM backbone so learned temporal representations of Arabic hand motions are preserved.
3. **Head Replacement**: Replaces the final 20-class linear layer with a new classification head targeting the 56 ESL vocabulary classes.
4. **Gradual Unfreezing**: Supports unfreezing the second LSTM layer after initial epochs for fine-grained adaptation.
5. **Checkpointing**: Saves the fine-tuned model directly to `models/arsl_ishara_lstm/weights/arsl_ishara_finetuned.pt` and `classes.json`.

## Running Fine-Tuning
```bash
python -m fine_tuning.arsl_ishara_lstm.finetune
```
