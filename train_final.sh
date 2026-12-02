#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -d checkpoints ] && [ -n "$(ls -A checkpoints)" ]; then
    echo "Existing checkpoints detected."
    echo "Use a fresh project directory for full retraining."
    exit 1
fi


export PYTHONHASHSEED=42
export HF_HUB_DISABLE_TELEMETRY=1

echo "===== DATA304 FINAL TRAINING ====="

# Original supervised dense encoder
python -u src/train_dual_encoder.py

test -s checkpoints/dual_encoder_best/model.safetensors

mkdir -p checkpoints/dual_encoder_v1
cp -a checkpoints/dual_encoder_best/. \
      checkpoints/dual_encoder_v1/

# Original retrieval and OOF candidates
python -u src/neural_fusion.py
python -u src/train_oof_encoders.py
python -u src/generate_training_candidates.py

# Original LightGBM model
python -u src/extract_reranker_features.py
python -u src/train_reranker.py

# Original cross-encoder
python -u src/prepare_cross_encoder.py
python -u src/train_cross_encoder.py

# Hard-negative preparation for E14
python -u src/E08_prepare.py

# Improved dense encoders
python -u src/E12_train_dual.py
python -u src/E14_train_dual.py

# Dense embedding caches
python -u src/E15_cache_embeddings.py

# Enhanced 58-feature LightGBM
python -u src/E22D_extract.py
python -u src/E22E_train.py

echo "===== FINAL MODEL TRAINING COMPLETED ====="
