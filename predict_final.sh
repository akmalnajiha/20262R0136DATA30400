#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export PYTHONHASHSEED=42
export HF_HUB_DISABLE_TELEMETRY=1

echo "===== DATA304 FINAL INFERENCE ====="

python -u src/E25_test_features.py
python -u src/E25_rank_test.py
python -u src/E25_score_test.py

python -u src/E25B_embeddings.py
python -u src/E25B_candidates.py
python -u src/E25B_extract.py
python -u src/E25B_rank_test.py
python -u src/E25B_score_test.py
python -u src/E25B_submit.py

echo "===== FINAL INFERENCE COMPLETED ====="
