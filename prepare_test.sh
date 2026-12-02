#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export PYTHONHASHSEED=42
export HF_HUB_DISABLE_TELEMETRY=1

echo "===== ORIGINAL TEST PREPARATION ====="

python -u src/generate_test_candidates.py
python -u src/extract_test_features.py
python -u src/rerank_test.py
python -u src/generate_submission.py

echo "===== TEST PREPARATION COMPLETED ====="
