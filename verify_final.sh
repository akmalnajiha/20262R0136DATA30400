#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "===== VERIFYING FINAL SUBMISSION ====="

sha256sum -c configs/final_submission.sha256

cmp submissions/best/2024320321_final.csv \
    submissions/optimized/E24_A/2024320321_final.csv

echo "FINAL SUBMISSION CHECKSUM MATCHED"

wc -l submissions/best/2024320321_final.csv
