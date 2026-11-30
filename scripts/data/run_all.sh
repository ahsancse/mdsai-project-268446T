#!/usr/bin/env bash
# End-to-end data preparation. Total download ~1.2 GB stored + 7.3 GB streamed (never written to disk).
# Run from anywhere; uses the repo-level .venv (create with: uv venv --python 3.11 && uv pip install -r requirements.txt).
set -euo pipefail
cd "$(dirname "$0")/../.."
. .venv/bin/activate
mkdir -p logs
python scripts/data/01_download.py                   2>&1 | tee logs/01_download.log
python scripts/data/02_build_products.py             2>&1 | tee logs/02_build_products.log
python scripts/data/03_stream_reviews.py --source hf 2>&1 | tee logs/03_stream_reviews.log   # ~15 min at 10 MB/s, resumable
python scripts/data/04_build_research_subset.py      2>&1 | tee logs/04_build_research_subset.log
python scripts/data/05_eda_report.py                 2>&1 | tee logs/05_eda_report.log
python scripts/data/06_map_lamaa_categories.py       2>&1 | tee logs/06_map_lamaa_categories.log
echo "done -> data/amazon/processed/  docs/data/data_card.md"
