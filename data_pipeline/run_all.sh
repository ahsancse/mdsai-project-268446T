#!/usr/bin/env bash
# End-to-end data preparation. Total download ~1.2 GB stored + 7.3 GB streamed (never written to disk).
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d .venv ]; then python3.11 -m venv .venv || python3 -m venv .venv; fi
. .venv/bin/activate && pip install -q -r requirements.txt
mkdir -p logs
python scripts/01_download.py                 2>&1 | tee logs/01_download.log
python scripts/02_build_products.py           2>&1 | tee logs/02_build_products.log
python scripts/03_stream_reviews.py --source hf 2>&1 | tee logs/03_stream_reviews.log   # ~15 min at 10 MB/s, resumable
python scripts/04_build_research_subset.py    2>&1 | tee logs/04_build_research_subset.log
python scripts/05_eda_report.py               2>&1 | tee logs/05_eda_report.log
python scripts/06_map_lamaa_categories.py       2>&1 | tee logs/06_map_lamaa_categories.log
echo "done -> data/processed/  reports/data_card.md"
