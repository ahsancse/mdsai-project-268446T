#!/usr/bin/env python
"""Step 01 - Download the small, pre-filtered inputs (NOT the 7 GB review dump).
   * official 5-core benchmark interactions (224 MB CSV)  -> data/amazon/raw/
   * product metadata as 5 Parquet shards (~970 MB)       -> data/amazon/raw/meta/
Resumable (curl -C -); verifies sizes against the Hugging Face API."""
import json, subprocess, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; RAW = ROOT / "data/amazon/raw"; (RAW / "meta").mkdir(parents=True, exist_ok=True)
REPO = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
API = "https://huggingface.co/api/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/main/"

def expected_sizes(folder):
    with urllib.request.urlopen(API + folder) as r:
        return {x["path"].split("/")[-1]: x["size"] for x in json.load(r) if x["type"] == "file"}

def fetch(rel, dest, size):
    for attempt in range(5):
        if dest.exists() and dest.stat().st_size == size:
            print(f"ok   {dest.name} ({size/1e6:.0f} MB)"); return
        subprocess.run(["curl", "-sL", "--retry", "5", "-C", "-", "-o", str(dest), f"{REPO}/resolve/main/{rel}"])
    raise SystemExit(f"failed to download {rel}")

fc = expected_sizes("benchmark/5core/rating_only")["Toys_and_Games.csv"]
fetch("benchmark/5core/rating_only/Toys_and_Games.csv", RAW / "5core_rating_only_Toys_and_Games.csv", fc)
for name, size in expected_sizes("raw_meta_Toys_and_Games").items():
    fetch(f"raw_meta_Toys_and_Games/{name}", RAW / "meta" / name, size)
print("downloads complete")
