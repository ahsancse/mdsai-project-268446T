#!/usr/bin/env python
"""Lamaa World study, step 2: chronological train / validation / test split by conversation.

    python scripts/lamaa/02_split.py
Conversations are ordered by their first message; the earliest configs/lamaa.yaml split.train share is the training
set, the next split.valid share the validation set and the latest split.test share the test set, so the test set is
later in time than everything used for training and no conversation is shared between splits. Writes
data/lamaa/splits.json (conversation id -> split; local) and counts to results/lamaa/split_stats.json.
"""
from __future__ import annotations

import json
from collections import Counter

from toyrec.config import RESULTS, ROOT, load


def main():
    cfg = load("lamaa")
    out = ROOT / cfg["out_dir"]
    rows = [json.loads(line) for line in (out / "messages.jsonl").open()]
    order = list(dict.fromkeys(r["conv"] for r in rows))            # messages.jsonl is in chronological order
    n = len(order)
    n_train, n_valid = round(cfg["split"]["train"] * n), round(cfg["split"]["valid"] * n)
    split = {c: "train" if i < n_train else "valid" if i < n_train + n_valid else "test" for i, c in enumerate(order)}
    (out / "splits.json").write_text(json.dumps(split))
    first = {}
    for r in rows:
        first.setdefault(r["conv"], r["ts"])
    content = [r for r in rows if r["who"] == "customer" and r["kind"] == "text" and not r["ad_default"] and not r["pii"]]
    stats = {}
    for s in ("train", "valid", "test"):
        convs = [c for c in order if split[c] == s]
        msgs = [r for r in content if split[r["conv"]] == s]
        stats[s] = {"conversations": len(convs), "content_messages": len(msgs), "from": first[convs[0]][:10],
                    "to": first[convs[-1]][:10], "script": dict(Counter(r["script"] for r in msgs).most_common())}
    train_texts = {r["text"].lower() for r in content if split[r["conv"]] == "train"}
    test = [r for r in content if split[r["conv"]] == "test"]
    stats["test_messages_not_seen_in_train"] = sum(r["text"].lower() not in train_texts for r in test)
    (RESULTS / "lamaa").mkdir(parents=True, exist_ok=True)
    (RESULTS / "lamaa" / "split_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
