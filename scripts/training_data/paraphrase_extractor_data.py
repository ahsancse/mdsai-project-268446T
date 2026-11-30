#!/usr/bin/env python
"""Rewrite a share of the synthetic training requests into natural parent language with the cloud LLM.

The gold form is unchanged, so every paraphrase is fact-checked: the rule extractor must still read the same
age and budget from the new text, and every stated avoid-constraint must still be detectable. Paraphrases that
fail the check are discarded and the template text is kept.

    python scripts/training_data/paraphrase_extractor_data.py --data data/training/extractor_v2 --share 0.4
"""
from __future__ import annotations

import argparse
import json
import random

from pydantic import BaseModel

from toyrec import llm
from toyrec.config import ROOT, load
from toyrec.eval import leakage
from toyrec.extract import rules

SYSTEM = """You rewrite customer messages to a Sri Lankan online toy store so they sound like real parents typing
on WhatsApp or a web chat: varied length, casual, sometimes Sri Lankan English, sometimes polite, occasional
typos. Keep every fact exactly: the child's age (same number and unit), the budget (same amount, in rupees),
the interests, the kind of toy, and any 'no ...' constraints. Do not add new facts. Fix grammar mistakes in the
original. Return one rewrite per input id."""


class Rewrite(BaseModel):
    id: int
    text: str


class Rewrites(BaseModel):
    rewrites: list[Rewrite]


def consistent(text: str, gold: dict) -> bool:
    f = rules.extract(text)
    if gold["child_age_years"] is not None and (f.child_age_years is None or abs(f.child_age_years - gold["child_age_years"]) > 0.1):
        return False
    if gold["budget_max_lkr"] is not None and f.budget_max_lkr != gold["budget_max_lkr"]:
        return False
    if gold["budget_max_lkr"] is None and f.budget_max_lkr is not None:
        return False
    return set(gold["avoid"]) <= set(f.avoid) or not gold["avoid"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "training" / "extractor_v2"))
    ap.add_argument("--share", type=float, default=0.4)
    ap.add_argument("--batch", type=int, default=20)
    args = ap.parse_args()
    rng = random.Random(load("extractor")["seed"])
    model = load("llm")["comparison_model"]
    stats = {"asked": 0, "accepted": 0, "rejected": 0}
    for split in ["train", "valid"]:
        path = ROOT / args.data / f"{split}.jsonl" if not args.data.startswith("/") else __import__("pathlib").Path(args.data) / f"{split}.jsonl"
        rows = [json.loads(line) for line in open(path)]
        idx = sorted(rng.sample(range(len(rows)), int(len(rows) * args.share)))
        for i in range(0, len(idx), args.batch):
            chunk = idx[i:i + args.batch]
            listing = "\n".join(f"{j}: {rows[j]['messages'][1]['content']}" for j in chunk)
            try:
                out, _ = llm.parse(model, SYSTEM, listing, Rewrites, purpose="paraphrase_training", effort="low", max_tokens=6000)
            except llm.LLMFailure as e:
                print("batch failed:", e)
                continue
            got = {r.id: r.text.strip() for r in out.rewrites}
            for j in chunk:
                stats["asked"] += 1
                gold = json.loads(rows[j]["messages"][2]["content"])
                if j in got and consistent(got[j], gold) and not leakage.leaks(got[j], 4):
                    rows[j]["messages"][1]["content"] = got[j]
                    rows[j]["paraphrased"] = True
                    stats["accepted"] += 1
                else:
                    stats["rejected"] += 1
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(stats, f"spent so far ${llm.spent_usd():.2f}")


if __name__ == "__main__":
    main()
