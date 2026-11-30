#!/usr/bin/env python
"""Distil training data for the small extractor from the cloud LLM (one-off cost, logged).

1. For random catalogue products, the LLM writes a realistic parent message that the product would answer.
2. The LLM labels each message with the same instructions as the comparison extractor (extract/llm.py).
3. Messages too similar to any evaluation request are dropped (token Jaccard >= 0.6).
The result is merged with the template data (data/training/extractor_v3) into data/training/extractor_distil.

    python scripts/training_data/distill_extractor_data.py --n 2000
"""
from __future__ import annotations

import argparse
import json
import random
import re

from pydantic import BaseModel

from toyrec import llm
from toyrec.catalog import products, usd_to_lkr
from toyrec.config import EVAL, ROOT, load
from toyrec.eval import leakage
from toyrec.extract.llm import SYSTEM as LABEL_SYSTEM
from toyrec.extract.schema import PreferenceForm
from toyrec.extract.slm import SYSTEM_PROMPT

WRITE_SYSTEM = """You write realistic messages that parents send to a Sri Lankan online toy store (web chat or
WhatsApp). For each product given, write ONE message from a parent for whom this product would be a good answer.
Do not name the product or brand. Vary everything: length (5-45 words), tone, Sri Lankan English, typos; who the
child is; age in years or months, or sometimes no age; a budget in rupees only sometimes (Rs, LKR, 5k, /-); what
the child likes; occasionally constraints (no small parts, no batteries, not noisy, no screens, no mess); sometimes
two children, gift occasions, vague requests, or indirect wording ("she lines up all her stuffed animals and plays
teacher")."""   # an earlier version quoted an evaluation request here (code review); rows reusing it were removed


class Message(BaseModel):
    id: int
    text: str


class Messages(BaseModel):
    messages: list[Message]


class Labeled(BaseModel):
    id: int
    form: PreferenceForm


class Labels(BaseModel):
    labels: list[Labeled]


def _tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--merge", default=str(ROOT / "data" / "training" / "extractor_v3"))
    ap.add_argument("--out", default=str(ROOT / "data" / "training" / "extractor_distil"))
    args = ap.parse_args()
    seed = load("extractor")["seed"]
    rng = random.Random(seed)
    model = load("llm")["comparison_model"]
    p = products().sample(args.n, random_state=seed)
    evals = [_tokens(json.loads(line)["text"]) for line in open(EVAL / "queries" / "parent_requests.jsonl")]
    rows, dropped = [], 0
    for i in range(0, len(p), args.batch):
        chunk = p.iloc[i:i + args.batch]
        listing = "\n".join(
            f"{j}: {r.title} | {r.subcategory} / {r.leaf_category} | ages {r.age_min_years:g}-{r.age_hi:g} | "
            f"{f'Rs {usd_to_lkr(r.price):.0f}' if r.price == r.price else 'price unknown'}"
            for j, r in enumerate(chunk.itertuples()))
        try:
            msgs, _ = llm.parse(model, WRITE_SYSTEM, listing, Messages, purpose="distil_write", effort="low", max_tokens=8000)
            texts = [m.text.strip() for m in msgs.messages if m.text.strip()]
            numbered = "\n".join(f"{k}: {t}" for k, t in enumerate(texts))
            labels, _ = llm.parse(model, LABEL_SYSTEM + "\nYou will get several numbered messages; return a form for each id.",
                                  numbered, Labels, purpose="distil_label", effort="low", max_tokens=12000)
        except llm.LLMFailure as e:
            print("batch failed:", e)
            continue
        forms = {lab.id: lab.form for lab in labels.labels}
        for k, t in enumerate(texts):
            tok = _tokens(t)
            if k not in forms or any(len(tok & e) / len(tok | e) >= 0.6 for e in evals) or leakage.leaks(t, 4):
                dropped += 1
                continue
            rows.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": t},
                                      {"role": "assistant", "content": forms[k].model_dump_json()}], "distilled": True})
        print(f"{len(rows)} distilled, spent ${llm.spent_usd():.2f}", flush=True)

    from pathlib import Path
    merge, out = Path(args.merge), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng.shuffle(rows)
    n_val = len(rows) // 10
    for split, extra in [("valid", rows[:n_val]), ("train", rows[n_val:])]:
        base = [json.loads(line) for line in open(merge / f"{split}.jsonl")]
        allrows = base + extra
        rng.shuffle(allrows)
        with open(out / f"{split}.jsonl", "w") as f:
            for r in allrows:
                f.write(json.dumps(r) + "\n")
    print(f"done: {len(rows)} distilled examples (+{dropped} dropped), merged with {merge.name} -> {out}")
    for r in rows[:6]:
        print(" ", r["messages"][1]["content"], "->", r["messages"][2]["content"])


if __name__ == "__main__":
    main()
