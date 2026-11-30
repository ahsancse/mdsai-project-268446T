#!/usr/bin/env python
"""Relabel the distilled training messages with the current label guide (extract/llm.py SYSTEM, prompt v2).

Template rows keep their constructed labels; only rows marked "distilled" are relabelled. Prints how many labels
changed per field (label drift between guide versions, measured on TRAINING data only).

    python scripts/training_data/relabel_distilled.py --src data/training/extractor_distil_clean --out data/training/extractor_distil_v2
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from pydantic import BaseModel

from toyrec import llm
from toyrec.config import ROOT, load
from toyrec.eval import leakage
from toyrec.extract.llm import PROMPT_VERSION, SYSTEM
from toyrec.extract.schema import PreferenceForm


class Labeled(BaseModel):
    id: int
    form: PreferenceForm


class Labels(BaseModel):
    labels: list[Labeled]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "training" / "extractor_distil_clean"))
    ap.add_argument("--out", default=str(ROOT / "data" / "training" / "extractor_distil_v2"))
    ap.add_argument("--batch", type=int, default=20)
    args = ap.parse_args()
    model = load("llm")["comparison_model"]
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    drift, n_relabelled, n_failed = collections.Counter(), 0, 0
    for split in ("train", "valid"):
        rows = [json.loads(line) for line in open(src / f"{split}.jsonl")]
        idx = [i for i, r in enumerate(rows) if r.get("distilled")]
        for b in range(0, len(idx), args.batch):
            chunk = idx[b:b + args.batch]
            listing = "\n".join(f"{k}: {rows[i]['messages'][1]['content']}" for k, i in enumerate(chunk))
            try:
                got, _ = llm.parse(model, SYSTEM + "\nYou will get several numbered messages; return a form for each id.",
                                   listing, Labels, purpose=f"relabel_distilled_{PROMPT_VERSION}", effort="low", max_tokens=12000)
            except llm.LLMFailure as e:
                print("batch failed:", e)
                n_failed += len(chunk)
                continue
            forms = {lab.id: lab.form for lab in got.labels}
            for k, i in enumerate(chunk):
                if k not in forms:
                    n_failed += 1
                    continue
                old = json.loads(rows[i]["messages"][2]["content"])
                new = forms[k].model_dump()
                for f in ("child_age_years", "budget_max_lkr", "product_type", "avoid", "interests"):
                    if old.get(f) != new.get(f):
                        drift[f] += 1
                if old.get("product_type") and not new.get("product_type"):
                    drift["product_type: set -> null"] += 1
                rows[i]["messages"][2]["content"] = forms[k].model_dump_json()
                rows[i]["label_guide"] = PROMPT_VERSION
                n_relabelled += 1
        keep = [r for r in rows if not leakage.leaks(r["messages"][1]["content"], 4)]
        with open(out / f"{split}.jsonl", "w") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        print(f"{split}: {len(keep)} rows written", flush=True)
    print(f"relabelled {n_relabelled} distilled rows ({n_failed} failed, kept old labels); changed labels per field: {dict(drift)}")
    print(f"spent so far ${llm.spent_usd():.2f}")


if __name__ == "__main__":
    main()
