#!/usr/bin/env python
"""Lamaa World study, step 3: annotation items and annotator A (Claude Opus 5.5) for every customer content message.

    python scripts/lamaa/03_annotate.py --items       # data/lamaa/annotation_items.jsonl (message + context)
    python scripts/lamaa/03_annotate.py --annotate    # data/lamaa/annotations_A.jsonl (resumable)
An item is one customer text message that is not the ad's default opener and not masked order details, with the
configs/lamaa.yaml context_turns messages before it. Only anonymised text is sent (toyrec.lamaa). The annotator follows
eval/lamaa/ANNOTATION_GUIDELINES.md; the cloud system later compared on this task (Claude Sonnet 5.5) takes no part.
The validation and test items are also labelled by an independent second annotator on a different model
(annotations_B.jsonl); agreement and the adjudicated gold labels come from 04_gold.py.
"""
from __future__ import annotations

import argparse
import json
from typing import Literal

from pydantic import BaseModel

from toyrec import llm
from toyrec.config import EVAL, ROOT, load

CFG = load("lamaa")
OUT = ROOT / CFG["out_dir"]
ITEMS, ANN_A = OUT / "annotation_items.jsonl", OUT / "annotations_A.jsonl"
Intent = Literal[tuple(CFG["intents"])]            # type: ignore[valid-type]
Language = Literal[tuple(CFG["languages"])]        # type: ignore[valid-type]


class Label(BaseModel):
    id: str
    intent: Intent
    secondary_intent: Intent | None
    language: Language
    child_age_years: float | None
    budget_max_lkr: float | None
    product_mention: str | None
    has_personal_data: bool
    english_gloss: str


class Labels(BaseModel):
    items: list[Label]


SYSTEM = """You are a careful annotator of customer messages sent to a Sri Lankan toy store on WhatsApp. The messages \
are in Sinhala, Singlish (Sinhala in Latin letters), English and sometimes Tamil. Label the MESSAGE of every item, \
using its CONTEXT only to understand it. Follow the guidelines exactly and return one label per item id.

{guidelines}"""


def build_items() -> list[dict]:
    rows = [json.loads(line) for line in (OUT / "messages.jsonl").open()]
    split = json.loads((OUT / "splits.json").read_text())
    by_conv: dict[str, list[dict]] = {}
    for r in rows:
        by_conv.setdefault(r["conv"], []).append(r)
    items = []
    for conv, msgs in by_conv.items():
        for m in msgs:
            if m["who"] != "customer" or m["kind"] != "text" or m["ad_default"] or m["pii"]:
                continue
            ctx = [{"who": c["who"], "text": c["text"][:200]} for c in msgs[max(0, m["turn"] - CFG["context_turns"]):m["turn"]]]
            items.append({"id": f"{conv}:{m['turn']}", "conv": conv, "turn": m["turn"], "split": split[conv],
                          "script": m["script"], "context": ctx, "text": m["text"]})
    return items


def show(item: dict) -> str:
    ctx = "\n".join(f"    {c['who']}: {c['text']}" for c in item["context"]) or "    (start of the conversation)"
    return f"[{item['id']}]\n  CONTEXT:\n{ctx}\n  MESSAGE: {item['text']}"


def annotate(shard: int = 0, shards: int = 1) -> None:
    """Shards (--shard i/n) label disjoint parts in parallel; each appends whole lines to the same file."""
    items = [json.loads(line) for line in ITEMS.open()]
    done = {json.loads(line)["id"] for line in ANN_A.open()} if ANN_A.exists() else set()
    todo = [i for k, i in enumerate(items) if k % shards == shard and i["id"] not in done]
    system = SYSTEM.format(guidelines=(EVAL / "lamaa" / "ANNOTATION_GUIDELINES.md").read_text())
    n = CFG["annotation"]["batch"]
    for k in range(0, len(todo), n):
        batch = todo[k:k + n]
        try:
            out, _ = llm.parse(CFG["annotation"]["model"], system, "Items:\n\n" + "\n\n".join(show(i) for i in batch),
                               Labels, purpose="lamaa_annotator", effort="low", max_tokens=6000)
        except llm.LLMFailure as e:
            print(f"batch {k // n}: {e} - skipped (re-run to retry)")
            continue
        want = {i["id"] for i in batch}
        with ANN_A.open("a") as f:
            for lab in out.items:
                if lab.id in want:
                    f.write(json.dumps({"annotator": "A", **lab.model_dump()}, ensure_ascii=False) + "\n")
        print(f"shard {shard}: annotated {min(k + n, len(todo))}/{len(todo)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--items", action="store_true")
    g.add_argument("--annotate", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: label every n-th item starting at i (parallel runs)")
    args = ap.parse_args()
    if args.items:
        items = build_items()
        with ITEMS.open("w") as f:
            for i in items:
                f.write(json.dumps(i, ensure_ascii=False) + "\n")
        print(f"{len(items)} items ->", ITEMS.relative_to(ROOT), {s: sum(i['split'] == s for i in items) for s in ("train", "valid", "test")})
    else:
        i, n = map(int, args.shard.split("/"))
        annotate(i, n)


if __name__ == "__main__":
    main()
