#!/usr/bin/env python
"""Lamaa World study, step 4: annotator agreement, adjudication input and the final labelled splits.

    python scripts/lamaa/04_gold.py --agreement    # A vs B on the validation and test items -> results/lamaa/
    python scripts/lamaa/04_gold.py --build        # data/lamaa/{train,valid,test}.jsonl (local) + label statistics
Training labels are annotator A's (single annotation). Validation and test labels are double-annotated: where A and B
give the same intent the label stands; where they differ the adjudicator's ruling (data/lamaa/adjudications.jsonl) is
the gold label. A message that either annotator flags as still showing personal data is kept as a labelled row with
its text replaced by a placeholder, and is left out of every modelling experiment.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from toyrec.config import RESULTS, ROOT, load
from toyrec.eval.stats import bootstrap_ci_clustered
from toyrec.lamaa import PII_TOKEN

CFG = load("lamaa")
OUT = ROOT / CFG["out_dir"]
RES = RESULTS / "lamaa"


def read(name: str) -> dict[str, dict]:
    p = OUT / name
    return {r["id"]: r for r in map(json.loads, p.open())} if p.exists() else {}


def kappa(a: list, b: list) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement() -> None:
    a, b, items = read("annotations_A.jsonl"), read("annotations_B.jsonl"), read("annotation_items.jsonl")
    ids = [i for i in b if i in a]
    conv = [items[i]["conv"] for i in ids]
    out = {"n": len(ids), "annotator_A": "claude-opus-5-5 (API)", "annotator_B": "claude-fable-5-2 (independent agent)"}
    for f in ("intent", "language"):
        same = [float(a[i][f] == b[i][f]) for i in ids]
        m, lo, hi = bootstrap_ci_clustered(same, conv)
        out[f] = {"agreement": round(m, 4), "ci": [round(lo, 4), round(hi, 4)],
                  "kappa": round(kappa([a[i][f] for i in ids], [b[i][f] for i in ids]), 4)}
    for f in ("child_age_years", "budget_max_lkr"):
        out[f] = {"agreement": round(sum(a[i][f] == b[i][f] for i in ids) / len(ids), 4),
                  "stated_by_either": sum(a[i][f] is not None or b[i][f] is not None for i in ids)}
    out["product_mention_stated_agreement"] = round(sum((a[i]["product_mention"] is None) == (b[i]["product_mention"] is None)
                                                        for i in ids) / len(ids), 4)
    out["confusions"] = [{"A": x, "B": y, "n": n} for (x, y), n in
                         Counter((a[i]["intent"], b[i]["intent"]) for i in ids if a[i]["intent"] != b[i]["intent"]).most_common(12)]
    diff = [i for i in ids if a[i]["intent"] != b[i]["intent"]]
    out["intent_disagreements"] = len(diff)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "annotation_agreement.json").write_text(json.dumps(out, indent=1) + "\n")
    with (OUT / "adjudication_input.jsonl").open("w") as f:
        for n, i in enumerate(diff):
            x, y = (a[i]["intent"], b[i]["intent"]) if n % 2 == 0 else (b[i]["intent"], a[i]["intent"])   # unnamed order
            f.write(json.dumps({"id": i, "context": items[i]["context"], "text": items[i]["text"], "labels": [x, y]},
                               ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1))


def build() -> None:
    a, b, adj, items = (read("annotations_A.jsonl"), read("annotations_B.jsonl"), read("adjudications.jsonl"),
                        read("annotation_items.jsonl"))
    rows, missing = [], []
    for i, it in items.items():
        if i not in a:
            missing.append(i)
            continue
        lab = dict(a[i])
        source = "A"
        if it["split"] != "train":
            if i not in b:
                missing.append(i)
                continue
            if b[i]["intent"] == a[i]["intent"]:
                source = "A=B"
            elif i in adj:
                lab["intent"], source = adj[i]["intent"], "adjudicated"
            else:
                missing.append(i)
                continue
        personal = bool(a[i]["has_personal_data"] or (i in b and b[i]["has_personal_data"]))
        rows.append({"id": i, "conv": it["conv"], "turn": it["turn"], "split": it["split"], "script": it["script"],
                     "context": it["context"], "text": PII_TOKEN if personal else it["text"], "masked": personal,
                     "intent": lab["intent"], "secondary_intent": lab["secondary_intent"], "language": lab["language"],
                     "child_age_years": lab["child_age_years"], "budget_max_lkr": lab["budget_max_lkr"],
                     "product_mention": None if personal else lab["product_mention"],
                     "english_gloss": "" if personal else lab["english_gloss"], "label_source": source})
    if missing:
        raise SystemExit(f"{len(missing)} items lack a label or an adjudication, e.g. {missing[:3]}")
    stats = {}
    for s in ("train", "valid", "test"):
        part = [r for r in rows if r["split"] == s]
        with (OUT / f"{s}.jsonl").open("w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        usable = [r for r in part if not r["masked"]]
        stats[s] = {"messages": len(part), "masked_personal": len(part) - len(usable), "usable": len(usable),
                    "conversations": len({r["conv"] for r in part}),
                    "intent": dict(Counter(r["intent"] for r in usable).most_common()),
                    "language": dict(Counter(r["language"] for r in usable).most_common()),
                    "label_source": dict(Counter(r["label_source"] for r in part).most_common()),
                    "with_child_age": sum(r["child_age_years"] is not None for r in usable),
                    "with_budget": sum(r["budget_max_lkr"] is not None for r in usable),
                    "with_product_mention": sum(r["product_mention"] is not None for r in usable)}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "label_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--agreement", action="store_true")
    g.add_argument("--build", action="store_true")
    args = ap.parse_args()
    agreement() if args.agreement else build()


if __name__ == "__main__":
    main()
