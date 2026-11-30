#!/usr/bin/env python
"""Agreement between the two independent annotators of the held-out test requests, before adjudication.

    python scripts/evaluation/annotation_agreement.py [--set lamaa]
Reads eval/queries/test_annotations.jsonl (or lamaa_annotations.jsonl) (annotators A and B; ADJ = the adjudicator's rulings). Per field: share
of requests with the same value (age within 0.05 years, budget within 1%, product type and avoid set exact), Cohen's
kappa for product type and for each avoid code, and the soft interests F1 of B against A (toyrec.eval.metrics, as
used to score readers). A request went to adjudication when the annotators differed on any structured field or their
interests F1 was below 1. Writes results/test_set/annotation_agreement.json (results/lamaa/requests_annotation_agreement.json
for --set lamaa).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from toyrec.config import EVAL, RESULTS
from toyrec.eval import metrics
from toyrec.eval.stats import bootstrap_ci
from toyrec.extract.schema import AVOIDS

Q = EVAL / "queries"


def kappa(a: list, b: list) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test", choices=["test", "lamaa"], help="test: held-out test requests; "
                    "lamaa: Lamaa-style requests (Sinhala, Singlish, English)")
    name = ap.parse_args().set
    ann = [json.loads(line) for line in (Q / f"{name}_annotations.jsonl").open()]
    a = {r["id"]: r["form"] for r in ann if r["annotator"] == "A"}
    b = {r["id"]: r["form"] for r in ann if r["annotator"] == "B"}
    adj = [r for r in ann if r["annotator"] == "ADJ"]
    ids = sorted(set(a) & set(b))
    sc = {i: metrics.form_scores(b[i], a[i]) for i in ids}              # B scored against A, as a reader would be
    out = {"n": len(ids), "annotator_A": "claude-opus-5-5 (API)", "annotator_B": "claude-fable-5-2 (independent agent)"}
    for f in ("age", "budget", "product_type", "avoid", "exact_hard_fields"):
        m, lo, hi = bootstrap_ci([sc[i][f] for i in ids])
        out[f"agree_{f}"] = {"share": round(m, 4), "ci": [round(lo, 4), round(hi, 4)]}
    m, lo, hi = bootstrap_ci([sc[i]["interests_f1"] for i in ids])
    out["interests_f1"] = {"mean": round(m, 4), "ci": [round(lo, 4), round(hi, 4)]}
    out["kappa_product_type"] = round(kappa([a[i]["product_type"] for i in ids], [b[i]["product_type"] for i in ids]), 4)
    out["kappa_avoid"] = {c: round(kappa([c in a[i]["avoid"] for i in ids], [c in b[i]["avoid"] for i in ids]), 4)
                          for c in AVOIDS}
    out["kappa_age_stated"] = round(kappa([a[i]["child_age_years"] is None for i in ids],
                                          [b[i]["child_age_years"] is None for i in ids]), 4)
    diff = [i for i in ids if sc[i]["exact_hard_fields"] < 1 or sc[i]["interests_f1"] < 1]
    out["disagreements"] = {"any": len(diff), "structured_field": int(sum(sc[i]["exact_hard_fields"] < 1 for i in ids)),
                            "interests_only": int(sum(sc[i]["exact_hard_fields"] == 1 and sc[i]["interests_f1"] < 1 for i in ids))}
    out["mean_form_score5_B_vs_A"] = round(float(np.mean([sc[i]["score5"] for i in ids])), 4)
    out["adjudication"] = {"adjudicator": "claude-fable-5-2 (independent agent; saw the two forms unnamed, in random order)",
                           "n": len(adj), "took": dict(Counter(r.get("chose", "?") for r in adj).most_common())}
    folder = RESULTS / ("test_set" if name == "test" else "lamaa")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ("annotation_agreement.json" if name == "test" else "requests_annotation_agreement.json")).write_text(
        json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
