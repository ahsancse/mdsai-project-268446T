#!/usr/bin/env python
"""Risk-coverage analysis of the explanation gates (selective generation): what does the local verifier buy?

    python scripts/evaluation/risk_coverage.py [--round round_5] [--cpu]
For every model-written explanation of a round that passes the rule check and the constraint-claim rule (gate G1), the
confidence is the lowest sentence-level entailment probability the local NLI verifier gives against the evidence.
Sweeping the acceptance threshold from 0 to 1 gives, per writer: coverage (share of all explanations shown as the
model's own text; the rest fall back to the evidence template, which makes no unsupported claim) and risk (share of
unsupported claims within the model's own shown text, from the judgments already stored in gates_eval.csv - no new
judge call). Also reported: the pooled rate a reader of the summary table sees (unsupported claims over all shown
claims, template claims included), the two operating points used in the project (G1 = threshold 0, G2 = the
configured threshold) and the area under the risk-coverage curve. Writes results/analysis/risk_coverage.csv,
risk_coverage_points.csv and risk_coverage_summary.csv.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from toyrec.config import RESULTS, load

NAMES = {"M_slm_w05_v2": "Qwen2.5-0.5B writer", "M_slm_w15_v2": "Qwen2.5-1.5B writer", "L_llm_final": "Claude Sonnet 5.5 writer"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="round_5")
    ap.add_argument("--cpu", action="store_true", help="run the verifier on the CPU (e.g. while the GPU is training)")
    args = ap.parse_args()
    from toyrec.explain.writer import nli_sentences
    if args.cpu:                                   # after the libraries are loaded, before the verifier is created
        import sentence_transformers  # noqa: F401
        import torch
        torch.backends.mps.is_available = lambda: False
    d = RESULTS / args.round
    gates = pd.read_csv(d / "gates_eval.csv")
    g1 = gates[(gates["gate"] == "G1")].set_index(["system", "qid", "asin"])
    tpl = gates[(gates["gate"] == "G0") & gates["fallback"].astype(bool)]             # judged template texts
    tpl_claims = float(tpl["n_claims"].mean()) if len(tpl) else 0.0                   # claims of an average template
    rows = []
    for rec in (json.loads(line) for line in open(d / "explanations.jsonl")):
        if rec["system"] not in NAMES:
            continue
        for asin, e in rec["explanations"].items():
            key = (rec["system"], rec["qid"], asin)
            g = g1.loc[key]
            own = not bool(g["fallback"])                                             # passed rules + constraint rule
            conf = min((p for _, p in nli_sentences(e.get("model_text") or "", e["facts"], e.get("evidence", []))),
                       default=0.0) if own else -1.0
            rows.append({"system": rec["system"], "qid": rec["qid"], "asin": asin, "passes_g1": own, "confidence": conf,
                         "n_claims": int(g["n_claims"]) if own else 0, "n_unsupported": int(g["n_unsupported"]) if own else 0,
                         "any_unsupported": float(g["any_unsupported"]) if own else 0.0})
    df = pd.DataFrame(rows)
    out = RESULTS / "analysis"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "risk_coverage_points.csv", index=False)
    thr_cfg = load("explain")["claim_check"]["nli"]["min_entail"]
    curve, summ = [], []
    for system, g in df.groupby("system", sort=False):
        n = len(g)
        for tau in sorted({0.0, thr_cfg, *np.round(np.linspace(0, 1, 101), 2)}):
            s = g[g["passes_g1"] & (g["confidence"] >= tau)]
            claims, uns = int(s["n_claims"].sum()), int(s["n_unsupported"].sum())
            pooled = uns / (claims + (n - len(s)) * tpl_claims) if claims + (n - len(s)) * tpl_claims else 0.0
            curve.append({"system": system, "writer": NAMES[system], "threshold": tau, "coverage": len(s) / n,
                          "n_shown": len(s), "claims": claims, "unsupported": uns,
                          "risk_own_text": uns / claims if claims else np.nan,
                          "any_unsupported_own_text": float(s["any_unsupported"].mean()) if len(s) else np.nan,
                          "pooled_unsupported": pooled})
        c = pd.DataFrame([x for x in curve if x["system"] == system]).dropna(subset=["risk_own_text"]).sort_values("coverage")
        aurc = float(np.trapezoid(c["risk_own_text"], c["coverage"]) / (c["coverage"].max() - c["coverage"].min())) \
            if c["coverage"].max() > c["coverage"].min() else np.nan
        at = {t: next(x for x in curve if x["system"] == system and x["threshold"] == t) for t in (0.0, thr_cfg)}
        summ.append({"system": system, "writer": NAMES[system], "n": n,
                     "coverage_g1": at[0.0]["coverage"], "risk_g1": at[0.0]["risk_own_text"], "pooled_g1": at[0.0]["pooled_unsupported"],
                     "threshold_g2": thr_cfg, "coverage_g2": at[thr_cfg]["coverage"], "risk_g2": at[thr_cfg]["risk_own_text"],
                     "pooled_g2": at[thr_cfg]["pooled_unsupported"], "mean_risk_over_coverage": aurc,
                     "spearman_confidence_vs_unsupported": float(g[g["passes_g1"]][["confidence", "any_unsupported"]]
                                                                 .corr(method="spearman").iloc[0, 1])})
    pd.DataFrame(curve).round(5).to_csv(out / "risk_coverage.csv", index=False)
    pd.DataFrame(summ).round(4).to_csv(out / "risk_coverage_summary.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
