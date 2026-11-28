#!/usr/bin/env python
"""Evaluate explanations from a round: unsupported-claim rate of (a) the raw model text, (b) the text shown after
the claim check / template fallback, and (c) an ablation where the same writer sees only the product title.

    python scripts/eval_explanations.py --round round_5 [--no-ablation]
Writes results/<round>/explanations_eval.csv and explanations_summary.csv.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from toyrec.config import EVAL, RESULTS
from toyrec.eval import grounding
from toyrec.eval.stats import bootstrap_ci_clustered
from toyrec.explain import template
from toyrec.explain.writer import write_free


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--no-ablation", action="store_true")
    args = ap.parse_args()
    out = RESULTS / args.round
    reqs = {json.loads(line)["id"]: json.loads(line)["text"] for line in open(EVAL / "queries" / "parent_requests.jsonl")}
    rows = []
    for rec in (json.loads(line) for line in open(out / "explanations.jsonl")):
        expl = rec["explanations"]
        if isinstance(expl, str):
            expl = json.loads(expl)
        if not expl:                                  # no explanations for this row (code review C5)
            continue
        for rank, (asin, e) in enumerate(expl.items(), 1):
            base = {"system": rec["system"], "qid": rec["qid"], "asin": asin, "rank": rank, "facts": e.get("facts"),
                    "evidence": e.get("evidence", [])}
            if base["facts"] is None:                       # template-only systems store no facts; rebuild them
                from toyrec.explain import evidence
                base["facts"] = evidence.facts(asin)
            src = e.get("source", "template")
            writer = "slm" if src.endswith("slm)") or src == "slm" else "llm" if src.endswith("llm)") or src == "llm" else "template"
            rows.append({**base, "variant": "shown", "writer": writer, "source": src, "text": e["text"],
                         "fallback": "fallback" in src, "problems": "; ".join(e.get("problems", []))})
            if writer != "template" and e.get("model_text"):
                rows.append({**base, "variant": "raw_model", "writer": writer, "source": src, "text": e["model_text"],
                             "fallback": False, "problems": ""})
                if not args.no_ablation:
                    opts = {k: e[k] for k in ("writer_model", "prompt") if k in e}
                    opts = {"slm_model": opts["writer_model"], "prompt": opts.get("prompt", "v1")} if "writer_model" in opts else None
                    free, _ = write_free(reqs[rec["qid"]], base["facts"], writer, opts)
                    if free:
                        rows.append({**base, "variant": "no_evidence", "writer": writer, "source": f"{writer}_free",
                                     "text": free, "fallback": False, "problems": ""})
            elif writer == "template":
                rows[-1]["text"] = e["text"] or template.render(base["facts"], base["evidence"])
    print(f"judging {len(rows)} explanation texts")
    claims = grounding.judge([{"text": r["text"], "facts": r["facts"], "evidence": r["evidence"]} for r in rows])
    for r, c in zip(rows, claims, strict=True):
        r.update(grounding.rates(c))
        r["claims"] = json.dumps(c)
    df = pd.DataFrame(rows)
    df.drop(columns=["facts", "evidence"]).to_csv(out / "explanations_eval.csv", index=False)

    summ = []
    for (system, variant), g in df.groupby(["system", "variant"], sort=False):
        judged = g[g["judged"]]
        rated = judged[judged["n_claims"] > 0]
        s = {"system": system, "variant": variant, "n": len(g), "n_unjudged": int((~g["judged"]).sum()),
             "n_zero_claims": int((judged["n_claims"] == 0).sum()),
             "fallback_rate": round(float(g["fallback"].mean()), 4), "mean_claims": round(float(judged["n_claims"].mean()), 2),
             "claim_weighted_unsupported": round(float(judged["n_unsupported"].sum() / max(judged["n_claims"].sum(), 1)), 4)}
        for m, frame in [("unsupported_rate", rated), ("any_unsupported", judged)]:
            mean, lo, hi = bootstrap_ci_clustered(frame[m], frame["qid"])      # resample queries, not explanations (C7)
            s[m], s[m + "_lo"], s[m + "_hi"] = round(mean, 4), round(lo, 4), round(hi, 4)
        summ.append(s)
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "explanations_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
