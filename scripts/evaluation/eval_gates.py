#!/usr/bin/env python
"""Round 5b: evaluate explanation gates offline on the stored round-5 outputs (writers are deterministic, so the
model texts are re-gated without regenerating them; only texts not judged before are sent to the judge).

Gates (applied to each model-written explanation):
  G0  rule check as run in round 5 (numbers, citations, product age, price slot)
  G1  G0 + constraint/safety claims must appear in the evidence
  G2  G1 + local NLI verifier: every sentence entailed by the evidence, else template
  G3  G1 + local NLI verifier: keep only entailed sentences (template if none)

    python scripts/evaluation/eval_gates.py --round round_5
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from toyrec.config import RESULTS
from toyrec.eval import grounding
from toyrec.eval.stats import bootstrap_ci_clustered
from toyrec.explain import template
from toyrec.explain.writer import check, constraint_problems, nli_sentences
from toyrec.extract.schema import PreferenceForm

WRITERS = {"M_slm_w05_v1", "M_slm_w05_v2", "M_slm_w15_v2", "L_llm_final"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="round_5")
    ap.add_argument("--min-entail", type=float, default=0.5)
    args = ap.parse_args()
    out = RESULTS / args.round
    import ast
    reqs = {json.loads(line)["id"]: json.loads(line)["text"] for line in open(RESULTS.parent / "eval/queries/parent_requests.jsonl")}
    pq = pd.read_csv(out / "per_query.csv")
    forms = {(r.system, r.qid): PreferenceForm(**ast.literal_eval(r.pred_form)) for r in pq.itertuples()}
    rows = []
    for rec in (json.loads(line) for line in open(out / "explanations.jsonl")):
        if rec["system"] not in WRITERS:
            continue
        for rank, (asin, e) in enumerate(rec["explanations"].items(), 1):
            f, qs, raw = e["facts"], e.get("evidence", []), e.get("model_text") or ""
            tpl = template.render(f, qs)
            g0 = e["text"]
            rule_ok = not e.get("problems")
            g1 = raw if rule_ok and raw and not constraint_problems(raw, f, qs) else tpl
            scored = nli_sentences(raw, f, qs) if g1 is not tpl else []
            weak = [s for s, p in scored if p < args.min_entail]
            kept = [s for s, p in scored if p >= args.min_entail]
            g2 = g1 if g1 is tpl or not weak else tpl
            g3 = tpl if g1 is tpl or not kept else " ".join(kept)
            if g3 is not tpl and g3 != raw and check(g3, f, qs, reqs[rec["qid"]], forms[(rec["system"], rec["qid"])]):
                g3 = tpl                                      # the kept text must pass the rule check again (K7)
            for gate, text in (("G0", g0), ("G1", g1), ("G2", g2), ("G3", g3)):
                rows.append({"system": rec["system"], "qid": rec["qid"], "asin": asin, "rank": rank, "gate": gate,
                             "text": text, "fallback": text == tpl, "words": len(text.split()), "facts": f, "evidence": qs,
                             "n_sentences_dropped": len(weak) if gate == "G3" and g3 is not tpl else 0})
    print(f"judging {len(rows)} gated texts (cached where already judged)")
    claims = grounding.judge([{"text": r["text"], "facts": r["facts"], "evidence": r["evidence"]} for r in rows])
    for r, c in zip(rows, claims, strict=True):
        r.update(grounding.rates(c))
    df = pd.DataFrame(rows).drop(columns=["facts", "evidence"])
    df.to_csv(out / "gates_eval.csv", index=False)
    summarise(df, out)


def summarise(df: pd.DataFrame, out) -> pd.DataFrame:
    summ = []
    for (system, gate), g in df.groupby(["system", "gate"], sort=False):
        j = g[g["judged"].astype(bool)]
        s = {"system": system, "gate": gate, "n": len(g), "fallback_rate": round(float(g["fallback"].astype(bool).mean()), 6),
             "model_text_shown": round(float(1 - g["fallback"].astype(bool).mean()), 6), "mean_words": round(float(g["words"].mean()), 1),
             "claim_weighted_unsupported": round(float(j["n_unsupported"].sum() / max(j["n_claims"].sum(), 1)), 6)}
        mean, lo, hi = bootstrap_ci_clustered(j["any_unsupported"], j["qid"])
        s["any_unsupported"], s["any_unsupported_lo"], s["any_unsupported_hi"] = round(mean, 6), round(lo, 6), round(hi, 6)
        summ.append(s)
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "gates_summary.csv", index=False)
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    main()
