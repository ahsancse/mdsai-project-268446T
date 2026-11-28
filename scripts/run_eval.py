#!/usr/bin/env python
"""Run systems on the parent requests, judge the pooled top-10, and write results/<round>/.

    python scripts/run_eval.py --round round_1 --systems B0_bm25 [--ref B0_bm25] [--no-judge]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from toyrec.catalog import products
from toyrec.config import EVAL, RESULTS
from toyrec.eval import judge, metrics
from toyrec.eval.stats import bootstrap_ci, paired_test
from toyrec.extract.schema import PreferenceForm
from toyrec.pipeline import recommend
from toyrec.retrieval import filters
from toyrec.systems import SYSTEMS

K = 10


def load_requests() -> list[dict]:
    return [json.loads(line) for line in open(EVAL / "queries" / "parent_requests.jsonl")]


def violation_rate(ranked: list[str], gold: dict, p_idx: pd.DataFrame) -> float:
    if not ranked:
        return 0.0
    rows = p_idx.loc[ranked]
    ok = filters.mask(rows, PreferenceForm(**gold), use_avoid=True)
    return float(1 - ok.mean())


def run_system(name: str, reqs: list[dict]) -> tuple[dict, list[dict]]:
    sysdef = SYSTEMS[name]
    ranked, rows = {}, []
    for r in reqs:
        res = recommend(r["text"], sysdef, k=K)
        ranked[r["id"]] = res.ranked
        row = {"system": name, "qid": r["id"], "difficulty": r["difficulty"], "n_results": len(res.ranked),
               "pred_form": res.form.model_dump(), **{k: round(v, 4) for k, v in res.timings.items()},
               "llm_tokens_in": res.extract_info.get("tokens_in", 0), "llm_tokens_out": res.extract_info.get("tokens_out", 0),
               "llm_usd": res.extract_info.get("usd", 0.0), "slm_tokens_in": res.extract_info.get("slm_tokens_in", 0),
               "slm_tokens_out": res.extract_info.get("slm_tokens_out", 0),
               "extract_fallback": bool(res.extract_info.get("fallback", False)), "relaxed": res.relaxed}
        if sysdef.extractor != "none":
            row.update({f"form_{k}": v for k, v in metrics.form_scores(row["pred_form"], r["gold"]).items()})
        if res.explanations:
            ex = res.explanations.values()
            row.update({"expl_n": len(res.explanations),
                        "expl_fallbacks": sum("fallback" in e.get("source", "") for e in ex),
                        "expl_tokens_in": sum(e.get("tokens_in", 0) for e in ex),
                        "expl_tokens_out": sum(e.get("tokens_out", 0) for e in ex),
                        "expl_usd": sum(e.get("usd", 0.0) for e in ex),
                        "expl_slm_tokens_in": sum(e.get("slm_tokens_in", 0) for e in ex),
                        "expl_slm_tokens_out": sum(e.get("slm_tokens_out", 0) for e in ex)})
            row["explanations"] = res.explanations
        rows.append(row)
    return ranked, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--systems", required=True)
    ap.add_argument("--ref", default=None, help="reference system for paired tests")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--rerun", default="", help="systems to run fresh even if --reuse-from has them")
    ap.add_argument("--reuse-from", default=None,
                    help="earlier round whose runs are reused (not re-run) for systems it contains; they are re-scored on the current pool")
    args = ap.parse_args()
    names = args.systems.split(",")
    out = RESULTS / args.round
    out.mkdir(parents=True, exist_ok=True)
    reqs = load_requests()
    p_idx = products().set_index("parent_asin", drop=False)

    runs, rows = {}, []
    prev_runs, prev_rows = {}, pd.DataFrame()
    if args.reuse_from:
        prev_runs = json.load(open(RESULTS / args.reuse_from / "runs.json"))
        prev_rows = pd.read_csv(RESULTS / args.reuse_from / "per_query.csv")
    metric_names = {"ndcg@10", "recall@10", "p@10", "p@10_grade2", "violation@10", "unjudged@10"}
    for n in names:
        if n in prev_runs and n not in args.rerun.split(","):
            runs[n] = prev_runs[n]
            keep = prev_rows[prev_rows.system == n].drop(columns=[c for c in metric_names if c in prev_rows])
            rows += [{**r, "pred_form": eval(r["pred_form"])} for r in keep.to_dict("records")]
            print(f"{n}: reused from {args.reuse_from}")
            continue
        t0 = time.time()
        runs[n], r = run_system(n, reqs)
        rows += r
        print(f"{n}: ran {len(reqs)} requests in {time.time() - t0:.1f}s")
    json.dump(runs, open(out / "runs.json", "w"), indent=1)

    if not args.no_judge:
        print(f"judged {judge.judge_pool(reqs, runs, depth=K)} new (query, product) pairs")
    qrels = judge.load_judgments()
    gold = {r["id"]: r["gold"] for r in reqs}
    for row in rows:
        rk, q = runs[row["system"]][row["qid"]], qrels.get(row["qid"], {})
        row.update({"ndcg@10": metrics.ndcg_at_k(rk, q, K), "recall@10": metrics.recall_at_k(rk, q, K),
                    "p@10": metrics.precision_at_k(rk, q, K), "p@10_grade2": metrics.precision_at_k(rk, q, K, 2),
                    "violation@10": violation_rate(rk, gold[row["qid"]], p_idx),
                    "unjudged@10": float(np.mean([a not in q for a in rk])) if rk else 0.0})
    df = pd.DataFrame(rows)
    df.drop(columns=[c for c in ["explanations"] if c in df]).to_csv(out / "per_query.csv", index=False)
    if "explanations" in df:
        df[["system", "qid", "explanations"]].to_json(out / "explanations.jsonl", orient="records", lines=True)

    metric_cols = ["ndcg@10", "recall@10", "p@10", "p@10_grade2", "violation@10", "form_field_accuracy",
                   "form_exact_hard_fields", "form_age", "form_budget", "form_product_type", "form_avoid",
                   "form_interests_f1", "extract_s", "explain_s", "total_s", "llm_tokens_in", "llm_tokens_out", "llm_usd",
                   "slm_tokens_in", "slm_tokens_out", "expl_fallbacks", "expl_tokens_in", "expl_tokens_out", "expl_usd",
                   "expl_slm_tokens_in", "expl_slm_tokens_out"]
    summ = []
    for n, g in df.groupby("system", sort=False):
        s = {"system": n, "n": len(g), "empty_results": int((g["n_results"] == 0).sum()),
             "extract_fallbacks": int(g["extract_fallback"].sum())}
        for m in metric_cols:
            if m in g and g[m].notna().any():
                mean, lo, hi = bootstrap_ci(g[m].fillna(0))
                s[m], s[m + "_lo"], s[m + "_hi"] = round(mean, 4), round(lo, 4), round(hi, 4)
        s["latency_p50_s"] = round(float(g["total_s"].quantile(0.5)), 3)
        s["latency_p95_s"] = round(float(g["total_s"].quantile(0.95)), 3)
        summ.append(s)
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "summary.csv", index=False)
    show = [c for c in ["system", "ndcg@10", "ndcg@10_lo", "ndcg@10_hi", "recall@10", "p@10", "violation@10",
                        "form_field_accuracy", "latency_p50_s", "empty_results"] if c in summary]
    print(summary[show].to_string(index=False))

    if args.ref and args.ref in names:
        tests = []
        a = df[df.system == args.ref].sort_values("qid")
        for n in names:
            if n == args.ref:
                continue
            b = df[df.system == n].sort_values("qid")
            for m in ["ndcg@10", "recall@10", "violation@10"]:
                tests.append({"ref": args.ref, "system": n, "metric": m, **paired_test(a[m], b[m])})
        pd.DataFrame(tests).round(4).to_csv(out / "paired_tests.csv", index=False)
        print(pd.DataFrame(tests).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
