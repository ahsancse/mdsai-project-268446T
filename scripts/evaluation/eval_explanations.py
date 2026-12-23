#!/usr/bin/env python
"""Evaluate explanations from a round: unsupported-claim rate of (a) the raw model text, (b) the text shown after
the claim check / template fallback, and (c) an ablation where the same writer sees only the product title.

    python scripts/evaluation/eval_explanations.py --round round_5 [--systems A,B] [--ablation A] [--tag x]   # one shard
    python scripts/evaluation/eval_explanations.py --round round_5 --merge                                    # combine shards
Each shard writes results/<round>/explanations_eval[_tag].csv; --merge concatenates all shards and writes
explanations_eval.csv and explanations_summary.csv. The no-evidence ablation runs only for systems in --ablation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from toyrec.config import RESULTS, requests_path, use_split
from toyrec.eval import grounding
from toyrec.eval.stats import bootstrap_ci_clustered
from toyrec.explain import template
from toyrec.explain.writer import write_free

# Every source label a writer can store (round 6, step 1): an unknown label raises instead of being scored as template.
WRITER_OF = {"slm": "slm", "template_fallback(slm)": "slm", "llm": "llm", "template_fallback(llm)": "llm",
             "template": "template"}


def writer_of(source: str) -> str:
    if source not in WRITER_OF:
        raise ValueError(f"unknown explanation source {source!r}")
    return WRITER_OF[source]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--systems", default="", help="only these systems (default: all in explanations.jsonl)")
    ap.add_argument("--ablation", default="", help="systems that also get the no-evidence ablation")
    ap.add_argument("--tag", default="", help="shard name for parallel runs")
    ap.add_argument("--merge", action="store_true", help="combine shard files and write the summary")
    ap.add_argument("--split", default=None, choices=["dev", "test", "lamaa", "lamaa2"])
    args = ap.parse_args()
    use_split(args.split)
    out = RESULTS / args.round
    if args.merge:
        shards = sorted(out.glob("explanations_eval_*.csv"))
        df = pd.concat([pd.read_csv(f) for f in shards], ignore_index=True)
        df.to_csv(out / "explanations_eval.csv", index=False)
        print(f"merged {len(shards)} shards, {len(df)} rows; rescoring from one judgment-cache snapshot")
        import importlib.util
        spec = importlib.util.spec_from_file_location("rescore_grounding", Path(__file__).with_name("rescore_grounding.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.rescore(args.round)                      # shards judged in parallel may disagree on duplicates (final review K8)
        return
    only = set(filter(None, args.systems.split(",")))
    ablate = set(filter(None, args.ablation.split(",")))
    reqs = {json.loads(line)["id"]: json.loads(line)["text"] for line in open(requests_path())}
    rows = []
    for rec in (json.loads(line) for line in open(out / "explanations.jsonl")):
        expl = rec["explanations"]
        if isinstance(expl, str):
            expl = json.loads(expl)
        if not expl:                                  # no explanations for this row (code review C5)
            continue
        if only and rec["system"] not in only:
            continue
        for rank, (asin, e) in enumerate(expl.items(), 1):
            base = {"system": rec["system"], "qid": rec["qid"], "asin": asin, "rank": rank, "facts": e.get("facts"),
                    "evidence": e.get("evidence", [])}
            if base["facts"] is None:                       # template-only systems store no facts; rebuild them
                from toyrec.explain import evidence
                base["facts"] = evidence.facts(asin)
            src = e.get("source", "template")
            writer = writer_of(src)
            rows.append({**base, "variant": "shown", "writer": writer, "source": src, "text": e["text"],
                         "fallback": "fallback" in src, "problems": "; ".join(e.get("problems", []))})
            if writer != "template" and e.get("model_text"):
                rows.append({**base, "variant": "raw_model", "writer": writer, "source": src, "text": e["model_text"],
                             "fallback": False, "problems": ""})
                if rec["system"] in ablate:
                    if e.get("writer_opts"):                   # round-6 local writer: its full settings were stored
                        opts = e["writer_opts"]
                    else:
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
    df = df.drop(columns=["facts", "evidence"])
    df.to_csv(out / (f"explanations_eval_{args.tag}.csv" if args.tag else "explanations_eval.csv"), index=False)
    if not args.tag:
        summarise(df, out)


def summarise(df: pd.DataFrame, out) -> None:
    df = df.copy()
    df["judged"] = df["judged"].astype(bool)
    summ = []
    for (system, variant), g in df.groupby(["system", "variant"], sort=False):
        judged = g[g["judged"]]
        rated = judged[judged["n_claims"] > 0]
        s = {"system": system, "variant": variant, "n": len(g), "n_unjudged": int((~g["judged"]).sum()),
             "n_zero_claims": int((judged["n_claims"] == 0).sum()),
             "fallback_rate": round(float(g["fallback"].astype(bool).mean()), 6),
             "mean_claims": round(float(judged["n_claims"].mean()), 2),
             "claim_weighted_unsupported": round(float(judged["n_unsupported"].sum() / max(judged["n_claims"].sum(), 1)), 6)}
        for m, frame in [("unsupported_rate", rated), ("any_unsupported", judged)]:
            mean, lo, hi = bootstrap_ci_clustered(frame[m], frame["qid"])      # resample queries, not explanations (C7)
            s[m], s[m + "_lo"], s[m + "_hi"] = round(mean, 6), round(lo, 6), round(hi, 6)   # 6 dp: avoids double rounding in reports
        summ.append(s)
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "explanations_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
