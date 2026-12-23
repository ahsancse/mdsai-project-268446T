#!/usr/bin/env python
"""Run systems on the parent requests, judge the pooled top-10, and write results/<round>/.

    python scripts/evaluation/run_eval.py --round round_4 --systems A,B --ref A [--reuse-from round_3e --rerun B] [--no-judge]
    python scripts/evaluation/run_eval.py --round round_6 --systems ... --reuse-from round_6/parts/a,round_6/parts/b,round_final

--reuse-from takes several rounds (the first one that has a reusable run of a system wins), so local-model systems can
run one server at a time into sub-rounds and be merged (round 6). --strict-local (default) stops the run when a system
records an infrastructure error (local server down, timeout); --no-extract-cache times fresh model calls.

Reuse (--reuse-from) is only allowed when the earlier run covered exactly the current requests with the same texts
(per-row text hashes); reused rows are re-scored against the CURRENT gold forms and judged pool, and their
explanations are carried over (code review C4/C9/C5/C12).
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import time

import numpy as np
import pandas as pd

from toyrec.catalog import products
from toyrec.config import RESULTS, requests_path, use_split
from toyrec.eval import judge, metrics
from toyrec.eval.stats import bootstrap_ci, paired_test
from toyrec.extract.schema import PreferenceForm
from toyrec.pipeline import recommend, warm_up
from toyrec.retrieval import filters
from toyrec.systems import SYSTEMS

K = 10
RANK_METRICS = ["ndcg@10", "recall@10", "rcap@10", "p@10", "p@10_grade2", "violation@10", "viol_age@10",
                "viol_budget@10", "viol_avoid@10", "unpriced@10", "unjudged@10"]


def load_requests() -> list[dict]:
    return [json.loads(line) for line in open(requests_path())]


def sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def violations(ranked: list[str], gold: dict, p_idx: pd.DataFrame) -> dict:
    """Share of the top-k breaking each gold constraint (age, budget, avoid; 'any' = at least one). A keyword proxy
    over catalogue text for avoid - see filters.violations."""
    if not ranked:
        return {"violation@10": 0.0, "viol_age@10": 0.0, "viol_budget@10": 0.0, "viol_avoid@10": 0.0}
    v = filters.violations(p_idx.loc[ranked], PreferenceForm(**gold))
    return {"violation@10": v["any"], "viol_age@10": v["age"], "viol_budget@10": v["budget"], "viol_avoid@10": v["avoid"]}


def run_system(name: str, reqs: list[dict], use_cache: bool = True, strict: bool = True) -> tuple[dict, list[dict]]:
    sysdef = SYSTEMS[name]
    warm_up(sysdef)                                   # load models/indexes before timing (code review C11)
    ranked, rows = {}, []
    for r in reqs:
        res = recommend(r["text"], sysdef, k=K, gold=r["gold"], use_cache=use_cache)
        ranked[r["id"]] = res.ranked
        info = res.extract_info
        row = {"system": name, "qid": r["id"], "text_sha": sha(r["text"]), "n_results": len(res.ranked),
               "pred_form": res.form.model_dump(), **{k: round(v, 4) for k, v in res.timings.items()},
               "llm_tokens_in": info.get("tokens_in", 0), "llm_tokens_out": info.get("tokens_out", 0),
               "llm_usd": info.get("usd", 0.0), "slm_tokens_in": info.get("slm_tokens_in", 0),
               "slm_tokens_out": info.get("slm_tokens_out", 0), "extract_fallback": bool(info.get("fallback", False)),
               "extract_cached": bool(info.get("cached", False)), "guarded": ";".join(info.get("guarded", [])),
               "relaxed": res.relaxed, "has_extractor": sysdef.extractor != "none",
               "extract_error": info.get("error", ""), "thinking_leak": bool(info.get("thinking_leak", False))}
        if res.explanations:
            ex = res.explanations.values()
            row.update({"expl_n": len(res.explanations),
                        "expl_fallbacks": sum("fallback" in e.get("source", "") for e in ex),
                        "expl_tokens_in": sum(e.get("tokens_in", 0) for e in ex),
                        "expl_tokens_out": sum(e.get("tokens_out", 0) for e in ex),
                        "expl_usd": sum(e.get("usd", 0.0) for e in ex),
                        "expl_slm_tokens_in": sum(e.get("slm_tokens_in", 0) for e in ex),
                        "expl_slm_tokens_out": sum(e.get("slm_tokens_out", 0) for e in ex),
                        "expl_errors": sum(bool(e.get("error")) for e in ex)})
            row["explanations"] = res.explanations
        rows.append(row)
        if strict and (row["extract_error"] or row.get("expl_errors")):
            # an infrastructure failure (e.g. a local server crashed) is not model behaviour: stop instead of silently
            # scoring rules/template fallbacks as this system's results (round 6)
            raise SystemExit(f"{name}: infrastructure error on {r['id']}: "
                             f"{row['extract_error'] or 'explanation error'} - fix it and re-run (or --no-strict-local)")
    return ranked, rows


def write_run_meta(out, names: list[str]) -> None:
    """Record what produced this round: git commit, models, prompt and writer settings, evaluation-set status."""
    import subprocess

    from toyrec.config import load
    from toyrec.extract.llm import PROMPT_VERSION
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "configs", "scripts"], capture_output=True, text=True).stdout.strip())
    reqs = load_requests()
    meta = {"git_commit": sha, "uncommitted_code_changes": dirty, "systems": names,
            "extractor": {k: load("extractor")[k] for k in ("mlx_model", "adapter", "train_data")},
            "llm": {"comparison_model": load("llm")["comparison_model"], "judge_model": load("llm")["judge_model"],
                    "label_guide_prompt": PROMPT_VERSION},
            "explain": {"final_small_writer": load("explain").get("final_small_writer"), "claim_check": load("explain")["claim_check"]},
            "eval_requests": {"n": len(reqs), "status": sorted({r["status"] for r in reqs})},
            "systems_detail": {n: dataclasses.asdict(SYSTEMS[n]) for n in names if n in SYSTEMS},
            "host": host_info(), "runtime_versions": runtime_versions()}
    from toyrec import local_llm
    if local_llm.SERVED:                               # identities of the local servers actually used (round 6)
        meta["served"] = local_llm.SERVED
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))


def host_info() -> dict:
    import platform
    import subprocess

    def run(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"platform": platform.platform(), "chip": run("sysctl", "-n", "machdep.cpu.brand_string"),
            "memory_bytes": run("sysctl", "-n", "hw.memsize"), "macos": run("sw_vers", "-productVersion"),
            "power": (run("pmset", "-g", "batt").splitlines() or [""])[0]}


def runtime_versions() -> dict:
    import shutil
    import subprocess
    from importlib import metadata
    out = {}
    for pkg in ("mlx", "mlx-lm", "torch", "transformers", "sentence-transformers", "httpx2"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    if shutil.which("llama-server"):
        try:
            v = subprocess.run(["llama-server", "--version"], capture_output=True, text=True, timeout=10)
            out["llama-server"] = next((ln.strip() for ln in (v.stdout + v.stderr).splitlines()
                                        if ln.strip().startswith("version:")), "")
        except (OSError, subprocess.SubprocessError):
            pass
    return out


def reusable(name: str, prev_runs: dict, prev_rows: pd.DataFrame, reqs: list[dict]) -> bool:
    if name not in prev_runs or "text_sha" not in prev_rows:
        return False
    cur = {r["id"]: sha(r["text"]) for r in reqs}
    old = prev_rows[prev_rows.system == name].set_index("qid")["text_sha"].to_dict()
    return set(prev_runs[name]) == set(cur) and old == cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--systems", required=True)
    ap.add_argument("--ref", default=None, help="reference system for paired tests")
    ap.add_argument("--pairs", default="", help="extra paired tests as A:B,C:D (difference = B - A)")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--split", default=None, choices=["dev", "test", "lamaa", "lamaa2"], help="request set: dev (default, the 90 development requests) or test (held-out)")
    ap.add_argument("--rerun", default="", help="systems to run fresh even if --reuse-from has them")
    ap.add_argument("--reuse-from", default=None, help="earlier round(s), comma-separated, whose runs may be reused")
    ap.add_argument("--no-extract-cache", action="store_true", help="call the readers fresh (latency repeats)")
    ap.add_argument("--strict-local", action=argparse.BooleanOptionalAction, default=True,
                    help="stop on infrastructure errors instead of scoring fallbacks (default on)")
    args = ap.parse_args()
    use_split(args.split)
    names = args.systems.split(",")
    out = RESULTS / args.round
    out.mkdir(parents=True, exist_ok=True)
    reqs = load_requests()
    req_by_id = {r["id"]: r for r in reqs}
    write_run_meta(out, names)
    p_idx = products().set_index("parent_asin", drop=False)

    sources = []                                       # (round, runs, rows, explanations), first match wins
    for rd in filter(None, (args.reuse_from or "").split(",")):
        d = RESULTS / rd
        prev_expl = {}
        if (d / "explanations.jsonl").exists():
            for line in open(d / "explanations.jsonl"):
                e = json.loads(line)
                if e.get("explanations"):
                    prev_expl[(e["system"], e["qid"])] = e["explanations"]
        sources.append((rd, json.load(open(d / "runs.json")), pd.read_csv(d / "per_query.csv"), prev_expl))

    runs, rows = {}, []
    for n in names:
        src = next((s for s in sources if reusable(n, s[1], s[2], reqs)), None) if n not in args.rerun.split(",") else None
        if src is not None:
            rd, prev_runs, prev_rows, prev_expl = src
            runs[n] = prev_runs[n]
            keep = prev_rows[prev_rows.system == n].drop(columns=[c for c in prev_rows if c in RANK_METRICS
                                                                   or c.startswith("form_") or c == "difficulty"])
            for rec in keep.to_dict("records"):
                rec["pred_form"] = ast.literal_eval(rec["pred_form"])
                if (n, rec["qid"]) in prev_expl:
                    rec["explanations"] = prev_expl[(n, rec["qid"])]
                rows.append(rec)
            print(f"{n}: reused from {rd}")
            continue
        if any(n in s[1] for s in sources) and n not in args.rerun.split(","):
            print(f"{n}: not reusable (requests or texts changed) - running fresh")
        t0 = time.time()
        runs[n], r = run_system(n, reqs, use_cache=not args.no_extract_cache, strict=args.strict_local)
        rows += r
        print(f"{n}: ran {len(reqs)} requests in {time.time() - t0:.1f}s")
    json.dump(runs, open(out / "runs.json", "w"), indent=1)
    write_run_meta(out, names)                         # again, now with the identities of the local servers used

    if not args.no_judge:
        print(f"judged {judge.judge_pool(reqs, runs, depth=K)} new (query, product) pairs")
    qrels = judge.load_judgments(reqs)
    for row in rows:
        req = req_by_id[row["qid"]]
        rk, q = runs[row["system"]][row["qid"]], qrels.get(row["qid"], {})
        row["difficulty"] = req["difficulty"]
        if row.get("has_extractor", True):            # always scored against the CURRENT gold (C4/C9)
            row.update({f"form_{k}": v for k, v in metrics.form_scores(row["pred_form"], req["gold"]).items()})
        row.update({"ndcg@10": metrics.ndcg_at_k(rk, q, K), "recall@10": metrics.recall_at_k(rk, q, K),
                    "rcap@10": metrics.rcap_at_k(rk, q, K), "p@10": metrics.precision_at_k(rk, q, K),
                    "p@10_grade2": metrics.precision_at_k(rk, q, K, 2),
                    **violations(rk, req["gold"], p_idx),
                    # share of the top-10 with no price, on requests that state a budget (unknown price passes the filter)
                    "unpriced@10": (float(p_idx.loc[rk, "price"].isna().mean()) if rk else 0.0)
                    if req["gold"]["budget_max_lkr"] is not None else float("nan"),
                    "unjudged@10": float(np.mean([a not in q for a in rk])) if rk else 0.0})
    df = pd.DataFrame(rows)
    df.drop(columns=[c for c in ["explanations"] if c in df]).to_csv(out / "per_query.csv", index=False)
    with open(out / "explanations.jsonl", "w") as f:  # only rows that have explanations (C5/C12)
        for row in rows:
            if row.get("explanations"):
                f.write(json.dumps({"system": row["system"], "qid": row["qid"], "explanations": row["explanations"]}) + "\n")

    metric_cols = RANK_METRICS + ["form_score5", "form_field_accuracy", "form_exact_hard_fields", "form_age", "form_budget",
                                  "form_product_type", "form_avoid", "form_interests_f1", "extract_s", "explain_s",
                                  "total_s", "llm_tokens_in", "llm_tokens_out", "llm_usd", "slm_tokens_in",
                                  "slm_tokens_out", "expl_fallbacks", "expl_tokens_in", "expl_tokens_out", "expl_usd",
                                  "expl_slm_tokens_in", "expl_slm_tokens_out"]
    summ = []
    for n, g in df.groupby("system", sort=False):
        s = {"system": n, "n": len(g), "empty_results": int((g["n_results"] == 0).sum()),
             "extract_fallbacks": int(g["extract_fallback"].sum()), "relaxed": int(g["relaxed"].sum()),
             "extract_errors": int((g.get("extract_error", pd.Series(dtype=str)).fillna("") != "").sum()),
             "expl_errors": int(g["expl_errors"].fillna(0).sum()) if "expl_errors" in g else 0,
             "thinking_leaks": int(g["thinking_leak"].fillna(False).astype(bool).sum()) if "thinking_leak" in g else 0,
             "guarded": int((g.get("guarded", pd.Series(dtype=str)).fillna("") != "").sum())}
        for m in metric_cols:
            if m in g and g[m].notna().any():
                vals = g[m].dropna() if m == "unpriced@10" else g[m].fillna(0)      # unpriced@10: budgeted requests only
                mean, lo, hi = bootstrap_ci(vals)
                s[m], s[m + "_lo"], s[m + "_hi"] = round(mean, 6), round(lo, 6), round(hi, 6)   # 6 dp: avoids double rounding in reports
        s["latency_p50_s"] = round(float(g["total_s"].quantile(0.5)), 4)
        s["latency_p95_s"] = round(float(g["total_s"].quantile(0.95)), 4)
        summ.append(s)
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "summary.csv", index=False)
    show = [c for c in ["system", "ndcg@10", "ndcg@10_lo", "ndcg@10_hi", "recall@10", "p@10", "violation@10",
                        "form_field_accuracy", "latency_p50_s", "empty_results", "relaxed"] if c in summary]
    print(summary[show].to_string(index=False))

    pairs = [(args.ref, n) for n in names if args.ref and args.ref in names and n != args.ref]
    pairs += [tuple(x.split(":")) for x in args.pairs.split(",") if x]
    if pairs:
        tests = []
        cols = RANK_METRICS + [c for c in ["form_score5"] if c in df]
        for ref, n in pairs:
            m_ab = df[df.system == ref][["qid"] + cols].merge(
                df[df.system == n][["qid"] + cols], on="qid", suffixes=("_a", "_b"))      # pair by qid
            for m in ["ndcg@10", "recall@10", "violation@10", "form_score5"]:
                if m not in cols or m_ab[m + "_a"].isna().any() or m_ab[m + "_b"].isna().any():
                    continue                           # reading scores only when both systems have a reader
                tests.append({"ref": ref, "system": n, "metric": m, "n_pairs": len(m_ab),
                              **paired_test(m_ab[m + "_a"], m_ab[m + "_b"])})
        pd.DataFrame(tests).round(4).to_csv(out / "paired_tests.csv", index=False)
        print(pd.DataFrame(tests).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
