#!/usr/bin/env python
"""Round 6: apply the pre-registered decision rules (configs/local_models.yaml `decision:`, frozen at CP4) to the
Stage B screening results. Nothing is tuned here; the rules are read from the config and applied as written.

    python scripts/evaluation/round6_decide.py reader     # -> results/round_6/stage_b/reader_decision.{csv,json}
    python scripts/evaluation/round6_decide.py writer     # -> results/round_6/stage_b/writer_decision.{csv,json}
    python scripts/evaluation/round6_decide.py quant      # -> results/round_6/stage_b/quant_check.json (Q4 vs Q8)
    python scripts/evaluation/round6_decide.py final --reader M6_x_ret --writer M6w_y --pipeline M6_final
                                                          # -> results/round_6/stage_c/adoption.{csv,json}

Reader (decision.reader): a run (key x condition, development rows, stratum 'all') is eligible when JSON-valid >=
json_valid_min, infrastructure errors <= infra_errors_max, thinking leaks <= thinking_leak_max, p95 latency <=
p95_latency_s_max and the server estimate (file + KV allowance + overhead, as checked before launch) <= server_gb_max.
Baselines (the M2 reader: key 'baseline' and the q25_0p5b runs) and the ceiling are reported, never chosen. The choice
is the smallest eligible candidate (parameters, then file size) whose form_score5 is within choose_within of the best
eligible candidate; for that model its best eligible condition. LoRA: the lora_top_n best keys (by their best eligible
form_score5) that loaded on MLX in the Stage A ladder and have <= 4B parameters, excluding keys already run with LoRA.
Writer (decision.writer): eligible when explain p95 (three explanations per request) <= p95_explain_s_max and the
server estimate <= server_gb_max; the choice is the smallest eligible writer within choose_within of the best shown
share. The baseline writer is reported, never chosen.
Final (decision.reader.adopt, decision.writer.adopt, decision.pipeline; Stage C, the 90 evaluation requests, reference
M_slm_final): reads results/round_6/stage_c/{per_query.csv, explanations_eval.csv, stress.csv}. Two confirmatory tests,
Holm-corrected together: the reader's paired form_score5 gain and the writer's paired gain in the share of explanations
showing the model's own text (per request). A gain counts when its Holm-adjusted Wilcoxon p is below 0.05 and its
paired bootstrap CI at the Holm level excludes 0 on the positive side. NDCG non-inferiority is the mean paired
difference >= the margin, as the rule was written; whether the 95% CI also clears the margin is reported next to it.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from toyrec.config import load

RES = Path("results/round_6")
STAGE_B = RES / "stage_b"
BASELINE_KEYS = {"baseline", "q25_0p5b", "q25_1p5b"}


def cfg() -> dict:
    return load("local_models")


def model_info(key: str) -> dict:
    """params_b and label from the registry (the in-process baseline is the 0.5B M2 reader / 1.5B M2 writer)."""
    cands = cfg()["candidates"]
    c = cands.get(key) or {}
    return {"params_b": c.get("params_b", math.nan), "label": c.get("label", key),
            "ceiling": "ceiling" in str(c.get("label", "")).lower()}


def run_meta(role: str, key: str, cond: str | None = None) -> dict:
    name = f"{role}__{key}__{cond}" if cond else f"{role}__{key}"
    p = STAGE_B / "runs" / f"{name}.meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def server_gb(meta: dict, role: str = "reader") -> float:
    """The pre-launch estimate (file + KV allowance + overhead). The in-process baseline has no server record; it is
    sized as its pre-flight sizes it (local_screen.baseline_need)."""
    v = (meta.get("server") or {}).get("estimate_gb")
    if v is not None:
        return float(v)
    if (meta.get("server") or {}).get("runtime") == "mlx_inprocess":
        import importlib.util
        spec = importlib.util.spec_from_file_location("local_screen", Path(__file__).with_name("local_screen.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return float(mod.baseline_need(role)[0])
    return math.nan


def size_gb(meta: dict) -> float:
    v = (meta.get("server") or {}).get("size_gb")
    return float(v) if v is not None else math.nan


def mlx_ok_keys() -> set[str]:
    p = RES / "stage_a" / "ladder.json"
    if not p.exists():
        return set()
    rungs = json.loads(p.read_text())["rungs"]
    return {r["key"] for r in rungs if r["runtime"] == "mlx" and r["outcome"] == "OK"}


def _le(v, limit) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v)) and v <= limit


def decide_reader(summary: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rule = cfg()["decision"]["reader"]
    el = rule["eligible"]
    s = summary[summary["stratum"] == "all"].copy()
    rows = []
    for _, r in s.iterrows():
        meta = run_meta("reader", r["key"], r["condition"])
        info = model_info(r["key"] if r["key"] != "baseline" else "q25_0p5b")
        checks = {"json_valid": r["json_valid"] >= el["json_valid_min"],
                  "infra_errors": int(r["errors"]) <= el["infra_errors_max"],
                  "thinking_leak": r["thinking_leak"] <= el["thinking_leak_max"],
                  "p95_latency": _le(r["latency_p95_s"], el["p95_latency_s_max"]),
                  "server_gb": _le(server_gb(meta), el["server_gb_max"])}
        role = "baseline" if r["key"] in BASELINE_KEYS else "ceiling" if info["ceiling"] else "candidate"
        rows.append({"key": r["key"], "condition": r["condition"], "role": role, "params_b": info["params_b"],
                     "size_gb": size_gb(meta), "server_gb": server_gb(meta), "n": int(r["n"]),
                     "json_valid": r["json_valid"], "thinking_leak": r["thinking_leak"], "errors": int(r["errors"]),
                     "latency_p95_s": r["latency_p95_s"], "form_score5": r["form_score5"],
                     "form_score5_lo": r["form_score5_lo"], "form_score5_hi": r["form_score5_hi"],
                     **{f"ok_{k}": bool(v) for k, v in checks.items()}, "eligible": all(checks.values())})
    d = pd.DataFrame(rows)
    cand = d[(d["role"] == "candidate") & d["eligible"]]
    out: dict = {"rule": rule, "n_runs": len(d), "n_eligible_candidates": len(cand)}
    if cand.empty:
        out.update(best=None, choice=None, lora=[])
        d["within"] = False
        d["chosen"] = False
        return d, out
    best = cand.loc[cand["form_score5"].idxmax()]
    floor = best["form_score5"] - rule["choose_within"]
    d["within"] = (d["role"] == "candidate") & d["eligible"] & (d["form_score5"] >= floor - 1e-12)
    w = d[d["within"]].sort_values(["params_b", "size_gb", "form_score5"], ascending=[True, True, False])
    pick_key = w.iloc[0]["key"]
    pick = d[d["within"] & (d["key"] == pick_key)].sort_values("form_score5", ascending=False).iloc[0]
    d["chosen"] = (d["key"] == pick["key"]) & (d["condition"] == pick["condition"])
    lora_done = set(d.loc[d["condition"] == "lora", "key"])
    mlx = mlx_ok_keys()
    by_key = (cand[(cand["params_b"] <= 4.0) & cand["key"].isin(mlx) & (cand["condition"] != "lora")]
              .groupby("key")["form_score5"].max().sort_values(ascending=False))
    lora = [k for k in by_key.index[: rule["lora_top_n"]] if k not in lora_done]
    out.update(best={"key": best["key"], "condition": best["condition"], "form_score5": float(best["form_score5"])},
               floor=float(floor),
               choice={"key": pick["key"], "condition": pick["condition"], "form_score5": float(pick["form_score5"]),
                       "params_b": float(pick["params_b"])},
               lora_ranking=[{"key": k, "best_form_score5": float(v)} for k, v in by_key.items()], lora=lora,
               mlx_loadable=sorted(mlx))
    return d, out


def decide_writer(summary: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rule = cfg()["decision"]["writer"]
    el = rule["eligible"]
    rows = []
    for _, r in summary.iterrows():
        key = r["key"]
        meta = run_meta("writer", key)
        info = model_info(key if key != "baseline" else "q25_1p5b")
        checks = {"p95_explain": _le(r["explain_p95_s"], el["p95_explain_s_max"]),
                  "server_gb": _le(server_gb(meta, "writer"), el["server_gb_max"])}
        role = "baseline" if key in BASELINE_KEYS else "ceiling" if info["ceiling"] else "candidate"
        rows.append({"key": key, "role": role, "params_b": info["params_b"], "size_gb": size_gb(meta),
                     "server_gb": server_gb(meta, "writer"), "n_requests": int(r["n_requests"]), "n_expl": int(r["n_expl"]),
                     "shown_share": r["shown_share"], "shown_share_lo": r["shown_share_lo"],
                     "shown_share_hi": r["shown_share_hi"], "explain_p95_s": r["explain_p95_s"],
                     **{f"ok_{k}": bool(v) for k, v in checks.items()}, "eligible": all(checks.values())})
    d = pd.DataFrame(rows)
    cand = d[(d["role"] == "candidate") & d["eligible"]]
    out: dict = {"rule": rule, "n_runs": len(d), "n_eligible_candidates": len(cand)}
    if cand.empty:
        out.update(best=None, choice=None)
        d["within"] = False
        d["chosen"] = False
        return d, out
    best = cand.loc[cand["shown_share"].idxmax()]
    floor = best["shown_share"] - rule["choose_within"]
    d["within"] = (d["role"] == "candidate") & d["eligible"] & (d["shown_share"] >= floor - 1e-12)
    pick = d[d["within"]].sort_values(["params_b", "size_gb", "shown_share"], ascending=[True, True, False]).iloc[0]
    d["chosen"] = d["key"] == pick["key"]
    out.update(best={"key": best["key"], "shown_share": float(best["shown_share"])}, floor=float(floor),
               choice={"key": pick["key"], "shown_share": float(pick["shown_share"]), "params_b": float(pick["params_b"])})
    return d, out


# ----------------------------------------------------------------------------------------------- quantisation check
def decide_quant() -> dict:
    """decision.quantization: 4-bit is acceptable when it is within q4_within of the 8-bit file on development
    form_score5, or when the CI of the paired difference includes 0. Compares every model that has both a fs_json
    (Q4_K_M) and a q8_json (Q8_0) run in Stage B, row by row."""
    from toyrec.eval.stats import paired_test
    rule = cfg()["decision"]["quantization"]
    rows = pd.read_csv(STAGE_B / "reader_rows.csv")
    out = {"rule": rule, "models": {}}
    for key in sorted(set(rows.loc[rows["condition"] == "q8_json", "key"])):
        a = rows[(rows["key"] == key) & (rows["condition"] == "fs_json")].set_index("row_index")
        b = rows[(rows["key"] == key) & (rows["condition"] == "q8_json")].set_index("row_index")
        m = a[["form_score5", "latency_s", "pred_form"]].join(b[["form_score5", "latency_s", "pred_form"]], lsuffix="_q4", rsuffix="_q8", how="inner")
        t = paired_test(m["form_score5_q8"], m["form_score5_q4"])               # difference = Q4 - Q8
        ok = abs(t["diff"]) <= rule["q4_within"] or (t["ci_lo"] <= 0 <= t["ci_hi"])
        out["models"][key] = {"n": len(m), "form_score5_q4": round(float(m["form_score5_q4"].mean()), 4),
                              "form_score5_q8": round(float(m["form_score5_q8"].mean()), 4),
                              "diff_q4_minus_q8": round(t["diff"], 4), "ci": [round(t["ci_lo"], 4), round(t["ci_hi"], 4)],
                              "wilcoxon_p": round(t["wilcoxon_p"], 4),
                              "same_form_share": round(float((m["pred_form_q4"] == m["pred_form_q8"]).mean()), 4),
                              "p95_s_q4": round(float(m["latency_s_q4"].quantile(.95)), 3),
                              "p95_s_q8": round(float(m["latency_s_q8"].quantile(.95)), 3), "q4_acceptable": bool(ok)}
    return out


# ----------------------------------------------------------------------------------------------- Stage C adoption
def _paired(df: pd.DataFrame, ref: str, name: str, col: str) -> pd.DataFrame:
    a = df[df["system"] == ref][["qid", col]]
    b = df[df["system"] == name][["qid", col]]
    return a.merge(b, on="qid", suffixes=("_a", "_b")).dropna()


def shown_share_by_request(expl: pd.DataFrame) -> pd.DataFrame:
    """Per system and request: share of the shown explanations that are the model's own text (not the template)."""
    g = expl[expl["variant"] == "shown"].copy()
    g["own"] = ~g["fallback"].astype(bool)
    return g.groupby(["system", "qid"], as_index=False)["own"].mean().rename(columns={"own": "shown_share"})


def shown_unsupported(expl: pd.DataFrame, name: str) -> dict:
    """Claim-weighted unsupported share over everything shown (the adoption rule) and within the model's own text."""
    g = expl[(expl["system"] == name) & (expl["variant"] == "shown") & expl["judged"].astype(bool)]
    own = g[~g["fallback"].astype(bool)]

    def rate(x):
        return float(x["n_unsupported"].sum() / x["n_claims"].sum()) if x["n_claims"].sum() else math.nan
    return {"shown_unsupported": rate(g), "own_text_unsupported": rate(own), "n_shown": int(len(g)),
            "n_own_text": int(len(own)), "own_claims": int(own["n_claims"].sum()),
            "own_unsupported_claims": int(own["n_unsupported"].sum())}


def stress_expected(stress: pd.DataFrame | None, name: str) -> tuple[int | None, int | None]:
    if stress is None or name not in set(stress["system"]):
        return None, None
    g = stress[stress["system"] == name]
    return int(g["expected"].astype(bool).sum()), int(len(g))


def system_gb(name: str) -> float:
    """Memory estimate of every model a system keeps loaded: served components as checked before launch, in-process
    M2 components as their pre-flight sizes them."""
    from toyrec import local_serve
    from toyrec.systems import SYSTEMS
    sysdef, total = SYSTEMS[name], 0.0
    for role, opts in (("reader", sysdef.extractor_opts), ("writer", sysdef.writer_opts)):
        if role == "writer" and sysdef.explainer != "slm":
            continue
        if (opts or {}).get("backend") == "local":
            fmt = opts.get("format", "gguf")
            total += local_serve.need_gb(opts["local_model"], fmt, opts.get("quant") if fmt == "gguf" else None, role,
                                         opts.get("adapter"))[0]
        else:
            total += server_gb({"server": {"runtime": "mlx_inprocess"}}, role)
    return round(total, 2)


def decide_final(stage_c: Path, reader: str | None, writer: str | None, pipeline: str | None, ref: str,
                 alpha: float = 0.05) -> tuple[pd.DataFrame, dict]:
    from toyrec.eval.stats import bootstrap_ci, holm, holm_alphas, paired_test
    rules = cfg()["decision"]
    pq = pd.read_csv(stage_c / "per_query.csv")
    expl = pd.read_csv(stage_c / "explanations_eval.csv") if (stage_c / "explanations_eval.csv").exists() else None
    stress = pd.read_csv(stage_c / "stress.csv") if (stage_c / "stress.csv").exists() else None
    tests: dict[str, dict] = {}
    if reader:
        m = _paired(pq, ref, reader, "form_score5")
        tests["reader"] = {"n": len(m), "a": m["form_score5_a"].to_numpy(), "b": m["form_score5_b"].to_numpy()}
    if writer and expl is not None:
        m = _paired(shown_share_by_request(expl), ref, writer, "shown_share")
        tests["writer"] = {"n": len(m), "a": m["shown_share_a"].to_numpy(), "b": m["shown_share_b"].to_numpy()}
    for t in tests.values():
        t.update(paired_test(t["a"], t["b"]))
    names = list(tests)
    adj = holm([tests[k]["wilcoxon_p"] for k in names])
    levels = holm_alphas([tests[k]["wilcoxon_p"] for k in names], alpha)
    for k, p_adj, lvl in zip(names, adj, levels, strict=True):
        t = tests[k]
        _, lo, hi = bootstrap_ci(t["b"] - t["a"], alpha=lvl)
        t.update(holm_p=p_adj, holm_alpha=lvl, holm_ci_lo=lo, holm_ci_hi=hi,
                 gain=bool(p_adj < alpha and lo > 0))

    rows, out = [], {"ref": ref, "stage_c": str(stage_c), "rules": {k: rules[k] for k in ("reader", "writer", "pipeline")},
                     "n_confirmatory_tests": len(names)}

    def add(component, check, value, threshold, ok, note=""):
        rows.append({"component": component, "check": check, "value": value, "threshold": threshold,
                     "ok": None if ok is None else bool(ok), "note": note})

    def summarise(component, checks):
        known = [r["ok"] for r in rows if r["component"] == component]
        out[component]["adopted"] = bool(known) and all(v is True for v in known)
        out[component]["missing_checks"] = [r["check"] for r in rows if r["component"] == component and r["ok"] is None]

    if reader:
        ad, t = rules["reader"]["adopt"], tests["reader"]
        nd = _paired(pq, ref, reader, "ndcg@10")
        ndt = paired_test(nd["ndcg@10_a"], nd["ndcg@10_b"])
        p95 = float(pq[pq["system"] == reader]["extract_s"].quantile(0.95))
        exp_n, exp_of = stress_expected(stress, pipeline or reader)
        out["reader"] = {"system": reader, "form_score5_ref": float(t["a"].mean()), "form_score5": float(t["b"].mean()),
                         "diff": t["diff"], "ci95": [t["ci_lo"], t["ci_hi"]], "wilcoxon_p": t["wilcoxon_p"],
                         "holm_p": t["holm_p"], "holm_alpha": t["holm_alpha"], "holm_ci": [t["holm_ci_lo"], t["holm_ci_hi"]],
                         "ndcg_diff": ndt["diff"], "ndcg_ci95": [ndt["ci_lo"], ndt["ci_hi"]], "ndcg_p": ndt["wilcoxon_p"],
                         "ndcg_ci_clears_margin": bool(ndt["ci_lo"] >= ad["ndcg_noninferiority"]),
                         "extract_p95_s": p95, "stress_expected": exp_n, "stress_cases": exp_of,
                         "stress_system": pipeline or reader}
        add("reader", "form_score5 gain (Holm)", round(t["diff"], 4), "CI excludes 0, gain", t["gain"],
            f"Holm p {t['holm_p']:.4f}; CI at alpha {t['holm_alpha']:.3f}: [{t['holm_ci_lo']:.4f}, {t['holm_ci_hi']:.4f}]")
        add("reader", "NDCG@10 non-inferior", round(ndt["diff"], 4), f">= {ad['ndcg_noninferiority']}",
            ndt["diff"] >= ad["ndcg_noninferiority"], f"95% CI [{ndt['ci_lo']:.4f}, {ndt['ci_hi']:.4f}]")
        add("reader", "stress expectations met", exp_n, f">= {ad['stress_expected_min']}",
            None if exp_n is None else exp_n >= ad["stress_expected_min"], f"of {exp_of}")
        add("reader", "reading p95 latency (s)", round(p95, 3), f"<= {ad['p95_latency_s_max']}", p95 <= ad["p95_latency_s_max"])
        summarise("reader", rows)
    if writer:
        ad = rules["writer"]["adopt"]
        out["writer"] = {"system": writer}
        if expl is None or "writer" not in tests:
            add("writer", "explanations judged", None, "explanations_eval.csv", None, "not judged yet")
        else:
            t, u = tests["writer"], shown_unsupported(expl, writer)
            share = float(t["b"].mean())
            out["writer"].update({"shown_share_ref": float(t["a"].mean()), "shown_share": share, "diff": t["diff"],
                                  "ci95": [t["ci_lo"], t["ci_hi"]], "wilcoxon_p": t["wilcoxon_p"], "holm_p": t["holm_p"],
                                  "holm_alpha": t["holm_alpha"], "holm_ci": [t["holm_ci_lo"], t["holm_ci_hi"]], **u,
                                  "ref_unsupported": shown_unsupported(expl, ref)})
            add("writer", "shown unsupported claims", round(u["shown_unsupported"], 4), f"<= {ad['shown_unsupported_max']}",
                u["shown_unsupported"] <= ad["shown_unsupported_max"],
                f"own text: {u['own_unsupported_claims']}/{u['own_claims']} claims")
            add("writer", "shown share", round(share, 4), f"> {ad['shown_share_above']}", share > ad["shown_share_above"])
            add("writer", "shown-share gain (Holm)", round(t["diff"], 4), "CI excludes 0, gain", t["gain"],
                f"Holm p {t['holm_p']:.4f}; CI at alpha {t['holm_alpha']:.3f}: [{t['holm_ci_lo']:.4f}, {t['holm_ci_hi']:.4f}]")
        summarise("writer", rows)
    if pipeline:
        ad = rules["pipeline"]
        g = pq[pq["system"] == pipeline]
        p95, gb = float(g["total_s"].quantile(0.95)), system_gb(pipeline)
        exp_n, exp_of = stress_expected(stress, pipeline)
        ref_n, _ = stress_expected(stress, ref)
        any_adopted = any(out.get(c, {}).get("adopted") for c in ("reader", "writer"))
        out["pipeline"] = {"system": pipeline, "total_p95_s": p95, "total_p50_s": float(g["total_s"].quantile(0.5)),
                           "models_gb": gb, "stress_expected": exp_n, "stress_ref": ref_n, "stress_cases": exp_of}
        add("pipeline", "a component is adopted", any_adopted, "reader or writer", any_adopted)
        add("pipeline", "end-to-end p95 latency (s)", round(p95, 3), f"<= {ad['total_p95_s_max']}", p95 <= ad["total_p95_s_max"])
        add("pipeline", "all models (GB)", gb, f"<= {ad['all_servers_gb_max']}", gb <= ad["all_servers_gb_max"])
        add("pipeline", "no stress regression", exp_n, f">= {ref_n} ({ref})",
            None if exp_n is None or ref_n is None else exp_n >= ref_n, f"of {exp_of}")
        summarise("pipeline", rows)
        out["decision"] = (f"{pipeline} replaces {ref}" if out["pipeline"]["adopted"]
                           else f"keep {ref}" + (" (checks missing)" if out["pipeline"]["missing_checks"] else ""))
    return pd.DataFrame(rows), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["reader", "writer", "final", "quant"])
    ap.add_argument("--stage-dir", default=None, help="Stage B folder (default results/round_6/stage_b)")
    ap.add_argument("--stage-c", default=str(RES / "stage_c"), help="Stage C folder (final)")
    ap.add_argument("--reader", default=None, help="final: the system that changes only the reader")
    ap.add_argument("--writer", default=None, help="final: the system that changes only the writer")
    ap.add_argument("--pipeline", default=None, help="final: the full candidate pipeline")
    ap.add_argument("--ref", default="M_slm_final")
    args = ap.parse_args()
    if args.stage_dir:
        global STAGE_B
        STAGE_B = Path(args.stage_dir)
    if args.role == "quant":
        out = decide_quant()
        (STAGE_B / "quant_check.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out["models"], indent=1))
        return
    if args.role == "final":
        d, out = decide_final(Path(args.stage_c), args.reader, args.writer, args.pipeline, args.ref)
        d.to_csv(Path(args.stage_c) / "adoption.csv", index=False)
        (Path(args.stage_c) / "adoption.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        print(d.to_string(index=False))
        print({k: out[k].get("adopted") for k in ("reader", "writer", "pipeline") if k in out}, out.get("decision"))
        return
    summary = pd.read_csv(STAGE_B / f"{args.role}_summary.csv")
    d, out = (decide_reader if args.role == "reader" else decide_writer)(summary)
    d.to_csv(STAGE_B / f"{args.role}_decision.csv", index=False)
    (STAGE_B / f"{args.role}_decision.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    show = ["key", "condition", "role", "eligible", "within", "chosen"] if args.role == "reader" else \
        ["key", "role", "eligible", "within", "chosen"]
    metric = "form_score5" if args.role == "reader" else "shown_share"
    print(d.sort_values(metric, ascending=False)[show + [metric]].to_string(index=False))
    print(json.dumps({k: v for k, v in out.items() if k != "rule"}, indent=1, default=str))


if __name__ == "__main__":
    main()
