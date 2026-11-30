#!/usr/bin/env python
"""Round 6: apply the pre-registered decision rules (configs/local_models.yaml `decision:`, frozen at CP4) to the
Stage B screening results. Nothing is tuned here; the rules are read from the config and applied as written.

    python scripts/evaluation/round6_decide.py reader     # -> results/round_6/stage_b/reader_decision.{csv,json}
    python scripts/evaluation/round6_decide.py writer     # -> results/round_6/stage_b/writer_decision.{csv,json}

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["reader", "writer"])
    ap.add_argument("--stage-dir", default=None, help="Stage B folder (default results/round_6/stage_b)")
    args = ap.parse_args()
    if args.stage_dir:
        global STAGE_B
        STAGE_B = Path(args.stage_dir)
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
