#!/usr/bin/env python
"""Recompute grounding rates for a round from ONE snapshot of the judgment cache (first judgment per text wins), so
the explanation table and the gate table agree. Needed because parallel judging shards judged some identical
template texts twice and the judge's claim splitting is not deterministic (the judge's test-retest agreement on
duplicates is written to results/judge_audit/grounding_test_retest.json).

    python scripts/evaluation/rescore_grounding.py --round round_5
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

from toyrec.config import RESULTS
from toyrec.eval import grounding
from toyrec.explain import evidence as ev_mod
from toyrec.explain.writer import evidence_block


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="round_5")
    rescore(ap.parse_args().round)


def rescore(round_name: str) -> None:
    out = RESULTS / round_name
    src = {}
    for rec in (json.loads(line) for line in open(out / "explanations.jsonl")):
        for asin, e in rec["explanations"].items():
            src[(rec["system"], rec["qid"], asin)] = (e.get("facts") or ev_mod.facts(asin), e.get("evidence", []))
    cache = grounding._load()
    for name in ("explanations_eval.csv", "gates_eval.csv"):
        path = out / name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        missing = 0
        for i, r in df.iterrows():
            f, qs = src[(r["system"], r["qid"], r["asin"])]
            claims = cache.get(grounding._key(r["text"], evidence_block(f, qs)))
            missing += claims is None
            for k, v in grounding.rates(claims).items():
                df.at[i, k] = v
            df.at[i, "claims"] = json.dumps(claims) if claims is not None else None
        df.to_csv(path, index=False)
        print(f"{name}: rescored {len(df)} rows from one cache snapshot ({missing} not in cache)")
    _load_script("eval_explanations").summarise(pd.read_csv(out / "explanations_eval.csv"), out)
    if (out / "gates_eval.csv").exists():
        _load_script("eval_gates").summarise(pd.read_csv(out / "gates_eval.csv"), out)
    test_retest()


def test_retest() -> None:
    """Agreement of the grounding judge with itself on texts it judged more than once (independent calls)."""
    seen: dict[str, list] = {}
    for line in grounding.CACHE.open():
        r = json.loads(line)
        seen.setdefault(r["key"], []).append(r["claims"])
    pairs = [(v[0], v[1]) for v in seen.values() if len(v) > 1]
    if not pairs:
        return
    rate = lambda c: sum(x["label"] == "unsupported" for x in c) / len(c) if c else 0.0  # noqa: E731
    any_agree = sum((rate(a) > 0) == (rate(b) > 0) for a, b in pairs) / len(pairs)
    mad = sum(abs(rate(a) - rate(b)) for a, b in pairs) / len(pairs)
    res = {"texts_judged_twice": len(pairs), "any_unsupported_agreement": round(any_agree, 3),
           "mean_abs_diff_unsupported_rate": round(mad, 4),
           "mean_claims_first_vs_second": [round(sum(len(a) for a, _ in pairs) / len(pairs), 2),
                                           round(sum(len(b) for _, b in pairs) / len(pairs), 2)]}
    (RESULTS / "judge_audit" / "grounding_test_retest.json").write_text(json.dumps(res, indent=2))
    print("grounding judge test-retest:", res)


if __name__ == "__main__":
    main()
