#!/usr/bin/env python
"""Agreement between the LLM relevance judge and blind double annotation (with tie-breaks).

    python scripts/evaluation/judge_audit_stats.py --annotations results/judge_audit/annotations.jsonl --key eval/qrels/audit/sample_key.jsonl
Writes results/judge_audit/summary.json and items.csv.
Consensus grade: the two annotators' grade if they agree, else the tie-breaker's grade if it matches one of them,
else the median of the three.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from toyrec.config import RESULTS


def weighted_kappa(a, b, k: int = 3) -> float:
    """Quadratic-weighted Cohen's kappa for ordinal grades 0..k-1."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    obs = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        obs[x, y] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    return float(1 - (w * obs).sum() / (w * exp).sum())


def consensus(a1, a2, a3) -> int:
    if a1 == a2:
        return a1
    if a3 is not None and a3 in (a1, a2):
        return a3
    return int(np.median([g for g in (a1, a2, a3) if g is not None]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default=str(RESULTS / "judge_audit" / "annotations.jsonl"))
    ap.add_argument("--key", default="eval/qrels/audit/sample_key.jsonl")
    args = ap.parse_args()
    ann = pd.read_json(args.annotations, lines=True)
    key = pd.read_json(args.key, lines=True)
    df = key.merge(ann, on="item")
    df = df[df["a1"].notna() & df["a2"].notna()].copy()
    df["a1"], df["a2"] = df["a1"].astype(int), df["a2"].astype(int)
    df["consensus"] = [consensus(r.a1, r.a2, None if pd.isna(r.a3) else int(r.a3)) for r in df.itertuples()]
    conf = pd.crosstab(df["judge_grade"], df["consensus"], rownames=["judge"], colnames=["annotators"])
    summary = {
        "n_items": int(len(df)),
        "inter_annotator_exact": round(float((df.a1 == df.a2).mean()), 3),
        "inter_annotator_kappa_w": round(weighted_kappa(df.a1, df.a2), 3),
        "tie_breaks": int(df["a3"].notna().sum()),
        "judge_vs_consensus_exact": round(float((df.judge_grade == df.consensus).mean()), 3),
        "judge_vs_consensus_kappa_w": round(weighted_kappa(df.judge_grade, df.consensus), 3),
        "judge_vs_consensus_within_1": round(float((abs(df.judge_grade - df.consensus) <= 1).mean()), 3),
        "binary_relevant_agreement": round(float(((df.judge_grade >= 1) == (df.consensus >= 1)).mean()), 3),
        "judge_more_lenient_share": round(float((df.judge_grade > df.consensus).mean()), 3),
        "judge_stricter_share": round(float((df.judge_grade < df.consensus).mean()), 3),
        "confusion_judge_rows_annotator_cols": conf.to_dict(),
        "note": "Annotators are Claude agents (same model family as the judge), blind to the judge's grade; "
                "this measures consistency, not agreement with independent human raters.",
    }
    out = RESULTS / "judge_audit"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "items.csv", index=False)
    Path(out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "confusion_judge_rows_annotator_cols"}, indent=2))
    print(conf)


if __name__ == "__main__":
    main()
