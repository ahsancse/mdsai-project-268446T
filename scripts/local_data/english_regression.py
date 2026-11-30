#!/usr/bin/env python
"""Does retraining the reader with Sinhala and Singlish rows cost accuracy on English requests?

    python scripts/local_data/english_regression.py
Paired comparison of the retrained reader (M6_q25_0p5b_srv_si_ret, results/round_local/parts/si_dev and si_test) with
the original small reader (M_slm_final) on the 90 development and the 120 held-out requests: mean form_score5 of each
and the paired bootstrap CI and Wilcoxon p of the difference. Writes results/round_local/si_reader_english.csv.
"""
from __future__ import annotations

import pandas as pd

from toyrec.config import RESULTS
from toyrec.eval.stats import paired_test


def main():
    rows = []
    for split, base in (("development", "round_6/stage_c"), ("held-out test", "round_test/final")):
        si = pd.read_csv(RESULTS / "round_local" / "parts" / f"si_{'dev' if split == 'development' else 'test'}" / "per_query.csv")
        b = pd.read_csv(RESULTS / base / "per_query.csv")
        b = b[b["system"] == "M_slm_final"]
        m = b[["qid", "form_score5"]].merge(si[["qid", "form_score5"]], on="qid", suffixes=("_a", "_b"))
        rows.append({"requests": split, "n": len(m), "original_reader": m["form_score5_a"].mean(),
                     "retrained_reader": m["form_score5_b"].mean(), **paired_test(m["form_score5_a"], m["form_score5_b"])})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RESULTS / "round_local" / "si_reader_english.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
