#!/usr/bin/env python
"""The author's check of 100 test items: agreement of the author with the gold forms.

    python scripts/evaluation/author_check_stats.py [--sheet eval/queries/author_check_sheet.xlsx]
Reads the filled workbook (sheet 'Check'; written by ../llm-internals/eval_set/export_author_check.py: 50 held-out test
and 50 Lamaa-style requests, seed 42). A row counts as checked when 'All correct?' is yes or no. With 'no', every
field that has a correction is a disagreement and the corrected value is the author's label; a 'no' without any
correction is counted as a disagreement of unknown field. The check is a verification with the gold labels visible,
not a blind annotation, so agreement is an upper bound on what blind labelling would give.
Writes eval/queries/author_check.csv (one row per checked item: verdict, corrected fields, the author's form, note -
the record behind the numbers) and results/test_set/author_check.json (share of items fully correct with a 95%
bootstrap CI, agreement per field, by set and by language / difficulty). The frozen request files are not changed.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
from openpyxl import load_workbook

from toyrec.config import EVAL, RESULTS
from toyrec.eval.stats import bootstrap_ci
from toyrec.extract.schema import AVOIDS, PRODUCT_TYPES, PreferenceForm

FIELDS = {"child_age_years": "Correct age", "budget_max_lkr": "Correct budget", "interests": "Correct interests",
          "product_type": "Correct product type", "avoid": "Correct avoid"}
NONE = {"", "(none)", "none", "not stated", "-", "null"}


def parse(field: str, raw: str):
    v = raw.strip()
    low = v.lower()
    if field in ("child_age_years", "budget_max_lkr"):
        return None if low in NONE else float(low.replace(",", "").replace("rs", "").replace("k", "000") if low.endswith("k") else low.replace(",", "").replace("rs", ""))
    if field == "product_type":
        if low in NONE:
            return None
        if low not in PRODUCT_TYPES:
            raise ValueError(f"unknown product type {v!r}")
        return low
    items = [x.strip().lower() for x in v.replace(",", ";").split(";") if x.strip() and x.strip().lower() not in NONE]
    if field == "avoid" and (bad := [x for x in items if x not in AVOIDS]):
        raise ValueError(f"unknown avoid code(s) {bad}")
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=str(EVAL / "queries" / "author_check_sheet.xlsx"))
    args = ap.parse_args()
    ws = load_workbook(args.sheet, data_only=True)["Check"]
    head = [c.value for c in ws[1]]
    gold = {}
    for name in ("test_requests.jsonl", "lamaa_requests.jsonl"):
        for line in open(EVAL / "queries" / name):
            r = json.loads(line)
            gold[r["id"]] = r["gold"]
    rows, problems = [], []
    for cells in ws.iter_rows(min_row=2, values_only=True):
        row = {h: ("" if v is None else str(v)) for h, v in zip(head, cells, strict=True)}
        verdict = row["All correct?"].strip().lower()
        if verdict not in ("yes", "no"):
            continue
        form, changed = dict(gold[row["id"]]), []
        for field, col in FIELDS.items():
            if verdict == "no" and row[col].strip():
                try:
                    form[field] = parse(field, row[col])
                    changed.append(field)
                except ValueError as e:
                    problems.append(f"row {row['#']} ({row['id']}), {col}: {e}")
        try:
            form = PreferenceForm(**form).model_dump()
        except Exception as e:  # noqa: BLE001 - reported to the author, the row is skipped
            problems.append(f"row {row['#']} ({row['id']}): {e}")
            continue
        rows.append({"id": row["id"], "set": row["Set"], "stratum": row["Language / difficulty"], "all_correct": verdict == "yes",
                     "corrected_fields": ";".join(changed), "unspecified_no": verdict == "no" and not changed,
                     "author_form": json.dumps(form, ensure_ascii=False), "note": row["Note"],
                     **{f"agree_{f}": f not in changed for f in FIELDS}})
    if problems:
        print("Could not read:\n  " + "\n  ".join(problems))
    if not rows:
        raise SystemExit("no row has 'All correct?' filled in yet")
    df = pd.DataFrame(rows)
    df.to_csv(EVAL / "queries" / "author_check.csv", index=False)

    def block(g: pd.DataFrame) -> dict:
        m, lo, hi = bootstrap_ci(g["all_correct"].astype(float))
        return {"n": len(g), "all_correct": round(m, 4), "all_correct_ci": [round(lo, 4), round(hi, 4)],
                **{f: round(float(g[f"agree_{f}"].mean()), 4) for f in FIELDS}}
    out = {"design": "verification with the gold labels visible (not blind); 50 held-out test + 50 Lamaa-style requests, seed 42",
           "checked": len(df), "of": ws.max_row - 1, "all": block(df),
           "by_set": {k: block(g) for k, g in df.groupby("set")},
           "by_stratum": {f"{s} / {k}": block(g) for (s, k), g in df.groupby(["set", "stratum"])},
           "no_without_correction": int(df["unspecified_no"].sum()),
           "items_with_corrections": df.loc[~df["all_correct"], "id"].tolist(), "unreadable_cells": problems}
    (RESULTS / "test_set").mkdir(parents=True, exist_ok=True)
    (RESULTS / "test_set" / "author_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("checked", "of", "all", "by_set", "no_without_correction")}, indent=1))


if __name__ == "__main__":
    main()
