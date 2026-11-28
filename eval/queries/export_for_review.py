"""Export the evaluation requests to a CSV for the author's review (open in Excel / Numbers / Google Sheets).

    python eval/queries/export_for_review.py          # -> eval/queries/author_review.csv

Fill the `new_*` columns only where you want a change (leave blank to keep), put 'x' in `checked` for every row you
have read, and import with eval/queries/import_author_review.py.
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
FIELDS = ["child_age_years", "budget_max_lkr", "interests", "product_type", "avoid"]


def main():
    rows = [json.loads(line) for line in open(HERE / "parent_requests.jsonl")]
    out = HERE / "author_review.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "checked", "text", "new_text", "difficulty", "new_difficulty"]
                   + [c for fld in FIELDS for c in (fld, f"new_{fld}")] + ["note"])
        for r in rows:
            g = r["gold"]
            w.writerow([r["id"], "", r["text"], "", r["difficulty"], ""]
                       + [c for fld in FIELDS for c in (json.dumps(g[fld]), "")] + [""])
    print(f"wrote {len(rows)} rows -> {out}  (values are JSON: null, 5.0, \"puzzles\", [\"cars\", \"learning\"])")


if __name__ == "__main__":
    main()
