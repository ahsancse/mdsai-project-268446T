"""Import the author's review (author_review.csv) into review_log.jsonl and rebuild parent_requests.jsonl.

    python eval/queries/import_author_review.py && python eval/queries/apply_review.py

Every filled `new_*` cell becomes an accepted decision with stage "author"; every row marked in `checked` becomes an
"author_checked" record, and apply_review.py then gives that request status "reviewed".
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
FIELDS = ["text", "difficulty", "child_age_years", "budget_max_lkr", "interests", "product_type", "avoid"]


def main():
    added = checked = 0
    with open(HERE / "author_review.csv", newline="") as f, open(HERE / "review_log.jsonl", "a") as log:
        for row in csv.DictReader(f):
            for fld in FIELDS:
                new = (row.get(f"new_{fld}") or "").strip()
                if new:
                    final = json.dumps(new) if fld in ("text", "difficulty") and not new.startswith('"') else new
                    json.loads(final)                       # fail loudly on malformed JSON
                    log.write(json.dumps({"stage": "author", "qid": row["id"], "field": fld, "accept": True,
                                          "final": final, "reason": row.get("note", "")}) + "\n")
                    added += 1
            if (row.get("checked") or "").strip():
                log.write(json.dumps({"stage": "author_checked", "qid": row["id"]}) + "\n")
                checked += 1
    print(f"imported {added} author corrections and {checked} checked rows; now run apply_review.py")


if __name__ == "__main__":
    main()
