"""Apply the recorded review decisions to the draft requests.

    python eval/queries/build_parent_requests.py      # draft set (status: draft)
    python eval/queries/apply_review.py               # + review_log.jsonl -> parent_requests.jsonl (status: ai_reviewed)

review_log.jsonl holds one decision per line: {"stage", "qid", "field", "accept", "final" (JSON text), "reason", ...}.
Only accepted decisions are applied, in file order (later decisions on the same field win). Relevance judgments
for requests whose text changed are moved to eval/qrels/superseded_judgments.jsonl so they are re-judged.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
QRELS = HERE.parent / "qrels"
GOLD_FIELDS = {"child_age_years", "budget_max_lkr", "interests", "product_type", "avoid"}


def main():
    import subprocess
    import sys
    subprocess.run([sys.executable, str(HERE / "build_parent_requests.py")], check=True, stdout=subprocess.DEVNULL)
    reqs = [json.loads(line) for line in open(HERE / "parent_requests.jsonl")]
    by_id = {r["id"]: r for r in reqs}
    decisions = [json.loads(line) for line in open(HERE / "review_log.jsonl")]
    changed_text, applied = set(), 0
    for d in decisions:
        if not d.get("accept"):
            continue
        r, value = by_id[d["qid"]], json.loads(d["final"])
        if d["field"] == "text":
            if value != r["text"]:
                changed_text.add(d["qid"])
            r["text"] = value
        elif d["field"] == "difficulty":
            r["difficulty"] = value
        elif d["field"] in GOLD_FIELDS:
            if d["field"] == "child_age_years" and value is not None:
                value = round(float(value), 2)
            if d["field"] == "budget_max_lkr" and value is not None:
                value = float(value)
            if d["field"] == "avoid":
                value = sorted(value)
            r["gold"][d["field"]] = value
        else:
            raise ValueError(f"unknown field {d['field']}")
        applied += 1
    checked = {d["qid"] for d in decisions if d.get("stage") == "checked"}
    author = {d["qid"] for d in decisions if d.get("stage") == "author_checked"}
    for r in reqs:
        r["status"] = "reviewed" if r["id"] in author else ("ai_reviewed" if r["id"] in checked else "draft")
    with open(HERE / "parent_requests.jsonl", "w") as f:
        for r in reqs:
            f.write(json.dumps(r) + "\n")

    moved = 0
    jpath = QRELS / "judgments.jsonl"
    if changed_text and jpath.exists():
        keep, gone = [], []
        for line in open(jpath):
            (gone if json.loads(line)["qid"] in changed_text else keep).append(line)
        if gone:
            with open(QRELS / "superseded_judgments.jsonl", "a") as f:
                f.writelines(gone)
            jpath.write_text("".join(keep))
            moved = len(gone)
    print(f"applied {applied} accepted decisions; text changed for {sorted(changed_text)}; "
          f"moved {moved} judgments to superseded_judgments.jsonl")


if __name__ == "__main__":
    main()
