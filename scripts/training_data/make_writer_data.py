#!/usr/bin/env python
"""Training data for the explanation writer (round 8): evidence-constrained distillation with filtering.

    TOYREC_DATASET=amazon python scripts/training_data/make_writer_data.py --write     # teacher answers, Amazon evidence
    TOYREC_DATASET=local  python scripts/training_data/make_writer_data.py --write     # teacher answers, local evidence
    python scripts/training_data/make_writer_data.py --merge                           # -> train.jsonl, valid.jsonl, report

For each training request of the reader's data (never an evaluation request; those sets were leak-checked when built)
the unchanged pipeline retrieves toys with the request's labelled form and selects the evidence exactly as at chat
time. For one of the top three toys the teacher (the comparison model, offline) writes the explanation from that
evidence under stricter style rules than the student will see. A teacher answer becomes a training row only if it
passes the deterministic checks the small writer faces at chat time (rule check and constraint-claim rule); a failing
answer is rewritten once with the reasons, then dropped. The NLI verifier's verdict is recorded for every row but is
not a filter (it rejected most faithful teacher answers in a trial). The student is trained on the chat-time prompt
(writer.INSTRUCTIONS + request + evidence -> answer). Seed 42; every call goes through toyrec.llm.parse (cost log).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from pydantic import BaseModel

from toyrec import llm
from toyrec.config import DATASET, ROOT, load
from toyrec.explain import writer
from toyrec.extract.schema import PreferenceForm
from toyrec.pipeline import recommend
from toyrec.systems import SYSTEMS

OUT = ROOT / "data" / "training" / "writer_distil_v1"
SRC = ROOT / "data" / "training" / "extractor_distil_v4_si"
SEED = 42
LOCAL_ENGLISH = {"train": 700, "valid": 80}          # English requests also answered from local-language evidence
TEACHER_SYSTEM = writer.INSTRUCTIONS + """

Style rules (follow all of them):
- 2 or 3 sentences, 30 to 70 words in total, plain English.
- Every sentence either states facts listed for the product (name or kind of toy, category, recommended age, price,
  rating) exactly as listed, or reports what one review quote says and cites it like [R1]. Stay close to the quote's
  own words; translate a quote that is not in English faithfully.
- Do not judge or promise: no "perfect", "ideal", "great choice", "will love", "fits your budget" or similar, unless a
  quote says it, and then report it as what the reviewer says.
- Do not turn the parent's wishes into facts about the product. Mention the child's age or the budget only if you
  need them, and never state a price or an age range that is not listed.
- If a quote is negative or irrelevant, do not use it. Cite at least one quote."""


class _Expl(BaseModel):
    text: str


def rows(split: str) -> list[dict]:
    """Training requests for this dataset: (text, form, language tag)."""
    out, rng = [], random.Random(SEED)
    for line in (SRC / f"{split}.jsonl").open():
        r = json.loads(line)
        if not (r.get("distilled") or r.get("translated")):
            continue                                     # template and paraphrased rows are not realistic requests
        text = r["messages"][1]["content"]
        form = json.loads(r["messages"][2]["content"])
        out.append({"text": text, "form": form, "lang": r.get("translated") or "english"})
    english = [r for r in out if r["lang"] == "english"]
    if DATASET == "amazon":
        return english
    rng.shuffle(english)
    return [r for r in out if r["lang"] != "english"] + english[:LOCAL_ENGLISH[split]]


def evidence_for(row: dict) -> dict | None:
    system = replace(SYSTEMS["M_rules_final"], extractor="gold")
    res = recommend(row["text"], system, gold=row["form"])
    items = [(a, e) for a, e in res.explanations.items() if e.get("evidence")]
    if not items:
        return None
    pick = int(hashlib.sha256(row["text"].encode()).hexdigest(), 16) % len(items)
    asin, e = items[pick]
    return {"asin": asin, "facts": e["facts"], "quotes": e["evidence"]}


def problems_of(text: str, row: dict, ev: dict) -> list[str]:
    """Rule check (numbers, price, ages, citations) and constraint-claim rule: the deterministic checks."""
    form = PreferenceForm(**row["form"])
    return (writer.check(text, ev["facts"], ev["quotes"], row["text"], form)
            or writer.constraint_problems(text, ev["facts"], ev["quotes"]))


def nli_min(text: str, ev: dict) -> float:
    """Lowest sentence-level entailment probability the verifier gives the answer (recorded, not used as a filter:
    in a trial the verifier rejected two thirds of faithful teacher answers)."""
    scored = writer.nli_sentences(text, ev["facts"], ev["quotes"])
    return round(min((p for _, p in scored), default=0.0), 4)


def ask(row: dict, ev: dict, feedback: list[str] | None = None) -> str | None:
    user = f"Parent request: {row['text']}\n\n{writer.evidence_block(ev['facts'], ev['quotes'])}"
    if feedback:
        user += ("\n\nYour previous answer was rejected by the automatic checks (" + "; ".join(feedback)[:300]
                 + "). Write it again, closer to the listed facts and the quotes.")
    try:
        out, _ = llm.parse(load("llm")["comparison_model"], TEACHER_SYSTEM, user, _Expl, purpose="writer_distil",
                           effort=load("llm")["effort"]["comparison"], max_tokens=1000)
        return " ".join(out.text.split())
    except Exception:  # noqa: BLE001 - a failed call is a dropped row, counted in the report
        return None


def write(split: str, limit: int | None, workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"raw_{DATASET}_{split}.jsonl"
    done = {json.loads(line)["text"] for line in path.open()} if path.exists() else set()
    todo = [r for r in rows(split) if r["text"] not in done][:limit]
    print(f"{DATASET} {split}: {len(done)} done, {len(todo)} to write")
    prepared = []
    for r in todo:                                         # retrieval and evidence selection (local, fast)
        ev = evidence_for(r)
        if ev is not None:
            prepared.append((r, ev))
    with path.open("a") as f:
        for i in range(0, len(prepared), 64):
            chunk = prepared[i:i + 64]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                first = list(ex.map(lambda it: ask(*it), chunk))
            bad = []
            results = []
            for (r, ev), text in zip(chunk, first, strict=True):
                p = ["no answer"] if not text else problems_of(text, r, ev)
                results.append([r, ev, text, p, 1])
                if p:
                    bad.append(len(results) - 1)
            with ThreadPoolExecutor(max_workers=workers) as ex:     # one rewrite with the reasons
                second = list(ex.map(lambda it: ask(it[0], it[1], it[3]), [results[j] for j in bad]))
            for j, text in zip(bad, second, strict=True):
                r, ev = results[j][0], results[j][1]
                results[j][2:] = [text, ["no answer"] if not text else problems_of(text, r, ev), 2]
            for r, ev, text, p, tries in results:
                f.write(json.dumps({"text": r["text"], "form": r["form"], "lang": r["lang"], "dataset": DATASET,
                                    "asin": ev["asin"], "facts": ev["facts"], "quotes": ev["quotes"], "answer": text,
                                    "problems": p, "tries": tries,
                                    "nli_min": nli_min(text, ev) if text and not p else None}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {min(i + 64, len(prepared))}/{len(prepared)}")


def merge() -> None:
    report = {"seed": SEED, "teacher": load("llm")["comparison_model"], "source_requests": str(SRC.relative_to(ROOT)),
              "checks": "rule check and constraint-claim rule as at chat time; NLI verdict recorded only", "sets": {}}
    for split in ("train", "valid"):
        out = []
        for path in sorted(OUT.glob(f"raw_*_{split}.jsonl")):
            raw = [json.loads(line) for line in path.open()]
            kept = [r for r in raw if r["answer"] and not r["problems"]]
            report["sets"][path.stem] = {"written": len(raw), "kept": len(kept), "kept_after_rewrite": sum(r["tries"] == 2 for r in kept),
                                         "kept_passing_nli": sum((r.get("nli_min") or 0) >= load("explain")["claim_check"]["nli"]["min_entail"] for r in kept),
                                         "by_language": {k: sum(r["lang"] == k for r in kept) for k in sorted({r["lang"] for r in raw})}}
            for r in kept:
                user = f"Parent request: {r['text']}\n\n{writer.evidence_block(r['facts'], r['quotes'])}"
                out.append({"messages": [{"role": "system", "content": writer.INSTRUCTIONS}, {"role": "user", "content": user},
                                         {"role": "assistant", "content": r["answer"]}],
                            "dataset": r["dataset"], "lang": r["lang"], "asin": r["asin"]})
        random.Random(SEED).shuffle(out)
        with (OUT / f"{split}.jsonl").open("w") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        report[f"{split}_rows"] = len(out)
    (OUT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--merge", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.merge:
        merge()
        return
    for split in ("valid", "train"):
        write(split, args.limit, args.workers)


if __name__ == "__main__":
    main()
