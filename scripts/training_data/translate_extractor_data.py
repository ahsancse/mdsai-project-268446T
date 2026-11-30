#!/usr/bin/env python
"""Add Sinhala and Singlish versions of training requests, so the reader also meets the languages of Lamaa World's
real customers (the chat study found mostly Singlish and Sinhala; the training data was English).

    python scripts/training_data/translate_extractor_data.py --src data/training/extractor_distil_v3 --out data/training/extractor_distil_v4_si \
        --n-train 900 --n-valid 100
A seeded sample of rows (half to Sinhala script, half to Singlish = Sinhala in Latin letters) is rewritten by the
teacher model; the gold form is unchanged (interests stay short English topics, as the annotation guidelines ask for
Sinhala requests). Every rewrite is fact-checked - the age and the budget must still appear as the same numbers - and
must share no content 3-gram with any evaluation request (development, held-out test, Lamaa-style); failures are
dropped. The output folder holds the source rows plus the accepted rewrites (flag "translated"), ready for
scripts/training/train_extractor.py. The style guide below describes the register in general terms; no evaluation
request and no customer message is shown to the model.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from pydantic import BaseModel

from toyrec import llm
from toyrec.config import ROOT, load
from toyrec.eval import leakage

SYSTEM = """You rewrite customer messages to a Sri Lankan toy store into {lang}, the way real customers type on \
WhatsApp. Keep every fact exactly: the child's age (same number), the budget (same amount in rupees, digits), what \
the child likes, the kind of toy and any 'no ...' constraint. Do not add or drop facts. Return one rewrite per id.
{style}"""
STYLES = {
    "sinhala": ("Sinhala script",
                "Write in Sinhala script. Everyday spoken Sinhala, casual, short sentences. Product words may stay in "
                "English or be written in Sinhala letters (කාර්, ජීප්, බයික්). Numbers stay as digits."),
    "singlish": ("Singlish (Sinhala written in Latin letters)",
                 "Write Sinhala in Latin letters with the loose, inconsistent spelling people use on phones (awurudu / "
                 "aurudu, puthata, duwata, babata, ekak, oni, thiyanawada, monawada honda, 'N ta adu' for under N), mixed "
                 "with English words for products. Short, direct, little punctuation. Numbers stay as digits."),
}


class Rewrite(BaseModel):
    id: int
    text: str


class Rewrites(BaseModel):
    rewrites: list[Rewrite]


def numbers(text: str) -> set[float]:
    out = set()
    for m in re.finditer(r"(\d[\d,]*\.?\d*)\s*(k\b)?", text.lower()):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        out.add(v * 1000 if m.group(2) else v)
    return out


def facts_kept(text: str, gold: dict) -> bool:
    """The age (years, or months for a baby) and the budget must still be readable as numbers in the rewrite."""
    nums = numbers(text)
    age, budget = gold.get("child_age_years"), gold.get("budget_max_lkr")
    if age is not None and not ({age, round(age * 12, 0)} & nums or (age == 0.5 and "1/2" in text)
                                or (age % 1 == 0.5 and {float(int(age))} & nums)):
        return False
    return budget is None or bool({budget, budget / 1000} & nums)


def translate(rows: list[dict], lang: str, model: str, batch: int = 20) -> tuple[list[dict], dict]:
    name, style = STYLES[lang]
    out, stats = [], {"asked": len(rows), "kept": 0, "fact_check_failed": 0, "leak": 0, "missing": 0}
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        listing = "\n".join(f"[{k}] {r['messages'][1]['content']}" for k, r in enumerate(part))
        try:
            res, _ = llm.parse(model, SYSTEM.format(lang=name, style=style), listing, Rewrites,
                               purpose="translate_training", effort="low", max_tokens=8000)
        except llm.LLMFailure as e:
            print(f"batch {i // batch}: {e}")
            stats["missing"] += len(part)
            continue
        got = {x.id: " ".join(x.text.split()) for x in res.rewrites}
        for k, r in enumerate(part):
            t = got.get(k)
            gold = json.loads(r["messages"][2]["content"])
            if not t:
                stats["missing"] += 1
            elif not facts_kept(t, gold):
                stats["fact_check_failed"] += 1
            elif leakage.leaks(t, 3):
                stats["leak"] += 1
            else:
                new = json.loads(json.dumps(r))
                new["messages"][1]["content"] = t
                new["translated"] = lang
                out.append(new)
                stats["kept"] += 1
        print(f"{lang}: {min(i + batch, len(rows))}/{len(rows)}", flush=True)
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/training/extractor_distil_v3")
    ap.add_argument("--out", default="data/training/extractor_distil_v4_si")
    ap.add_argument("--n-train", type=int, default=900)
    ap.add_argument("--n-valid", type=int, default=100)
    args = ap.parse_args()
    if Path(args.out).parts[:1] == ("eval",):
        raise SystemExit("--out must not point into eval/")
    rng = random.Random(load("extractor")["seed"])
    model = load("llm")["comparison_model"]                      # the project's offline teacher for training data
    src, out = ROOT / args.src, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    report = {"src": args.src, "teacher": model, "seed": load("extractor")["seed"]}
    for split, n in (("train", args.n_train), ("valid", args.n_valid)):
        rows = [json.loads(line) for line in (src / f"{split}.jsonl").open()]
        pick = rng.sample(rows, n)
        half = n // 2
        added = []
        for lang, part in (("sinhala", pick[:half]), ("singlish", pick[half:])):
            new, stats = translate(part, lang, model)
            added += new
            report[f"{split}_{lang}"] = stats
        both = rows + added
        rng.shuffle(both)
        with (out / f"{split}.jsonl").open("w") as f:
            for r in both:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        report[f"{split}_rows"] = {"source": len(rows), "added": len(added), "total": len(both)}
    (out / "translate_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
