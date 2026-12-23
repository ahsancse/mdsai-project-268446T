#!/usr/bin/env python
"""Model reader training requests for the Sri Lankan context (round 10, configs/round10.yaml).

    python scripts/training_data/make_local_extractor_data.py            # writes data/training/extractor_local_v5/
    python scripts/training_data/make_local_extractor_data.py --dry-run  # prints the plan and two prompts, no API call

The rows of round 7 were English requests rewritten into Sinhala and Singlish, so they kept English sentence shapes.
Here each request is written from scratch for a seed product and a specification drawn from a seeded grid:

- seed product: from the local-context catalogue (prices in rupees) or the Amazon research catalogue (price converted),
  so the vocabulary covers both;
- language: Singlish, Sinhala script, a mix of the two, or Sri Lankan English;
- length band, and which facts the customer states: the child's age (inside the product's age range), a budget
  (a round amount at or above the price), something to avoid.

The teacher model writes the message, a second call labels it with the label guide of the comparison reader (interests
and product type in English), and a row is kept only if
  1. the label agrees with the specification (the same age and the same budget whenever they were to be stated),
  2. the script matches the language asked for,
  3. it shares no distinctive wording with any evaluation request (Latin 3-grams of content words, and for Sinhala
     script 3-grams of whole words).
The register is described to the teacher in general terms and with the most frequent function words of the store's
aggregate language profile (data/local/style_profile.json: word counts only). No customer message and no evaluation
request is shown to the model. The accepted rows are merged with the base set and shuffled.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re

import pandas as pd
from pydantic import BaseModel

from toyrec import llm
from toyrec.config import EVAL, REQUEST_FILES, ROOT, load
from toyrec.eval import leakage
from toyrec.extract.llm import SYSTEM as LABEL_SYSTEM
from toyrec.extract.schema import PreferenceForm
from toyrec.extract.slm import SYSTEM_PROMPT

SINHALA = re.compile(r"[\u0D80-\u0DFF]")
WRITE_SYSTEM = """You write messages that customers send to a toy store in Sri Lanka when they want advice on what to \
buy for a child. For each numbered job you get a product that would be a good answer, and a specification. Write ONE \
message from a customer for whom this product would fit. Never name the product or its brand; describe the child and \
what the child likes instead.

Follow the specification exactly:
- language: the language and script of the message (described below);
- words: the length band;
- age: if given, state exactly this age of the child (in years, or in months for a baby); if "none", do not mention any age;
- budget: if given, state exactly this amount in rupees as digits (forms such as 2500, Rs 2500, 2500/=, 2.5k are \
fine); if "none", do not mention money;
- avoid: if given, say that the customer does not want this; if "none", state no such constraint.
Vary who the child is (son, daughter, baby, niece, nephew, grandchild, a friend's child, a birthday or a gift), the \
order of the facts and the tone. People type quickly on phones: little punctuation, lower case, occasional typos.

Languages:
- singlish: Sinhala written in Latin letters with the loose, inconsistent spelling people use on phones (awurudu / \
aurudu / awrudu, puthata, duwata, babata, ekak, oni / one / ona, thiyanawada / tiyenawada, monawada honda), mixed with \
English words for products. Common function words in this store's messages: {words}.
- sinhala: Sinhala script, everyday spoken Sinhala, casual. Product words may stay in English or be written in \
Sinhala letters. Numbers as digits.
- mixed: one message that mixes Sinhala script and Latin letters (Singlish or English words), as people do.
- sl_english: Sri Lankan English, informal, possibly with one or two Sinhala words in Latin letters.
Length bands: short = 3 to 8 words, medium = 9 to 20 words, long = 21 to 40 words. A short message is a fragment, as \
in a chat: it states only what the specification asks for.
Return one message per job id."""
AVOIDS = ["small parts", "batteries", "noise", "screens", "mess", "sharp edges"]
BANDS = {"short": (3, 8), "medium": (9, 20), "long": (21, 40)}


class Message(BaseModel):
    id: int
    text: str


class Messages(BaseModel):
    messages: list[Message]


class Labeled(BaseModel):
    id: int
    form: PreferenceForm


class Labels(BaseModel):
    labels: list[Labeled]


def pick(rng: random.Random, shares: dict) -> str:
    return rng.choices(list(shares), weights=list(shares.values()))[0]


def seeds(n: int, cfg: dict, rng: random.Random) -> list[dict]:
    """n seed products with a price in rupees and an age range, drawn from the two catalogues."""
    rate = load("retrieval")["currency"]["lkr_per_usd"]
    out = []
    for name, k in (("local", round(n * cfg["seeds_local_share"])), ("amazon", n - round(n * cfg["seeds_local_share"]))):
        p = pd.read_parquet(ROOT / "data" / name / "processed" / "products.parquet")
        p = p[p["age_min_years"].notna()]
        for r in p.sample(k, replace=k > len(p), random_state=rng.randrange(10 ** 6)).itertuples():
            lkr = getattr(r, "price_lkr", None)
            if lkr is None or (isinstance(lkr, float) and math.isnan(lkr)):
                lkr = None if r.price != r.price else r.price * rate
            hi = r.age_max_years if r.age_max_years == r.age_max_years else r.age_min_years + 4
            out.append({"title": r.title[:110], "subcategory": r.subcategory, "age_lo": float(r.age_min_years),
                        "age_hi": float(max(hi, r.age_min_years)), "price_lkr": lkr})
    rng.shuffle(out)
    return out


def specify(seed: dict, cfg: dict, rng: random.Random) -> dict:
    """What the customer states: language, length, and an age and a budget consistent with the seed product."""
    spec = {"language": pick(rng, cfg["language_share"]), "words": pick(rng, cfg["length_share"]), "age": None,
            "budget": None, "avoid": None}
    if rng.random() < cfg["p_age"]:
        lo, hi = seed["age_lo"], min(seed["age_hi"], 14)
        if lo < 1:
            spec["age"] = rng.choice([0.5, 0.75, 1.0]) if hi >= 1 else 0.5
        else:
            spec["age"] = float(rng.randint(math.ceil(lo), max(math.ceil(lo), math.floor(hi))))
    if seed["price_lkr"] and rng.random() < cfg["p_budget"]:
        step = 500 if seed["price_lkr"] < 10000 else 1000 if seed["price_lkr"] < 30000 else 5000
        spec["budget"] = float(math.ceil(seed["price_lkr"] * rng.choice([1.0, 1.15, 1.4]) / step) * step)
    if rng.random() < cfg["p_avoid"]:
        spec["avoid"] = rng.choice(AVOIDS)
    return spec


def job(i: int, seed: dict, spec: dict) -> str:
    age = "none" if spec["age"] is None else (f"{spec['age'] * 12:g} months" if spec["age"] < 1 else f"{spec['age']:g} years")
    budget = "none" if spec["budget"] is None else f"{spec['budget']:.0f} rupees"
    return (f"[{i}] product: {seed['title']} | {seed['subcategory']} || language: {spec['language']} | words: {spec['words']} | "
            f"age: {age} | budget: {budget} | avoid: {spec['avoid'] or 'none'}")


def script_ok(text: str, language: str) -> bool:
    si = len(SINHALA.findall(text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if language == "sinhala":
        return si > latin
    if language == "mixed":
        return si >= 3 and latin >= 3
    return si == 0


def eval_word_ngrams(n: int = 3) -> frozenset:
    """Whole-word n-grams of every evaluation request (catches copied Sinhala-script phrases, which the Latin-only
    content-word check cannot see)."""
    out = set()
    for name in REQUEST_FILES.values():
        path = EVAL / "queries" / name
        if path.exists():
            for line in path.open():
                w = json.loads(line)["text"].lower().split()
                out |= {tuple(w[i:i + n]) for i in range(len(w) - n + 1) if any(SINHALA.search(x) for x in w[i:i + n])}
    return frozenset(out)


def accept(text: str, form: PreferenceForm, spec: dict, sinhala_grams: frozenset) -> str:
    """'' if the row is kept, else the reason it is dropped."""
    if not script_ok(text, spec["language"]):
        return "script"
    if spec["age"] is not None and (form.child_age_years is None or abs(form.child_age_years - spec["age"]) > 0.05):
        return "age_mismatch"
    if spec["budget"] is not None and (form.budget_max_lkr is None or abs(form.budget_max_lkr - spec["budget"]) > 1):
        return "budget_mismatch"
    w = text.lower().split()
    if leakage.leaks(text, 3) or {tuple(w[i:i + 3]) for i in range(len(w) - 2)} & sinhala_grams:
        return "leak"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    r10 = load("round10")
    cfg = r10["data"]
    out = ROOT / cfg["out"]
    if out.parts[-2:-1] == ("queries",) or "eval" in out.relative_to(ROOT).parts[:1]:
        raise SystemExit("the output must not point into eval/")
    rng = random.Random(r10["seed"])
    model = load("llm")["comparison_model"]                         # the project's offline teacher for training data
    profile = json.loads((ROOT / cfg["profile"]).read_text())
    words = profile["frequent_words"]
    if isinstance(words, str):
        words = re.findall(r"'([^']+)'", words)
    hint = ", ".join(w for w in words if not SINHALA.search(w))[:400]
    system = WRITE_SYSTEM.format(words=hint)
    n = cfg["n_train"] + cfg["n_valid"]
    todo = [(s, specify(s, cfg, rng)) for s in seeds(n, cfg, rng)]
    if args.dry_run:
        print(system, "\n")
        print("\n".join(job(i, s, sp) for i, (s, sp) in enumerate(todo[:8])))
        print(pd.Series([sp["language"] for _, sp in todo]).value_counts().to_dict(),
              pd.Series([sp["words"] for _, sp in todo]).value_counts().to_dict())
        return
    grams = eval_word_ngrams()
    rows, stats = [], {"asked": n, "kept": 0, "missing": 0, "script": 0, "age_mismatch": 0, "budget_mismatch": 0, "leak": 0}
    for i in range(0, n, args.batch):
        part = todo[i:i + args.batch]
        try:
            msgs, _ = llm.parse(model, system, "\n".join(job(k, s, sp) for k, (s, sp) in enumerate(part)), Messages,
                                purpose="local_reader_write", effort="low", max_tokens=8000)
            texts = {m.id: " ".join(m.text.split()) for m in msgs.messages if m.text.strip()}
            labels, _ = llm.parse(model, LABEL_SYSTEM + "\nYou will get several numbered messages; return a form for each id.",
                                  "\n".join(f"{k}: {t}" for k, t in sorted(texts.items())), Labels,
                                  purpose="local_reader_label", effort="low", max_tokens=12000)
        except llm.LLMFailure as e:
            print(f"batch {i // args.batch} failed: {e}")
            stats["missing"] += len(part)
            continue
        forms = {x.id: x.form for x in labels.labels}
        for k, (_, sp) in enumerate(part):
            if k not in texts or k not in forms:
                stats["missing"] += 1
                continue
            why = accept(texts[k], forms[k], sp, grams)
            if why:
                stats[why] += 1
                continue
            stats["kept"] += 1
            rows.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": texts[k]},
                                      {"role": "assistant", "content": forms[k].model_dump_json()}],
                         "local_modelled": sp["language"], "length": sp["words"]})
        print(f"{min(i + args.batch, n)}/{n} asked, {stats['kept']} kept, ${llm.spent_usd():.2f}", flush=True)
    rng.shuffle(rows)
    n_val = round(len(rows) * cfg["n_valid"] / n)
    base = ROOT / cfg["base"]
    out.mkdir(parents=True, exist_ok=True)
    report = {"base": cfg["base"], "teacher": model, "seed": r10["seed"], "new": stats,
              "kept_by_language": pd.Series([r["local_modelled"] for r in rows]).value_counts().to_dict(),
              "kept_by_length": pd.Series([r["length"] for r in rows]).value_counts().to_dict(),
              "median_words": float(pd.Series([len(r["messages"][1]["content"].split()) for r in rows]).median())}
    for split, extra in (("valid", rows[:n_val]), ("train", rows[n_val:])):
        both = [json.loads(line) for line in (base / f"{split}.jsonl").open()] + extra
        rng.shuffle(both)
        with (out / f"{split}.jsonl").open("w") as f:
            for r in both:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        report[f"{split}_rows"] = {"base": len(both) - len(extra), "added": len(extra), "total": len(both)}
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=1, ensure_ascii=False))
    for r in rows[:8]:
        print(" ", r["local_modelled"], "|", r["messages"][1]["content"], "->", r["messages"][2]["content"])


if __name__ == "__main__":
    main()
