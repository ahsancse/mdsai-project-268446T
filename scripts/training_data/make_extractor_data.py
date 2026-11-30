#!/usr/bin/env python
"""Generate synthetic (parent request -> preference form) pairs for fine-tuning the small extractor.

Requests are composed from catalogue products and phrase templates, so the gold form is known by
construction. Templates are independent of eval/queries; a leakage check rejects any generated request that
is too similar to an evaluation request (token Jaccard >= 0.6).

    python scripts/training_data/make_extractor_data.py [--n 3000] [--out data/training/extractor]
"""
from __future__ import annotations

import argparse
import json
import random
import re

import numpy as np

from toyrec.catalog import products
from toyrec.config import EVAL, ROOT, load
from toyrec.eval import leakage
from toyrec.extract.slm import SYSTEM_PROMPT

RELATIONS = ["my son", "my daughter", "my nephew", "my niece", "my grandson", "my granddaughter", "my kid",
             "my little one", "my boy", "my girl", "our son", "our daughter", "my duwa", "my putha", "a friend's kid",
             "my baby", "my brother's son", "my sister's daughter", "the birthday boy", "the birthday girl"]
TYPE_WORDS = {
    "building": ["building set", "blocks", "construction toy", "brick set", "magnetic tiles", "stacking blocks"],
    "vehicles": ["toy car", "truck", "train set", "remote control car", "toy vehicle", "race car set", "ride-on"],
    "dolls": ["doll", "dollhouse", "baby doll", "fashion doll"],
    "plush": ["soft toy", "stuffed animal", "plush toy", "teddy"],
    "arts_crafts": ["craft kit", "art set", "colouring kit", "bead kit", "painting set", "sticker book"],
    "puzzles": ["puzzle", "jigsaw", "floor puzzle"],
    "games": ["board game", "card game", "family game", "party game"],
    "stem": ["STEM kit", "science kit", "coding toy", "educational toy", "learning toy", "experiment set"],
    "pretend_play": ["pretend play set", "dress-up costume", "play kitchen", "doctor set", "puppet", "tool set"],
    "outdoor": ["outdoor toy", "garden toy", "sports set", "scooter", "water toy", "ball set"],
    "baby_toddler": ["baby toy", "toddler toy", "activity toy", "sensory toy", "rattle", "push toy"],
    "figures": ["action figure", "figure set", "playset", "animal figures", "dinosaur figures"],
    "electronics": ["walkie talkie", "kids camera", "electronic toy", "karaoke machine"],
}
TOPICS = ["cars", "trucks", "trains", "dinosaurs", "animals", "space", "robots", "music", "art", "science",
          "unicorns", "princess", "superheroes", "ocean", "farm", "cooking", "math", "letters", "coding", "horses",
          "construction", "planes", "magic", "bugs", "nature", "sharks", "dolls", "puzzles", "football", "fairies",
          "mermaids", "pirates", "knights", "monsters", "slime", "drawing", "painting", "building", "lego", "pets"]
AVOID_PHRASES = {
    "small_parts": ["no small parts", "nothing with small pieces", "{rel} still puts things in the mouth", "no choking hazards"],
    "batteries": ["no batteries", "battery-free please", "I don't want anything that needs batteries"],
    "noise": ["nothing too loud", "a quiet toy please", "not noisy"],
    "screens": ["no screens", "no apps or tablets", "screen-free please"],
    "mess": ["nothing messy", "no glitter or slime", "mess-free please"],
}
OPENERS = ["", "Hi, ", "Hello! ", "Good evening, ", "Hi there. ", "Hey, ", "Ayubowan, "]
ASK = ["Looking for", "I need", "Can you suggest", "Please recommend", "Do you have", "I want to buy", "Searching for",
       "Any ideas for", "What do you have for", "Help me find"]
LEAF_TOPICS = {"chemistry": ["science", "chemistry"], "robotics": ["robots", "coding"], "dinosaur": ["dinosaurs"],
               "archaeology": ["dinosaurs", "science"], "magnet": ["science", "magnets"], "geology": ["rocks", "science"],
               "anatomy": ["science", "human body"], "math": ["math", "numbers"], "arithmetic": ["math", "numbers"],
               "drum": ["music"], "piano": ["music"], "guitar": ["music"], "musical": ["music"], "karaoke": ["music", "singing"],
               "letter": ["letters", "reading"], "flash card": ["learning"], "book": ["reading"], "jewelry": ["jewellery making"],
               "drawing": ["drawing"], "coloring": ["colouring"], "paint": ["painting"], "sticker": ["stickers"],
               "bubble": ["bubbles"], "beach": ["beach"], "pool": ["swimming"], "water": ["water play"], "bath": ["bath time"],
               "kitchen": ["cooking"], "cooking": ["cooking"], "medical": ["doctor"], "makeup": ["makeup"], "costume": ["dress up"],
               "money": ["shopping"], "race": ["racing", "cars"], "car": ["cars"], "truck": ["trucks"], "train": ["trains"],
               "excavator": ["construction"], "construction": ["construction"], "tractor": ["farm"], "animal": ["animals"],
               "action figure": ["superheroes"], "creature": ["fantasy creatures"], "electronic pet": ["pets"],
               "walkie": ["walkie talkies"], "dance": ["dancing"], "story": ["stories"], "nature": ["nature"], "meteorology": ["weather"],
               "physics": ["science"], "circuit": ["electronics"], "marble run": ["building"], "magnetic building": ["building"],
               "puzzle": ["puzzles"], "doll": ["dolls"], "plush": ["soft toys"], "stuffed": ["soft toys"], "slot car": ["racing", "cars"]}
GENERIC_LEAVES = {"toys", "toy", "vehicles", "learning & education", "arts & crafts", "kids' electronics", "building toys",
                  "dress up & pretend play", "toy figures & playsets", "baby & toddler toys", "learning", "figures"}
TYPE_TO_SUBCATS = load("taxonomy")["product_types"]
SUBCAT_TO_TYPE = {s: t for t, subs in TYPE_TO_SUBCATS.items() for s in subs}
PRESCHOOL_LEAF = load("taxonomy")["preschool_leaf_types"]
TYPE_TOPIC = {"building": "building", "dolls": "dolls", "plush": "soft toys", "arts_crafts": "crafts", "puzzles": "puzzles",
              "games": "games", "stem": "learning", "pretend_play": "pretend play", "outdoor": "outdoor play",
              "figures": "figures", "vehicles": "cars", "electronics": None, "baby_toddler": None}


def product_type_of(row, style: str) -> str | None:
    if style == "v3" and row.subcategory == "Preschool":
        return PRESCHOOL_LEAF.get(row.leaf_category)
    return SUBCAT_TO_TYPE.get(row.subcategory)


def thing_topic(thing: str, ptype: str | None) -> str | None:
    low = thing.lower()
    for key, topics in LEAF_TOPICS.items():
        if key in low:
            return topics[0]
    return TYPE_TOPIC.get(ptype) if ptype else None


def age_phrase(rng, age):
    if age < 2 and rng.random() < 0.8:
        m = int(round(age * 12))
        return rng.choice([f"{m} months old", f"{m} month old", f"{m}-month-old", f"{m} mths"]), round(m / 12, 2)
    a = int(age)
    return rng.choice([f"{a} years old", f"{a} year old", f"{a}yo", f"{a} yrs", f"{a}-year-old", f"turning {a}",
                       f"aged {a}", f"{a} y/o"]), float(a)


def budget_phrase(rng, lkr):
    n = int(lkr)
    k = f"{n // 1000}k" if n % 1000 == 0 else f"{n:,}"
    return rng.choice([f"under Rs {n:,}", f"budget Rs. {n}", f"max {k}", f"below LKR {n:,}", f"around {n} rupees",
                       f"up to Rs {k}", f"within {n:,}/-", f"less than {n} LKR", f"budget is {k}"])


def interests_of(row, rng, style: str) -> list[str]:
    low = row.title.lower()
    found = [t for t in TOPICS if re.search(rf"\b{t.rstrip('s')}s?\b", low)]
    if style in ("v2", "v3"):
        ctx = f"{row.leaf_category if isinstance(row.leaf_category, str) else ''} {row.title}".lower()
        for key, topics in LEAF_TOPICS.items():
            if key in ctx:
                found += [t for t in topics if t not in found]
    rng.shuffle(found)
    return found[:2]


def leaf_noun(row) -> str | None:
    leaf = (row.leaf_category if isinstance(row.leaf_category, str) else "").split("&")[0].strip().lower()
    if not leaf or leaf in GENERIC_LEAVES or leaf == str(row.subcategory).lower():
        return None
    words = leaf.split()
    if words[-1].endswith("ies"):
        words[-1] = words[-1][:-3] + "y"
    elif words[-1].endswith("s") and not words[-1].endswith("ss"):
        words[-1] = words[-1][:-1]
    noun = " ".join(words)
    return noun + rng_choice_suffix(noun)


def rng_choice_suffix(noun: str) -> str:
    return " set" if noun in {"chemistry", "geology", "physics", "anatomy", "meteorology", "robotics", "magnet", "jewelry"} else ""


def make_example(rng: random.Random, row, style: str = "v2") -> tuple[str, dict]:
    hi = row.age_hi if row.age_hi == row.age_hi else row.age_min_years + 4
    age = rng.uniform(max(row.age_min_years, 0.3), min(hi, 12))
    include_age = rng.random() < 0.9
    a_txt, a_val = age_phrase(rng, age)
    ptype = product_type_of(row, style)
    use_type = ptype is not None and rng.random() < 0.7
    interests = interests_of(row, rng, style) if rng.random() < (0.9 if style in ("v2", "v3") else 0.8) else []
    budget = None
    if rng.random() < 0.55:
        base = (row.price * 300) if row.price == row.price else rng.uniform(1500, 15000)
        budget = float(max(500, int(base * rng.uniform(1.1, 2.0) / 500 + 1) * 500))
    avoid = sorted(rng.sample(list(AVOID_PHRASES), k=rng.choice([1, 1, 2]))) if rng.random() < 0.25 else []
    rel = rng.choice(RELATIONS)

    parts = []
    lead = rng.choice(OPENERS)
    thing = rng.choice(TYPE_WORDS[ptype]) if use_type else rng.choice(["a gift", "a toy", "something", "a present"])
    noun = leaf_noun(row) if style in ("v2", "v3") else None
    if use_type and noun and rng.random() < 0.6:
        thing = rng.choice(["a ", "an " if noun[0] in "aeiou" else "a ", "some ", ""]) + noun
    if style == "v3" and use_type:
        topic = thing_topic(thing, ptype)          # the toy asked for is also a topic (same convention as eval gold)
        if topic and topic not in interests:
            interests = ([topic] + interests)[:3]
    style = rng.randrange(3)
    if style == 0:
        parts.append(f"{lead}{rng.choice(ASK)} {thing} for {rel}" + (f", {a_txt}" if include_age else ""))
    elif style == 1:
        parts.append(f"{lead}{rel.capitalize()} is {a_txt}" if include_age else f"{lead}It's for {rel}")
        parts.append(f"{rng.choice(ASK).lower()} {thing}")
    else:
        parts.append(f"{lead}{thing} for {a_txt + ' ' if include_age else ''}{rel.replace('my ', '').replace('our ', '')}")
    if interests:
        verb = rng.choice(["loves", "is into", "likes", "is obsessed with", "can't get enough of", "is crazy about"])
        parts.append(f"{rng.choice(['he', 'she', 'they'])} {verb} {' and '.join(interests)}")
    if budget is not None:
        parts.append(budget_phrase(rng, budget))
    for a in avoid:
        parts.append(rng.choice(AVOID_PHRASES[a]).format(rel=rel))
    sep = rng.choice([". ", ", ", " - ", ". "])
    text = sep.join(p for p in parts if p).strip()
    text = text + rng.choice([".", "", "!", " please", " thanks"])
    if rng.random() < 0.3:
        text = text.lower()
    gold = {"child_age_years": a_val if include_age else None, "budget_max_lkr": budget,
            "interests": interests, "product_type": ptype if use_type else None, "avoid": avoid}
    return text, gold


def _tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main():
    ap = argparse.ArgumentParser()
    cfg = load("extractor")
    ap.add_argument("--n", type=int, default=cfg["train"]["n_examples"])
    ap.add_argument("--out", default=str(ROOT / "data" / "training" / "extractor"))
    ap.add_argument("--style", choices=["v1", "v2", "v3"], default="v3", help="v1 = round 3a; v2 = leaf nouns + topic map; v3 = + preschool split, toy topic as interest")
    args = ap.parse_args()
    rng = random.Random(cfg["seed"])
    p = products()
    p = p[p["subcategory"].isin(SUBCAT_TO_TYPE) | (np.random.default_rng(cfg["seed"]).random(len(p)) < 0.15)]
    evals = [_tokens(json.loads(line)["text"]) for line in open(EVAL / "queries" / "parent_requests.jsonl")]
    rows, rejected = [], 0
    while len(rows) < args.n:
        text, gold = make_example(rng, p.iloc[rng.randrange(len(p))], args.style)
        t = _tokens(text)
        if any(len(t & e) / len(t | e) >= 0.6 for e in evals) or leakage.leaks(text, 4):
            rejected += 1
            continue
        rows.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                  {"role": "user", "content": text},
                                  {"role": "assistant", "content": json.dumps(gold)}]})
    n_val = int(len(rows) * cfg["train"]["valid_fraction"])
    out = ROOT / args.out if not args.out.startswith("/") else __import__("pathlib").Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, chunk in [("valid", rows[:n_val]), ("train", rows[n_val:])]:
        with open(out / f"{name}.jsonl", "w") as f:
            for r in chunk:
                f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows) - n_val} train / {n_val} valid to {out} (rejected {rejected} for eval overlap)")
    for r in rows[:6]:
        print(" ", r["messages"][1]["content"], "->", r["messages"][2]["content"])


if __name__ == "__main__":
    main()
