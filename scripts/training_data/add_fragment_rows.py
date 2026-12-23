#!/usr/bin/env python
"""Add follow-up fragments to the reader's training data (round 10b; no model, no API).

    python scripts/training_data/add_fragment_rows.py        # data/training/extractor_local_v5 -> ..._v5b

In a chat most messages after the first are fragments: "under 4000", "awurudu 6", "බැටරි නැති ඒවා". The modelled
requests of round 10 always describe a child and what the child likes, so a reader trained on them fills in interests
for a fragment that states none, and the chat then replaces the topic of the conversation. This script composes
fragments from fixed phrase lists in English, Singlish and Sinhala script, with seeded ages, budgets and constraints;
the form of a fragment holds only what the fragment states (no interests, no product type). Rows that share wording
with an evaluation request are dropped. The fragments are merged with the source set and shuffled.
"""
from __future__ import annotations

import json
import random

from toyrec.config import ROOT, load
from toyrec.eval import leakage
from toyrec.extract.slm import SYSTEM_PROMPT

SRC, OUT = "data/training/extractor_local_v5", "data/training/extractor_local_v5b"
N_TRAIN, N_VALID = 420, 42
BUDGET = {
    "english": ["under {b}", "below {b}", "budget {b}", "max {b}", "under Rs {b}", "{b} or less", "something under {b}",
                "can you show ones under {b}", "my budget is {b}", "less than {b} please", "within {b}", "Rs {b} max"],
    "singlish": ["{b}ta adu", "{b} ta adu ewa", "budget eka {b}", "Rs {b} ta aduwen", "{b}ta adu ewa pennanna", "{b}ta wada adu",
                 "{b} ta adu ekak", "budget {b} witharai", "{b}k athule", "{b} ta adu toys", "mila {b} ta adu"],
    "sinhala": ["රු {b}ට අඩු", "{b}ට අඩු ඒවා", "බජට් එක {b}", "රුපියල් {b}ට අඩුවෙන්", "{b}ට අඩු එකක්", "රු. {b} ඇතුළත",
                "{b}ට වඩා අඩු ඒවා පෙන්නන්න", "මිල {b}ට අඩු"],
}
AGE = {
    "english": ["he is {a}", "she is {a}", "for a {a} year old", "{a} years old", "age {a}", "she's {a} now", "it is for a {a} yr old",
                "the child is {a}", "my son is {a}", "my daughter is {a}"],
    "singlish": ["awurudu {a}", "eyata awurudu {a}", "{a} yi", "awurudu {a}yi", "puthata awurudu {a}", "duwata awurudu {a}yi",
                 "wayasa {a}", "lamayata awurudu {a}k", "aurudu {a}", "babata awurudu {a}"],
    "sinhala": ["අවුරුදු {a}", "එයාට අවුරුදු {a}යි", "අවුරුදු {a}යි", "පුතාට අවුරුදු {a}", "දුවට අවුරුදු {a}යි", "වයස {a}",
                "දරුවාට අවුරුදු {a}ක්"],
}
MONTHS = {"english": ["{m} months old", "baby is {m} months", "{m} month old baby"], "singlish": ["masa {m}", "babata masa {m}", "masa {m}k"],
          "sinhala": ["මාස {m}", "බබාට මාස {m}යි", "මාස {m}ක්"]}
AVOID = {
    "batteries": {"english": ["no batteries", "without batteries please", "nothing with batteries"],
                  "singlish": ["battery nathuwa", "battery nathi ewa", "battery epa"], "sinhala": ["බැටරි නැති ඒවා", "බැටරි එපා", "බැටරි නැතුව"]},
    "small_parts": {"english": ["no small parts", "nothing with small pieces", "no tiny parts please"],
                    "singlish": ["podi kalli nathi ewa", "podi parts epa", "small parts nathuwa"],
                    "sinhala": ["පොඩි කෑලි නැති ඒවා", "පොඩි කොටස් එපා"]},
    "noise": {"english": ["not noisy", "no loud toys", "something quiet"], "singlish": ["sadda nathi ewa", "sadde epa", "sadda nathuwa"],
              "sinhala": ["සද්ද නැති ඒවා", "සද්දෙ එපා"]},
    "screens": {"english": ["no screens", "nothing with a screen"], "singlish": ["screen nathi ewa", "screen epa"], "sinhala": ["ස්ක්‍රීන් එපා"]},
}
NOTHING = {"english": ["something else", "cheaper ones", "any others", "show me different ones", "not these", "anything better"],
           "singlish": ["wena ewa", "thawa pennanna", "wena mokak hari", "meewa epa", "aduwen thiyenawada", "thawa monawada thiyenne"],
           "sinhala": ["වෙන ඒවා", "තව පෙන්නන්න", "මේවා එපා", "අඩුවෙන් තියෙනවද", "වෙන මොනවද තියෙන්නේ"]}


def number(b: int, rng: random.Random) -> str:
    return rng.choice([str(b), f"{b:,}", f"{b // 1000}k" if b % 1000 == 0 else str(b), f"{b}/="])


def fragment(rng: random.Random, avoids: tuple) -> tuple[str, dict]:
    lang = rng.choices(["english", "singlish", "sinhala"], weights=[0.3, 0.4, 0.3])[0]
    form = {"child_age_years": None, "budget_max_lkr": None, "interests": [], "product_type": None, "avoid": []}
    kind = rng.choices(["budget", "age", "both", "avoid", "nothing"], weights=[0.34, 0.24, 0.16, 0.14, 0.12])[0]
    parts = []
    if kind in ("budget", "both"):
        b = rng.choice([1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000, 7500, 8000, 10000, 12000, 15000, 20000, 25000, 30000, 50000])
        form["budget_max_lkr"] = float(b)
        parts.append(rng.choice(BUDGET[lang]).format(b=number(b, rng)))
    if kind in ("age", "both"):
        if rng.random() < 0.12:
            m = rng.choice([6, 9])
            form["child_age_years"] = m / 12
            parts.append(rng.choice(MONTHS[lang]).format(m=m))
        else:
            a = rng.randint(1, 12)
            form["child_age_years"] = float(a)
            parts.append(rng.choice(AGE[lang]).format(a=a))
    if kind == "avoid":
        key = rng.choice([k for k in AVOID if k in avoids])
        form["avoid"] = [key]
        parts.append(rng.choice(AVOID[key][lang]))
    if kind == "nothing":
        parts.append(rng.choice(NOTHING[lang]))
    rng.shuffle(parts)
    text = rng.choice([", ", " ", ". "]).join(parts)
    return (text if rng.random() < 0.7 else text.capitalize()), form


def main():
    from toyrec.extract.schema import AVOIDS
    rng = random.Random(load("round10")["seed"])
    seen, rows, leak = set(), [], 0
    while len(rows) < N_TRAIN + N_VALID:
        text, form = fragment(rng, AVOIDS)
        if text in seen:
            continue
        seen.add(text)
        if leakage.leaks(text, 3):
            leak += 1
            continue
        rows.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text},
                                  {"role": "assistant", "content": json.dumps(form, separators=(",", ":"))}], "fragment": True})
    (ROOT / OUT).mkdir(parents=True, exist_ok=True)
    report = {"src": SRC, "seed": load("round10")["seed"], "fragments": len(rows), "dropped_for_leak": leak}
    for split, extra in (("valid", rows[:N_VALID]), ("train", rows[N_VALID:])):
        both = [json.loads(line) for line in (ROOT / SRC / f"{split}.jsonl").open()] + extra
        rng.shuffle(both)
        with (ROOT / OUT / f"{split}.jsonl").open("w") as f:
            for r in both:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        report[f"{split}_rows"] = {"source": len(both) - len(extra), "added": len(extra), "total": len(both)}
    (ROOT / OUT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    for r in rows[:10]:
        print(" ", r["messages"][1]["content"], "->", r["messages"][2]["content"])


if __name__ == "__main__":
    main()
