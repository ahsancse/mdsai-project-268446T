"""Rule-based preference extractor: the no-model baseline and the fallback when a model fails."""
from __future__ import annotations

import re

from ..config import load
from .schema import PreferenceForm

NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "eleven": 11, "twelve": 12, "a": 1}
_NUM = r"(\d+(?:\.\d+)?|" + "|".join(NUM_WORDS) + r")"

AGE_PATTERNS = [
    (re.compile(_NUM + r"\s*(?:-|\s)?\s*(?:months?|mos?|mths?)\b(?:\s*old)?", re.I), 1 / 12),
    (re.compile(_NUM + r"\s*(?:-|\s)?\s*(?:years?|yrs?|y/?o|yo)\b", re.I), 1.0),
    (re.compile(r"\b(?:age[ds]?|turning|turns|aged)\s*" + _NUM + r"\b", re.I), 1.0),
    (re.compile(r"\b" + _NUM + r"(?:st|nd|rd|th)\s+birthday", re.I), 1.0),
    (re.compile(r"\b(?:son|daughter|kid|child|boy|girl|nephew|niece|grandson|granddaughter|he|she|duwa|putha)\s*(?:is|'s|who is|who's)\s+(?:just\s+|now\s+|almost\s+|nearly\s+)?" + _NUM + r"\b(?![\d,]*\s*(?:k\b|rs|lkr|rupees))", re.I), 1.0),
]
AGE_WORDS = {"newborn": 0.25, "infant": 0.5, "baby": 0.75, "toddler": 2.0, "preschooler": 4.0, "tween": 11.0}

BUDGET_PATTERNS = [
    re.compile(r"\b(?:rs\.?|lkr|rupees?)\s*(\d[\d,]*(?:\.\d+)?)\s*(k)?\b", re.I),
    re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\s*(k)?\s*(?:rs\b\.?|lkr\b|rupees?\b|/-)", re.I),
    re.compile(r"(?:under|below|less than|max(?:imum)?|budget(?: is| of)?|up to|within)\s*(?:rs\.?|lkr)?\s*(\d[\d,]*(?:\.\d+)?)\s*(k)?\b", re.I),
]
USD_PATTERN = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)|\b(\d[\d,]*(?:\.\d+)?)\s*(?:usd|dollars)\b", re.I)

TYPE_KEYWORDS = {
    "building": ["lego", "building block", "blocks", "construction", "magnetic tiles", "bricks", "duplo"],
    "vehicles": ["car", "cars", "truck", "trucks", "vehicle", "train", "remote control", "rc ", "racing", "bike",
                 "scooter", "tricycle", "digger", "excavator"],
    "dolls": ["doll", "dolls", "barbie", "dollhouse"],
    "plush": ["plush", "soft toy", "stuffed", "teddy", "cuddly"],
    "arts_crafts": ["art", "craft", "drawing", "painting", "colouring", "coloring", "crayons", "bead", "sticker"],
    "puzzles": ["puzzle", "jigsaw"],
    "games": ["board game", "card game", "family game", "game night", "games"],
    "stem": ["stem", "science", "coding", "robot", "experiment", "educational", "learning", "math", "maths",
             "alphabet", "counting", "montessori"],
    "pretend_play": ["pretend", "kitchen set", "doctor kit", "dress up", "costume", "role play", "puppet"],
    "outdoor": ["outdoor", "garden", "sports", "ball", "sand", "water play", "swing"],
    "baby_toddler": ["rattle", "teether", "stacking", "sensory", "shape sorter", "push toy", "activity cube"],
    "figures": ["action figure", "figures", "playset", "dinosaur figures", "figurine"],
    "electronics": ["walkie talkie", "camera", "tablet", "electronic"],
}
INTEREST_WORDS = ["cars", "trucks", "trains", "dinosaurs", "animals", "space", "robots", "music", "art", "drawing",
                  "science", "building", "puzzles", "dolls", "princess", "unicorns", "superheroes", "ocean",
                  "farm", "cooking", "reading", "math", "letters", "numbers", "coding", "sports", "football",
                  "cricket", "magic", "horses", "construction", "planes", "boats", "fairies", "bugs", "nature"]
INTEREST_ALIASES = {"car": "cars", "truck": "trucks", "train": "trains", "dinosaur": "dinosaurs", "dino": "dinosaurs",
                    "dinos": "dinosaurs", "animal": "animals", "robot": "robots", "unicorn": "unicorns",
                    "superhero": "superheroes", "plane": "planes", "aeroplane": "planes", "airplane": "planes",
                    "boat": "boats", "fairy": "fairies", "bug": "bugs", "insects": "bugs", "maths": "math",
                    "lego": "building", "blocks": "building", "horse": "horses", "space ": "space"}
AVOID_PATTERNS = {
    "small_parts": re.compile(r"(no|without|avoid|nothing with|not?)\s+(?:any\s+)?(small|tiny)\s+(parts|pieces)|choking|puts everything in (?:his|her|their) mouth", re.I),
    "batteries": re.compile(r"(no|without|avoid|nothing with|don'?t want|hate)\s+(?:any\s+)?batter(y|ies)|battery[- ]free|no electronics", re.I),
    "noise": re.compile(r"(not too|no|without|avoid|not)\s+(?:\w+\s+)?(loud|noisy|noise)|quiet", re.I),
    "screens": re.compile(r"(no|without|avoid|not)\s+(?:\w+\s+)?(screens?|apps?|tablets?|phone)|screen[- ]free", re.I),
    "mess": re.compile(r"(no|without|avoid|not)\s+(?:\w+\s+)?(mess|messy|slime|glitter|paint)|mess[- ]free", re.I),
}


def _num(tok: str) -> float:
    tok = tok.lower()
    return float(NUM_WORDS[tok]) if tok in NUM_WORDS else float(tok.replace(",", ""))


def extract_age(text: str) -> float | None:
    for pat, scale in AGE_PATTERNS:
        m = pat.search(text)
        if m:
            age = _num(m.group(1)) * scale
            if 0 <= age <= 16:
                return round(age, 2)
    low = text.lower()
    for w, age in AGE_WORDS.items():
        if re.search(rf"\b{w}\b", low):
            return age
    return None


def extract_budget(text: str) -> float | None:
    for i, pat in enumerate(BUDGET_PATTERNS):
        m = pat.search(text)
        if m:
            val = _num(m.group(1)) * (1000 if m.group(2) else 1)
            if i < 2 or val >= 100:             # explicit Rs/LKR marker: trust it; bare "under N": ignore ages/quantities
                return val
    m = USD_PATTERN.search(text)
    if m:
        return _num(m.group(1) or m.group(2)) * load("retrieval")["currency"]["lkr_per_usd"]
    return None


def extract_type(text: str) -> str | None:
    low = f" {text.lower()} "
    best, best_pos = None, len(low)
    for t, kws in TYPE_KEYWORDS.items():
        for kw in kws:
            pos = low.find(kw if kw.endswith(" ") else f"{kw}")
            if 0 <= pos < best_pos and re.search(rf"\b{re.escape(kw.strip())}\b", low):
                best, best_pos = t, pos
    return best


def extract_interests(text: str) -> list[str]:
    low = text.lower()
    found = []
    for w in INTEREST_WORDS:
        if re.search(rf"\b{w}\b", low):
            found.append(w)
    for alias, canon in INTEREST_ALIASES.items():
        if re.search(rf"\b{alias.strip()}\b", low) and canon not in found:
            found.append(canon)
    return found[:4]


def extract_avoid(text: str) -> list[str]:
    return sorted(k for k, pat in AVOID_PATTERNS.items() if pat.search(text))


def extract(text: str) -> PreferenceForm:
    return PreferenceForm(child_age_years=extract_age(text), budget_max_lkr=extract_budget(text),
                          interests=extract_interests(text), product_type=extract_type(text),
                          avoid=extract_avoid(text))
