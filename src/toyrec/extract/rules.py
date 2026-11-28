"""Rule-based preference extractor: the no-model baseline and the fallback when a model fails."""
from __future__ import annotations

import re

from ..config import load
from .schema import PreferenceForm

NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "eleven": 11, "twelve": 12, "a": 1}
_WORD_NUMS = "|".join(w for w in NUM_WORDS if w != "a")
# The article "a" is not a number: "he is a big Lego fan", "a yo-yo", "for a year" carry no age ...
_NUM = r"(\d+(?:\.\d+)?|" + _WORD_NUMS + r")"
# ... except right before a unit and "old" ("a year old", "a month-old"). \b: no number words inside other words.
_NUM_UNIT = r"\b(\d+(?:\.\d+)?|" + _WORD_NUMS + r"|a(?=[\s-]*(?:months?|mths?|years?|yrs?)[\s-]*old\b))"
_MONTHS = r"\s*(?:-|\s)?\s*(?:months?|mos?|mths?)\b"
_NOT_AGO = r"(?!\s*ago\b)"      # "a month ago", "3 years ago" date an event; they are not the child's age

AGE_PATTERNS = [
    (re.compile(_NUM_UNIT + _MONTHS + _NOT_AGO + r"(?:\s*old)?", re.I), 1 / 12),
    # years, optionally followed by months: "2 years and 3 months" (group 2 holds the months)
    (re.compile(_NUM_UNIT + r"\s*(?:-|\s)?\s*(?:years?|yrs?|y/?o|yo)\b" + _NOT_AGO
                + r"(?:\s*(?:,|and|&)?\s*\b" + _NUM + _MONTHS + _NOT_AGO + r")?", re.I), 1.0),
    (re.compile(r"\b(?:age[ds]?|turning|turns|turned|aged)\s*" + _NUM + r"\b", re.I), 1.0),
    (re.compile(r"\b" + _NUM + r"(?:st|nd|rd|th)\s+birthday", re.I), 1.0),
    (re.compile(r"\b(?:son|daughter|kid|child|boy|girl|nephew|niece|grandson|granddaughter|he|she|duwa|putha)\s*"
                r"(?:is|'s|who is|who's)\s+(?:just\s+|now\s+|almost\s+|nearly\s+)?" + _NUM
                + r"\b(?!\s+of\b)(?![\d,]*\s*(?:k\b|rs|lkr|rupees))", re.I), 1.0),
]
_UNIT_PATTERNS = 2              # AGE_PATTERNS[:2] read "N months" / "N years"
# "has wanted a bike for 6 months" is a duration; "a toy for 6 month old", "for 8yo", "for 5 years boy" are ages.
_FOR_BEFORE = re.compile(r"\bfor\s+(?:the\s+)?(?:last\s+|past\s+)?$", re.I)
_AGE_AFTER = re.compile(r"[\s-]*(?:olds?|bab(?:y|ies)|boys?|girls?|kids?|child(?:ren)?|sons?|daughters?|toddlers?|"
                        r"infants?)\b", re.I)
_ENDS_AS_AGE = re.compile(r"(?:old|y/?o)$", re.I)
# Age words only when no number is given; "baby" last so a stated "toddler"/"preschooler" wins over "baby doll".
AGE_WORDS = {"newborn": 0.25, "infant": 0.5, "toddler": 2.0, "preschooler": 4.0, "tween": 11.0, "baby": 0.75}
# An age word inside a toy or character name does not describe the child: "baby doll", "Baby Shark", "reborn baby".
_NOT_CHILD_BEFORE = r"(?<!reborn[\s-])"
_NOT_CHILD_AFTER = (r"(?![\s-]+(?:dolls?|shark|yoda|alive|born|annabell?e?|animals?|strollers?|prams?|carriages?|"
                    r"clothes)\b)")

_AMOUNT = r"(\d[\d,]*(?:\.\d+)?)\s*(k)?"
# A number followed by a unit is a quantity, not a price: "under 500 pieces", "up to 300-piece", "up to 4 players".
_NOT_QTY = (r"(?![\s-]*(?:pieces?|pcs?|parts?|bricks?|blocks?|cards?|pages?|players?|people|kids|children|"
            r"years?|yrs?|y/?o|months?|mos?|mths?|weeks?|days?|hours?|hrs?|minutes?|mins?|"
            r"cm|mm|m|metres?|meters?|km|ft|feet|foot|inch(?:es)?|kgs?|g|grams?|lbs?|ml)\b)")
BUDGET_PATTERNS = [
    re.compile(r"\b(?:rs\.?|lkr|rupees?)\s*" + _AMOUNT + r"\b", re.I),
    re.compile(r"\b" + _AMOUNT + r"\s*(?:rs\b\.?|lkr\b|rupees?\b|/-)", re.I),
    re.compile(r"(?:under|below|less than|max(?:imum)?|budget(?: is| of)?|up to|within|between)\s*(?:rs\.?|lkr)?\s*"
               + _AMOUNT + r"\b" + _NOT_QTY, re.I),
]
# Upper end of a range right after an amount: "Rs 3000-5000", "Rs 5-6k", "between Rs 2,000 and Rs 4,000".
_RANGE_HI = re.compile(r"\s*(?:/-)?\s*(?:-|\u2013|\u2014|to|and)\s*(?:rs\.?|lkr)?\s*" + _AMOUNT + r"\b" + _NOT_QTY,
                       re.I)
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
_NO_PLURAL = {"electronic", "tablet"}   # "no electronics", "no tablets" state an avoid, not the toy type wanted
INTEREST_WORDS = ["cars", "trucks", "trains", "dinosaurs", "animals", "space", "robots", "music", "art", "drawing",
                  "science", "building", "puzzles", "dolls", "princess", "unicorns", "superheroes", "ocean",
                  "farm", "cooking", "reading", "math", "letters", "numbers", "coding", "sports", "football",
                  "cricket", "magic", "horses", "construction", "planes", "boats", "fairies", "bugs", "nature"]
INTEREST_ALIASES = {"car": "cars", "truck": "trucks", "train": "trains", "dinosaur": "dinosaurs", "dino": "dinosaurs",
                    "dinos": "dinosaurs", "animal": "animals", "robot": "robots", "unicorn": "unicorns",
                    "superhero": "superheroes", "plane": "planes", "aeroplane": "planes", "airplane": "planes",
                    "boat": "boats", "fairy": "fairies", "bug": "bugs", "insects": "bugs", "maths": "math",
                    "lego": "building", "blocks": "building", "horse": "horses", "space ": "space"}
# Negation as a whole word, then at most one filler word that is not "mind" ("does not mind loud toys" is no avoid).
_NEG = r"\b(?:no|not|cannot|without|avoid|nothing with)\s+(?:(?!mind\b)\w+\s+)?"
AVOID_PATTERNS = {
    "small_parts": re.compile(r"\b(no|without|avoid|nothing with|not?)\s+(?:any\s+)?(small|tiny)\s+(parts|pieces)\b"
                              r"|\bchoking|\bputs everything in (?:his|her|their) mouth", re.I),
    "batteries": re.compile(r"\b(no|without|avoid|nothing with|don'?t want|hate)\s+(?:any\s+)?batter(y|ies)"
                            r"|\bbattery[- ]free|\bno electronics", re.I),
    "noise": re.compile(r"\b(?:not too|no|not|cannot|without|avoid)\s+(?:(?!mind\b)\w+\s+)?(?:loud|noisy|noise)"
                        r"|\bquiet", re.I),
    "screens": re.compile(_NEG + r"(?:screens?|screentime|apps?|tablets?|phones?)\b|\bscreen[- ]free", re.I),
    "mess": re.compile(_NEG + r"(?:mess|messes|messy|messiness|slimes?|slimy|glitters?|glittery|paints?|paintings?)\b"
                       r"|\bmess[- ]free", re.I),
}
# "quiet" describing the child ("my son is very quiet and shy") is not a request for quiet toys.
_CHILD_QUIET = re.compile(
    r"\b(?:he|she|son|daughter|boy|girl|kid|child|kids|children)\s*(?:is|'s|are|'re|was)\s+"
    r"(?:(?:very|so|quite|really|pretty|rather|super|a bit|bit|a|the)\s+)*quiet\b(?!\s+time)"
    r"|\bquiet\s*(?:,|and|but)\s*shy\b|\bshy\s*(?:,|and|but)\s*quiet\b"
    r"|\bquiet\s+(?:little\s+)?(?:kid|child|boy|girl|son|daughter|type)\b", re.I)


def _num(tok: str) -> float:
    tok = tok.lower()
    return float(NUM_WORDS[tok]) if tok in NUM_WORDS else float(tok.replace(",", ""))


def _amount(num: str, k: str | None) -> float:
    return _num(num) * (1000 if k else 1)


def extract_age(text: str) -> float | None:
    """Child age in years, or None.

    Every match of every pattern counts; values outside 0-16 are skipped. If several different ages are mentioned
    (siblings), the youngest wins, as the annotation guideline says; otherwise the earliest number wins, pattern order
    breaks ties, and a "for N months/years" duration is used only when no other number is found.
    Age words ("toddler") are read only when there is no number at all.
    """
    cands, folded = [], set()
    for prio, (pat, scale) in enumerate(AGE_PATTERNS):
        for m in pat.finditer(text):
            age, months = _num(m.group(1)) * scale, m.group(2) if pat.groups > 1 else None
            if months and _num(months) < 12:
                age += _num(months) / 12        # "2 years and 3 months" -> 2.25
                folded.add(m.start(2))
            if not 0 <= age <= 16:
                continue
            duration = (prio < _UNIT_PATTERNS and _FOR_BEFORE.search(text, 0, m.start(1)) is not None
                        and not _ENDS_AS_AGE.search(m.group(0)) and not _AGE_AFTER.match(text, m.end()))
            cands.append((duration, m.start(1), prio, round(age, 2)))
    cands = [c for c in cands if c[1] not in folded]   # the months already folded into "N years M months"
    if cands:
        by_pos = {}                                     # one reading per number position (best pattern wins), so
        for c in sorted(cands, key=lambda c: c[2]):     # "is 2 years and 3 months" is one child, not two
            by_pos.setdefault(c[1], c)
        ages = {c[3] for c in by_pos.values() if not c[0]}   # real age mentions, not "for N months" durations
        if len(ages) > 1:                               # several children: the youngest (annotation guideline)
            return min(ages)
        return min(cands)[3]
    low = text.lower()
    for not_toy in (r"(?![\s-]+toys?\b)", ""):         # "a toddler toy for my baby": the word naming the child wins
        for w, age in AGE_WORDS.items():
            if re.search(_NOT_CHILD_BEFORE + rf"\b{re.escape(w)}\b" + _NOT_CHILD_AFTER + not_toy, low):
                return age
    return None


def extract_budget(text: str) -> float | None:
    """Maximum spend in rupees, or None. A range ("Rs 3000-5000", "between 5000 and 8000") gives its upper end."""
    for i, pat in enumerate(BUDGET_PATTERNS):
        for m in pat.finditer(text):            # a rejected "under 5 year olds" does not end the search
            val = _amount(m.group(1), m.group(2))
            hi = _RANGE_HI.match(text, m.end())
            if hi:
                val = max(val, _amount(hi.group(1), hi.group(2)))
            if i < 2 or val >= 100:             # explicit Rs/LKR marker: trust it; bare "under N": ignore ages/quantities
                return val
    m = USD_PATTERN.search(text)
    if m:
        return _num(m.group(1) or m.group(2)) * load("retrieval")["currency"]["lkr_per_usd"]
    return None


def _keyword_res(kw: str) -> tuple[re.Pattern[str], re.Pattern[str] | None]:
    """Whole-word patterns for a keyword and its plural ('puppet' -> 'puppets', 'teddy' -> 'teddies')."""
    kw = kw.strip()
    exact = re.compile(rf"\b{re.escape(kw)}\b")
    if kw in _NO_PLURAL or kw.endswith("s"):
        return exact, None
    plural = re.escape(kw[:-1]) + "ies" if re.search(r"[^aeiou]y$", kw) else re.escape(kw) + "s"
    return exact, re.compile(rf"\b{plural}\b")


_TYPE_PATTERNS = {t: [_keyword_res(kw) for kw in kws] for t, kws in TYPE_KEYWORDS.items()}
# A plural naming what the child likes ("she loves puzzles", "into trains and robots") is an interest, not a request
# for that kind of toy ("Walkie talkies for two brothers", "Hand puppets for storytelling").
_INTEREST_BEFORE = re.compile(
    r"\b(?:lov(?:e|es|ed|ing)|lik(?:e|es|ed|ing)|enjoy(?:s|ed|ing)?|into|about|obsessed with|fan of|enough of|"
    r"fond of|addicted to|interested in|passionate about)\s+(?:[\w'&-]+,?\s+){0,3}$", re.I)


def extract_type(text: str) -> str | None:
    """The product type whose keyword appears first in the text (whole words; plurals unless an interest), or None."""
    low = text.lower()
    best, best_pos = None, len(low) + 1
    for t, pats in _TYPE_PATTERNS.items():
        for exact, plural in pats:
            m = exact.search(low)
            pos = m.start() if m else len(low) + 1
            if plural is not None:
                for pm in plural.finditer(low, 0, pos):
                    if not _INTEREST_BEFORE.search(low, 0, pm.start()):
                        pos = pm.start()
                        break
            if pos < best_pos:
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
    noise_text = _CHILD_QUIET.sub(" ", text)
    return sorted(k for k, pat in AVOID_PATTERNS.items() if pat.search(noise_text if k == "noise" else text))


def extract(text: str) -> PreferenceForm:
    return PreferenceForm(child_age_years=extract_age(text), budget_max_lkr=extract_budget(text),
                          interests=extract_interests(text), product_type=extract_type(text),
                          avoid=extract_avoid(text))
