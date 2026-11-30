"""Lamaa World intent task: data loading, scoring and a keyword baseline (shared by scripts/lamaa/05-06)."""
from __future__ import annotations

import json
import re

import numpy as np

from .config import ROOT, load


def load_split(split: str) -> list[dict]:
    """Labelled messages of a split that are usable for modelling (personal-data rows are masked and left out)."""
    p = ROOT / load("lamaa")["out_dir"] / f"{split}.jsonl"
    return [r for r in map(json.loads, p.open()) if not r["masked"]]


def with_context(row: dict, turns: int = 1) -> str:
    """The message preceded by the last `turns` earlier messages (store replies carry most of the context)."""
    ctx = " ".join(f"[{c['who']}] {c['text']}" for c in row["context"][-turns:]) if turns else ""
    return f"{ctx} [message] {row['text']}".strip()


def macro_f1(gold: list[str], pred: list[str], labels: list[str]) -> float:
    f = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred, strict=True))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred, strict=True))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred, strict=True))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else 0.0


def score(rows: list[dict], pred: list[str], n_boot: int = 2000, seed: int = 42) -> dict:
    """Accuracy and macro-F1 (over the intents present in gold or predictions) with 95% CIs from a bootstrap over
    conversations (messages of one conversation are resampled together)."""
    gold = [r["intent"] for r in rows]
    labels = sorted(set(gold))
    convs = sorted({r["conv"] for r in rows})
    idx = {c: [i for i, r in enumerate(rows) if r["conv"] == c] for c in convs}
    rng = np.random.default_rng(seed)
    acc, f1 = [], []
    for _ in range(n_boot):
        pick = [i for c in rng.choice(convs, len(convs)) for i in idx[c]]
        g, p = [gold[i] for i in pick], [pred[i] for i in pick]
        acc.append(np.mean([x == y for x, y in zip(g, p, strict=True)]))
        f1.append(macro_f1(g, p, labels))
    return {"n": len(rows), "accuracy": float(np.mean([g == p for g, p in zip(gold, pred, strict=True)])),
            "accuracy_lo": float(np.quantile(acc, .025)), "accuracy_hi": float(np.quantile(acc, .975)),
            "macro_f1": macro_f1(gold, pred, labels), "macro_f1_lo": float(np.quantile(f1, .025)),
            "macro_f1_hi": float(np.quantile(f1, .975))}


# Keyword baseline: written from the annotation guidelines' examples and glossary, before any test message was scored.
RULES = [
    ("order_details", r"<order_details>|<phone>"),
    ("after_sale", r"\bany update|thama awe|thaama awe|not received|awe na|return|warranty|damage|kedila\b"),
    ("promotion", r"competition|discount|offer|points?\b|giveaway|winner"),
    ("payment", r"\baccount|bank|card pay|payment|slip|transfer|deposit\b"),
    ("delivery", r"deliver|diliw|dilw|courier|kuriyar|kuria|\bcod\b|cash on|dawas kiyak|davas kiyak|ewanna puluwan"),
    ("media", r"\bphoto|poto|pic|image|video|catalog"),
    ("store_info", r"\bshop|location|koheda|kohe|kohed|where|situated|open|awith\b"),
    ("price", r"\bprice|prize|kiyada|keeyada|kiyda|kiyad|kyd|how much|gana|ganan|rate\b|කීයද|කියද|ගාන|මිල"),
    ("availability", r"thiyanawa|tiyenawa|thiyenawa|thiyeda|tiyeda|available|stock|colou?rs?\b|wena|another|තියෙනව|තියනව"),
    ("recommendation", r"suggest|recommend|monawada honda|what.*(suit|good for)|gift for"),
    ("product_info", r"\bsize|age|kg\b|weight|battery|remote|charge|speed|quality|loku|podi|height|diga"),
    ("order", r"\border|odar|oni\b|one\b|ganna|gannawa|want|need|ekak ewanna|black|white|red|blue|pink|green|yellow"),
    ("opener", r"^(hi+|hello+|hey|helo|good (morning|evening|afternoon)|ayubowan)\W*$"),
    ("ack", r"^(ok+|okay|k|hari|ow|ah|hm+|thanks?|thank you|tnx|thx|elakiri|ela|niyamai|yes|no|ne|neh|na|👍|🙏)[\s.!👍🙏]*$"),
]
_RULES = [(lab, re.compile(pat, re.I)) for lab, pat in RULES]


def keyword_intent(text: str) -> str:
    t = text.lower()
    for lab, rx in _RULES:
        if rx.search(t):
            return lab
    return "ack" if len(t.split()) <= 2 else "other"
