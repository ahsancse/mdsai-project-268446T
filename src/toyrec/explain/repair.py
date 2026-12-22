"""Quote repair (round 9): a deterministic, sentence-level guard for model-written explanations.

The fine-tuned writer's remaining errors are small distortions when it reports a review (two quotes mixed, a detail
added, the wrong review cited) or embellishes the product description. Instead of rejecting the whole answer, each
sentence is checked against the one thing it may rely on, and a failing sentence is replaced by text that is correct by
construction:
  - a sentence that cites a review must stay close to the cited quote: at least `min_quote_overlap` of its content
    words must occur, in order, in the quote (longest common subsequence); otherwise it becomes the quote itself
    ("One parent wrote: "..." [R1].");
  - a sentence without a citation may only use words of the listed facts (title, category, age, price, rating) and a
    small neutral vocabulary; below `min_fact_coverage` it becomes the fact sentence of the template.
The check is lexical, so it needs no model and works for any language: an English paraphrase of a Singlish or Sinhala
quote has little overlap with it and is replaced by the original quote. It cannot catch a distortion that reuses the
quote's own words (for example a reversed cause); that residual is measured by the judge.
"""
from __future__ import annotations

import re

from ..config import load
from . import template

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_CITE = re.compile(r"\[\s*(R\d+(?:\s*(?:[,;&]|and)\s*R\d+)*)\s*\]")
STOP = set("""a an the this that these those it its is are was were be been being am do does did has have had and or but so
if then than as at by for from in into of on to up with within about after before over under out off not no very too
just also only their they them he she his her him i my me we our us you your one two another other others some any
reviewer reviewers review parent parents customer customers buyer buyers says said say saying notes noted note mentions
mentioned mention reports reported adds added writes wrote write calls called describes described found finds find
according which who whom whose what when where while because there here can could will would may might should
s t m re ve ll d""".split())


def _stem(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


def tokens(text: str) -> list[str]:
    return [_stem(t) for t in _WORD.findall(_CITE.sub(" ", text).lower()) if t not in STOP]


def _lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def quote_overlap(sentence: str, quote: str) -> float:
    s = tokens(sentence)
    return _lcs(s, tokens(quote)) / len(s) if s else 0.0


def fact_coverage(sentence: str, f: dict, vocabulary: set[str]) -> float:
    s = tokens(sentence)
    allowed = set(tokens(" ".join(str(f.get(k) or "") for k in ("title", "category", "age", "price", "rating")))) | vocabulary
    return sum(t in allowed for t in s) / len(s) if s else 0.0


def repair(text: str, f: dict, qs: list[dict]) -> tuple[str, list[str]]:
    """Return (repaired text, notes). The text is unchanged when every sentence passes."""
    from .writer import _sentences
    cfg = load("explain")["repair"]
    vocab = {_stem(w) for w in cfg["fact_vocabulary"]}
    by_id = {q["id"]: q for q in qs}
    out, notes, quoted, fact_done = [], [], set(), False
    for s in _sentences(text):
        ids = [c for group in _CITE.findall(s) for c in re.findall(r"R\d+", group)]
        if ids:
            known = [i for i in ids if i in by_id]
            if known and quote_overlap(s, " ".join(by_id[i]["text"] for i in known)) >= cfg["min_quote_overlap"]:
                out.append(s)
                quoted.update(known)
                continue
            target = next((i for i in known if i not in quoted), None)
            if target is None:
                notes.append("dropped a review sentence")
                continue
            out.append(f"One parent wrote: \"{by_id[target]['text']}\" [{target}].")
            quoted.add(target)
            notes.append(f"review sentence replaced by the quote {target}")
        elif fact_coverage(s, f, vocab) >= cfg["min_fact_coverage"]:
            out.append(s)
            fact_done = True
        elif not fact_done:
            out.append(template.facts_sentence(f))
            fact_done = True
            notes.append("fact sentence replaced by the listed facts")
        else:
            notes.append("dropped a sentence beyond the listed facts")
    if qs and not quoted:                                  # an answer always carries at least one piece of evidence
        out.append(f"One parent wrote: \"{qs[0]['text']}\" [{qs[0]['id']}].")
        notes.append("quote added")
    return " ".join(out), notes
