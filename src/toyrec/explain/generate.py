"""Explanation generation. 'template' needs no model; 'slm'/'llm' write from the evidence only (round 5)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from ..extract.schema import PreferenceForm
from . import evidence, template


def explain(request: str, form: PreferenceForm, ranked: list[str], how: str, top_n: int | None = None,
            opts: dict | None = None) -> dict:
    from ..config import load
    top_n = top_n or load("explain")["top_n"]
    items = [(asin, evidence.facts(asin), evidence.quotes(asin, request, form)) for asin in ranked[:top_n]]
    if how == "template":
        return {a: {"text": template.render(f, qs), "source": "template", "evidence": qs, "facts": f} for a, f, qs in items}
    from . import writer
    if how == "llm":            # network-bound: the top-n explanations are written concurrently; results keep rank order
        with ThreadPoolExecutor(max_workers=len(items) or 1) as ex:
            outs = list(ex.map(lambda it: writer.write(request, form, it[1], it[2], how, opts), items))
    else:                       # the local model runs one generation at a time
        outs = [writer.write(request, form, f, qs, how, opts) for _, f, qs in items]
    return {a: o for (a, _, _), o in zip(items, outs, strict=True)}
