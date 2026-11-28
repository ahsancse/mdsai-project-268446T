"""Explanation generation. 'template' needs no model; 'slm'/'llm' write from the evidence only (R5)."""
from __future__ import annotations

from ..extract.schema import PreferenceForm
from . import evidence, template


def explain(request: str, form: PreferenceForm, ranked: list[str], how: str, top_n: int | None = None,
            opts: dict | None = None) -> dict:
    from ..config import load
    top_n = top_n or load("explain")["top_n"]
    out = {}
    for asin in ranked[:top_n]:
        f, qs = evidence.facts(asin), evidence.quotes(asin, request, form)
        if how == "template":
            out[asin] = {"text": template.render(f, qs), "source": "template", "evidence": qs}
        else:
            from . import writer
            out[asin] = writer.write(request, form, f, qs, how, opts)
    return out
