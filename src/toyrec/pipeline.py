"""End-to-end recommendation: understand -> find -> (score) -> select evidence -> respond.

A System is a named combination of components so that every variant in the evaluation runs through the
same code path and differs only in the parts being compared.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .catalog import products
from .config import load
from .extract import rules
from .extract.schema import PreferenceForm
from .retrieval import bm25, filters, hybrid


@dataclass
class System:
    name: str
    extractor: str = "rules"          # rules | slm | llm | none
    retriever: str = "bm25"           # bm25 | dense | hybrid
    query_from_form: bool = False     # add extracted interests/type to the search query
    use_avoid: bool = False           # apply avoid-constraints as filters
    scorer: bool = False              # transparent re-scoring (R4)
    explainer: str = "none"           # none | template | slm | llm


@dataclass
class Result:
    form: PreferenceForm
    ranked: list[str]
    timings: dict = field(default_factory=dict)
    extract_info: dict = field(default_factory=dict)
    explanations: dict = field(default_factory=dict)


def extract(text: str, how: str) -> tuple[PreferenceForm, dict]:
    if how == "rules":
        return rules.extract(text), {}
    if how == "slm":
        from .extract import slm
        return slm.extract(text)
    if how == "llm":
        from .extract import llm as llm_extract
        return llm_extract.extract(text)
    return PreferenceForm(), {}


def build_query(text: str, form: PreferenceForm, from_form: bool) -> str:
    if not from_form:
        return text
    taxo = load("taxonomy")["product_types"]
    extra = list(form.interests)
    if form.product_type:
        extra += taxo[form.product_type]
    return text + " " + " ".join(extra)


def retrieve(query: str, how: str) -> np.ndarray:
    if how == "bm25":
        return bm25.search(query)[0]
    from .retrieval import dense
    if how == "dense":
        return dense.search(query)[0]
    return hybrid.rrf(bm25.search(query)[0], dense.search(query)[0])[0]


def recommend(text: str, system: System, k: int | None = None) -> Result:
    k = k or load("retrieval")["top_k"]
    p = products()
    t = {}
    t0 = time.perf_counter()
    form, info = extract(text, system.extractor)
    t["extract_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cand = retrieve(build_query(text, form, system.query_from_form), system.retriever)
    if len(cand):
        ok = filters.mask(p.iloc[cand], form, use_avoid=system.use_avoid)
        cand = cand[ok]
    if system.scorer and len(cand):
        from .recommend import scorer
        cand = scorer.rerank(cand, form)
    top = cand[:k]
    t["retrieve_s"] = time.perf_counter() - t0
    ranked = p["parent_asin"].to_numpy()[top].tolist()

    expl = {}
    if system.explainer != "none" and ranked:
        t0 = time.perf_counter()
        from .explain import generate
        expl = generate.explain(text, form, ranked, system.explainer)
        t["explain_s"] = time.perf_counter() - t0
    t["total_s"] = sum(t.values())
    return Result(form=form, ranked=ranked, timings=t, extract_info=info, explanations=expl)
