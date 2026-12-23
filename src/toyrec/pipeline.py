"""End-to-end recommendation: understand -> find -> (score) -> select evidence -> respond.

A System is a named combination of components so that every variant in the evaluation runs through the
same code path and differs only in the parts being compared.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from .catalog import products
from .config import load
from .extract import rules
from .extract.schema import PreferenceForm
from .retrieval import bm25, filters, hybrid

EXTRACTORS = ("rules", "slm", "llm", "none", "gold", "slm+llm_interests", "llm+slm_interests")
RETRIEVERS = ("bm25", "dense", "hybrid")
EXPLAINERS = ("none", "template", "slm", "llm")


@dataclass
class System:
    name: str
    extractor: str = "rules"          # rules | slm | llm | none (gold and the interest swaps: analysis only)
    retriever: str = "bm25"           # bm25 | dense | hybrid
    query_from_form: bool = False     # add extracted interests/type to the search query
    use_avoid: bool = False           # apply avoid-constraints as filters
    scorer: bool = False              # transparent re-scoring (R4)
    explainer: str = "none"           # none | template | slm | llm
    relax: bool = False               # if filters leave nothing: drop avoid, then budget (round 5)
    scorer_weights: dict = field(default_factory=dict)   # per-system overrides of configs/retrieval.yaml scorer weights
    writer_opts: dict = field(default_factory=dict)      # per-system overrides of configs/explain.yaml writer settings
    demote_unpriced: bool = False     # analysis: with a budget, rank priced in-budget items before unpriced ones
    extractor_opts: dict = field(default_factory=dict)   # per-system reader settings (round 6: local runtimes)
    dense_variant: str = ""           # embedding model variant of configs/retrieval.yaml dense_variants (round 10)

    def __post_init__(self):
        """Fail loudly on a misspelled component: an unknown reader used to give an empty form, an unknown writer
        went to the paid cloud writer (round 6, step 1)."""
        for value, allowed, what in ((self.extractor, EXTRACTORS, "extractor"), (self.retriever, RETRIEVERS, "retriever"),
                                     (self.explainer, EXPLAINERS, "explainer")):
            if value not in allowed:
                raise ValueError(f"system {self.name!r}: unknown {what} {value!r} (allowed: {', '.join(allowed)})")


@dataclass
class Result:
    form: PreferenceForm
    ranked: list[str]
    timings: dict = field(default_factory=dict)
    extract_info: dict = field(default_factory=dict)
    explanations: dict = field(default_factory=dict)
    relaxed: bool = False


def is_local(opts: dict | None) -> bool:
    """Round 6: the component runs on a local llama.cpp / MLX server instead of in-process MLX."""
    return bool(opts) and opts.get("backend") == "local"


def model_id(how: str, opts: dict | None = None) -> str:
    if how == "slm" and is_local(opts):              # round 6: runtime, pinned model, quant, adapter, prompt, decoding
        from .local_llm import cache_id
        return cache_id(opts)
    if how == "slm":
        cfg = load("extractor")
        return f"{cfg['mlx_model']}+{cfg['adapter']}"
    if how == "llm":                                 # the prompt version is part of the key: v1 forms are never reused for v2
        from .extract.llm import PROMPT_VERSION
        return load("llm")["comparison_model"] if PROMPT_VERSION == "v1" else f"{load('llm')['comparison_model']}:{PROMPT_VERSION}"
    return how


def extract(text: str, how: str, use_cache: bool = True, gold: dict | None = None,
            opts: dict | None = None, store: bool = True) -> tuple[PreferenceForm, dict]:
    """store=False: the reading is not written to the extraction cache (the chat service must not keep message text)."""
    if how == "rules":
        return rules.extract(text), {}
    if how == "gold":                                # analysis only: the annotated form (upper bound for reading)
        return PreferenceForm(**gold), {}
    if how in ("slm+llm_interests", "llm+slm_interests"):   # analysis only: swap the interests between readers
        base, other = ("slm", "llm") if how.startswith("slm") else ("llm", "slm")
        f_base, info = extract(text, base, use_cache)
        f_other, _ = extract(text, other, use_cache)
        return f_base.model_copy(update={"interests": f_other.interests}), info
    if how == "none":
        return PreferenceForm(), {}
    if how not in ("slm", "llm"):                    # a misspelled reader must not silently become an empty form
        raise ValueError(f"unknown extractor {how!r}")
    from .extract import cache
    mid = model_id(how, opts)
    if use_cache and (hit := cache.get(how, mid, text)) is not None:
        return guard_ranges(text, *hit)                         # guards run on every read, so guard fixes apply
    if how == "slm":
        from .extract import slm
        form, info = slm.extract(text, opts)
    else:
        from .extract import llm as llm_extract
        form, info = llm_extract.extract(text)
    if store and not info.get("error") and not info.get("fallback"):   # cache the model's own form; never a failed call or fallback
        cache.put(how, mid, text, form, info)
    return guard_ranges(text, form, info)


MISPLACED_AVOID = {"small_parts": "small_parts", "small parts": "small_parts", "batteries": "batteries",
                   "battery": "batteries", "screens": "screens"}


def guard_ranges(text: str, form: PreferenceForm, info: dict) -> tuple[PreferenceForm, dict]:
    """Output validation for model-read forms.
    - Ages outside 0-16 would empty the results (age is never relaxed) -> the rule reading, which may be None (C23).
    - Budgets below Rs 100 are implausible (cheapest toys cost more; "$15" read as Rs 15 in the stress test) -> the
      rule reading, which converts USD and keeps an explicit small rupee amount.
    - An interest that is literally an avoid value ("batteries", "small_parts") is a misplaced constraint -> avoid."""
    upd = {}
    if form.child_age_years is not None and not 0 <= form.child_age_years <= 16:
        upd["child_age_years"] = rules.extract_age(text)
    usd = re.search(r"\$|\busd\b|\bdollars?\b", text, re.I)
    if usd or (form.budget_max_lkr is not None and form.budget_max_lkr < 100):  # "$150" read as Rs 150, or not read (K6)
        rb = rules.extract_budget(text)
        if rb != form.budget_max_lkr and (rb is not None or (form.budget_max_lkr or 0) < 100):
            upd["budget_max_lkr"] = rb
    moved = [MISPLACED_AVOID[i] for i in form.interests if i in MISPLACED_AVOID]
    if moved:
        upd["interests"] = [i for i in form.interests if i not in MISPLACED_AVOID]
        upd["avoid"] = sorted(set(form.avoid) | set(moved))
    if upd:
        info = {**info, "guarded": sorted(upd)}
        form = form.model_copy(update=upd)
    return form, info


def warm_up(system: System) -> None:
    """Load models and indexes before timing so one-time load cost is not reported as request latency (C11)."""
    bm25._model()
    if system.retriever in ("dense", "hybrid"):
        from .retrieval import dense
        dense._encoder(system.dense_variant)
        dense._matrix(system.dense_variant)
    if system.extractor == "slm":
        if is_local(system.extractor_opts):         # round 6: the server must answer and serve the expected model
            from . import local_llm
            local_llm.warm("reader")
        else:
            from .extract import slm
            slm._model()
    if system.explainer in ("slm", "llm"):
        from .explain import writer
        if system.explainer == "slm" and is_local(system.writer_opts):
            from . import local_llm
            local_llm.warm("writer")
        elif system.explainer == "slm":
            _w = {**load("explain")["writer"], **system.writer_opts}
            writer._base_slm(_w["slm_model"], _w.get("adapter"))
        if (system.writer_opts.get("nli_mode") or load("explain")["claim_check"]["nli"]["mode"]) != "off":
            writer._nli(load("explain")["claim_check"]["nli"]["model"])
    if system.scorer:
        from .recommend import scorer
        scorer._stemmed_titles()


def build_query(text: str, form: PreferenceForm, from_form: bool) -> str:
    if not from_form:
        return text
    taxo = load("taxonomy")["product_types"]
    extra = list(form.interests)
    if form.product_type:
        extra += taxo[form.product_type]
    return text + " " + " ".join(extra)


def retrieve(query: str, how: str, dense_variant: str = "") -> np.ndarray:
    if how == "bm25":
        return bm25.search(query)[0]
    from .retrieval import dense
    if how == "dense":
        return dense.search(query, variant=dense_variant)[0]
    return hybrid.rrf(bm25.search(query)[0], dense.search(query, variant=dense_variant)[0])[0]


def recommend(text: str, system: System, k: int | None = None, gold: dict | None = None,
              use_cache: bool = True) -> Result:
    k = k or load("retrieval")["top_k"]
    p = products()
    t = {}
    t0 = time.perf_counter()
    form, info = extract(text, system.extractor, use_cache=use_cache, gold=gold, opts=system.extractor_opts)
    t["extract_s"] = time.perf_counter() - t0
    if "latency_s" in info:          # the model's own latency (fresh or cached), excluding load time and cache I/O
        t["extract_s"] = info["latency_s"]

    t0 = time.perf_counter()
    relaxed_flag = False
    raw = retrieve(build_query(text, form, system.query_from_form), system.retriever, system.dense_variant)
    tiers = [raw[filters.mask(p.iloc[raw], form, use_avoid=system.use_avoid)] if len(raw) else raw]
    if system.relax and len(raw) and len(tiers[0]) < k:
        seen = set(tiers[0].tolist())
        # relax step by step: drop avoid, then budget; age is never relaxed (safety)
        for relaxed in (form.model_copy(update={"avoid": []}), form.model_copy(update={"avoid": [], "budget_max_lkr": None})):
            more = raw[filters.mask(p.iloc[raw], relaxed, use_avoid=True)]
            new = more[~np.isin(more, list(seen))]
            if len(new):                                   # only flag relaxation when it actually added items (C20)
                tiers.append(new)
                seen |= set(new.tolist())
                relaxed_flag = True
            if len(seen) >= k:
                break
    if system.scorer:                                      # re-rank within each tier: compliant items always come first (C15)
        from .recommend import scorer
        tiers = [scorer.rerank(tier, form, overrides=system.scorer_weights) if len(tier) else tier for tier in tiers]
    if system.demote_unpriced and form.budget_max_lkr is not None:   # priced in-budget items first, within each tier
        tiers = [np.concatenate([t[~np.isnan(p["price"].to_numpy()[t])], t[np.isnan(p["price"].to_numpy()[t])]]) if len(t) else t
                 for t in tiers]
    cand = np.concatenate(tiers) if len(tiers) > 1 else tiers[0]
    top = cand[:k]
    t["retrieve_s"] = time.perf_counter() - t0
    ranked = p["parent_asin"].to_numpy()[top].tolist()

    expl = {}
    if system.explainer != "none" and ranked:
        t0 = time.perf_counter()
        from .explain import generate
        expl = generate.explain(text, form, ranked, system.explainer, opts=system.writer_opts)
        t["explain_s"] = time.perf_counter() - t0
    t["total_s"] = sum(t.values())
    return Result(form=form, ranked=ranked, timings=t, extract_info=info, explanations=expl, relaxed=relaxed_flag)
