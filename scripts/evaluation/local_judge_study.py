#!/usr/bin/env python
"""Stage D of round 6: can a local open-weight model stand in for the Claude judge? ($0 Claude; never writes eval/qrels)

    python scripts/evaluation/local_judge_study.py --dry-run          # plan only: items, calls, pins, pre-flight
    python scripts/evaluation/local_judge_study.py [--parts D1,D2,D3] [--judges q35_4b,q35_9b]
    python scripts/evaluation/local_judge_study.py --parts D4         # rebuild d4.json and summary.csv only

Each judge is served by llama.cpp (GGUF Q4_K_M; thinking off through its chat-template kwargs) with
toyrec.local_serve.serving("judge", ...): one server at a time, pre-flight first, resource monitor on, and a cool-down
before each timed judge (configs/local_models.yaml safety.cooldown). Prompts, product cards and output schemas are
exactly the Claude judge's (toyrec.eval.judge.judge_pool, toyrec.eval.grounding.judge). A failed or invalid local reply
leaves its items unjudged - reported as coverage, never replaced by a default grade. Nothing is tuned on the evaluation
requests: the judges, prompts, sample and statistics are fixed before any local grade exists.

D1  The 120 blind-audit pairs (eval/qrels/audit/, results/judge_audit/annotations.jsonl), one pair per call.
    Quadratic-weighted kappa (CI clustered by request), exact / within-1 / binary (grade >= 1) agreement and the
    confusion matrix vs the Claude grade and vs the annotator consensus. The sample is stratified by the Claude grade,
    so these values describe the sample, not the population of judged pairs.
D2  Every cached Claude grade valid for the current request texts, re-graded through judge_pool (same batches).
    Weighted kappa vs Claude with a bootstrap CI clustered by request; NDCG@10 of every system in
    results/round_final/runs.json recomputed with the local grades: Kendall tau of the system order (all systems and
    the 4 final systems) and the mean absolute NDCG difference.
D3  A random sample (seed 42) of explanation texts that already have Claude claims (results/round_final and round_5,
    items rebuilt as rescore_grounding.py does). Agreement and Cohen's kappa on any_unsupported, mean absolute
    difference of unsupported_rate, and the writer ranking by claim-weighted unsupported rate.
D4  Latency and energy per item (call log; monitor samples while each part ran) vs the Claude judge's logged cost and
    latency (results/llm_costs.jsonl, purposes judge_relevance and judge_grounding).

Local grades are resumable caches in results/round_6/local_judge/ (audit_/relevance_/grounding_<judge>.jsonl, plus
identity_<judge>.json, so a changed model file or prompt never reuses them); a judge whose caches already cover every
item is not served again. The statistics of the selected parts are rebuilt from the caches of every judge that has
them: results/round_6/stage_d/{d1,d2,d3,d4}.json and summary.csv (plus timing.jsonl, calls.jsonl, runs.jsonl and the
servers' resources.jsonl). Study settings: DEFAULTS below, overridden by configs/local_models.yaml round6.judge_study.
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import shutil
import subprocess
import sys
import time
import warnings
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from toyrec import local_llm, local_monitor
from toyrec.catalog import products
from toyrec.config import EVAL, RESULTS, ROOT
from toyrec.eval import grounding, judge
from toyrec.eval.metrics import ndcg_at_k
from toyrec.eval.stats import bootstrap_ci_clustered
from toyrec.explain import evidence as ev_mod
from toyrec.explain.writer import evidence_block
from toyrec.local_llm import LocalFailure
from toyrec.local_serve import need_gb, serving

LOCAL_DIR = RESULTS / "round_6" / "local_judge"       # local grades and claims - never eval/qrels
STAGE_DIR = RESULTS / "round_6" / "stage_d"           # statistics, timing and call logs, server resources
AUDIT_DIR = EVAL / "qrels" / "audit"                  # read only
ANNOTATIONS = RESULTS / "judge_audit" / "annotations.jsonl"
COST_LOG = RESULTS / "llm_costs.jsonl"
K = 10                                                # NDCG@10, as run_eval.py
FINAL_SYSTEMS = ("B0_bm25", "M_rules_final", "M_slm_final", "L_llm_final")
GRADED_PARTS = ("D1", "D2", "D3")
PROGRESS_EVERY = 10                                   # calls between progress lines (display only)
SUMMARY_COLS = ["judge", "part", "metric", "value", "ci_lo", "ci_hi", "n"]

# Study settings (the values used are written into every output file); configs/local_models.yaml round6.judge_study
# overrides any of them.
DEFAULTS = {
    "format": "gguf", "quant": "q4_k_m",              # every judge is served the same way
    "d1_pairs_per_call": 1,                           # each audit pair is graded on its own, as the annotators did
    "d3_sample": 300,                                 # distinct explanation texts (text + evidence); seed from config
    "d3_rounds": ["round_final", "round_5"],          # the first round that has a (system, variant) supplies its rows
    "ndcg_runs": "round_final",                       # runs.json whose NDCG@10 is recomputed with local grades
    "n_boot": 10000, "alpha": 0.05,                   # as toyrec.eval.stats
    "max_consecutive_failures": 5,                    # then stop, instead of leaving every remaining item unjudged
    "temp_poll_s": 10,                                # cool-down: seconds between temperature readings
}


def settings() -> dict:
    c = local_llm.cfg()
    st = {**DEFAULTS, **((c.get("round6") or {}).get("judge_study") or {})}
    st["seed"] = c["seed"]
    return st


# ----------------------------------------------------------------------------------------------- small helpers
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")


def num(x, digits: int = 6) -> float | None:
    """A JSON-safe rounded number (6 dp, as the other result files); None when missing or not finite."""
    if x is None:
        return None
    x = float(x)
    return round(x, digits) if math.isfinite(x) else None


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def cache_path(prefix: str, key: str) -> Path:
    return LOCAL_DIR / f"{prefix}_{key}.jsonl"


def default_batch(fn) -> int:
    """The batch size judge_pool / grounding.judge use by default - the same as for the Claude judge."""
    return inspect.signature(fn).parameters["batch"].default


@cache
def audit_stats():
    """scripts/evaluation/judge_audit_stats.py, for weighted_kappa and consensus (its main() is never called)."""
    spec = importlib.util.spec_from_file_location("judge_audit_stats", Path(__file__).with_name("judge_audit_stats.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------- statistics
def kappa_w(a, b, k: int = 3) -> float | None:
    """judge_audit_stats.weighted_kappa (quadratic weights; with k=2 it is Cohen's kappa). None when undefined: no
    items, or both raters always give the same single grade."""
    if len(a) == 0:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        v = audit_stats().weighted_kappa(a, b, k)
    return float(v) if np.isfinite(v) else None


def kappa_from_counts(obs: np.ndarray) -> np.ndarray:
    """Quadratic-weighted kappa of (..., k, k) confusion counts: weighted_kappa's formula, vectorised over bootstrap
    replicates (NaN where undefined)."""
    k = obs.shape[-1]
    w = np.subtract.outer(np.arange(k), np.arange(k)) ** 2 / (k - 1) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        p = obs / obs.sum(axis=(-2, -1), keepdims=True)
        exp = p.sum(axis=-1)[..., :, None] * p.sum(axis=-2)[..., None, :]
        return 1 - (w * p).sum(axis=(-2, -1)) / (w * exp).sum(axis=(-2, -1))


def kappa_ci(a, b, groups, k: int, st: dict) -> tuple[float | None, float | None]:
    """Percentile CI of the weighted kappa from a cluster bootstrap: whole requests are resampled (the scheme of
    toyrec.eval.stats.bootstrap_ci_clustered), so the correlated grades of one request do not count as independent."""
    if len(a) == 0:
        return None, None
    keys, inv = np.unique(np.asarray(groups), return_inverse=True)
    counts = np.zeros((len(keys), k * k))
    np.add.at(counts, (inv, np.asarray(a, int) * k + np.asarray(b, int)), 1)
    rng = np.random.default_rng(st["seed"])
    pick = rng.integers(0, len(keys), size=(st["n_boot"], len(keys)))
    mult = np.zeros((st["n_boot"], len(keys)))
    np.add.at(mult, (np.repeat(np.arange(st["n_boot"]), len(keys)), pick.ravel()), 1)
    reps = kappa_from_counts((mult @ counts).reshape(-1, k, k))
    reps = reps[np.isfinite(reps)]
    if not len(reps):
        return None, None
    lo, hi = np.quantile(reps, [st["alpha"] / 2, 1 - st["alpha"] / 2])
    return float(lo), float(hi)


def confusion(a, b, k: int) -> dict:
    conf = np.zeros((k, k), int)
    np.add.at(conf, (np.asarray(a, int), np.asarray(b, int)), 1)
    return {str(i): {str(j): int(conf[i, j]) for j in range(k)} for i in range(k)}


def agreement(rater, ref, groups, st: dict) -> dict:
    """A rater's grades (0/1/2; confusion rows) against a reference (columns)."""
    a, b = np.asarray(rater, int), np.asarray(ref, int)
    if not len(a):
        return {"n": 0}
    lo, hi = kappa_ci(a, b, groups, 3, st)
    return {"n": len(a), "kappa_w": num(kappa_w(a, b)), "kappa_w_ci_lo": num(lo), "kappa_w_ci_hi": num(hi),
            "exact": num((a == b).mean()), "within_1": num((np.abs(a - b) <= 1).mean()),
            "binary": num(((a >= 1) == (b >= 1)).mean()),
            "more_lenient_share": num((a > b).mean()), "stricter_share": num((a < b).mean()),
            "confusion_rater_rows_reference_cols": confusion(a, b, 3)}


def binary_agreement(rater, ref, groups, st: dict) -> dict:
    """Agreement and Cohen's kappa on a 0/1 label, both with CIs from a bootstrap clustered by request."""
    a, b = np.asarray(rater, int), np.asarray(ref, int)
    if not len(a):
        return {"n": 0}
    mean, lo, hi = bootstrap_ci_clustered((a == b).astype(float), groups, n=st["n_boot"], alpha=st["alpha"],
                                          seed=st["seed"])
    klo, khi = kappa_ci(a, b, groups, 2, st)
    return {"n": len(a), "agreement": num(mean), "agreement_ci_lo": num(lo), "agreement_ci_hi": num(hi),
            "kappa": num(kappa_w(a, b, 2)), "kappa_ci_lo": num(klo), "kappa_ci_hi": num(khi),
            "rater_share_1": num(a.mean()), "reference_share_1": num(b.mean()),
            "confusion_rater_rows_reference_cols": confusion(a, b, 2)}


def kendall(x, y) -> float | None:
    """Kendall's tau-b (ties allowed); None for fewer than 2 values or a constant input."""
    if len(x) < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tau = sps.kendalltau(x, y).statistic
    return None if np.isnan(tau) else float(tau)


def coverage(n_judged: int, n_items: int) -> dict:
    return {"n_items": n_items, "n_judged": n_judged, "share": num(n_judged / n_items) if n_items else None}


def mean_or_none(values) -> float | None:
    return num(np.mean(values)) if len(values) else None


# ----------------------------------------------------------------------------------------------- local parse wrapper
class StudyAborted(RuntimeError):
    """The monitor aborted, or the local judge keeps failing: stop instead of leaving every remaining item unjudged."""


def empty(schema):
    """The schema with its list field empty - Grades(grades=[]) or JudgedBatch(items=[]) - i.e. nothing judged."""
    return schema.model_validate({name: [] for name in schema.model_fields})


class LocalParse:
    """The toyrec.llm.parse call shape (as judge_pool and grounding.judge call it) for toyrec.local_llm.parse(...,
    role="judge"). A LocalFailure (server error, or invalid or truncated output) returns an empty schema object, so the
    items of that call count as unjudged. Every call is logged; a monitor abort, or `max_failures` failed calls in a
    row, raises StudyAborted."""

    def __init__(self, judge_key: str, max_failures: int, role: str = "judge"):
        self.judge_key, self.max_failures, self.role = judge_key, max_failures, role
        self.part: str | None = None
        self.calls: list[dict] = []
        self._in_row = 0
        self._part_calls = self._part_failed = 0

    def start_part(self, name: str) -> None:
        self.part, self._part_calls, self._part_failed = name, 0, 0

    def __call__(self, model, system, user, schema, purpose, effort="low", max_tokens=4000):
        t0 = time.perf_counter()
        try:
            cap = (local_llm.cfg()["round6"].get("judge_study") or {}).get("max_tokens_cap") or max_tokens
            out, usage = local_llm.parse(model, system, user, schema, purpose, effort=effort,
                                         max_tokens=min(max_tokens, cap), role=self.role)
        except LocalFailure as e:
            usage = {"latency_s": time.perf_counter() - t0, **e.usage}
            self._log(purpose, usage, error=str(e))
            self._in_row += 1
            if why := local_llm.abort_reason():
                raise StudyAborted(f"monitor abort: {why}") from e
            if self._in_row >= self.max_failures:
                raise StudyAborted(f"{self._in_row} local judge calls failed in a row; last: {e}") from e
            return empty(schema), {**usage, "purpose": purpose, "usd": 0.0, "error": str(e)}
        self._in_row = 0
        self._log(purpose, usage)
        return out, usage

    def _log(self, purpose: str, usage: dict, error: str | None = None) -> None:
        rec = {"judge": self.judge_key, "part": self.part, "purpose": purpose, "ok": error is None,
               **{k: usage.get(k) for k in ("latency_s", "tokens_in", "tokens_out", "finish_reason", "reasoning_chars",
                                            "prompt_ms", "predicted_per_second")}}
        if error:
            rec["error"] = error[:300]
        self.calls.append(rec)
        self._part_calls += 1
        self._part_failed += error is not None
        if self._part_calls % PROGRESS_EVERY == 0:
            print(f"  {self.judge_key} {self.part}: {self._part_calls} calls, {self._part_failed} failed", flush=True)


# ----------------------------------------------------------------------------------------------- study parts
class Part:
    """One study part: the items it grades, how they are graded, and the statistics from one judge's cache."""
    name = purpose = prefix = ""

    def __init__(self, st: dict):
        self.st = st

    def cache_file(self, key: str) -> Path:
        return cache_path(self.prefix, key)

    def cached_judges(self) -> list[str]:
        return sorted(p.stem.split("_", 1)[1] for p in LOCAL_DIR.glob(f"{self.prefix}_*.jsonl"))


class D1(Part):
    """The blind-audit pairs, each graded on its own with judge_pool's prompt, product cards and schema."""
    name, purpose, prefix = "D1", "judge_relevance", "audit"

    def __init__(self, st: dict):
        super().__init__(st)
        blind = {r["item"]: r for r in read_jsonl(AUDIT_DIR / "sample_blind.jsonl")}
        ann = {r["item"]: r for r in read_jsonl(ANNOTATIONS)}
        catalog = set(products()["parent_asin"])
        self.items: list[dict] = []
        self.excluded: Counter = Counter()
        for k in read_jsonl(AUDIT_DIR / "sample_key.jsonl"):
            a = ann.get(k["item"]) or {}
            if a.get("a1") is None or a.get("a2") is None:          # as judge_audit_stats: both annotators needed
                self.excluded["not double-annotated"] += 1
                continue
            if k["asin"] not in catalog:
                self.excluded["not in the catalogue"] += 1
                continue
            a1, a2, a3 = int(a["a1"]), int(a["a2"]), None if a.get("a3") is None else int(a["a3"])
            self.items.append({"item": k["item"], "qid": k["qid"], "asin": k["asin"],
                               "text": blind[k["item"]]["request"], "blind_card": blind[k["item"]]["product"],
                               "claude": int(k["judge_grade"]), "a1": a1, "a2": a2, "a3": a3,
                               "consensus": int(audit_stats().consensus(a1, a2, a3))})
        # the request text the annotators and the Claude judge saw (grades are tied to it through text_sha)
        self.requests = list({it["qid"]: {"id": it["qid"], "text": it["text"]} for it in self.items}.values())
        self.run: dict[str, list[str]] = {}
        for it in self.items:
            self.run.setdefault(it["qid"], []).append(it["asin"])
        self.n_items = len(self.items)

    def missing(self, key: str) -> list[tuple[str, str]]:
        done = judge.load_judgments(self.requests, path=self.cache_file(key))
        return [(it["qid"], it["asin"]) for it in self.items if it["asin"] not in done.get(it["qid"], {})]

    def calls_needed(self, missing: list) -> int:
        return sum(math.ceil(n / self.st["d1_pairs_per_call"]) for n in Counter(q for q, _ in missing).values())

    def grade(self, key: str, parse) -> None:
        judge.judge_pool(self.requests, {"audit": self.run}, depth=max(map(len, self.run.values()), default=0),
                         batch=self.st["d1_pairs_per_call"], path=self.cache_file(key), parse=parse, model=key)

    def plan_line(self) -> str:
        grades = dict(sorted(Counter(it["claude"] for it in self.items).items()))
        return (f"{self.n_items} audit pairs from {len(self.requests)} requests, "
                f"{self.st['d1_pairs_per_call']} pair(s) per call; Claude grades {grades}; "
                f"excluded {dict(self.excluded) or 0}")

    def describe(self) -> dict:
        cards = products().set_index("parent_asin", drop=False)
        cl, co = [it["claude"] for it in self.items], [it["consensus"] for it in self.items]
        a1, a2 = np.array([it["a1"] for it in self.items]), np.array([it["a2"] for it in self.items])
        audit_summary = RESULTS / "judge_audit" / "summary.json"
        return {
            "n_items": self.n_items, "n_requests": len(self.requests), "excluded": dict(self.excluded),
            "pairs_per_call": self.st["d1_pairs_per_call"],
            "claude_grade_counts": {str(g): n for g, n in sorted(Counter(cl).items())},
            "cards_identical_to_blind_sample": sum(judge.product_card(cards.loc[it["asin"]]) == it["blind_card"]
                                                   for it in self.items),
            "reference": {
                "claude_vs_consensus": agreement(cl, co, [it["qid"] for it in self.items], self.st),
                "inter_annotator": {"n": len(a1), "kappa_w": num(kappa_w(a1, a2)), "exact": num((a1 == a2).mean()),
                                    "tie_breaks": sum(it["a3"] is not None for it in self.items)},
                "annotation_note": json.loads(audit_summary.read_text()).get("note")
                if audit_summary.exists() else None},
            "notes": [
                "The audit sample is stratified by the Claude grade (claude_grade_counts), so these agreement values "
                "describe the sample, not the population of judged pairs.",
                "Consensus: the annotators' grade if they agree, else the tie-breaker's grade if it matches one of "
                "them, else the median (judge_audit_stats.consensus).",
                "Each pair is graded on its own (pairs_per_call); the Claude grades come from judge_pool batches of "
                f"up to {default_batch(judge.judge_pool)} candidates per request.",
                "single_vs_batched compares the local judge's single-pair grade with its own D2 (batched) grade."]}

    def analyse(self, key: str) -> dict:
        local = judge.load_judgments(self.requests, path=self.cache_file(key))
        got = [(it, local[it["qid"]][it["asin"]]) for it in self.items if it["asin"] in local.get(it["qid"], {})]
        grades, groups = [g for _, g in got], [it["qid"] for it, _ in got]
        cl, co = [it["claude"] for it, _ in got], [it["consensus"] for it, _ in got]
        out = {"coverage": coverage(len(got), self.n_items),
               "vs_claude": agreement(grades, cl, groups, self.st),
               "vs_consensus": agreement(grades, co, groups, self.st),
               "claude_vs_consensus_same_items": {"n": len(got), "kappa_w": num(kappa_w(cl, co)),
                                                  "exact": mean_or_none([x == y for x, y in zip(cl, co, strict=True)])}}
        batched = judge.load_judgments(self.requests, path=cache_path(D2.prefix, key))
        pairs = [(g, batched[it["qid"]][it["asin"]]) for it, g in got if it["asin"] in batched.get(it["qid"], {})]
        if pairs:
            s, b = zip(*pairs, strict=True)
            out["single_vs_batched"] = {"n": len(pairs), "kappa_w": num(kappa_w(s, b)),
                                        "exact": mean_or_none([x == y for x, y in pairs])}
        return out


class D2(Part):
    """Every cached Claude grade valid for the current request texts, re-graded through judge_pool."""
    name, purpose, prefix = "D2", "judge_relevance", "relevance"

    def __init__(self, st: dict):
        super().__init__(st)
        self.requests = read_jsonl(EVAL / "queries" / "parent_requests.jsonl")
        catalog = set(products()["parent_asin"])
        claude = judge.load_judgments(self.requests)               # official cache, read only
        self.not_in_catalog = sum(a not in catalog for g in claude.values() for a in g)
        self.claude = {q: {a: g for a, g in v.items() if a in catalog} for q, v in claude.items()}
        self.run = {q: list(v) for q, v in self.claude.items() if v}
        self.n_items = sum(map(len, self.run.values()))
        self.runs_path = RESULTS / st["ndcg_runs"] / "runs.json"

    def missing(self, key: str) -> list[tuple[str, str]]:
        done = judge.load_judgments(self.requests, path=self.cache_file(key))
        return [(q, a) for q, asins in self.run.items() for a in asins if a not in done.get(q, {})]

    def calls_needed(self, missing: list) -> int:
        batch = default_batch(judge.judge_pool)
        return sum(math.ceil(n / batch) for n in Counter(q for q, _ in missing).values())

    def grade(self, key: str, parse) -> None:
        judge.judge_pool(self.requests, {"cached": self.run}, depth=max(map(len, self.run.values()), default=0),
                         path=self.cache_file(key), parse=parse, model=key)

    def plan_line(self) -> str:
        return (f"{self.n_items} cached Claude grades valid for the current texts ({len(self.run)} of "
                f"{len(self.requests)} requests), batches of up to {default_batch(judge.judge_pool)} per request; "
                f"{self.not_in_catalog} not in the catalogue")

    def describe(self) -> dict:
        return {"n_items": self.n_items, "n_requests": len(self.requests), "n_requests_with_grades": len(self.run),
                "not_in_catalogue": self.not_in_catalog, "pairs_per_call": default_batch(judge.judge_pool),
                "claude_grade_counts": {str(g): n for g, n in sorted(Counter(
                    g for v in self.claude.values() for g in v.values()).items())},
                "ndcg_runs": rel(self.runs_path), "final_systems": list(FINAL_SYSTEMS),
                "notes": ["Local NDCG@10 uses only the Claude-judged pool; pairs the local judge left unjudged count "
                          "as not relevant, as unjudged products do in the official metric.",
                          "Claude NDCG@10 is recomputed from the current judgment cache, so it can differ from "
                          "results/round_final/summary.csv if the judged pool grew after that round."]}

    def analyse(self, key: str) -> dict:
        local = judge.load_judgments(self.requests, path=self.cache_file(key))
        trip = [(q, g, local[q][a]) for q, v in self.claude.items() for a, g in v.items() if a in local.get(q, {})]
        return {"coverage": coverage(len(trip), self.n_items),
                "vs_claude": agreement([t[2] for t in trip], [t[1] for t in trip], [t[0] for t in trip], self.st),
                "ndcg": self.ndcg(local)}

    def ndcg(self, local: dict) -> dict:
        runs = json.loads(self.runs_path.read_text())
        qids = [r["id"] for r in self.requests]
        raw = {}
        for system, run in runs.items():
            q = [x for x in qids if x in run]
            if not q:
                continue
            c = np.array([ndcg_at_k(run[x], self.claude.get(x, {}), K) for x in q])
            loc = np.array([ndcg_at_k(run[x], local.get(x, {}), K) for x in q])
            raw[system] = (len(q), c.mean(), loc.mean(), float(np.abs(loc - c).mean()))
        names = list(raw)
        final = [s for s in FINAL_SYSTEMS if s in raw]

        def tau(sel):
            return num(kendall([raw[s][1] for s in sel], [raw[s][2] for s in sel]))

        def order(sel, i):
            return sorted(sel, key=lambda s: -raw[s][i])
        return {"systems": {s: {"n_requests": n, "ndcg_claude": num(c), "ndcg_local": num(loc),
                                "abs_diff": num(abs(loc - c)), "per_request_mad": num(mad)}
                            for s, (n, c, loc, mad) in raw.items()},
                "kendall_tau_all": tau(names), "kendall_tau_final": tau(final),
                "mean_abs_ndcg_diff": mean_or_none([abs(raw[s][2] - raw[s][1]) for s in names]),
                "mean_abs_ndcg_diff_final": mean_or_none([abs(raw[s][2] - raw[s][1]) for s in final]),
                "order_claude": order(names, 1), "order_local": order(names, 2),
                "order_final_claude": order(final, 1), "order_final_local": order(final, 2)}


def explanation_rows(rounds: list[str]) -> list[dict]:
    """Every explanation text with Claude claims, rebuilt as rescore_grounding.py does: facts and evidence from
    explanations.jsonl, the text from explanations_eval.csv, the claims from the official cache (first judgment per
    text). The first round that has a (system, variant) supplies its rows, so a writer present in two rounds (the
    unchanged template baselines) is counted once."""
    claims_cache = grounding._load()                              # official cache, read only
    rows, seen = [], set()
    for rnd in rounds:
        out = RESULTS / rnd
        src = {}
        for rec in read_jsonl(out / "explanations.jsonl"):
            expl = json.loads(rec["explanations"]) if isinstance(rec["explanations"], str) else rec["explanations"]
            for asin, e in (expl or {}).items():
                src[(rec["system"], rec["qid"], asin)] = (e.get("facts") or ev_mod.facts(asin), e.get("evidence", []))
        here = set()
        for r in pd.read_csv(out / "explanations_eval.csv").itertuples(index=False):
            if (r.system, r.variant) in seen or not isinstance(r.text, str):
                continue
            here.add((r.system, r.variant))
            facts, quotes = src[(r.system, r.qid, r.asin)]
            key = grounding._key(r.text, evidence_block(facts, quotes))
            if (claims := claims_cache.get(key)) is not None:
                rows.append({"round": rnd, "system": r.system, "variant": r.variant, "qid": r.qid, "asin": r.asin,
                             "key": key, "text": r.text, "facts": facts, "evidence": quotes, "claude": claims})
        seen |= here
    return rows


def n_unsupported(claims: list[dict]) -> int:
    return sum(c["label"] == "unsupported" for c in claims)


class D3(Part):
    """A seeded random sample of distinct explanation texts that have Claude claims, re-judged with grounding.judge."""
    name, purpose, prefix = "D3", "judge_grounding", "grounding"

    def __init__(self, st: dict):
        super().__init__(st)
        self.rows = explanation_rows(st["d3_rounds"])
        self.first: dict[str, dict] = {}
        for r in self.rows:
            self.first.setdefault(r["key"], r)
        keys = sorted(self.first)
        pick = np.random.default_rng(st["seed"]).choice(len(keys), size=min(st["d3_sample"], len(keys)), replace=False)
        self.sample = [keys[i] for i in pick]
        self.n_universe, self.n_items = len(keys), len(self.sample)

    def items(self) -> list[dict]:
        return [{k: self.first[key][k] for k in ("text", "facts", "evidence")} for key in self.sample]

    def missing(self, key: str) -> list[str]:
        done = grounding._load(self.cache_file(key))
        return [k for k in self.sample if k not in done]

    def calls_needed(self, missing: list) -> int:
        return math.ceil(len(missing) / default_batch(grounding.judge))

    def grade(self, key: str, parse) -> None:
        grounding.judge(self.items(), cache_path=self.cache_file(key), parse=parse, model=key)

    def groups(self) -> Counter:
        return Counter(f"{r['system']}/{r['variant']}" for r in self.rows)

    def plan_line(self) -> str:
        return (f"{self.n_items} of {self.n_universe} distinct explanation texts with Claude claims (seed "
                f"{self.st['seed']}; {len(self.rows)} rows in {len(self.groups())} writer groups from "
                f"{', '.join(self.st['d3_rounds'])}), batches of {default_batch(grounding.judge)}")

    def describe(self) -> dict:
        retest = RESULTS / "judge_audit" / "grounding_test_retest.json"
        sample = set(self.sample)
        return {"n_items": self.n_items, "n_universe_texts": self.n_universe, "n_rows": len(self.rows),
                "rounds": self.st["d3_rounds"], "texts_per_call": default_batch(grounding.judge),
                "rows_per_group": dict(sorted(self.groups().items())),
                "sampled_rows_per_group": dict(sorted(Counter(f"{r['system']}/{r['variant']}" for r in self.rows
                                                              if r["key"] in sample).items())),
                "reference": {"claude_test_retest": json.loads(retest.read_text()) if retest.exists() else None},
                "notes": ["A text is a distinct (explanation text, evidence) pair; Claude's claims are the first "
                          "judgment per text in the official cache, as rescore_grounding.py uses them.",
                          "The first round listed in `rounds` that has a (system, variant) supplies that group's rows, "
                          "so each writer group comes from one run and identical baseline rows are not counted twice.",
                          "The any_unsupported kappa is Cohen's kappa (judge_audit_stats.weighted_kappa with 2 "
                          "categories); CIs come from a bootstrap clustered by request.",
                          "unsupported_rate is undefined for a text without claims; those texts are left out of its "
                          "mean absolute difference.",
                          "Writer ranking: claim-weighted unsupported rate per system/variant over the sampled rows "
                          "both judges judged (ascending = better grounded)."]}

    def analyse(self, key: str) -> dict:
        local = grounding._load(self.cache_file(key))
        got = [k for k in self.sample if k in local]
        rc = {k: grounding.rates(self.first[k]["claude"]) for k in got}
        rl = {k: grounding.rates(local[k]) for k in got}
        rated = [k for k in got
                 if math.isfinite(rc[k]["unsupported_rate"]) and math.isfinite(rl[k]["unsupported_rate"])]
        claims_l = sum(len(local[k]) for k in got)
        claims_c = sum(len(self.first[k]["claude"]) for k in got)
        return {"coverage": coverage(len(got), self.n_items),
                "any_unsupported": binary_agreement([int(rl[k]["any_unsupported"]) for k in got],
                                                    [int(rc[k]["any_unsupported"]) for k in got],
                                                    [self.first[k]["qid"] for k in got], self.st),
                "unsupported_rate": {
                    "n": len(rated),
                    "mean_abs_diff": mean_or_none([abs(rl[k]["unsupported_rate"] - rc[k]["unsupported_rate"])
                                                   for k in rated]),
                    "mean_local": mean_or_none([rl[k]["unsupported_rate"] for k in rated]),
                    "mean_claude": mean_or_none([rc[k]["unsupported_rate"] for k in rated]),
                    "claim_weighted_local": num(sum(n_unsupported(local[k]) for k in got) / claims_l)
                    if claims_l else None,
                    "claim_weighted_claude": num(sum(n_unsupported(self.first[k]["claude"]) for k in got) / claims_c)
                    if claims_c else None},
                "claims_per_text": {"local": num(claims_l / len(got)) if got else None,
                                    "claude": num(claims_c / len(got)) if got else None},
                "writer_ranking": self.ranking(local)}

    def ranking(self, local: dict) -> dict:
        sample = set(self.sample)
        agg: dict[str, dict] = {}
        for r in self.rows:
            if r["key"] not in sample or r["key"] not in local:
                continue
            g = agg.setdefault(f"{r['system']}/{r['variant']}", {"round": r["round"], "rows": 0, "claims_claude": 0,
                                                                "unsupported_claude": 0, "claims_local": 0,
                                                                "unsupported_local": 0})
            g["rows"] += 1
            g["claims_claude"] += len(r["claude"])
            g["unsupported_claude"] += n_unsupported(r["claude"])
            g["claims_local"] += len(local[r["key"]])
            g["unsupported_local"] += n_unsupported(local[r["key"]])
        for g in agg.values():
            for who in ("claude", "local"):
                g[f"rate_{who}"] = g[f"unsupported_{who}"] / g[f"claims_{who}"] if g[f"claims_{who}"] else None
        ranked = [n for n, g in agg.items() if g["rate_claude"] is not None and g["rate_local"] is not None]
        return {"groups": {n: {**g, "rate_claude": num(g["rate_claude"]), "rate_local": num(g["rate_local"])}
                           for n, g in sorted(agg.items())},
                "n_groups": len(ranked),
                "kendall_tau": num(kendall([agg[n]["rate_claude"] for n in ranked],
                                           [agg[n]["rate_local"] for n in ranked])),
                "order_claude": sorted(ranked, key=lambda n: agg[n]["rate_claude"]),
                "order_local": sorted(ranked, key=lambda n: agg[n]["rate_local"])}


PART_CLASSES = {"D1": D1, "D2": D2, "D3": D3}


# ----------------------------------------------------------------------------------------------- identity, cool-down
def identity(key: str, st: dict) -> dict:
    """What a judge's caches were graded with: the pinned model file and both judge prompt versions."""
    pin = local_llm.pins().get(key, {}).get(st["format"]) or {}
    f = ((pin.get("files") or {}).get(st["quant"]) or [{}])[0]
    return {"model_key": key, "format": st["format"], "quant": st["quant"], "repo": pin.get("repo"),
            "revision": pin.get("revision"), "file": f.get("name"), "sha256": f.get("sha256"),
            "chat_template_kwargs": local_llm.cfg()["candidates"].get(key, {}).get("chat_template_kwargs") or {},
            "relevance_prompt": judge.PROMPT_VERSION, "grounding_prompt": grounding.PROMPT_VERSION}


def check_identity(key: str, st: dict, write: bool) -> str:
    """'same' or 'new' (recorded when `write`); SystemExit if the caches were graded with another model or prompt."""
    cur, path = identity(key, st), LOCAL_DIR / f"identity_{key}.json"
    if path.exists():
        old = json.loads(path.read_text())
        diff = {k: [old.get(k), cur.get(k)] for k in sorted(set(old) | set(cur)) if old.get(k) != cur.get(k)}
        if diff:
            raise SystemExit(f"{key}: the caches in {rel(LOCAL_DIR)} were graded with a different model file or prompt "
                             f"(recorded vs now: {diff}); move {rel(LOCAL_DIR)}/*_{key}.jsonl and identity_{key}.json "
                             "away to grade again")
        return "same"
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cur, indent=1))
    return "new"


def temperatures() -> dict | None:
    """CPU and GPU temperature from one `macmon pipe` sample; None if macmon is missing or gives no reading."""
    if not shutil.which("macmon"):
        return None
    try:
        out = subprocess.run(["macmon", "pipe", "-s", "1", "-i", "500"], capture_output=True, text=True,
                             timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        m = local_monitor.parse_macmon(line)
        if m.get("cpu_temp_c") is not None or m.get("gpu_temp_c") is not None:
            return {"cpu_temp_c": m.get("cpu_temp_c"), "gpu_temp_c": m.get("gpu_temp_c")}
    return None


def _hottest(t: dict) -> float:
    return max(v for v in t.values() if v is not None)


def cool_down(between_models: bool, st: dict, sleep=time.sleep) -> dict:
    """safety.cooldown: the fixed gap between two models, then wait (at most max_wait_s) until CPU and GPU are below
    start_below_c, so each judge's timing starts from a similar thermal state. Without macmon only the gap applies."""
    cd = local_llm.cfg()["safety"]["cooldown"]
    t0 = time.time()
    if between_models:
        sleep(cd["between_models_s"])
    t1 = time.time()
    temps = temperatures()
    while temps and _hottest(temps) >= cd["start_below_c"] and time.time() - t1 < cd["max_wait_s"]:
        sleep(st["temp_poll_s"])
        temps = temperatures()
    return {"waited_s": round(time.time() - t0, 1), "start_temps": temps,
            "below_start_threshold": None if not temps else _hottest(temps) < cd["start_below_c"]}


def window(samples: list[dict], t0: float, t1: float) -> dict:
    """Monitor samples taken while one part ran (t: seconds since the monitor started). Gross system energy = mean
    macmon system power x the part's wall time (idle draw included; None without macmon), mean GPU power and peaks."""
    s = [x for x in samples if t0 <= x.get("t", -1.0) <= t1]
    sys_w = [x["sys_w"] for x in s if x.get("sys_w") is not None]

    def peak(k):
        v = [x[k] for x in s if x.get(k) is not None]
        return max(v) if v else None
    return {"n_samples": len(s), "energy_j": num(np.mean(sys_w) * (t1 - t0), 1) if sys_w else None,
            "mean_sys_w": mean_or_none(sys_w),
            "mean_gpu_w": mean_or_none([x["gpu_w"] for x in s if x.get("gpu_w") is not None]),
            "max_cpu_temp_c": peak("cpu_temp_c"), "max_gpu_temp_c": peak("gpu_temp_c"),
            "peak_wired_gb": peak("wired_gb"), "max_swap_gb": peak("swap_gb")}


# ----------------------------------------------------------------------------------------------- grading
def run_part(part: Part, key: str, parse: LocalParse, info: dict) -> None:
    """Grade what is missing for one part and append its timing record (also when it stops early)."""
    mon = info["monitor"]
    n_todo = len(part.missing(key))
    parse.start_part(part.name)
    c0, t0 = len(parse.calls), time.time()
    print(f"{key} {part.name}: grading {n_todo} items", flush=True)
    stopped = None
    try:
        part.grade(key, parse)
        if mon.aborted:
            raise StudyAborted(f"monitor abort: {mon.aborted}")
    except StudyAborted as e:
        stopped = str(e)
        raise
    finally:
        t1 = time.time()
        calls = parse.calls[c0:]
        rec = {"ts": now(), "judge": key, "part": part.name, "purpose": part.purpose, "n_todo": n_todo,
               "n_graded": n_todo - len(part.missing(key)), "n_calls": len(calls),
               "n_failed_calls": sum(not c["ok"] for c in calls), "wall_s": round(t1 - t0, 3),
               "latency_s": round(sum(c.get("latency_s") or 0.0 for c in calls), 3),
               "tokens_in": sum(c.get("tokens_in") or 0 for c in calls),
               "tokens_out": sum(c.get("tokens_out") or 0 for c in calls),
               "monitor": window(list(mon.samples), t0 - mon.t0, t1 - mon.t0),
               "server": {k: info.get(k) for k in ("run_id", "runtime_version", "load_s", "estimate_gb", "size_gb",
                                                   "ctx", "device")},
               "stopped": stopped}
        append_jsonl(STAGE_DIR / "timing.jsonl", [rec])
        append_jsonl(STAGE_DIR / "calls.jsonl", calls)
        print(f"{key} {part.name}: {rec['n_graded']} of {n_todo} graded in {rec['wall_s']:.0f} s "
              f"({rec['n_failed_calls']} of {len(calls)} calls failed)", flush=True)


def preflight_now(key: str, st: dict) -> tuple[float, float, list[str]]:
    """serving()'s pre-flight for this judge, run now (read only): (estimate GB, budget GB, failed checks)."""
    est, budget = need_gb(key, st["format"], st["quant"], "judge")
    _, checks = local_monitor.preflight(need_gb=est, budget_gb=budget, port=local_llm.cfg()["roles"]["judge"]["port"])
    return est, budget, [f"{c['check']} ({c['detail']})" for c in checks if not c["ok"]]


def grade_all(parts: dict[str, Part], judges: list[str], st: dict) -> dict[str, dict]:
    """Serve each judge in turn (only if something is missing) and grade the selected parts. A judge that cannot
    start (pre-flight - checked before the cool-down wait - or load) is recorded and the next one is tried; a monitor
    abort or a judge that keeps failing (StudyAborted) stops the whole study."""
    for key in judges:                                            # refuse stale caches before serving anything
        check_identity(key, st, write=False)
    status: dict[str, dict] = {}
    served = False
    for key in judges:
        todo = {name: len(p.missing(key)) for name, p in parts.items()}
        if not any(todo.values()):
            status[key] = {"status": "cached", "todo": todo}
            print(f"{key}: every selected item is already graded; not served")
            continue
        status[key] = {"status": "starting", "todo": todo}
        parse = LocalParse(key, st["max_consecutive_failures"])
        try:
            if failed := preflight_now(key, st)[2]:
                raise LocalFailure("pre-flight failed: " + "; ".join(failed))
            cd = status[key]["cooldown"] = cool_down(served, st)
            print(f"{key}: cool-down {cd['waited_s']} s, start temperatures {cd['start_temps']}", flush=True)
            with serving("judge", key, st["format"], st["quant"], out_dir=STAGE_DIR) as info:
                served = True
                check_identity(key, st, write=True)
                print(f"{key}: serving on 127.0.0.1:{info['port']} (loaded in {info.get('load_s')} s, "
                      f"estimate {info['estimate_gb']} GB)", flush=True)
                local_llm.warm("judge")                           # model load and prompt-cache setup are not timed
                for name, p in parts.items():
                    if todo[name]:
                        run_part(p, key, parse, info)
            status[key]["status"] = "done"
        except (LocalFailure, StudyAborted) as e:
            stop = isinstance(e, StudyAborted) or local_llm.abort_reason() is not None   # e.g. abort while loading
            status[key].update(status="aborted" if stop else "failed", error=str(e))
            print(f"{key}: {'STUDY STOPPED' if stop else 'could not run'} - {e}")
        finally:
            append_jsonl(STAGE_DIR / "runs.jsonl", [{"ts": now(), "judge": key, **status[key]}])
        if status[key]["status"] == "aborted":
            break
    return status


# ----------------------------------------------------------------------------------------------- reports
def claude_costs() -> dict:
    """The Claude judge's logged calls by purpose. Per item = logged spend or latency / judgments in the official cache
    (approximate: a failed call is billed but leaves no judgment)."""
    log = read_jsonl(COST_LOG)
    items = {"judge_relevance": len(read_jsonl(judge.JUDGMENTS)), "judge_grounding": len(read_jsonl(grounding.CACHE))}
    out = {}
    for purpose, n_items in items.items():
        rs = [r for r in log if r.get("purpose") == purpose]
        if not rs:
            continue
        lat = [r["latency_s"] for r in rs if r.get("latency_s") is not None]
        usd = sum(r.get("usd") or 0.0 for r in rs)
        out[purpose] = {"models": sorted({str(r.get("model")) for r in rs}), "calls": len(rs), "usd_total": num(usd, 4),
                        "usd_per_call": num(usd / len(rs)), "call_latency_mean_s": mean_or_none(lat),
                        "call_latency_p50_s": num(np.percentile(lat, 50)) if lat else None,
                        "call_latency_p95_s": num(np.percentile(lat, 95)) if lat else None,
                        "tokens_in_per_call": mean_or_none([r.get("tokens_in") or 0 for r in rs]),
                        "tokens_out_per_call": mean_or_none([r.get("tokens_out") or 0 for r in rs]),
                        "cached_items": n_items, "usd_per_item": num(usd / n_items) if n_items else None,
                        "latency_s_per_item": num(sum(lat) / n_items) if n_items else None}
    return out


def costs() -> dict:
    """D4: latency and energy per item of every local judge and part (all timing records) vs the Claude judge."""
    timing, calls = read_jsonl(STAGE_DIR / "timing.jsonl"), read_jsonl(STAGE_DIR / "calls.jsonl")
    by: dict[tuple[str, str], list[dict]] = {}
    for r in timing:
        by.setdefault((r["judge"], r["part"]), []).append(r)
    judges: dict[str, dict] = {}
    for (key, part), recs in sorted(by.items()):
        items = sum(r["n_todo"] for r in recs)
        lat = [c["latency_s"] for c in calls if c.get("judge") == key and c.get("part") == part
               and c.get("latency_s") is not None]
        with_e = [r for r in recs if r["monitor"].get("energy_j") is not None]
        e_items = sum(r["n_todo"] for r in with_e)
        energy = sum(r["monitor"]["energy_j"] for r in with_e)
        wall = sum(r["wall_s"] for r in recs)

        def per_item(total, n=items):
            return num(total / n) if n else None
        judges.setdefault(key, {})[part] = {
            "purpose": recs[0]["purpose"], "runs": len(recs), "items": items,
            "graded": sum(r["n_graded"] for r in recs), "calls": sum(r["n_calls"] for r in recs),
            "failed_calls": sum(r["n_failed_calls"] for r in recs), "wall_s": num(wall, 1),
            "wall_s_per_item": per_item(wall), "latency_s_per_item": per_item(sum(r["latency_s"] for r in recs)),
            "call_latency_p50_s": num(np.percentile(lat, 50)) if lat else None,
            "call_latency_p95_s": num(np.percentile(lat, 95)) if lat else None,
            "tokens_in_per_item": per_item(sum(r["tokens_in"] for r in recs)),
            "tokens_out_per_item": per_item(sum(r["tokens_out"] for r in recs)),
            "energy_j": num(energy, 1) if with_e else None,
            "energy_j_per_item": per_item(energy, e_items) if with_e else None,
            "mean_sys_w": mean_or_none([r["monitor"]["mean_sys_w"] for r in recs if r["monitor"].get("mean_sys_w")]),
            "max_cpu_temp_c": max((r["monitor"]["max_cpu_temp_c"] for r in recs
                                   if r["monitor"].get("max_cpu_temp_c") is not None), default=None),
            "max_gpu_temp_c": max((r["monitor"]["max_gpu_temp_c"] for r in recs
                                   if r["monitor"].get("max_gpu_temp_c") is not None), default=None),
            "usd_per_item": 0.0,
            "runtime_version": recs[-1]["server"].get("runtime_version"), "load_s": recs[-1]["server"].get("load_s")}
    return {"part": "D4", "generated": now(), "judges": judges, "claude": claude_costs(),
            "notes": ["Local items = items a part set out to grade (resumed runs add up); latency = sum of call "
                      "latencies, wall = the part's elapsed time.",
                      "Local energy is gross system energy (mean macmon system power while the part ran x its wall "
                      "time, idle draw included); None when macmon was not available. Electricity is not priced "
                      "(usd 0).",
                      "Claude per item = the logged spend or latency of every judge call for that purpose / the number "
                      "of judgments in its official cache (approximate: a failed call is billed but leaves no "
                      "judgment). Claude's relevance calls were batched like D2, its grounding calls like D3."]}


def decision_rows(d: dict) -> list[dict]:
    """Pre-registered 'fit for screening' rule from configs/local_models.yaml decision.judge_fit_for_screening (frozen
    at CP4): kappa_w_vs_claude_min, kappa_w_lower_ci_min, kappa_w_vs_consensus_min, kendall_tau_final4,
    grounding_agreement_min, grounding_kappa_min (and an optional coverage_min); a threshold that is not set is not
    checked. No rule -> no decision rows."""
    rule = (local_llm.cfg().get("decision") or {}).get("judge_fit_for_screening") or {}
    if not rule:
        return []
    judges = sorted({k for p in ("D1", "D2", "D3") for k in d.get(p, {}).get("judges", {})})
    rows = []
    for key in judges:
        j1, j2, j3 = (d.get(p, {}).get("judges", {}).get(key, {}) for p in ("D1", "D2", "D3"))
        metrics = {"d2_kappa_w_vs_claude": ("kappa_w_vs_claude_min", j2.get("vs_claude", {}).get("kappa_w")),
                   "d2_kappa_w_ci_lo": ("kappa_w_lower_ci_min", j2.get("vs_claude", {}).get("kappa_w_ci_lo")),
                   "d1_kappa_w_vs_consensus": ("kappa_w_vs_consensus_min", j1.get("vs_consensus", {}).get("kappa_w")),
                   "d2_kendall_tau_final": ("kendall_tau_final4", j2.get("ndcg", {}).get("kendall_tau_final")),
                   "d3_any_unsupported_agreement": ("grounding_agreement_min",
                                                    j3.get("any_unsupported", {}).get("agreement")),
                   "d3_kappa_any_unsupported": ("grounding_kappa_min", j3.get("any_unsupported", {}).get("kappa"))}
        for p, j in (("d1", j1), ("d2", j2), ("d3", j3)):
            metrics[f"{p}_coverage"] = ("coverage_min", (j.get("coverage") or {}).get("share"))
        checks = {name: None if value is None else float(value >= rule[thr])
                  for name, (thr, value) in metrics.items() if rule.get(thr) is not None}
        vals = list(checks.values())
        fit = 0.0 if 0.0 in vals else (1.0 if vals and None not in vals else None)
        rows.append({"judge": key, "part": "decision", "metric": "fit_for_screening", "value": fit, "ci_lo": None,
                     "ci_hi": None, "n": None})
        rows += [{"judge": key, "part": "decision", "metric": f"check_{name}", "value": v, "ci_lo": None, "ci_hi": None,
                  "n": None} for name, v in checks.items()]
    return rows


def summary_rows() -> list[dict]:
    """summary.csv: one row per judge, part and metric, from the part files in results/round_6/stage_d/."""
    d = {p: json.loads((STAGE_DIR / f"{p.lower()}.json").read_text()) for p in ("D1", "D2", "D3", "D4")
         if (STAGE_DIR / f"{p.lower()}.json").exists()}
    rows: list[dict] = []

    def add(who, part, metric, value, lo=None, hi=None, n=None):
        if value is not None:
            rows.append(dict(zip(SUMMARY_COLS, (who, part, metric, value, lo, hi, n), strict=True)))

    def add_agreement(who, part, suffix, a):
        if a.get("n"):
            add(who, part, f"kappa_w_{suffix}", a["kappa_w"], a["kappa_w_ci_lo"], a["kappa_w_ci_hi"], a["n"])
            for m in ("exact", "within_1", "binary"):
                add(who, part, f"{m}_{suffix}", a[m], n=a["n"])

    def add_coverage(who, part, j):
        add(who, part, "coverage", j["coverage"]["share"], n=j["coverage"]["n_items"])

    if "D1" in d:
        ref = d["D1"]["reference"]
        add_agreement("claude", "D1", "vs_consensus", ref["claude_vs_consensus"])
        inter = ref["inter_annotator"]
        add("annotators", "D1", "inter_annotator_kappa_w", inter["kappa_w"], n=inter["n"])
        for key, j in d["D1"]["judges"].items():
            add_coverage(key, "D1", j)
            add_agreement(key, "D1", "vs_claude", j["vs_claude"])
            add_agreement(key, "D1", "vs_consensus", j["vs_consensus"])
    if "D2" in d:
        for key, j in d["D2"]["judges"].items():
            add_coverage(key, "D2", j)
            add_agreement(key, "D2", "vs_claude", j["vs_claude"])
            for m in ("kendall_tau_all", "kendall_tau_final", "mean_abs_ndcg_diff", "mean_abs_ndcg_diff_final"):
                add(key, "D2", m, j["ndcg"][m])
    if "D3" in d:
        retest = d["D3"]["reference"].get("claude_test_retest") or {}
        add("claude", "D3", "test_retest_any_unsupported_agreement", retest.get("any_unsupported_agreement"),
            n=retest.get("texts_judged_twice"))
        add("claude", "D3", "test_retest_mean_abs_diff_unsupported_rate", retest.get("mean_abs_diff_unsupported_rate"),
            n=retest.get("texts_judged_twice"))
        for key, j in d["D3"]["judges"].items():
            add_coverage(key, "D3", j)
            a = j["any_unsupported"]
            if a.get("n"):
                add(key, "D3", "any_unsupported_agreement", a["agreement"], a["agreement_ci_lo"], a["agreement_ci_hi"],
                    a["n"])
                add(key, "D3", "kappa_any_unsupported", a["kappa"], a["kappa_ci_lo"], a["kappa_ci_hi"], a["n"])
            u = j["unsupported_rate"]
            add(key, "D3", "mean_abs_diff_unsupported_rate", u["mean_abs_diff"], n=u["n"])
            add(key, "D3", "claim_weighted_unsupported_local", u["claim_weighted_local"], n=j["coverage"]["n_judged"])
            add(key, "D3", "claim_weighted_unsupported_claude", u["claim_weighted_claude"], n=j["coverage"]["n_judged"])
            add(key, "D3", "writer_kendall_tau", j["writer_ranking"]["kendall_tau"], n=j["writer_ranking"]["n_groups"])
    if "D4" in d:
        for key, by_part in d["D4"]["judges"].items():
            for part, c in by_part.items():
                for m in ("latency_s_per_item", "wall_s_per_item", "energy_j_per_item", "call_latency_p50_s",
                          "call_latency_p95_s", "usd_per_item"):
                    add(key, part, m, c.get(m), n=c.get("items"))
        for purpose, c in d["D4"]["claude"].items():
            for m in ("latency_s_per_item", "usd_per_item", "usd_per_call", "call_latency_p50_s", "call_latency_p95_s"):
                add("claude", "D3" if purpose == "judge_grounding" else "D2", m, c.get(m), n=c.get("cached_items"))
    return rows + decision_rows(d)


def report(parts: dict[str, Part], judges: list[str], st: dict) -> pd.DataFrame:
    """Rebuild the selected parts' files (every judge with a cache, plus the requested ones), d4.json and
    summary.csv."""
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    for p in parts.values():
        res = {"part": p.name, "generated": now(), "settings": st, **p.describe(), "judges": {}}
        for key in dict.fromkeys([*judges, *p.cached_judges()]):
            ident = LOCAL_DIR / f"identity_{key}.json"
            res["judges"][key] = {"identity": json.loads(ident.read_text()) if ident.exists() else None,
                                  **p.analyse(key)}
        (STAGE_DIR / f"{p.name.lower()}.json").write_text(json.dumps(res, indent=1))
    (STAGE_DIR / "d4.json").write_text(json.dumps(costs(), indent=1))
    df = pd.DataFrame(summary_rows(), columns=SUMMARY_COLS)
    df.to_csv(STAGE_DIR / "summary.csv", index=False)
    return df


# ----------------------------------------------------------------------------------------------- plan, CLI
def plan(parts: dict[str, Part], judges: list[str], st: dict) -> int:
    """--dry-run: what would be graded and served; checks pins, cache identity and today's pre-flight (read only)."""
    print("Stage D plan - dry run: no server is started, no model is called, nothing is written")
    print("settings:", json.dumps(st))
    for p in parts.values():
        print(f"{p.name}: {p.plan_line()}")
    print(f"D4: {len(read_jsonl(STAGE_DIR / 'timing.jsonl'))} timing records so far; Claude judge calls from "
          f"{rel(COST_LOG)}")
    bad = 0
    for key in judges:
        ident = identity(key, st)
        try:
            caches = check_identity(key, st, write=False)
        except SystemExit as e:
            caches, bad = f"MISMATCH: {e}", bad + 1
        try:
            est, budget, failed = preflight_now(key, st)
            mem = f"estimate {est:.1f} GB (budget {budget} GB)"
            pre = "FAIL - " + "; ".join(failed) if failed else "PASS"
        except LocalFailure as e:
            mem, pre, bad = "-", f"cannot check ({e})", bad + 1
        print(f"judge {key}: {ident['repo']}@{(ident['revision'] or '?')[:7]} {ident['file']}, {mem}; caches: {caches}")
        print(f"  pre-flight now: {pre}")
        for p in parts.values():
            miss = p.missing(key)
            print(f"  {p.name}: {len(miss)} of {p.n_items} items to grade -> {p.calls_needed(miss)} calls")
    return 1 if bad else 0


def parse_parts(text: str) -> list[str]:
    names = [x.strip().upper() for x in text.split(",") if x.strip()]
    bad = [x for x in names if x not in (*GRADED_PARTS, "D4")]
    if bad or not names:
        raise SystemExit(f"--parts takes D1, D2, D3 (graded and reported) and D4 (reports only), got {text!r}")
    return [x for x in GRADED_PARTS if x in names]


def parse_judges(text: str | None) -> list[str]:
    cands = local_llm.cfg()["candidates"]
    keys = [k for k, c in cands.items() if "judge" in c.get("roles", [])] if text is None else \
        [x.strip() for x in text.split(",") if x.strip()]
    bad = [k for k in keys if "judge" not in cands.get(k, {}).get("roles", [])]
    if bad:
        raise SystemExit(f"not a judge candidate in configs/local_models.yaml: {bad}")
    return keys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default="D1,D2,D3",
                    help="parts to grade and report (default D1,D2,D3); d4.json and summary.csv are always rebuilt, "
                         "so --parts D4 only rebuilds them")
    ap.add_argument("--judges", default=None,
                    help="local judge model keys, comma-separated (default: every candidate with the judge role in "
                         "configs/local_models.yaml)")
    ap.add_argument("--dry-run", action="store_true",
                    help="plan only: items and calls per judge and part, pins, cache identity and today's pre-flight; "
                         "no server, no model call, nothing written")
    args = ap.parse_args(argv)
    st, names, judges = settings(), parse_parts(args.parts), parse_judges(args.judges)
    parts = {n: PART_CLASSES[n](st) for n in names}
    if args.dry_run:
        return plan(parts, judges, st)
    status = grade_all(parts, judges, st) if parts else {}
    df = report(parts, judges, st)
    if not df.empty:
        print(df.to_string(index=False))
    print(f"wrote {rel(STAGE_DIR)}/: {', '.join(p.lower() + '.json' for p in names)}{', ' if names else ''}d4.json, "
          "summary.csv")
    if any(s["status"] == "aborted" for s in status.values()):
        return 3
    return 1 if any(s["status"] == "failed" for s in status.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
