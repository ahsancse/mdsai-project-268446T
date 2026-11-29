#!/usr/bin/env python
"""Round 6, Stage B: screen local readers and writers on development data only (never the 90 evaluation requests).

    python scripts/evaluation/local_screen.py --role reader --runs q35_2b:fs_json,q35_2b:fs_free,baseline:inproc
    python scripts/evaluation/local_screen.py --role writer --writers q35_2b,q35_4b --baseline
    --dry-run    print the plan; nothing is started
    --limit N    smoke run on the first N rows / requests, written to results/round_6/stage_b/limit_N/
    --skip-done  skip runs whose run file already covers exactly the planned rows (resume after a stop)

Readers: every row of round6.dev.reader_rows (configs/local_models.yaml), strata distilled / paraphrased / template.
A run is key:condition; the condition (reader_conditions) sets format, quant, prompt, decoding and adapter ("{key}" is
filled in with the model key). 'baseline:inproc' is the in-process M_slm_final reader (no server). Each row is a fresh
reading with the pipeline's output guards - slm.extract + pipeline.guard_ranges, i.e. pipeline.extract(text, "slm",
use_cache=False, opts) without its append to the committed extraction cache (results/cache/, which holds the forms of
the evaluation requests) - scored against the row's label with metrics.form_scores.
Writers: the first round6.dev.writer_requests distilled dev rows (file order) whose request shares no content 3-gram
with an evaluation request (toyrec.eval.leakage; the leakage check is the only use of the evaluation requests). The
row's label is the gold form, so only the writer varies: extractor 'gold', hybrid retrieval, form query, avoid filters,
relax, explainer 'slm' with GGUF q4_k_m, prompt v2 and the NLI gate (reject). --baseline adds the in-process
configs/explain.yaml final_small_writer.

Safety: every server runs under toyrec.local_serve.serving (pre-flight, resource monitor, always stopped); the
in-process baselines get the same pre-flight and monitor and run last, so no in-process model stays loaded next to a
server. Before each model: a pause of safety.cooldown.between_models_s after the previous one, then a wait until CPU
and GPU are below start_below_c (at most max_wait_s; skipped without macmon). Strict: the first infrastructure error
(server down, timeout, identity mismatch, monitor abort) stops the screen; the rows read so far go to failed/.

Outputs (results/round_6/stage_b/; serving() appends one record per server to resources.jsonl):
  runs/reader__<key>__<condition>.csv (+ .meta.json)  one file per run, replaced by a re-run of that run
  reader_rows.csv, reader_summary.csv                  rebuilt from every run file after each invocation
  runs/writer__<key>.csv (+ .jsonl, .meta.json)        one row per explanation; the .jsonl keeps texts and evidence
  writer_rows.csv, writer_summary.csv
  failures.jsonl, failed/                              stopped runs and their partial rows (never merged)
Reader rows: key, condition, row_index (0-based line of the dev file), stratum, json_valid, error, thinking_leak,
latency_s, tokens_in/out, form_<field> for every metrics.form_scores field, pred_form. Writer rows: key,
request_index (dev-file line), rank, asin, source, shown_model (source == 'slm'), generated, rule_ok, constraint_ok,
nli_ok (NaN where that gate was not reached), problems, words, n_citations, latency_s, explain_s (per request).
reader_summary (per key x condition x stratum, plus 'all'): n, json_valid, thinking_leak, errors, guarded, truncated,
form_score5 with _lo/_hi (bootstrap 95% CI), the mean of every other form_ field, latency_p50_s/p95_s, mean tokens.
writer_summary (per writer): n_requests, n_expl, shown_share with _lo/_hi (bootstrap CI clustered by request),
generated, rule_pass (share of all explanations), constraint_pass and nli_pass (each among the texts that reached that
gate; with NLI in reject mode rule_pass x constraint_pass x nli_pass = shown_share), errors, truncated, words_mean / citations_mean /
cited_share (generated texts), explain_p50_s/p95_s (per request: the top-3 explanations), mean tokens.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import pandas as pd

from toyrec import local_llm, local_monitor, local_serve, pipeline
from toyrec.config import MODELS, RESULTS, ROOT, load
from toyrec.eval import leakage, metrics
from toyrec.eval.stats import bootstrap_ci, bootstrap_ci_clustered
from toyrec.explain import writer
from toyrec.extract import rules, slm
from toyrec.extract.schema import PreferenceForm
from toyrec.local_llm import LocalFailure

STAGE = RESULTS / "round_6" / "stage_b"
STRATA = ("distilled", "paraphrased", "template")
BASELINE = "baseline"
WARM_TEXT = "A toy for a 5 year old."   # generic warm-up request (the one local_llm.warm sends), never a dev/eval row
# Stage B writer protocol (plan: every candidate writes with prompt v2 through the existing gates); a
# round6.dev.writer_opts mapping in configs/local_models.yaml overrides these values
WRITER_SCREEN = {"format": "gguf", "quant": "q4_k_m", "prompt": "v2", "nli_mode": "reject"}
TEMP_POLL_S = 15                        # cool-down temperature poll (safety.cooldown.poll_s overrides)
GATE_CONSTRAINT = re.compile(r"^unsupported \w+ claim$")       # writer.constraint_problems
GATE_NLI = ("not entailed", "no entailed sentence")             # writer.verify (reject / keep_entailed)
NAN = float("nan")


class Stop(RuntimeError):
    """An infrastructure failure: the screen stops instead of scoring rule or template fallbacks (strict)."""


def cfg() -> dict:
    return load("local_models")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def stage_dir(limit: int | None) -> Path:
    """Full screens write to results/round_6/stage_b/; smoke runs (--limit) to a subfolder, so they never mix."""
    return STAGE if limit is None else STAGE / f"limit_{limit}"


# ----------------------------------------------------------------------------------------------- development data
def stratum(row: dict) -> str:
    return "distilled" if row.get("distilled") else "paraphrased" if row.get("paraphrased") else "template"


def _content(row: dict, role: str) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == role)


def row_text(row: dict) -> str:
    return _content(row, "user")


def row_gold(row: dict) -> dict:
    return json.loads(_content(row, "assistant"))


def dev_path() -> Path:
    return ROOT / cfg()["round6"]["dev"]["reader_rows"]


def dev_rows(limit: int | None = None) -> list[tuple[int, dict]]:
    """(0-based line, row) for every row of the development file, in file order."""
    path = dev_path()
    if not path.exists():
        raise SystemExit(f"development data missing: {path}")
    rows = [(i, json.loads(line)) for i, line in enumerate(path.read_text().splitlines()) if line.strip()]
    return rows[:limit] if limit else rows


def check_labels(rows: list[tuple[int, dict]]) -> None:
    """Every gold label must be a valid form before any model starts (not halfway through a run)."""
    for i, r in rows:
        try:
            PreferenceForm(**row_gold(r))
        except (ValueError, TypeError, KeyError, StopIteration) as e:
            raise SystemExit(f"dev line {i}: invalid gold label ({str(e)[:200]})") from e


def writer_requests(limit: int | None = None) -> list[tuple[int, dict]]:
    """The first round6.dev.writer_requests distilled dev rows (file order) whose request shares no content 3-gram
    with any evaluation request."""
    n = cfg()["round6"]["dev"]["writer_requests"]
    clean = [(i, r) for i, r in dev_rows() if r.get("distilled") and not leakage.leaks(row_text(r), 3)]
    if len(clean) < n:
        raise SystemExit(f"only {len(clean)} leakage-clean distilled dev rows; round6.dev.writer_requests asks for {n}")
    return clean[:n][:limit] if limit else clean[:n]


# ----------------------------------------------------------------------------------------------- runs and options
def check_key(key: str, hint: str) -> None:
    if key not in cfg()["candidates"]:
        raise SystemExit(f"unknown model key {key!r} (configs/local_models.yaml candidates: "
                         f"{', '.join(cfg()['candidates'])}; {hint})")


def parse_runs(spec: str) -> list[tuple[str, str]]:
    runs: list[tuple[str, str]] = []
    for item in filter(None, (s.strip() for s in spec.split(","))):
        key, sep, cond = item.partition(":")
        if not (sep and key and cond):
            raise SystemExit(f"bad run {item!r} (expected key:condition, e.g. q35_2b:fs_json or {BASELINE}:inproc)")
        if (key, cond) in runs:
            raise SystemExit(f"run {item} is listed twice")
        runs.append((key, cond))
    if not runs:
        raise SystemExit("--runs lists no run")
    return runs


def parse_writers(spec: str) -> list[str]:
    keys = list(dict.fromkeys(filter(None, (s.strip() for s in spec.split(",")))))
    for k in keys:
        check_key(k, "--baseline adds the in-process writer")
    return keys


def reader_opts(key: str, condition: str) -> dict:
    """System.extractor_opts for a reader run; {} = the in-process baseline reader."""
    if key == BASELINE:
        if condition != "inproc":
            raise SystemExit(f"the baseline reader runs only as {BASELINE}:inproc (in-process, no server)")
        return {}
    check_key(key, f"the in-process reader is {BASELINE}:inproc")
    conds = cfg()["reader_conditions"]
    if condition not in conds:
        raise SystemExit(f"unknown reader condition {condition!r} (reader_conditions: {', '.join(conds)})")
    c = conds[condition]
    adapter = c.get("adapter")
    return {"backend": "local", "local_model": key, "format": c["format"], "quant": c["quant"], "prompt": c["prompt"],
            "constrained": bool(c.get("constrained", False)), "adapter": adapter.format(key=key) if adapter else None}


def writer_opts(key: str) -> dict:
    """System.writer_opts for a writer run: a local GGUF model under the Stage B protocol, or the baseline
    (configs/explain.yaml final_small_writer, in-process MLX)."""
    if key == BASELINE:
        return dict(load("explain")["final_small_writer"])
    check_key(key, "--baseline adds the in-process writer")
    return {"backend": "local", "local_model": key, **WRITER_SCREEN, **(cfg()["round6"].get("writer_protocol") or {})}


def writer_system(key: str, opts: dict) -> pipeline.System:
    return pipeline.System(f"stage_b_writer_{key}", extractor="gold", retriever="hybrid", query_from_form=True,
                           use_avoid=True, relax=True, explainer="slm", writer_opts=opts)


def baseline_last(items: list[tuple]) -> list[tuple]:
    """In-process baselines run after every server, so no in-process model stays loaded next to a server."""
    return [x for x in items if x[0] != BASELINE] + [x for x in items if x[0] == BASELINE]


# ----------------------------------------------------------------------------------------------- per-row records
def read_form(text: str, opts: dict) -> tuple[PreferenceForm, dict]:
    """A fresh model reading with the pipeline's output guards (pipeline.extract minus the extraction-cache write)."""
    form, info = slm.extract(text, opts or None)
    return pipeline.guard_ranges(text, form, info)


def reader_record(key: str, condition: str, idx: int, row: dict, form: PreferenceForm, info: dict) -> dict:
    scores = metrics.form_scores(form.model_dump(), row_gold(row))
    return {"key": key, "condition": condition, "row_index": idx, "stratum": stratum(row), "text_sha": sha(row_text(row)),
            "json_valid": not info["fallback"], "error": info.get("error") or "",
            "thinking_leak": bool(info.get("thinking_leak", False)), "finish_reason": info.get("finish_reason") or "",
            "guarded": ";".join(info.get("guarded", [])), "latency_s": round(float(info.get("latency_s", 0.0)), 4),
            "tokens_in": int(info.get("slm_tokens_in", 0)), "tokens_out": int(info.get("slm_tokens_out", 0)),
            **{f"form_{k}": v for k, v in scores.items()}, "pred_form": form.model_dump_json()}


def citations(text: str) -> int:
    """Review ids cited in a text ([R1] or [R1, R2]), counted as the claim check reads them."""
    return sum(len(re.findall(r"R\d+", group)) for group in writer._CITE.findall(text or ""))


def gate_flags(model_text: str, problems: list[str], nli_on: bool = True) -> dict:
    """Which gate stopped a model text, read from writer.write()'s problems. The gates run in order - rule check
    (writer.check), constraint-claim rule, NLI - and each sees only texts that passed the earlier ones, so
    constraint_ok / nli_ok are NaN where the gate was not reached (or, for NLI, is off)."""
    constraint = [p for p in problems if GATE_CONSTRAINT.match(p)]
    nli = [p for p in problems if p.startswith(GATE_NLI)]
    rule_ok = bool(model_text) and len(problems) == len(constraint) + len(nli)
    return {"generated": bool(model_text), "rule_ok": rule_ok,
            "constraint_ok": float(not constraint) if rule_ok else NAN,
            "nli_ok": float(not nli) if rule_ok and not constraint and nli_on else NAN}


def writer_records(key: str, idx: int, text: str, res: pipeline.Result, nli_on: bool = True) -> list[dict]:
    out = []
    for rank, (asin, e) in enumerate(res.explanations.items(), 1):
        model_text, problems = e.get("model_text") or "", list(e.get("problems") or [])
        out.append({"key": key, "request_index": idx, "text_sha": sha(text), "rank": rank, "asin": asin,
                    "source": e["source"], "shown_model": e["source"] == "slm", **gate_flags(model_text, problems, nli_on),
                    "problems": "; ".join(problems), "words": len(model_text.split()), "n_citations": citations(model_text),
                    "finish_reason": e.get("finish_reason") or "", "error": e.get("error") or "",
                    "latency_s": round(float(e.get("latency_s", 0.0)), 4),
                    "explain_s": round(float(res.timings.get("explain_s", 0.0)), 4),
                    "tokens_in": int(e.get("slm_tokens_in", 0)), "tokens_out": int(e.get("slm_tokens_out", 0))})
    return out


# ----------------------------------------------------------------------------------------------- summaries
def _r(x) -> float:
    return round(float(x), 6)       # 6 dp, as run_eval: avoids double rounding in reports


def _errors(g: pd.DataFrame) -> int:
    return int((g["error"].fillna("").astype(str) != "").sum())


def _truncated(g: pd.DataFrame) -> float:
    """Share of outputs cut at max_tokens; NaN where no finish reason is reported (the in-process models)."""
    fr = g["finish_reason"].fillna("").astype(str)
    return _r((fr == "length").mean()) if (fr != "").any() else NAN


def summarize_reader(df: pd.DataFrame) -> pd.DataFrame:
    """Per key x condition x stratum (and 'all'): validity, leaks, errors, form_score5 with a bootstrap CI, every
    field mean, p50/p95 latency and mean tokens."""
    fields = [c for c in df.columns if c.startswith("form_") and c != "form_score5"]
    out = []
    for (key, cond), g in df.groupby(["key", "condition"], sort=False):
        for st in ("all", *STRATA):
            gg = g if st == "all" else g[g["stratum"] == st]
            if gg.empty:
                continue
            mean, lo, hi = bootstrap_ci(gg["form_score5"])
            out.append({"key": key, "condition": cond, "stratum": st, "n": len(gg),
                        "json_valid": _r(gg["json_valid"].astype(float).mean()),
                        "thinking_leak": _r(gg["thinking_leak"].astype(float).mean()), "errors": _errors(gg),
                        "guarded": int((gg["guarded"].fillna("").astype(str) != "").sum()), "truncated": _truncated(gg),
                        "form_score5": _r(mean), "form_score5_lo": _r(lo), "form_score5_hi": _r(hi),
                        **{f: _r(gg[f].mean()) for f in fields},
                        "latency_p50_s": _r(gg["latency_s"].quantile(0.5)),
                        "latency_p95_s": _r(gg["latency_s"].quantile(0.95)),
                        "tokens_in": _r(gg["tokens_in"].mean()), "tokens_out": _r(gg["tokens_out"].mean())})
    return pd.DataFrame(out)


def summarize_writer(df: pd.DataFrame) -> pd.DataFrame:
    """Per writer: shown share (bootstrap CI clustered by request), gate pass rates (each among the texts that reached
    the gate), errors, truncation, words and citations of the generated texts, p50/p95 explain_s per request."""
    out = []
    for key, g in df.groupby("key", sort=False):
        per_req = g.drop_duplicates("request_index")
        gen = g[g["generated"].astype(bool)]
        mean, lo, hi = bootstrap_ci_clustered(g["shown_model"].astype(float), g["request_index"])
        out.append({"key": key, "n_requests": len(per_req), "n_expl": len(g),
                    "shown_share": _r(mean), "shown_share_lo": _r(lo), "shown_share_hi": _r(hi),
                    "generated": _r(g["generated"].astype(float).mean()),
                    "rule_pass": _r(g["rule_ok"].astype(float).mean()),
                    "constraint_pass": _r(g["constraint_ok"].astype(float).mean()),
                    "nli_pass": _r(g["nli_ok"].astype(float).mean()),
                    "errors": _errors(g), "truncated": _truncated(g),
                    "words_mean": _r(gen["words"].mean()) if len(gen) else NAN,
                    "citations_mean": _r(gen["n_citations"].mean()) if len(gen) else NAN,
                    "cited_share": _r((gen["n_citations"] > 0).mean()) if len(gen) else NAN,
                    "explain_p50_s": _r(per_req["explain_s"].quantile(0.5)),
                    "explain_p95_s": _r(per_req["explain_s"].quantile(0.95)),
                    "tokens_in": _r(g["tokens_in"].mean()), "tokens_out": _r(g["tokens_out"].mean())})
    return pd.DataFrame(out)


SUMMARIZE = {"reader": summarize_reader, "writer": summarize_writer}


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write through a temporary file, so an interrupted write never leaves a truncated run file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def merge(out: Path, role: str) -> pd.DataFrame | None:
    """Rebuild <role>_rows.csv and <role>_summary.csv from every run file (runs may come from separate invocations)."""
    files = sorted((out / "runs").glob(f"{role}__*.csv"))
    if not files:
        return None
    rows = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    write_csv(rows, out / f"{role}_rows.csv")
    summary = SUMMARIZE[role](rows)
    write_csv(summary, out / f"{role}_summary.csv")
    return summary


def run_done(path: Path, ids: set[tuple[int, str]], col: str) -> bool:
    """True when a run file covers exactly these (dev-file line, text hash) pairs (for --skip-done)."""
    if not path.exists():
        return False
    try:
        df = pd.read_csv(path, usecols=[col, "text_sha"])
    except (ValueError, OSError):        # unreadable or written by an older version: run it again
        return False
    return set(zip(df[col].astype(int), df["text_sha"], strict=True)) == ids


# ----------------------------------------------------------------------------------------------- safety
def temp_c() -> float | None:
    """The hotter of CPU and GPU from one macmon sample; None without macmon or without a temperature reading."""
    if not shutil.which("macmon"):
        return None
    for line in local_monitor.sh("macmon", "pipe", "-s", "1", "-i", "500", timeout=15).splitlines():
        m = local_monitor.parse_macmon(line)
        temps = [t for t in (m.get("cpu_temp_c"), m.get("gpu_temp_c")) if t]
        if temps:
            return float(max(temps))
    return None


def cooldown(first: bool, *, read_temp: Callable[[], float | None] | None = None,
             sleep: Callable[[float], None] | None = None, clock: Callable[[], float] | None = None) -> dict:
    """safety.cooldown: a pause of between_models_s after the previous model, then wait (at most max_wait_s) until CPU
    and GPU are below start_below_c. Without macmon the temperature wait is skipped. A start above the threshold after
    max_wait_s is allowed (the monitor's abort rules still apply) and recorded in the run's meta."""
    read_temp, sleep, clock = read_temp or temp_c, sleep or time.sleep, clock or time.monotonic
    cd = cfg()["safety"]["cooldown"]
    paused = 0 if first else cd["between_models_s"]
    if paused:
        print(f"cool-down: {paused} s between models", flush=True)
        sleep(paused)
    t0 = clock()
    deadline = t0 + cd["max_wait_s"]
    temp = read_temp()
    while temp is not None and temp >= cd["start_below_c"] and clock() < deadline:
        print(f"cool-down: CPU/GPU at {temp:.0f} C, waiting for < {cd['start_below_c']} C", flush=True)
        sleep(min(cd.get("poll_s", TEMP_POLL_S), max(0.0, deadline - clock())))
        temp = read_temp()
    below = temp is None or temp < cd["start_below_c"]
    if not below:
        print(f"WARNING: still {temp:.0f} C after {cd['max_wait_s']} s of cool-down; starting anyway", flush=True)
    return {"paused_s": paused, "waited_s": round(clock() - t0, 1), "start_temp_c": temp, "below_start_c": below,
            "macmon": temp is not None}


@contextmanager
def inprocess(role: str, run_id: str, out: Path, model: dict):
    """The in-process MLX baseline (no server), under the same pre-flight and resource monitor as a server. The
    monitor cannot stop this process, so the run loops check monitor.aborted before every row."""
    if (why := local_llm.abort_reason()):
        raise LocalFailure(f"ABORT marker present ({why}); fix the cause, then delete it")
    est, budget = baseline_need(role)
    ok, checks = local_monitor.preflight(need_gb=est, budget_gb=budget)
    if not ok:
        raise LocalFailure("pre-flight failed: " + "; ".join(f"{c['check']} ({c['detail']})" for c in checks if not c["ok"]))
    mon = local_monitor.Monitor(run_id, out_dir=out)
    mon.start()
    info = {"role": role, "runtime": "mlx_inprocess", "model_key": BASELINE, "run_id": run_id, **model, "monitor": mon}
    try:
        yield info
    finally:
        mon.stop()
        info["resources"] = mon.summary()
        out.mkdir(parents=True, exist_ok=True)
        with (out / "resources.jsonl").open("a") as f:
            f.write(json.dumps({k: v for k, v in info.items() if k != "monitor"}, default=str) + "\n")


@contextmanager
def model_context(role: str, key: str, opts: dict, out: Path, run_id: str):
    """A supervised local server for a candidate, or the in-process baseline; yields the server record."""
    if key == BASELINE:
        model = ({k: load("extractor")[k] for k in ("mlx_model", "adapter")} if role == "reader"
                 else {"mlx_model": opts.get("slm_model")})
        with inprocess(role, run_id, out, model) as info:
            yield info
        return
    with local_serve.serving(role, key, opts.get("format", "gguf"), opts.get("quant"), opts.get("adapter"),
                             run_id=run_id, out_dir=out) as info:
        yield info


def check_abort(info: dict) -> None:
    mon = info.get("monitor")
    if (why := (mon.aborted if mon is not None else None) or local_llm.abort_reason()):
        raise Stop(f"monitor abort: {why}")


def monitor_summary(info: dict, n: int) -> dict:
    mon = info.get("monitor")
    return mon.summary(n_requests=n) if mon is not None else {}


def server_record(info: dict) -> dict:
    return {k: v for k, v in info.items() if k not in ("monitor", "api_key", "resources")}


def git_state() -> dict:
    def run(*cmd: str) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"git_commit": run("git", "rev-parse", "--short", "HEAD"),
            "uncommitted_code_changes": bool(run("git", "status", "--porcelain", "src", "configs", "scripts"))}


def write_meta(path: Path, **meta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**meta, **git_state()}, indent=1, default=str))


def record_failure(out: Path, name: str, recs: list[dict], err: BaseException, **ident) -> None:
    """Keep the rows read before a stop (failed/<run>.csv, never merged) and log the stop (failures.jsonl)."""
    out.mkdir(parents=True, exist_ok=True)
    if recs:
        write_csv(pd.DataFrame(recs), out / "failed" / f"{name}.csv")
    with (out / "failures.jsonl").open("a") as f:
        f.write(json.dumps({"time": now(), **ident, "rows_done": len(recs), "error": f"{type(err).__name__}: {err}"},
                           default=str) + "\n")


# ----------------------------------------------------------------------------------------------- runs
def warm_reader(opts: dict) -> None:
    """Model load, kernel compilation and the prompt prefix stay out of the timed rows: the server's generic warm-up,
    then one reading of the generic text with this condition's prompt (not recorded)."""
    if opts:
        local_llm.warm("reader")
    _, info = slm.extract(WARM_TEXT, opts or None)
    if info.get("error"):
        raise Stop(f"warm-up failed: {info['error']}")


def run_reader(key: str, condition: str, opts: dict, rows: list[tuple[int, dict]], out: Path, data: dict,
               cool: dict) -> None:
    """One reader run: start the model, warm it up, read every dev row (strict), write the run file and its meta."""
    name = f"reader__{key}__{condition}"
    recs: list[dict] = []
    started, t0 = now(), time.perf_counter()
    try:
        with model_context("reader", key, opts, out, f"stageb_{name}_{time.strftime('%Y%m%d_%H%M%S')}") as info:
            warm_reader(opts)
            for n, (idx, row) in enumerate(rows, 1):
                check_abort(info)
                form, xinfo = read_form(row_text(row), opts)
                recs.append(reader_record(key, condition, idx, row, form, xinfo))
                if recs[-1]["error"]:
                    raise Stop(f"infrastructure error on dev row {idx}: {recs[-1]['error']}")
                if n % 50 == 0 or n == len(rows):
                    print(f"  {key}:{condition} {n}/{len(rows)} rows, JSON-valid {sum(r['json_valid'] for r in recs)}"
                          f"/{n}, {time.perf_counter() - t0:.0f} s", flush=True)
            resources = monitor_summary(info, len(recs))
    except BaseException as e:
        record_failure(out, name, recs, e, role="reader", key=key, condition=condition)
        raise
    write_csv(pd.DataFrame(recs), out / "runs" / f"{name}.csv")
    write_meta(out / "runs" / f"{name}.meta.json", role="reader", key=key, condition=condition, opts=opts,
               model_id=pipeline.model_id("slm", opts or None), data=data, n_rows=len(recs), cooldown=cool,
               started=started, finished=now(), duration_s=round(time.perf_counter() - t0, 1),
               server=server_record(info), resources=resources)


def run_writer(key: str, opts: dict, reqs: list[tuple[int, dict]], out: Path, data: dict, cool: dict) -> None:
    """One writer run: start the model, warm up, recommend + explain every dev request with its gold form (strict),
    then write the run file (one row per explanation), the texts with their evidence (.jsonl) and the meta."""
    name = f"writer__{key}"
    system = writer_system(key, opts)
    nli_on = (opts.get("nli_mode") or load("explain")["claim_check"]["nli"]["mode"]) != "off"
    recs: list[dict] = []
    docs: list[dict] = []
    started, t0 = now(), time.perf_counter()
    try:
        with model_context("writer", key, opts, out, f"stageb_{name}_{time.strftime('%Y%m%d_%H%M%S')}") as info:
            pipeline.warm_up(system)              # indexes, NLI verifier, writer model (local: health + generic request)
            warm = pipeline.recommend(WARM_TEXT, system, gold=rules.extract(WARM_TEXT).model_dump())
            if (err := next((e["error"] for e in warm.explanations.values() if e.get("error")), None)):
                raise Stop(f"warm-up failed: {err}")
            for n, (idx, row) in enumerate(reqs, 1):
                check_abort(info)
                text, gold = row_text(row), row_gold(row)
                res = pipeline.recommend(text, system, gold=gold)
                new = writer_records(key, idx, text, res, nli_on)
                recs += new
                docs.append({"key": key, "request_index": idx, "text": text, "gold": gold, "ranked": res.ranked,
                             "explain_s": res.timings.get("explain_s"), "explanations": res.explanations})
                if (err := next((r["error"] for r in new if r["error"]), None)):
                    raise Stop(f"infrastructure error on dev request {idx}: {err}")
                if n % 10 == 0 or n == len(reqs):
                    print(f"  {key} {n}/{len(reqs)} requests, model text shown {sum(r['shown_model'] for r in recs)}"
                          f"/{len(recs)}, {time.perf_counter() - t0:.0f} s", flush=True)
            if not recs:
                raise Stop("no request produced an explanation (empty results everywhere?)")
            resources = monitor_summary(info, len(reqs))
    except BaseException as e:
        record_failure(out, name, recs, e, role="writer", key=key)
        raise
    explained = {r["request_index"] for r in recs}
    empty = [idx for idx, _ in reqs if idx not in explained]
    if empty:
        print(f"  note: {len(empty)} request(s) gave no explanation (no results): {empty}", flush=True)
    write_csv(pd.DataFrame(recs), out / "runs" / f"{name}.csv")
    tmp = out / "runs" / f"{name}.jsonl.tmp"
    tmp.write_text("".join(json.dumps(d, default=str) + "\n" for d in docs))
    tmp.replace(out / "runs" / f"{name}.jsonl")
    write_meta(out / "runs" / f"{name}.meta.json", role="writer", key=key, opts=opts, system=dataclasses.asdict(system),
               data=data, n_requests=len(reqs), n_explanations=len(recs), requests_without_explanations=empty,
               cooldown=cool, started=started, finished=now(), duration_s=round(time.perf_counter() - t0, 1),
               server=server_record(info), resources=resources)


# ----------------------------------------------------------------------------------------------- plan (--dry-run)
def server_status(role: str, key: str, opts: dict) -> str:
    """What starting this server needs, without starting anything: memory estimate vs budget, files, adapter."""
    fmt, adapter = opts.get("format", "gguf"), opts.get("adapter")
    quant = opts.get("quant") if fmt == "gguf" else None
    rc = cfg()["roles"][role]
    parts = [f"{role} server 127.0.0.1:{rc['port']} (ctx {rc['ctx']}, {local_llm.runtime_of(fmt)})"]
    try:
        est, budget = local_serve.need_gb(key, fmt, quant, role, adapter)
        parts.append(f"estimate {est:.1f} GB / budget {budget} GB" + (" - OVER BUDGET" if est > budget else ""))
        local_serve.model_files(key, fmt, quant)
        parts.append("files present")
    except LocalFailure as e:
        parts.append(f"NOT READY: {e}")
    if adapter:
        parts.append(f"adapter {adapter} " + ("present" if (MODELS / adapter / "adapters.safetensors").exists() else "MISSING"))
    return "; ".join(parts)


def describe(role: str, key: str, cond: str | None, opts: dict) -> list[str]:
    label = f"{key}:{cond}" if cond else key
    if key == BASELINE and role == "reader":
        ex = load("extractor")
        ok = (MODELS / ex["adapter"] / "adapters.safetensors").exists()
        return [f"{label} - in-process MLX {ex['mlx_model']} + {ex['adapter']} ({'present' if ok else 'MISSING'}); "
                "no server; pre-flight + monitor"]
    if key == BASELINE:
        return [f"{label} - in-process MLX final_small_writer {opts}; no server; pre-flight + monitor"]
    if role == "reader":
        decoding = "JSON grammar" if opts["constrained"] and opts["format"] == "gguf" else "free decoding"
        head = f"{label} - {opts['format']} {opts['quant']}, prompt {opts['prompt']}, {decoding}, adapter {opts['adapter'] or '-'}"
    else:
        head = f"{label} - writer_opts {opts}"
    return [head, server_status(role, key, opts)]


def print_plan(role: str, plan: list[tuple[str, str | None, dict]], header: list[str], out: Path,
               skipped: set[str]) -> None:
    print("\n".join(header))
    print(f"output: {rel(out)}/ (run files in runs/)")
    for i, (key, cond, opts) in enumerate(plan, 1):
        name = run_name(role, key, cond)
        lines = describe(role, key, cond, opts)
        state = ("done - skipped (--skip-done)" if name in skipped else
                 "exists - replaced" if (out / "runs" / f"{name}.csv").exists() else "new")
        print(f"{i:>2}. {lines[0]}")
        for line in lines[1:]:
            print(f"    {line}")
        print(f"    -> runs/{name}.csv ({state})")
    cd = cfg()["safety"]["cooldown"]
    print(f"cool-down: {cd['between_models_s']} s between models, then wait for CPU/GPU < {cd['start_below_c']} C "
          f"(max {cd['max_wait_s']} s; skipped without macmon)")
    print("strict: the first infrastructure error stops the screen (rows so far -> failed/)")
    print("dry run: nothing was started")


# ----------------------------------------------------------------------------------------------- main
def run_name(role: str, key: str, cond: str | None) -> str:
    return f"{role}__{key}__{cond}" if cond else f"{role}__{key}"


def reader_plan(args: argparse.Namespace, out: Path):
    """(plan, header, skipped run names, jobs) for --role reader; a job takes the cool-down record."""
    plan = [(k, c, reader_opts(k, c)) for k, c in baseline_last(parse_runs(args.runs))]
    rows = dev_rows(args.limit)
    check_labels(rows)
    counts = {s: sum(stratum(r) == s for _, r in rows) for s in STRATA}
    data = {"file": rel(dev_path()), "rows": len(rows), "limit": args.limit, "strata": counts}
    header = [f"Stage B reader screen on development data: {data['file']}, {len(rows)} rows "
              f"({', '.join(f'{s} {n}' for s, n in counts.items())})"]
    ids = {(i, sha(row_text(r))) for i, r in rows}
    skipped = {run_name("reader", k, c) for k, c, _ in plan
               if args.skip_done and run_done(out / "runs" / f"{run_name('reader', k, c)}.csv", ids, "row_index")}
    jobs = [(f"{k}:{c}", partial(run_reader, k, c, o, rows, out, data)) for k, c, o in plan
            if run_name("reader", k, c) not in skipped]
    return plan, header, skipped, jobs


def writer_plan(args: argparse.Namespace, out: Path):
    """(plan, header, skipped run names, jobs) for --role writer; the baseline is added last."""
    keys = parse_writers(args.writers) + ([BASELINE] if args.baseline else [])
    if not keys:
        raise SystemExit("--writers lists no model (and no --baseline)")
    plan = [(k, None, writer_opts(k)) for k in keys]
    reqs = writer_requests(args.limit)
    check_labels(reqs)
    n = cfg()["round6"]["dev"]["writer_requests"]
    data = {"file": rel(dev_path()), "requests": len(reqs), "limit": args.limit,
            "selection": f"first {n} distilled rows sharing no content 3-gram with an evaluation request",
            "row_indices": [i for i, _ in reqs]}
    header = [f"Stage B writer screen on development data: {len(reqs)} requests of {data['file']} ({data['selection']}; "
              f"lines {reqs[0][0]}..{reqs[-1][0]}) with their gold forms, so only the writer varies",
              "system: extractor gold, hybrid retrieval, form query, avoid filters, relax, explainer slm"]
    ids = {(i, sha(row_text(r))) for i, r in reqs}
    skipped = {run_name("writer", k, None) for k, _, _ in plan
               if args.skip_done and run_done(out / "runs" / f"{run_name('writer', k, None)}.csv", ids, "request_index")}
    jobs = [(k, partial(run_writer, k, o, reqs, out, data)) for k, _, o in plan if run_name("writer", k, None) not in skipped]
    return plan, header, skipped, jobs


def execute(role: str, jobs: list[tuple[str, Callable[[dict], None]]], out: Path) -> None:
    """Run the jobs in order with cool-downs; stop at the first failure; always rebuild the merged files."""
    done, label = 0, ""
    try:
        for i, (label, job) in enumerate(jobs):
            print(f"[{i + 1}/{len(jobs)}] {role} {label}", flush=True)
            job(cooldown(first=i == 0))
            done += 1
    except (Stop, LocalFailure) as e:
        raise SystemExit(f"STOPPED at {role} {label}: {e}\nrows read so far: {rel(out)}/failed/; fix the cause and "
                         "re-run (--skip-done skips finished runs)") from e
    finally:
        if done and (summary := merge(out, role)) is not None:
            show(role, summary)


def show(role: str, summary: pd.DataFrame) -> None:
    if role == "reader":
        cols = ["key", "condition", "n", "json_valid", "thinking_leak", "errors", "form_score5", "form_score5_lo",
                "form_score5_hi", "latency_p50_s", "latency_p95_s"]
        summary = summary[summary["stratum"] == "all"]
    else:
        cols = ["key", "n_requests", "shown_share", "shown_share_lo", "shown_share_hi", "rule_pass", "constraint_pass",
                "nli_pass", "explain_p50_s", "explain_p95_s"]
    print(summary[[c for c in cols if c in summary]].round(3).to_string(index=False))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Round 6 Stage B: screen local readers / writers on development data only "
                                             "(see the module docstring for outputs).")
    ap.add_argument("--role", required=True, choices=["reader", "writer"])
    ap.add_argument("--runs", default="", help="reader runs key:condition,... (conditions: configs/local_models.yaml "
                    f"reader_conditions; {BASELINE}:inproc = the in-process M_slm_final reader)")
    ap.add_argument("--writers", default="", help="writer model keys key,key,... (GGUF q4_k_m, prompt v2, NLI reject)")
    ap.add_argument("--baseline", action="store_true", help="writer screen: add the in-process final_small_writer")
    ap.add_argument("--limit", type=int, default=None, help="first N rows / requests (smoke run, written to limit_N/)")
    ap.add_argument("--skip-done", action="store_true", help="skip runs whose run file already covers the planned rows")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; start nothing")
    args = ap.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be >= 1")
    if args.role == "reader" and (args.writers or args.baseline):
        ap.error("--writers and --baseline belong to --role writer")
    if args.role == "writer" and args.runs:
        ap.error("--runs belongs to --role reader")
    if args.role == "reader" and not args.runs.strip():
        ap.error("--role reader needs --runs key:condition,...")
    if args.role == "writer" and not (args.writers.strip() or args.baseline):
        ap.error("--role writer needs --writers key,... and/or --baseline")
    return args


def baseline_need(role: str) -> tuple[float, float]:
    """Memory estimate and budget of the in-process baseline (reader: base + adapter; writer: the 1.5B base)."""
    repo = load("extractor")["mlx_model"] if role == "reader" else load("explain")["final_small_writer"]["slm_model"]
    key = next((k for k, m in local_llm.pins().items() if (m.get("mlx") or {}).get("repo") == repo), None)
    if key is None:
        raise LocalFailure(f"no pinned model for {repo}: cannot size the pre-flight")
    from toyrec import local_serve
    return local_serve.need_gb(key, "mlx", None, role, load("extractor")["adapter"] if role == "reader" else None)


def main(argv: list[str] | None = None) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"          # never download or update a model during screening
    args = parse_args(argv)
    out = stage_dir(args.limit)
    plan, header, skipped, jobs = (reader_plan if args.role == "reader" else writer_plan)(args, out)
    if args.dry_run:
        print_plan(args.role, plan, header, out, skipped)
        return
    if not jobs:
        print("every planned run is already done (--skip-done); rebuilding the merged files")
        if (summary := merge(out, args.role)) is not None:
            show(args.role, summary)
        return
    execute(args.role, jobs, out)


if __name__ == "__main__":
    main()
