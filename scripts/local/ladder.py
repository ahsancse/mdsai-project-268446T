#!/usr/bin/env python
"""Stage A size ladder (round 6): which local models load and answer safely on this laptop, for each runtime.

    python scripts/local/ladder.py --dry-run                         # the plan and memory estimates; starts nothing
    python scripts/local/ladder.py                                   # climb the gguf ladder, then the mlx ladder
    python scripts/local/ladder.py --runtimes mlx --keys q35_2b,gr42_3b

The rungs of configs/local_models.yaml round6.ladder[<runtime>] are climbed in order of file size. Each rung:
1. Cool-down (safety.cooldown) when a server has run since the last one (so never before the first rung):
   between_models_s, then until CPU and GPU are below start_below_c (one `macmon pipe -s 1 -i 500` sample per check;
   the temperature wait is skipped if macmon is missing), at most max_wait_s in total.
2. Pre-flight for this model (local_monitor.preflight). A failed machine check (power, low-power mode, thermal
   warning, swap, memory pressure, disk, port, ...) stops the whole ladder - that is not a model result. Failed
   memory checks (memory available, within budget) are the rung's BUDGET outcome.
3. local_serve.serving("reader", ...) starts the supervised server, then sends
   a. 1 short request ("A toy for a 5 year old.", max_tokens 32);
   b. 5 reader requests: slm.messages(text, "guide_v3_fs4") for the first 5 rows of the reader training data
      (<configs/extractor.yaml train_data>/train.jsonl, never an evaluation request), with the form's JSON schema on
      gguf only, max_tokens 160 (the reader's own limit);
   c. 1 request whose prompt fills ~90% of the reader context with a neutral sentence (max_tokens 16). Its length
      comes from one small calibration request (the sentence repeated, max_tokens 1), so whatever the tokenizer and
      chat template it lands just under the target and never past the context.
Outcomes: OK; MLX_GPU_OOM (the MLX server exited and its log has the Metal out-of-memory error); HANG (a request timed
out - roles.reader.timeout_s - while the server was alive; it is then killed); LOAD_FAIL (exited or not ready while
loading, any other error);
BUDGET (failed pre-flight memory checks, or a monitor abort). The first non-OK rung ends the climb of its
runtime; on gguf that rung is retried once on the CPU (-ngl 0). A monitor abort leaves logs/local_servers/ABORT, which
stops the ladder until the operator has fixed the cause and deleted it. Rungs whose files are not downloaded are
skipped.

Output: results/round_6/stage_a/ladder.json - the latest record of every rung (a run replaces the rungs it tries;
when a climb stops, older records of the rungs above are dropped), the largest safe file size per runtime, and one
entry per run; serving() appends resource records to resources.jsonl in the same folder; server logs and raw monitor
samples stay in logs/. Probe settings can be overridden in configs/local_models.yaml round6.ladder_probe.
Exit codes: 0 finished (whatever the outcomes), 1 error, 2 stopped by the machine state, 3 stopped by a monitor abort
or by a server that would not stop, 130 interrupted.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from toyrec import local_llm, local_monitor, local_serve
from toyrec.config import RESULTS, ROOT, load
from toyrec.extract import slm
from toyrec.extract.schema import form_json_schema, parse_form
from toyrec.local_llm import LocalFailure

ROLE = "reader"
OUT_DIR = RESULTS / "round_6" / "stage_a"
OOM_MARKERS = ("kIOGPUCommandBufferCallbackErrorOutOfMemory", "Command buffer execution failed")
# local_monitor.preflight check names: only the memory checks depend on the model; any other failure is the machine
PREFLIGHT_CHECKS = ("power", "low power mode off", "no thermal warning", "GPU wired limit untouched", "swap",
                    "memory pressure normal", "memory available", "within budget", "disk", "port free")
MODEL_CHECKS = ("memory available", "within budget")
MACHINE_ABORTS = ("running on battery",)          # monitor aborts caused by the machine, not by the model
MISSING_RE = re.compile(r"has no pinned|files not downloaded|no \w+ files for quant")
DEFAULTS = {                                      # overridable in configs/local_models.yaml round6.ladder_probe
    "short_text": "A toy for a 5 year old.", "short_max_tokens": 32,
    "reader_rows": 5, "reader_prompt": "guide_v3_fs4",
    "reader_max_tokens": None,                    # None: configs/extractor.yaml inference.max_tokens (the reader's)
    "filler": "The weather was calm and the streets were quiet that morning.", "calibration_reps": 64,
    "long_fill": 0.9, "long_max_tokens": 16,
    "exit_grace_s": 5.0,                          # after a failed request, time for a crashing server to exit
    "temp_poll_s": 10.0,                          # cool-down: seconds between temperature checks
    "log_tail_lines": 20}
CALIBRATION_PREFIX = "Calibration."               # so the long prompt cannot reuse the calibration's cached prefix
TOTAL_RE = re.compile(r"(?<!buffer )size\s*=\s*([\d.]+)\s*MiB")
BUFFER_RE = re.compile(r"buffer size\s*=\s*([\d.]+)\s*MiB")


class LadderStop(Exception):
    """The machine state (not a model) ends the whole ladder; `record` is a rung result to keep, if any."""

    def __init__(self, msg: str, code: int = 2, record: dict | None = None):
        super().__init__(msg)
        self.code, self.record = code, record


def cfg() -> dict:
    return load("local_models")


def settings() -> dict:
    s = {**DEFAULTS, **(cfg().get("round6", {}).get("ladder_probe") or {})}
    if s["reader_max_tokens"] is None:
        s["reader_max_tokens"] = load("extractor")["inference"]["max_tokens"]
    return s


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# ----------------------------------------------------------------------------------------------- plan and probes
def plan(runtimes: list[str], keys: list[str] | None = None) -> dict[str, list[tuple[str, str]]]:
    """{runtime: [(key, quant), ...]} in ladder order, restricted to `keys` when given."""
    ladder = cfg()["round6"]["ladder"]
    bad = [rt for rt in runtimes if rt not in ladder]
    if bad:
        raise SystemExit(f"unknown runtime(s) {bad}; round6.ladder has {list(ladder)}")
    steps = {rt: [(k, q) for k, q in ladder[rt] if not keys or k in keys] for rt in runtimes}
    unknown = [k for k in keys or [] if not any(k == key for rungs in steps.values() for key, _ in rungs)]
    if unknown:
        raise SystemExit(f"--keys {unknown} are not on the {'/'.join(runtimes)} ladder(s)")
    return steps


def reader_texts(n: int) -> list[str]:
    """The first n requests of the reader training data that are not few-shot examples of the guide_v3_fs4 prompt
    (a probe must not contain its own answer); never the evaluation requests."""
    path = ROOT / load("extractor")["train_data"] / "train.jsonl"
    fewshot = set(load("local_models")["reader_prompts"]["guide_v3_fs4"].get("fewshot_rows") or [])
    with path.open() as f:
        rows = ((i, line) for i, line in enumerate(f) if i not in fewshot)
        return [json.loads(line)["messages"][1]["content"] for _, line in itertools.islice(rows, n)]


def static_probes(fmt: str, s: dict) -> list[dict]:
    """(a) the short request and (b) the reader requests; built before any server starts."""
    probes = [{"probe": "short", "messages": [{"role": "user", "content": s["short_text"]}],
               "max_tokens": s["short_max_tokens"]}]
    schema = form_json_schema() if fmt == "gguf" else None          # mlx_lm.server has no constrained decoding
    for i, text in enumerate(reader_texts(s["reader_rows"]), 1):
        probes.append({"probe": f"reader_{i}", "messages": slm.messages(text, s["reader_prompt"]),
                       "max_tokens": s["reader_max_tokens"], "schema": schema})
    return probes


def filler(s: dict, reps: int, prefix: str = "") -> str:
    return " ".join(([prefix] if prefix else []) + [s["filler"]] * reps)


def long_reps(s: dict, ctx: int, short_tokens: int, cal_tokens: int) -> int:
    """Filler repetitions for a prompt of about long_fill x ctx tokens. The chat-template overhead is under-estimated
    (the short text has at most one token per character) and the cost per repetition over-estimated (the calibration
    prompt also holds its prefix), so while the calibration prompt is shorter than the target, the long prompt stays
    at or just under the target - never over it."""
    base = max(0, short_tokens - len(s["short_text"]))
    per_rep = (cal_tokens - base) / s["calibration_reps"] if cal_tokens > base else 0.0
    if per_rep <= 0:                              # no token counts reported: assume 2.5 characters per token
        base, per_rep = 64, len(s["filler"]) / 2.5
    target = min(s["long_fill"] * ctx, ctx - s["long_max_tokens"] - 32)
    return max(1, int((target - base) / per_rep))


def send(pr: dict, expect: dict) -> dict:
    """One probe request -> its record. LocalFailure propagates, tagged with the probe name."""
    try:
        text, usage = local_llm.chat(pr["messages"], role=ROLE, max_tokens=pr["max_tokens"], schema=pr.get("schema"),
                                     expect=expect,
                                     timeout_s=load("local_models")["safety"]["ladder"]["first_token_timeout_s"])
    except LocalFailure as e:
        e.probe = pr["probe"]
        raise
    rec = {"probe": pr["probe"], "tokens_in": usage.get("tokens_in"), "tokens_out": usage.get("tokens_out"),
           "latency_s": round(usage.get("latency_s") or 0.0, 3), "finish_reason": usage.get("finish_reason"),
           "thinking_leak": "<think" in text or (usage.get("reasoning_chars") or 0) > 0}
    for k in ("prompt_ms", "predicted_per_second"):                 # llama.cpp timings
        if usage.get(k) is not None:
            rec[k] = round(usage[k], 2)
    if pr["probe"].startswith("reader"):
        rec["valid_form"] = parse_form(local_llm._json_part(text)) is not None
    if "reps" in pr:
        rec["reps"] = pr["reps"]
    rec["output_head"] = text[:120]
    return rec


def run_probes(fmt: str, expect: dict, ctx: int, s: dict, static: list[dict], done: list[dict]) -> None:
    """Probes (a)-(c) in order; each record is appended to `done` as soon as it is back."""
    for pr in static:
        done.append(send(pr, expect))
    reps = s["calibration_reps"]
    cal = filler(s, reps, CALIBRATION_PREFIX)
    done.append(send({"probe": "calibrate", "messages": [{"role": "user", "content": cal}], "max_tokens": 1,
                      "reps": reps}, expect))
    reps = long_reps(s, ctx, done[0]["tokens_in"] or 0, done[-1]["tokens_in"] or 0)
    done.append(send({"probe": "long", "messages": [{"role": "user", "content": filler(s, reps)}],
                      "max_tokens": s["long_max_tokens"], "reps": reps}, expect))
    done[-1]["fill"] = round((done[-1]["tokens_in"] or 0) / ctx, 3)


def summarize(done: list[dict]) -> dict:
    reader = [r for r in done if r["probe"].startswith("reader")]
    reader_lat = [r["latency_s"] for r in reader]
    by = {r["probe"]: r for r in done}
    pps = [r["predicted_per_second"] for r in done if r.get("predicted_per_second")]
    long = by.get("long")
    return {"latency_s": {"short": by.get("short", {}).get("latency_s"),
                          "reader_mean": round(sum(reader_lat) / len(reader_lat), 3) if reader_lat else None,
                          "reader_max": max(reader_lat, default=None),
                          "long": long["latency_s"] if long else None},
            "predicted_per_second_mean": round(sum(pps) / len(pps), 1) if pps else None,
            "reader_valid_forms": sum(bool(r.get("valid_form")) for r in reader), "reader_requests": len(reader),
            "thinking_leaks": sum(r["thinking_leak"] for r in done),
            "long_prompt": {k: long.get(k) for k in ("reps", "tokens_in", "fill")} if long else None}


# ----------------------------------------------------------------------------------------------- server logs
def read_log(path: Path) -> str:
    return path.read_text(errors="replace") if path.exists() else ""


def _mib(lines: list[str]) -> float | None:
    """Sum of the `size = X MiB` totals (one per cache), else of the per-device `buffer size = X MiB` lines."""
    vals = [float(m.group(1)) for ln in lines if (m := TOTAL_RE.search(ln))]
    if not vals:
        vals = [float(m.group(1)) for ln in lines if (m := BUFFER_RE.search(ln))]
    return round(sum(vals), 2) if vals else None


def parse_kv_cache(log_text: str) -> tuple[float | None, list[str]]:
    """KV-cache size (MiB) from a llama-server log and the lines it came from: `llama_kv_cache...: size = X MiB`
    (sliding-window models have two caches), older builds' `KV self size = X MiB`, else `KV buffer size = X MiB`."""
    lines = [ln.strip() for ln in log_text.splitlines()
             if ("llama_kv_cache" in ln or "KV self size" in ln) and "MiB" in ln]
    return _mib(lines), [ln[:300] for ln in lines]


def parse_recurrent_state(log_text: str) -> float | None:
    """Recurrent-state size (MiB) of hybrid models (Qwen3.5 GatedDeltaNet, Granite 4 Mamba layers), which the KV
    cache alone does not cover."""
    return _mib([ln for ln in log_text.splitlines() if "llama_memory_recurrent" in ln and "MiB" in ln])


# ----------------------------------------------------------------------------------------------- classification
def is_timeout(msg: str) -> bool:
    return bool(re.search(r"Timeout\b|timed out", msg))


def classify(msg: str, fmt: str, phase: str, exited: bool, log_text: str) -> tuple[str, str]:
    """(outcome, reason) for a failed rung. phase "load": serving() raised; "request": a probe failed. Outcome STOP
    (machine state: stop the ladder) and MISSING (files) are not model results."""
    if msg.startswith("pre-flight failed"):
        failed = [c for c in PREFLIGHT_CHECKS if f"{c} (" in msg]
        return ("BUDGET" if failed and all(c in MODEL_CHECKS for c in failed) else "STOP"), msg
    if msg.startswith("ABORT marker present"):
        return "STOP", msg
    if msg.startswith("monitor abort"):
        return ("STOP" if any(m in msg for m in MACHINE_ABORTS) else "BUDGET"), msg
    if MISSING_RE.search(msg):
        return "MISSING", msg
    if exited and fmt == "mlx" and any(m in log_text for m in OOM_MARKERS):
        return "MLX_GPU_OOM", "the MLX server exited with a Metal out-of-memory error"
    if phase == "request" and not exited and is_timeout(msg):
        return "HANG", f"a request timed out while the server was alive ({msg})"
    if phase == "load":
        return "LOAD_FAIL", f"{'exited' if exited else 'not ready'} while loading: {msg}"
    return "LOAD_FAIL", f"{'the server exited while serving' if exited else 'request failed'}: {msg}"


def alive(pid: int | None) -> bool:
    """True while the process runs; one that exited but is not yet reaped by serving() (a zombie) is not."""
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    state = local_monitor.sh("ps", "-o", "stat=", "-p", str(pid)).strip()
    return bool(state) and not state.startswith("Z")


def wait_exit(pid: int | None, timeout_s: float) -> bool:
    end = time.monotonic() + timeout_s
    while alive(pid):
        if time.monotonic() >= end:
            return False
        time.sleep(0.2)
    return True


def kill(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


# ----------------------------------------------------------------------------------------------- cool-down
def read_temps() -> dict | None:
    """CPU and GPU temperature (C) from one macmon sample; None if macmon is missing or reports no temperature."""
    if not shutil.which("macmon"):
        return None
    for line in local_monitor.sh("macmon", "pipe", "-s", "1", "-i", "500", timeout=15).splitlines():
        m = local_monitor.parse_macmon(line)
        temps = {k: m[k] for k in ("cpu_temp_c", "gpu_temp_c") if m.get(k) is not None}
        if temps:
            return temps
    return None


def cooldown(c: dict, poll_s: float, sleep=time.sleep, temps=read_temps, clock=time.monotonic) -> dict:
    """safety.cooldown: between_models_s, then until CPU and GPU are below start_below_c, max_wait_s in total."""
    t0 = clock()
    sleep(c["between_models_s"])
    t = temps()
    if t is None:
        return {"waited_s": round(clock() - t0, 1), "temps": None, "note": "no macmon temperature - wait skipped"}
    while max(t.values()) >= c["start_below_c"] and clock() - t0 < c["max_wait_s"]:
        sleep(min(poll_s, c["max_wait_s"] - (clock() - t0)))
        t = temps() or t
    return {"waited_s": round(clock() - t0, 1), **t, "start_below_c": c["start_below_c"],
            "reached": max(t.values()) < c["start_below_c"]}


# ----------------------------------------------------------------------------------------------- one rung
def missing_files(rt: str, key: str, quant: str) -> str | None:
    try:
        local_serve.model_files(key, rt, quant if rt == "gguf" else None)
    except LocalFailure as e:
        return str(e)
    return None


def resources_record(run_id: str) -> dict:
    """The record serving() appended to resources.jsonl for this run (load time, versions, monitor summary)."""
    p = OUT_DIR / "resources.jsonl"
    for line in reversed(p.read_text().splitlines() if p.exists() else []):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("run_id") == run_id:
            return r
    return {}


def attempt(rt: str, key: str, quant: str, cpu: bool, static: list[dict], s: dict) -> dict:
    """One rung on one device: pre-flight, serve, probes, classification. Raises LadderStop on machine-state stops."""
    device = "cpu" if cpu else "gpu"
    run_id = f"ladder_{rt}_{key}_{quant}_{device}_{time.strftime('%Y%m%d_%H%M%S')}"
    log_path = local_llm.servers_dir() / f"{run_id}.log"
    role = cfg()["roles"][ROLE]
    q = quant if rt == "gguf" else None
    est, budget = local_serve.need_gb(key, rt, q, ROLE)
    cand = cfg()["candidates"].get(key, {})
    rec = {"runtime": rt, "key": key, "quant": quant, "device": device, "label": cand.get("label"),
           "params_b": cand.get("params_b"), "size_gb": round(local_serve.pinned_size_gb(key, rt, q), 3),
           "estimate_gb": round(est, 2), "budget_gb": budget, "run_id": run_id, "started": now()}
    snap = local_monitor.snapshot()
    ok, checks = local_monitor.preflight(need_gb=est, budget_gb=budget, port=role["port"], snap=snap)
    rec.update(preflight=checks, wired_before_gb=round(snap["memory"]["wired_gb"], 2),
               available_before_gb=round(snap["memory"]["available_gb"], 2),
               swap_before_gb=round(snap["swap"]["used_gb"], 2))
    if not ok:
        failed = [c for c in checks if not c["ok"]]
        detail = "; ".join(f"{c['check']} ({c['detail']})" for c in failed)
        if any(c["check"] not in MODEL_CHECKS for c in failed):
            raise LadderStop(f"pre-flight failed before {rt}/{key} on the {device} because of the machine state: "
                             f"{detail} - not a model result; fix it (scripts/local/preflight.py), then resume")
        return {**rec, "outcome": "BUDGET", "reason": f"pre-flight: {detail}", "server_started": False}

    outcome = reason = error = None
    info: dict | None = None
    done: list[dict] = []
    t0 = time.time()
    try:
        with local_serve.serving(ROLE, key, rt, quant, cpu=cpu, run_id=run_id, out_dir=OUT_DIR) as info:
            expect = {**local_llm.expected_identity({"local_model": key, "format": rt, "quant": quant}),
                      "device": device}
            try:
                run_probes(rt, expect, role["ctx"], s, static, done)
            except LocalFailure as e:
                error, rec["failed_probe"] = str(e), getattr(e, "probe", None)
                if not is_timeout(error):
                    wait_exit(info["pid"], s["exit_grace_s"])      # a crashing server gets a moment to exit
                outcome, reason = classify(error, rt, "request", not alive(info["pid"]), read_log(log_path))
                if outcome == "HANG":
                    kill(info["pid"])
                    rec["killed"] = True
    except LocalFailure as e:                     # serving() itself: pre-flight, ABORT marker, exited/not ready loading
        error = str(e)
        rec["fail_after_s"] = round(time.time() - t0, 1)
        outcome, reason = classify(error, rt, "load", "exited with code" in error, read_log(log_path))
    except subprocess.SubprocessError as e:       # serving() could not start or stop the process cleanly
        if info is not None and info.get("monitor"):
            info["monitor"].stop()
        port = role["port"]
        record = None
        if info is not None and outcome not in ("STOP", "MISSING"):   # the model ran, then would not stop: keep it
            record = {**rec, "outcome": outcome or "LOAD_FAIL", "reason": f"{reason or 'ran'}; then the server would "
                      f"not stop ({e.__class__.__name__})", "error": error, "requests": done, **summarize(done),
                      "log_tail": [ln[:300] for ln in read_log(log_path).splitlines()[-s["log_tail_lines"]:]]}
        raise LadderStop(f"{rt}/{key} on the {device}: the server process would not stop ({e.__class__.__name__}: {e}) "
                         f"- make sure nothing is left on 127.0.0.1:{port} (lsof -i :{port}); restart the Mac if it "
                         f"is stuck", code=3, record=record) from e

    res = resources_record(run_id) or {k: v for k, v in (info or {}).items() if k != "monitor"}
    summary = res.get("resources") or {}
    # only this rung's monitor can have written the ABORT marker (it was absent before), and only if a server ran
    aborted = summary.get("aborted") or (local_llm.abort_reason() if log_path.exists() else None)
    if aborted:                                   # the monitor killed the server: that decides the outcome
        outcome, reason = classify(f"monitor abort: {aborted}", rt, "request", True, "")
    log_text = read_log(log_path)
    if outcome == "LOAD_FAIL" and rt == "mlx" and any(m in log_text for m in OOM_MARKERS):
        outcome, reason = "MLX_GPU_OOM", "the MLX server hit a Metal out-of-memory error (it exits on it)"
    if outcome == "STOP":
        raise LadderStop(f"{rt}/{key} on the {device}: {reason} - not a model result; fix the cause"
                         f"{', delete ' + rel(local_monitor.abort_file()) if aborted else ''}, then resume",
                         code=3 if aborted else 2)
    if outcome == "MISSING":
        return {**rec, "outcome": "MISSING", "reason": reason, "server_started": False}
    rec.update(outcome=outcome or "OK", reason=reason, error=error, load_s=res.get("load_s"),
               runtime_version=res.get("runtime_version"), server_started=log_path.exists(),
               server_log=rel(log_path) if log_path.exists() else None, requests=done, **summarize(done))
    if rt == "gguf":
        rec["kv_cache_mib"], rec["kv_cache_lines"] = parse_kv_cache(log_text)
        rec["recurrent_state_mib"] = parse_recurrent_state(log_text)
    else:
        rec["kv_cache_mib"] = None                # MLX grows its cache per request and does not log a size
    peak = summary.get("peak_wired_gb")
    rec.update(peak_wired_gb=peak, wired_delta_gb=round(peak - rec["wired_before_gb"], 2) if peak is not None else None,
               monitor=summary)
    if rec["outcome"] != "OK":
        rec["log_tail"] = [ln[:300] for ln in log_text.splitlines()[-s["log_tail_lines"]:]]
        rec["gpu_oom_in_log"] = any(m in log_text for m in OOM_MARKERS)
    return rec


# ----------------------------------------------------------------------------------------------- results file
def brief(r: dict | None) -> dict | None:
    return {"key": r["key"], "quant": r["quant"], "size_gb": r.get("size_gb"), "outcome": r["outcome"]} if r else None


def largest_safe(rungs: list[dict]) -> dict:
    """Per runtime: the largest file that ran OK on the GPU with no failure at or below its size, the first failure,
    OK rungs above that failure (possible only after --keys re-runs), and the CPU retries."""
    out = {}
    for rt in cfg()["round6"]["ladder"]:
        mine = [r for r in rungs if r["runtime"] == rt]
        safe = first_fail = None
        ok_above = []
        for r in sorted((r for r in mine if r["device"] == "gpu"), key=lambda r: r.get("size_gb") or 0.0):
            if r["outcome"] == "OK" and first_fail is None:
                safe = r
            elif r["outcome"] == "OK":
                ok_above.append(r["key"])
            elif first_fail is None:
                first_fail = r
        out[rt] = {"largest_safe_gb": safe.get("size_gb") if safe else None, "largest_safe": brief(safe),
                   "first_failure": brief(first_fail), "ok_above_failure": ok_above,
                   "cpu_retries": [brief(r) for r in mine if r["device"] == "cpu"],
                   "rungs_tested": sum(r["device"] == "gpu" for r in mine)}
    return out


def settings_record(s: dict) -> dict:
    c = cfg()
    role = c["roles"][ROLE]
    return {"role": ROLE, "port": role["port"], "ctx": role["ctx"], "request_timeout_s": role["timeout_s"],
            "load_timeout_s": c["safety"]["ladder"]["load_timeout_s"], "request": c["request"], "probe": s,
            "reader_rows_file": f"{load('extractor')['train_data']}/train.jsonl", "cooldown": c["safety"]["cooldown"],
            "runtimes": c["runtimes"], "ladder": c["round6"]["ladder"]}


class Results:
    """ladder.json: the latest record of every rung, the largest safe size per runtime, and one entry per run."""

    def __init__(self, path: Path):
        self.path = path
        old = json.loads(path.read_text()) if path.exists() else {}
        self.rungs: list[dict] = old.get("rungs", [])
        self.runs: list[dict] = old.get("runs", [])

    def drop(self, rt: str, key: str, quant: str) -> None:
        """Forget a rung's records on both devices (it is being re-run, or a smaller rung failed)."""
        self.rungs = [r for r in self.rungs if (r["runtime"], r["key"], r["quant"]) != (rt, key, quant)]

    def put(self, rec: dict) -> None:
        same = (rec["runtime"], rec["key"], rec["quant"], rec["device"])
        self.rungs = [r for r in self.rungs if (r["runtime"], r["key"], r["quant"], r["device"]) != same] + [rec]

    def save(self, s: dict) -> None:
        ladder = cfg()["round6"]["ladder"]
        pos = {(rt, k, q): (i, j) for i, rt in enumerate(ladder) for j, (k, q) in enumerate(ladder[rt])}
        self.rungs.sort(key=lambda r: (*pos.get((r["runtime"], r["key"], r["quant"]), (len(ladder), 0)),
                                       r["device"] != "gpu"))
        doc = {"stage": "A", "what": "size ladder (scripts/local/ladder.py)", "updated": now(),
               "settings": settings_record(s), "largest_safe": largest_safe(self.rungs), "rungs": self.rungs,
               "runs": self.runs}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
        tmp.replace(self.path)


def provenance() -> dict:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10, cwd=ROOT).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    mem = local_monitor.sh("sysctl", "-n", "hw.memsize").strip()
    chip = local_monitor.sh("sysctl", "-n", "machdep.cpu.brand_string").strip()
    return {"git_commit": git("rev-parse", "--short", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain", "src", "configs", "scripts")),
            "host": {"platform": platform.platform(), "chip": chip,
                     "memory_gb": round(int(mem) / 1024 ** 3) if mem.isdigit() else None,
                     "python": platform.python_version()}}


# ----------------------------------------------------------------------------------------------- reporting
def gb(x: float | None) -> str:
    return f"{x:.2f} GB" if x is not None else "? GB"


def tag(rec: dict) -> str:
    return f"{rec['runtime']}/{rec['key']}/{rec['quant']}/{rec['device']}: {rec['outcome']}"


def line(rec: dict) -> str:
    bits = [tag(rec)]
    if rec.get("load_s") is not None:
        bits.append(f"load {rec['load_s']} s")
    lat = rec.get("latency_s") or {}
    if lat.get("reader_mean") is not None:
        bits.append(f"reader mean {lat['reader_mean']} s, long {lat.get('long')} s")
    if rec.get("predicted_per_second_mean"):
        bits.append(f"{rec['predicted_per_second_mean']} tok/s")
    if rec.get("kv_cache_mib") is not None:
        bits.append(f"KV {rec['kv_cache_mib']} MiB")
    if rec.get("peak_wired_gb") is not None:
        bits.append(f"peak wired {rec['peak_wired_gb']} GB")
    if rec.get("reason"):
        bits.append(str(rec["reason"])[:200])
    return " | ".join(bits)


def report(out: Results, runtimes) -> None:
    ls = largest_safe(out.rungs)
    print(f"\n{rel(out.path)}")
    for rt in runtimes:
        x = ls[rt]
        safe, fail = x["largest_safe"], x["first_failure"]
        if not x["rungs_tested"]:
            print(f"{rt}: no rung tested yet")
            continue
        msg = (f"{rt}: largest safe {gb(safe['size_gb'])} ({safe['key']} {safe['quant']})" if safe
               else f"{rt}: no rung ran OK")
        if fail:
            msg += f"; first failure {fail['key']} ({gb(fail['size_gb'])}): {fail['outcome']}"
        msg += "".join(f"; CPU retry {c['key']}: {c['outcome']}" for c in x["cpu_retries"])
        print(msg)


# ----------------------------------------------------------------------------------------------- modes
def dry_run(runtimes: list[str], keys: list[str] | None, s: dict) -> int:
    steps = plan(runtimes, keys)
    c, role = cfg(), cfg()["roles"][ROLE]
    static = static_probes("gguf", s)             # also checks that the reader rows and the prompt build
    reader_chars = [sum(len(m["content"]) for m in p["messages"]) for p in static[1:]]
    cool = c["safety"]["cooldown"]
    print("Stage A size ladder - dry run: nothing is started\n")
    print(f"reader server 127.0.0.1:{role['port']}, ctx {role['ctx']}, request timeout {role['timeout_s']} s, "
          f"load timeout {c['safety']['ladder']['load_timeout_s']} s")
    print("per rung: pre-flight, serve, then")
    print(f"  1 short request ({s['short_text']!r}, max_tokens {s['short_max_tokens']})")
    print(f"  {len(reader_chars)} reader requests ({s['reader_prompt']}; the first {s['reader_rows']} rows of "
          f"{settings_record(s)['reader_rows_file']}; {min(reader_chars, default=0)}-{max(reader_chars, default=0)} "
          f"characters; max_tokens {s['reader_max_tokens']}; JSON schema on gguf only)")
    print(f"  1 calibration request ({s['calibration_reps']} x the filler sentence, max_tokens 1), then 1 long request "
          f"(~{s['long_fill']:.0%} of ctx = ~{int(s['long_fill'] * role['ctx'])} tokens, "
          f"max_tokens {s['long_max_tokens']})")
    print(f"cool-down after any rung that ran a server: {cool['between_models_s']} s, then until CPU and GPU < "
          f"{cool['start_below_c']} C (at most {cool['max_wait_s']} s in total; macmon "
          f"{'found' if shutil.which('macmon') else 'missing - temperature wait skipped'})")
    print("the first non-OK rung ends the climb of its runtime; gguf retries that rung once on the CPU (-ngl 0)")
    print(f"estimate = file + KV allowance + {c['safety']['overhead_gb']} GB; the pre-flight also needs estimate + "
          f"{c['safety']['reserve_after_load_gb']} GB available")
    for rt, rungs in steps.items():
        print(f"\n{rt}: {len(rungs)} rung(s)")
        print(f"  {'#':>2}  {'key':<10} {'quant':<7} {'file GB':>7} {'estimate GB':>11} {'budget GB':>9}  "
              f"{'fits':<4}  files")
        for i, (key, quant) in enumerate(rungs, 1):
            q = quant if rt == "gguf" else None
            try:
                est, budget = local_serve.need_gb(key, rt, q, ROLE)
                size = local_serve.pinned_size_gb(key, rt, q)
            except LocalFailure as e:
                print(f"  {i:>2}  {key:<10} {quant:<7} {'-':>7} {'-':>11} {'-':>9}  {'-':<4}  {e}")
                continue
            files = missing_files(rt, key, quant) or "downloaded"
            print(f"  {i:>2}  {key:<10} {quant:<7} {size:>7.2f} {est:>11.2f} {budget:>9.1f}  "
                  f"{'yes' if est <= budget else 'NO':<4}  {files}")
    if (why := local_llm.abort_reason()):
        print(f"\nWARNING: ABORT marker present ({why}) - the ladder will not start until it is deleted")
    print(f"\nwrites {rel(OUT_DIR / 'ladder.json')} and {rel(OUT_DIR / 'resources.jsonl')}; server logs "
          f"{rel(local_llm.servers_dir())}/ladder_*.log")
    print("run scripts/local/preflight.py first: the ladder stops by itself when the machine state fails the "
          "pre-flight")
    return 0


def climb(runtimes: list[str], keys: list[str] | None, s: dict) -> int:
    steps = plan(runtimes, keys)
    if (why := local_llm.abort_reason()):
        print(f"ABORT marker present ({why}): fix the cause, then delete {rel(local_monitor.abort_file())}",
              file=sys.stderr)
        return 2
    static = {rt: static_probes(rt, s) for rt in steps}
    out = Results(OUT_DIR / "ladder.json")
    print("Stage A size ladder: " + ", ".join(f"{rt} {len(r)} rung(s)" for rt, r in steps.items())
          + f" -> {rel(out.path)}", flush=True)
    run = {"started": now(), "runtimes": list(steps), "keys": keys or "all", **provenance(), "attempts": [],
           "missing": [], "not_reached": [], "stopped": None, "finished": None}
    out.runs.append(run)
    warm = False                                  # a server has run since the last cool-down

    def go(rt: str, key: str, quant: str, cpu: bool) -> dict:
        nonlocal warm
        if (why := local_llm.abort_reason()):
            raise LadderStop(f"ABORT marker present ({why}): a monitor abort needs the operator - fix the cause, "
                             f"delete {rel(local_monitor.abort_file())}, then resume", code=3)
        cool = None
        if warm:
            c = cfg()["safety"]["cooldown"]
            print(f"cool-down: {c['between_models_s']} s, then until CPU and GPU < {c['start_below_c']} C "
                  f"(at most {c['max_wait_s']} s)", flush=True)
            cool = cooldown(c, s["temp_poll_s"])
            temps = ", ".join(f"{k.split('_')[0].upper()} {cool[k]} C" for k in ("cpu_temp_c", "gpu_temp_c")
                              if k in cool)
            print(f"  waited {cool['waited_s']} s{'; ' + temps if temps else ''}", flush=True)
            warm = False
        print(f"{rt}/{key}/{quant} on the {'cpu' if cpu else 'gpu'} ...", flush=True)
        rec = attempt(rt, key, quant, cpu, static[rt], s)
        warm = bool(rec.get("server_started"))
        rec["cooldown"] = cool
        if rec["outcome"] == "MISSING":
            run["missing"].append(f"{rt}/{key}/{quant}: {rec['reason']}")
        else:
            run["attempts"].append(tag(rec))
        print(f"  {line(rec)}", flush=True)
        return rec

    try:
        for rt, rungs in steps.items():
            for i, (key, quant) in enumerate(rungs):
                if (why := missing_files(rt, key, quant)):
                    run["missing"].append(f"{rt}/{key}/{quant}: {why}")
                    print(f"{rt}/{key}/{quant}: skipped, not a model result - {why}", flush=True)
                    continue
                rec = go(rt, key, quant, cpu=False)
                if rec["outcome"] == "MISSING":
                    continue
                out.drop(rt, key, quant)
                out.put(rec)
                out.save(s)
                if rec["outcome"] == "OK":
                    continue
                if rt == "gguf":                  # llama.cpp only: the same rung once more, CPU only (-ngl 0)
                    cpu_rec = go(rt, key, quant, cpu=True)
                    if cpu_rec["outcome"] != "MISSING":
                        out.put(cpu_rec)
                for k2, q2 in rungs[i + 1:]:
                    out.drop(rt, k2, q2)
                    run["not_reached"].append(f"{rt}/{k2}/{q2}")
                out.save(s)
                break
    except LadderStop as e:
        if e.record:
            if e.record["device"] == "gpu":
                out.drop(e.record["runtime"], e.record["key"], e.record["quant"])
            out.put(e.record)
            run["attempts"].append(tag(e.record))
        run.update(stopped={"reason": str(e), "exit_code": e.code}, finished=now())
        out.save(s)
        print(f"\nLADDER STOPPED: {e}", file=sys.stderr)
        report(out, steps)
        return e.code
    except KeyboardInterrupt:
        run.update(stopped={"reason": "interrupted", "exit_code": 130}, finished=now())
        out.save(s)
        print("\ninterrupted - serving() stopped the server; ladder.json keeps the finished rungs", file=sys.stderr)
        return 130
    except Exception as e:
        run.update(stopped={"reason": f"error: {e.__class__.__name__}: {e}", "exit_code": 1}, finished=now())
        out.save(s)
        port = cfg()["roles"][ROLE]["port"]
        print(f"\nerror - make sure no server is left on 127.0.0.1:{port} (lsof -i :{port})", file=sys.stderr)
        raise
    run["finished"] = now()
    code = 0
    if (why := local_llm.abort_reason()):         # a monitor abort on the last rung that ran: the climb ended anyway
        run["abort_marker"] = why
        code = 3
    out.save(s)
    report(out, steps)
    if code:
        print(f"\nmonitor abort ({why}): fix the cause, then delete {rel(local_monitor.abort_file())}", file=sys.stderr)
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runtimes", default="gguf,mlx", help="comma-separated runtimes to climb, in this order")
    ap.add_argument("--keys", default="", help="comma-separated model keys: only these rungs (default: every rung)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and memory estimates; start nothing")
    args = ap.parse_args(argv)
    runtimes = list(dict.fromkeys(r.strip() for r in args.runtimes.split(",") if r.strip()))
    keys = list(dict.fromkeys(k.strip() for k in args.keys.split(",") if k.strip())) or None
    s = settings()
    return dry_run(runtimes, keys, s) if args.dry_run else climb(runtimes, keys, s)


if __name__ == "__main__":
    sys.exit(main())
