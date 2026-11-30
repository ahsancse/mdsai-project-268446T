#!/usr/bin/env python
"""Stage A of round 6: speed, memory and energy of the local runtimes, plus the parity and determinism checks.

    python scripts/local/bench.py llama-bench [--keys q35_0p8b,q35_2b] [--quant q4_k_m]
    python scripts/local/bench.py http --serve reader:q35_2b:gguf:q4_k_m --serve reader:q35_2b:mlx:4bit
    python scripts/local/bench.py parity
    python scripts/local/bench.py determinism --serve reader:q35_2b:gguf:q4_k_m
    python scripts/local/bench.py <subcommand> ... --dry-run        # print what would run; nothing is started

llama-bench   Per GGUF model (default: the GGUF size ladder): pre-flight, then `llama-bench -m <file> -p 512 -n 128
              -fa 1 -ngl 99 -r 3 -o json`, supervised by the resource monitor. Every result object llama-bench prints
              goes unchanged into llama_bench.jsonl, with the model pin, the start temperatures and the monitor summary.
http          Per --serve spec (role:model[:format[:quant[:adapter]]], as in serve.py): start it with serving(),
              measure idle power for 30 s (mean macmon system power), send one generic warm-up request, then 40
              reader-shaped requests (reader prompt guide_v3_fs4; request texts = training rows 100-139).
              bench_requests.csv: one row per request (latency, tokens in/out, llama.cpp decode tokens/s).
              bench.csv: one row per model (p50/p95 latency, mean tokens/s, peak wired memory and server RSS, energy
              per request = the monitor summary over the request window, above the idle power).
parity        The baseline reader in-process (extract.slm.generate_raw: configs/extractor.yaml base + adapter) against
              the same base and adapter on mlx_lm.server (reader condition `srv`), on the first
              round6.dev.parity_rows dev rows -> parity.json (share of identical raw outputs; every difference).
determinism   Two passes of a served model over the first round6.dev.determinism_rows dev rows -> determinism.json.

Data: development rows only (data/training/extractor_distil_v3), never the evaluation requests. Safety: a model starts only
after its pre-flight passes and runs under the resource monitor; before each timed run the script cools down
(configs/local_models.yaml safety.cooldown). Outputs go to results/round_6/stage_a/ (--out; re-running a condition
replaces its rows); raw monitor samples go to logs/local_monitor/, process logs to logs/local_servers/.
Settings: configs/local_models.yaml round6.bench (keys it does not set fall back to DEFAULTS in this script).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from toyrec import local_llm, local_monitor, local_serve
from toyrec.config import EVAL, MODELS, RESULTS, ROOT, load
from toyrec.extract import slm
from toyrec.extract.schema import form_json_schema, parse_form
from toyrec.local_llm import LocalFailure

DEFAULTS = {
    "out": "round_6/stage_a",
    "llama_bench": {"bin": "llama-bench", "timeout_s": 1800,
                    "args": ["-p", "512", "-n", "128", "-fa", "on", "-ngl", "99", "-r", "3", "-o", "json"]},
    "http": {"first_row": 100, "n_requests": 40, "idle_s": 30, "prompt": "guide_v3_fs4"},
    "temp_poll_s": 10,
}
FINETUNED = "finetuned"   # the one-line system prompt the LoRA readers were trained on (= what slm.generate_raw sends)


def cfg() -> dict:
    return load("local_models")


def settings() -> dict:
    """configs/local_models.yaml round6.bench over DEFAULTS (one level deep)."""
    user = (cfg().get("round6") or {}).get("bench") or {}
    return {k: ({**v, **(user.get(k) or {})} if isinstance(v, dict) else user.get(k, v)) for k, v in DEFAULTS.items()}


def say(*a) -> None:
    print(*a, flush=True)


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def out_dir(arg: str | None) -> Path:
    """results/<arg> (default round6.bench.out). Benchmark output never goes under eval/ (queries, qrels)."""
    out, ev = (RESULTS / (arg or settings()["out"])).resolve(), EVAL.resolve()
    if out == ev or ev in out.parents:
        raise SystemExit(f"refusing to write benchmark output under {ev}")
    return out


def wait(seconds: float) -> None:
    time.sleep(seconds)


# ----------------------------------------------------------------------------------------------- specs and data
@cache
def _serve_script():
    """scripts/local/serve.py (scripts are not a package), for its --serve spec parser."""
    spec = importlib.util.spec_from_file_location("serve_script", Path(__file__).with_name("serve.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_spec(text: str) -> dict:
    """role:model[:format[:quant[:adapter]]] -> {role, key, fmt, quant, adapter}, exactly as serve.py reads it."""
    s = _serve_script().parse_spec(text)
    if s["role"] not in cfg()["roles"]:
        raise SystemExit(f"bad --serve spec {text!r}: role must be one of {', '.join(cfg()['roles'])}")
    if s["fmt"] not in ("gguf", "mlx"):
        raise SystemExit(f"bad --serve spec {text!r}: format must be gguf or mlx")
    if s["key"] not in cfg()["candidates"]:
        raise SystemExit(f"bad --serve spec {text!r}: unknown model {s['key']!r}")
    return s


def columns(s: dict, prompt: str, constrained: bool, cpu: bool) -> dict:
    """The condition a row belongs to; `label` identifies it (re-running a condition replaces its rows)."""
    device = "cpu" if cpu else "gpu"
    lab = ":".join([s["role"], s["key"], s["fmt"], s["quant"], s["adapter"] or "-", device, prompt,
                    "json" if constrained else "free"])
    return {"label": lab, "role": s["role"], "model_key": s["key"], "format": s["fmt"], "quant": s["quant"],
            "adapter": s["adapter"], "device": device, "prompt": prompt, "constrained": constrained}


def run_id(kind: str, s: dict, cpu: bool = False) -> str:
    return f"{kind}_{s['role']}_{s['key']}_{s['fmt']}_{s['quant']}{'_cpu' if cpu else ''}_{time.strftime('%Y%m%d_%H%M%S')}"


def request_texts(path: Path, first: int, n: int) -> list[tuple[int, str]]:
    """(0-based line, request text) for n lines from `first` of a chat-format JSONL file (development data only)."""
    path = Path(path).resolve()
    if EVAL.resolve() in path.parents:
        raise SystemExit(f"{path} is evaluation data; benchmarks use development rows only")
    lines = path.read_text().splitlines()
    if first < 0 or n < 1 or first + n > len(lines):
        raise SystemExit(f"{rel(path)} has {len(lines)} rows; rows {first}-{first + n - 1} were asked for")
    out = []
    for i in range(first, first + n):
        msgs = json.loads(lines[i])["messages"]
        out.append((i, next(m["content"] for m in msgs if m["role"] == "user")))
    return out


def train_path() -> Path:
    return ROOT / load("extractor")["train_data"] / "train.jsonl"


def dev_path() -> Path:
    return ROOT / cfg()["round6"]["dev"]["reader_rows"]


def bench_texts() -> list[tuple[int, str]]:
    h = settings()["http"]
    return request_texts(train_path(), h["first_row"], h["n_requests"])


def max_tokens() -> int:
    return load("extractor")["inference"]["max_tokens"]


# ----------------------------------------------------------------------------------------------- safety
def temps() -> tuple[float | None, float | None] | None:
    """(CPU, GPU) temperature in C from one macmon sample; None if macmon is missing or reports none."""
    if not shutil.which("macmon"):
        return None
    for line in local_monitor.sh("macmon", "pipe", "-s", "1", "-i", "500", timeout=15).splitlines():
        m = local_monitor.parse_macmon(line)
        if m.get("cpu_temp_c") is not None or m.get("gpu_temp_c") is not None:
            return m.get("cpu_temp_c"), m.get("gpu_temp_c")
    return None


def cooldown(pause_s: float) -> dict:
    """Before a timed run: pause `pause_s` (the rest of safety.cooldown.between_models_s since the last model), then
    wait until CPU and GPU are below start_below_c, at most max_wait_s (no temperature wait without macmon). A run
    that starts warmer anyway is flagged (start_cool = False)."""
    cd = cfg()["safety"]["cooldown"]
    if pause_s > 0:
        say(f"  cool-down: {pause_s:.0f} s between models")
        wait(pause_s)
    waited = 0.0
    while True:
        t = temps()
        if t is None:
            return {"cooldown_s": round(pause_s), "start_cpu_temp_c": None, "start_gpu_temp_c": None, "start_cool": None}
        hot = max(x for x in t if x is not None)
        if hot < cd["start_below_c"] or waited >= cd["max_wait_s"]:
            if hot >= cd["start_below_c"]:
                say(f"  warning: {hot:.0f} C after waiting {waited:.0f} s; starting anyway (recorded as start_cool=False)")
            return {"cooldown_s": round(pause_s + waited), "start_cpu_temp_c": t[0], "start_gpu_temp_c": t[1],
                    "start_cool": hot < cd["start_below_c"]}
        step = min(float(settings()["temp_poll_s"]), cd["max_wait_s"] - waited)
        say(f"  cool-down: {hot:.0f} C >= {cd['start_below_c']} C, waiting {step:.0f} s")
        wait(step)
        waited += step


def pause_left(last_end: float | None) -> float:
    """What remains of the between-models pause since the previous model stopped (0 before the first model)."""
    if last_end is None:
        return 0.0
    return max(0.0, cfg()["safety"]["cooldown"]["between_models_s"] - (time.time() - last_end))


def cooldown_plan() -> str:
    cd = cfg()["safety"]["cooldown"]
    mm = "macmon found" if shutil.which("macmon") else "macmon missing: no temperature wait"
    return (f"  cool-down before each model: the rest of {cd['between_models_s']} s since the previous one, then until "
            f"CPU and GPU < {cd['start_below_c']} C (at most {cd['max_wait_s']} s; {mm})")


def preflight_or_fail(key: str, fmt: str, quant: str | None, adapter: str | None = None) -> tuple[float, float]:
    """The checks serving() runs, for processes started here (llama-bench, the in-process reader)."""
    if (why := local_llm.abort_reason()):
        raise LocalFailure(f"ABORT marker present ({why}); fix the cause, then delete it")
    est, budget = local_serve.need_gb(key, fmt, quant if fmt == "gguf" else None, "reader", adapter)
    ok, checks = local_monitor.preflight(need_gb=est, budget_gb=budget)
    if not ok:
        raise LocalFailure("pre-flight failed: " + "; ".join(f"{c['check']} ({c['detail']})" for c in checks if not c["ok"]))
    return est, budget


# ----------------------------------------------------------------------------------------------- monitor windows
def clock(mon) -> float:
    """Seconds since the monitor started: the time base of its samples."""
    return time.time() - mon.t0


def window(mon, t0: float, t1: float) -> list[dict]:
    return [s for s in list(mon.samples) if t0 <= s["t"] <= t1]


def window_summary(mon, t0: float, t1: float, n_requests: int, idle_w: float | None) -> dict:
    """Monitor.summary() over the samples taken between t0 and t1 only (load and idle time excluded), so energy per
    request = energy above idle power during the requests / requests answered."""
    view = local_monitor.Monitor(f"{mon.run_id}_window")      # never started: a container for the summary formula
    view.samples = window(mon, t0, t1)
    view.swap0 = view.samples[0]["swap_gb"] if view.samples else 0.0
    view.aborted = mon.aborted
    return view.summary(n_requests=n_requests or None, idle_w=idle_w)


def idle_power(mon, seconds: float) -> tuple[float | None, int]:
    """Mean system power (macmon sys_w) with the model loaded and no request running; (watts, samples)."""
    t0 = clock(mon)
    for _ in range(int(seconds)):
        if mon.aborted:
            break
        wait(1.0)
    w = [s["sys_w"] for s in window(mon, t0, clock(mon)) if s.get("sys_w") is not None]
    return (round(statistics.fmean(w), 2) if w else None), len(w)


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 3) if xs else None


def pct(xs: list, q: float) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(float(np.percentile(xs, q)), 4) if xs else None


def peak(samples: list[dict], key: str) -> float | None:
    vals = [s[key] for s in samples if s.get(key) is not None]
    return round(max(vals), 3) if vals else None


# ----------------------------------------------------------------------------------------------- requests
def expected(s: dict) -> dict:
    return local_llm.expected_identity({"local_model": s["key"], "format": s["fmt"], "quant": s["quant"],
                                        "adapter": s["adapter"]})


def reader_request(text: str, role: str, prompt: str, constrained: bool, expect: dict) -> tuple[str, dict]:
    """The request a local reader sends (extract.slm._extract_local): same messages, token cap, schema and kwargs."""
    extra = {"template": json.dumps(slm.NUEXTRACT_TEMPLATE)} if prompt == "nuextract" else None
    return local_llm.chat(slm.messages(text, prompt), role=role, max_tokens=max_tokens(),
                          schema=form_json_schema() if constrained else None, expect=expect, extra_kwargs=extra)


def form_of(raw: str | None) -> dict | None:
    form = parse_form(local_llm._json_part(raw)) if raw else None
    return form.model_dump() if form is not None else None


def measure(text: str, role: str, prompt: str, constrained: bool, expect: dict) -> dict:
    """One timed request: latency and tokens as local_llm.chat reports them; decode speed from llama.cpp's timings
    (MLX reports none, so e2e tokens/s = tokens out / latency is the measure both runtimes share)."""
    try:
        raw, u = reader_request(text, role, prompt, constrained, expect)
        err = ""
    except LocalFailure as e:
        raw, u, err = "", e.usage, str(e)
    lat, n_out = u.get("latency_s"), u.get("tokens_out")
    return {"latency_s": None if lat is None else round(lat, 4), "tokens_in": u.get("tokens_in"), "tokens_out": n_out,
            "predicted_per_second": u.get("predicted_per_second"), "prompt_ms": u.get("prompt_ms"),
            "e2e_tokens_per_s": round(n_out / lat, 2) if n_out and lat else None,
            "finish_reason": u.get("finish_reason"), "json_ok": form_of(raw) is not None,
            "thinking_leak": "<think" in raw or (u.get("reasoning_chars") or 0) > 0, "error": err}


def identity(info: dict) -> dict:
    return {**{k: info.get(k) for k in local_llm.IDENTITY_KEYS}, "run_id": info.get("run_id"), "load_s": info.get("load_s")}


def compare(texts: list[tuple[int, str]], a: dict, b: dict, names: tuple[str, str]) -> dict:
    """Raw outputs of two runs over the same rows (row -> text; rows missing after an error are not compared).
    Identical = the same string; also reported: the same after stripping whitespace, and the same parsed form."""
    both = [(row, text) for row, text in texts if a.get(row) is not None and b.get(row) is not None]
    diffs, n_raw, n_strip, n_form = [], 0, 0, 0
    for row, text in both:
        x, y = a[row], b[row]
        same_form = form_of(x) == form_of(y)
        n_raw, n_strip, n_form = n_raw + (x == y), n_strip + (x.strip() == y.strip()), n_form + same_form
        if x != y:
            diffs.append({"row": row, "text": text, names[0]: x, names[1]: y, "same_form": same_form})
    n = len(both)

    def share(k: int) -> float | None:
        return round(k / n, 4) if n else None
    return {"n_rows": len(texts), "n_compared": n, "n_identical": n_raw, "share_identical": share(n_raw),
            "share_identical_stripped": share(n_strip), "share_same_form": share(n_form), "differences": diffs}


# ----------------------------------------------------------------------------------------------- output files
def upsert_csv(path: Path, rows: list[dict]) -> None:
    """Add rows to a CSV, replacing earlier rows of the same condition (label)."""
    if not rows:
        return
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old["label"].isin(set(new["label"]))]
        new = pd.concat([d for d in (old, new) if not d.empty], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)


def upsert_jsonl(path: Path, lines: list[dict]) -> None:
    """Add JSON lines, replacing earlier lines of the same label."""
    labels = {x["label"] for x in lines}
    old = [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x, default=str) + "\n" for x in [*(o for o in old if o.get("label") not in labels),
                                                                       *lines]))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str) + "\n")


def upsert_json(path: Path, key: str, rec: dict) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = rec
    write_json(path, data)


def describe_server(s: dict, cpu: bool) -> list[str]:
    """Dry run: what serving() would start for this spec."""
    q = s["quant"] if s["fmt"] == "gguf" else None
    try:
        est, budget = local_serve.need_gb(s["key"], s["fmt"], q, s["role"], s["adapter"])
    except LocalFailure as e:
        return [f"cannot run: {e}"]
    lines = [f"memory estimate {est:.1f} GB (budget {budget} GB); pre-flight incl. port {cfg()['roles'][s['role']]['port']}"]
    if s["adapter"] and not (MODELS / s["adapter"] / "adapters.safetensors").exists():
        lines.append(f"adapter missing: models/{s['adapter']}/adapters.safetensors")
    try:
        cmd = local_serve._command(s["role"], s["key"], s["fmt"], q, s["adapter"], cpu, "<per-session key>")
        lines.append("server: " + shlex.join(cmd))
    except LocalFailure as e:
        lines.append(f"cannot start yet: {e}")
    return lines


def check_files(s: dict) -> str | None:
    """Why this spec cannot be served yet (not pinned, not downloaded, adapter missing), or None."""
    try:
        local_serve.model_files(s["key"], s["fmt"], s["quant"] if s["fmt"] == "gguf" else None)
    except LocalFailure as e:
        return str(e)
    if s["adapter"] and not (MODELS / s["adapter"] / "adapters.safetensors").exists():
        return f"adapter missing: models/{s['adapter']}/adapters.safetensors"
    return None


# ----------------------------------------------------------------------------------------------- llama-bench
def gguf_targets(keys: str, quant: str | None) -> list[tuple[str, str]]:
    """(model, quant) pairs: --keys, or the GGUF size ladder (configs/local_models.yaml round6.ladder.gguf)."""
    if not keys:
        return [(k, quant or q) for k, q in cfg()["round6"]["ladder"]["gguf"]]
    out = []
    for k in filter(None, (x.strip() for x in keys.split(","))):
        if k not in cfg()["candidates"]:
            raise SystemExit(f"unknown model {k!r} (configs/local_models.yaml candidates)")
        out.append((k, quant or "q4_k_m"))
    return out


def parse_bench_json(text: str) -> list[dict]:
    """Result objects from llama-bench's stdout: `-o json` prints one array, `-o jsonl` one object per line."""
    text = text.strip()
    for cand in (text, text[text.find("["):text.rfind("]") + 1]):
        if not cand:
            continue
        try:
            data = json.loads(cand)
        except json.JSONDecodeError:
            continue
        return [x for x in (data if isinstance(data, list) else [data]) if isinstance(x, dict)]
    out = []
    for line in text.splitlines():
        try:
            x = json.loads(line.strip().rstrip(","))
        except json.JSONDecodeError:
            continue
        if isinstance(x, dict):
            out.append(x)
    return out


def run_llama_bench(key: str, quant: str, path: Path, out: Path) -> tuple[list[dict], dict]:
    """llama-bench as a monitored subprocess; (raw result objects, {run_id, cmd, log, returncode, error, resources})."""
    st = settings()["llama_bench"]
    rid = f"llama_bench_{key}_{quant}_{time.strftime('%Y%m%d_%H%M%S')}"
    logs = local_llm.servers_dir()
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{rid}.log"
    cmd = [shutil.which(st["bin"]) or st["bin"], "-m", str(path), *map(str, st["args"])]
    rec = {"run_id": rid, "cmd": shlex.join(cmd), "log": rel(log_path), "error": ""}
    stdout, mon = "", None
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT,
                                env={**os.environ, "HF_HUB_OFFLINE": "1"})
        try:                                          # the process never outlives this block
            mon = local_monitor.Monitor(rid, pid=proc.pid, out_dir=out)
            mon.start()
            stdout, _ = proc.communicate(timeout=st["timeout_s"])
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, _ = proc.communicate()
            rec["error"] = f"timed out after {st['timeout_s']} s"
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if mon is not None:
                mon.stop()
    rec["returncode"] = proc.returncode
    results = parse_bench_json(stdout or "")
    if mon.aborted:
        rec["error"] = f"monitor abort: {mon.aborted}"
    elif not rec["error"] and proc.returncode != 0:
        rec["error"] = f"exit code {proc.returncode}: {local_serve.tail(log_path)}"
    elif not rec["error"] and not results:
        rec["error"] = f"no results in llama-bench output: {local_serve.tail(log_path)}"
    rec["resources"] = mon.summary()
    rec["aborted"] = mon.aborted
    return results, rec


def cmd_llama_bench(args) -> int:
    st, out = settings()["llama_bench"], out_dir(args.out)
    targets, dest = gguf_targets(args.keys, args.quant), out / "llama_bench.jsonl"
    exe = shutil.which(st["bin"])
    if args.dry_run:
        say(f"llama-bench (dry run: nothing is started) -> {rel(dest)}")
        say(f"  binary: {exe or st['bin'] + ' (NOT FOUND on PATH)'}; timeout {st['timeout_s']} s per model; resource "
            f"monitor on; process logs in {rel(local_llm.servers_dir())}/")
        for key, quant in targets:
            try:
                path, size_gb, _ = local_serve.model_files(key, "gguf", quant)
                est, budget = local_serve.need_gb(key, "gguf", quant, "reader")
            except LocalFailure as e:
                say(f"  {key} {quant}: skipped ({e})")
                continue
            say(f"  {key} {quant}: {size_gb:.2f} GB file, estimate {est:.1f} GB (budget {budget} GB): pre-flight, then")
            say(f"    {shlex.join([st['bin'], '-m', rel(path), *map(str, st['args'])])}")
        say(cooldown_plan())
        return 0
    if not exe:
        raise SystemExit(f"{st['bin']} not found on PATH (Homebrew: brew install llama.cpp)")
    code, last_end = 0, None
    for key, quant in targets:
        if (why := local_llm.abort_reason()):
            say(f"ABORT marker present ({why}); stopping")
            return 3
        say(f"{key} {quant}")
        try:
            path, size_gb, pin = local_serve.model_files(key, "gguf", quant)
        except LocalFailure as e:
            say(f"  skipped: {e}")
            code = max(code, 1)
            continue
        f0 = pin["files"][quant][0]
        meta = {"label": f"{key}:{quant}", "model_key": key, "quant": quant, "repo": pin["repo"],
                "revision": pin["revision"], "file": rel(path), "sha256": f0.get("sha256"), "size_gb": round(size_gb, 3),
                "created": now()}
        start = cooldown(pause_left(last_end))
        try:
            est, budget = preflight_or_fail(key, "gguf", quant)
        except LocalFailure as e:
            say(f"  not started: {e}")
            upsert_jsonl(dest, [{**meta, **start, "error": str(e)}])
            code = max(code, 1)
            continue
        say(f"  running llama-bench (estimate {est:.1f} GB, budget {budget} GB)")
        results, rec = run_llama_bench(key, quant, path, out)
        last_end = time.time()
        meta = {**meta, "estimate_gb": round(est, 2), "budget_gb": budget, **start, **rec}
        upsert_jsonl(dest, [{**meta, **r} for r in results] or [meta])
        for r in results:
            test = f"tg{r.get('n_gen')}" if r.get("n_gen") else f"pp{r.get('n_prompt')}"
            say(f"  {test}: {r.get('avg_ts')} +- {r.get('stddev_ts')} tokens/s")
        if rec["error"]:
            say(f"  failed: {rec['error']}")
            code = max(code, 1)
        if rec["aborted"]:
            say(f"MONITOR ABORT: {rec['aborted']}")
            return 3
    return 3 if local_llm.abort_reason() else code


# ----------------------------------------------------------------------------------------------- http
def http_model(s: dict, texts: list[tuple[int, str]], prompt: str, constrained: bool, cpu: bool,
               out: Path) -> tuple[list[dict], dict]:
    """Serve one model: idle power, one warm-up request, then the timed reader-shaped requests."""
    st, cols, expect = settings()["http"], columns(s, prompt, constrained, cpu), expected(s)
    wired0 = local_monitor.parse_vm_stat(local_monitor.sh("vm_stat"))["wired_gb"]
    rows: list[dict] = []
    with local_serve.serving(s["role"], s["key"], s["fmt"], s["quant"], s["adapter"], cpu=cpu, out_dir=out,
                             run_id=run_id("bench", s, cpu)) as info:
        mon = info["monitor"]
        say(f"  loaded in {info.get('load_s')} s; idle power for {st['idle_s']} s")
        idle_w, idle_n = idle_power(mon, st["idle_s"])
        local_llm.warm(s["role"])                     # one generic request: load and prompt-cache setup are not timed
        say(f"  {len(texts)} requests")
        t0 = clock(mon)
        for i, (row, text) in enumerate(texts):
            if mon.aborted or local_llm.abort_reason():
                break
            rows.append({**cols, "run_id": info["run_id"], "i": i, "row": row,
                         **measure(text, s["role"], prompt, constrained, expect)})
            if rows[-1]["error"]:                     # a failed request (e.g. a hung server): stop, do not keep waiting
                break
        t1 = clock(mon)
        ok = [r for r in rows if not r["error"]]
        run = mon.summary()                           # the whole run so far (load, idle, requests): memory peaks
        win = window_summary(mon, t0, t1, len(ok), idle_w)
        samples = list(mon.samples)
    lat = [r["latency_s"] for r in ok]
    pw = run.get("peak_wired_gb")
    summary = {**cols, "run_id": info["run_id"], "created": now(), "n_requests": len(rows), "n_ok": len(ok),
               "n_errors": len(rows) - len(ok), "n_json_ok": sum(r["json_ok"] for r in ok),
               "p50_latency_s": pct(lat, 50), "p95_latency_s": pct(lat, 95), "mean_latency_s": mean(lat),
               "mean_tokens_in": mean(r["tokens_in"] for r in ok), "mean_tokens_out": mean(r["tokens_out"] for r in ok),
               "mean_decode_tokens_per_s": mean(r["predicted_per_second"] for r in ok),
               "mean_e2e_tokens_per_s": mean(r["e2e_tokens_per_s"] for r in ok),
               "load_s": info.get("load_s"), "size_gb": info.get("size_gb"), "estimate_gb": info.get("estimate_gb"),
               "idle_w": idle_w, "idle_samples": idle_n, "wired_before_gb": round(wired0, 2), "peak_wired_gb": pw,
               "wired_delta_gb": round(pw - wired0, 2) if pw is not None else None, "peak_rss_gb": run.get("peak_rss_gb"),
               "peak_gpu_mem_gb": peak(samples, "gpu_mem_gb"), "swap_delta_gb": run.get("swap_delta_gb"),
               "max_cpu_temp_c": run.get("max_cpu_temp_c"), "max_gpu_temp_c": run.get("max_gpu_temp_c"),
               "request_window_s": round(t1 - t0, 1), "request_mean_sys_w": win.get("mean_sys_w"),
               "request_energy_j": win.get("energy_j"), "energy_j_per_request": win.get("energy_j_per_request"),
               "runtime_version": info.get("runtime_version"), "aborted": mon.aborted,
               "error": next((r["error"] for r in rows if r["error"]), "")}
    return rows, summary


def cmd_http(args) -> int:
    out, st = out_dir(args.out), settings()["http"]
    prompt = args.prompt or st["prompt"]
    specs = [parse_spec(x) for x in args.serve]
    if args.cpu and any(s["fmt"] != "gguf" for s in specs):
        raise SystemExit("--cpu applies to GGUF (llama.cpp) specs only")
    texts = bench_texts()
    if args.dry_run:
        say(f"http bench (dry run: nothing is started) -> {rel(out)}/bench_requests.csv, bench.csv, resources.jsonl")
        say(f"  per model: cool-down, pre-flight, start, {st['idle_s']} s idle power, 1 warm-up request, {len(texts)} timed "
            f"requests, stop")
        say(f"  requests: prompt {prompt}, {'JSON-schema (llama.cpp)' if args.constrained else 'free'} decoding, "
            f"max_tokens {max_tokens()}; texts = {rel(train_path())} rows {texts[0][0]}-{texts[-1][0]}")
        for s in specs:
            say(f"  {columns(s, prompt, args.constrained and s['fmt'] == 'gguf', args.cpu)['label']}")
            for line in describe_server(s, args.cpu):
                say(f"    {line}")
        say(cooldown_plan())
        return 0
    code, last_end = 0, None
    for s in specs:
        constrained = args.constrained and s["fmt"] == "gguf"
        cols = columns(s, prompt, constrained, args.cpu)
        if (why := local_llm.abort_reason()):
            say(f"ABORT marker present ({why}); stopping")
            return 3
        say(cols["label"])
        if (why := check_files(s)):
            say(f"  skipped: {why}")
            code = max(code, 1)
            continue
        start = cooldown(pause_left(last_end))
        try:
            rows, summary = http_model(s, texts, prompt, constrained, args.cpu, out)
        except LocalFailure as e:
            rows, summary = [], {**cols, "created": now(), "error": str(e)}
        last_end = time.time()
        summary = {**summary, **start}
        upsert_csv(out / "bench_requests.csv", rows)
        upsert_csv(out / "bench.csv", [summary])
        if summary["error"]:
            say(f"  failed: {summary['error']}")
            code = max(code, 1)
        else:
            say(f"  {summary['n_ok']}/{summary['n_requests']} ok; p50 {summary['p50_latency_s']} s, p95 "
                f"{summary['p95_latency_s']} s; {summary['mean_e2e_tokens_per_s']} tokens/s e2e; peak wired "
                f"{summary['peak_wired_gb']} GB; {summary['energy_j_per_request']} J/request above idle")
        if summary.get("aborted"):
            say(f"MONITOR ABORT: {summary['aborted']}")
            return 3
    return 3 if local_llm.abort_reason() else code


# ----------------------------------------------------------------------------------------------- parity
def baseline_key() -> str | None:
    """The pinned model whose MLX repo is the in-process reader base (configs/extractor.yaml mlx_model)."""
    repo = load("extractor")["mlx_model"]
    for key, m in local_llm.pins().items():
        if (m.get("mlx") or {}).get("repo") == repo:
            return key
    return next((k for k, c in cfg()["candidates"].items() if repo in (c.get("mlx") or [])), None)


def parity_spec(arg: str | None) -> dict:
    """The server side: --serve, or the baseline base with reader condition `srv` (same adapter, unconstrained)."""
    if arg:
        return parse_spec(arg)
    key = baseline_key()
    if key is None:
        raise SystemExit(f"no candidate serves {load('extractor')['mlx_model']} (configs/local_models.yaml candidates)")
    c = cfg()["reader_conditions"]["srv"]
    return {"role": "reader", "key": key, "fmt": c["format"], "quant": c["quant"], "adapter": c.get("adapter")}


def hf_cache_revision(repo: str) -> str | None:
    """Commit of the cached snapshot the in-process reader loads (local cache only; no network)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(repo, "config.json")
    except Exception:  # noqa: BLE001 - not installed, not a repo id, or not cached: unknown
        return None
    return Path(path).parent.name if isinstance(path, str) else None


@contextmanager
def hf_offline():
    """The in-process reader loads its base from the local Hugging Face cache; nothing is downloaded here."""
    old = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = old


def inprocess_pass(texts: list[tuple[int, str]], out: Path) -> tuple[dict, dict, list[dict], dict]:
    """The baseline reader exactly as M_slm_final runs it (extract.slm.generate_raw), after the pre-flight and under
    the monitor (no pid: on an abort rule it writes ABORT and this loop stops). -> (raw, tokens_in, errors, resources)"""
    ex = load("extractor")
    raws, toks, errors = {}, {}, []
    key = baseline_key()
    try:
        if key is None:
            raise LocalFailure(f"no pinned model for {ex['mlx_model']}: cannot size the pre-flight")
        preflight_or_fail(key, "mlx", None, ex["adapter"])
    except LocalFailure as e:
        return raws, toks, [{"side": "inprocess", "row": None, "error": str(e)}], {}
    mon = local_monitor.Monitor(f"parity_inprocess_{time.strftime('%Y%m%d_%H%M%S')}", out_dir=out)
    mon.start()
    row = None
    try:
        with hf_offline():
            slm._model()                              # load once, outside the loop (a missing adapter is loud)
            for row, text in texts:
                if mon.aborted:
                    break
                raw, n_in, _ = slm.generate_raw(text)
                raws[row], toks[row] = raw, n_in
    except Exception as e:  # noqa: BLE001 - a load or generation failure ends the pass and is recorded
        errors.append({"side": "inprocess", "row": row, "error": f"{e.__class__.__name__}: {e}"})
    finally:
        mon.stop()
    return raws, toks, errors, {**mon.summary(), "aborted": mon.aborted}


def cmd_parity(args) -> int:
    out, ex = out_dir(args.out), load("extractor")
    s = parity_spec(args.serve)
    n = args.rows or cfg()["round6"]["dev"]["parity_rows"]
    texts = request_texts(dev_path(), 0, n)
    pin = (local_llm.pins().get(s["key"]) or {}).get(s["fmt"]) or {}
    same = {"same_base": pin.get("repo") == ex["mlx_model"], "same_adapter": s["adapter"] == ex["adapter"]}
    lab = columns(s, FINETUNED, False, False)["label"]
    if args.dry_run:
        say(f"parity (dry run: nothing is started) -> {rel(out)}/parity.json")
        say(f"  rows: {rel(dev_path())} lines 0-{n - 1}; prompt {FINETUNED}, free decoding, max_tokens {max_tokens()}")
        say(f"  1. server {lab}")
        for line in describe_server(s, False):
            say(f"     {line}")
        ad = MODELS / ex["adapter"] / "adapters.safetensors"
        say(f"  2. in-process: extract.slm.generate_raw = {ex['mlx_model']} (Hugging Face cache, offline, revision "
            f"{hf_cache_revision(ex['mlx_model']) or 'unknown'}) + models/{ex['adapter']} "
            f"({'present' if ad.exists() else 'MISSING'}); pre-flight and monitor first")
        say(f"  server pin: {pin.get('repo')}@{pin.get('revision')}; same base: {same['same_base']}, same adapter: "
            f"{same['same_adapter']}")
        return 0
    if not all(same.values()):
        say(f"warning: the server side is not the in-process reader's model ({same}); recorded in parity.json")
    rec = {"label": lab, "created": now(), "prompt": FINETUNED, "max_tokens": max_tokens(),
           "rows": f"{rel(dev_path())} lines 0-{n - 1}", **same,
           "inprocess": {"model": ex["mlx_model"], "adapter": ex["adapter"], "hf_cache_revision": None},
           "server": {}, "error": "", "aborted": None}
    dest = out / "parity.json"
    if (why := check_files(s)):
        write_json(dest, {**rec, "error": f"server: {why}"})
        say(f"cannot serve {lab}: {why}")
        return 1
    server, s_tok, errors = {}, {}, []
    say(f"1. server {lab}")
    try:
        with local_serve.serving(s["role"], s["key"], s["fmt"], s["quant"], s["adapter"], out_dir=out,
                                 run_id=run_id("parity", s)) as info:
            mon, expect = info["monitor"], expected(s)
            local_llm.warm(s["role"])
            for row, text in texts:
                if mon.aborted or local_llm.abort_reason():
                    break
                try:
                    raw, u = reader_request(text, s["role"], FINETUNED, False, expect)
                    server[row], s_tok[row] = raw, u.get("tokens_in")
                except LocalFailure as e:
                    errors.append({"side": "server", "row": row, "error": str(e)})
    except LocalFailure as e:
        write_json(dest, {**rec, "error": f"server: {e}"})
        say(f"  failed: {e}")
        return 1
    rec.update(server=identity(info), aborted=mon.aborted)
    resources = {"server": info.get("resources")}
    if mon.aborted:
        write_json(dest, {**rec, "errors": errors, "resources": resources})
        say(f"MONITOR ABORT: {mon.aborted}")
        return 3
    say(f"2. in-process {ex['mlx_model']} + {ex['adapter']}")
    inproc, i_tok, i_err, resources["inprocess"] = inprocess_pass(texts, out)
    errors += i_err
    rev = hf_cache_revision(ex["mlx_model"])
    rec["inprocess"]["hf_cache_revision"] = rev
    rec["same_revision"] = (rev == pin.get("revision")) if rev and pin.get("revision") else None
    both_tok = [r for r in i_tok if s_tok.get(r) is not None]
    rec.update(compare(texts, inproc, server, ("inprocess", "server")))
    rec.update(tokens_in_match=round(sum(i_tok[r] == s_tok[r] for r in both_tok) / len(both_tok), 4) if both_tok else None,
               errors=errors, resources=resources, aborted=resources["inprocess"].get("aborted"))
    write_json(dest, rec)
    say(f"  identical raw outputs: {rec['n_identical']}/{rec['n_compared']} ({rec['share_identical']}); same form: "
        f"{rec['share_same_form']}; errors: {len(errors)} -> {rel(dest)}")
    if rec["aborted"]:
        say(f"MONITOR ABORT: {rec['aborted']}")
        return 3
    return 1 if errors or not rec["n_compared"] else 0


# ----------------------------------------------------------------------------------------------- determinism
def default_prompt(s: dict) -> str:
    """LoRA readers run with the prompt they were trained on; base models with the few-shot reader prompt."""
    return FINETUNED if s["adapter"] else settings()["http"]["prompt"]


def two_passes(s: dict, texts: list[tuple[int, str]], prompt: str, constrained: bool, cpu: bool, out: Path) -> dict:
    outs: list[dict] = [{}, {}]
    errors = []
    expect = expected(s)
    with local_serve.serving(s["role"], s["key"], s["fmt"], s["quant"], s["adapter"], cpu=cpu, out_dir=out,
                             run_id=run_id("determinism", s, cpu)) as info:
        mon = info["monitor"]
        local_llm.warm(s["role"])
        for p in (0, 1):
            say(f"  pass {p + 1}: {len(texts)} rows")
            for row, text in texts:
                if mon.aborted or local_llm.abort_reason():
                    break
                try:
                    outs[p][row] = reader_request(text, s["role"], prompt, constrained, expect)[0]
                except LocalFailure as e:
                    errors.append({"pass": p + 1, "row": row, "error": str(e)})
    return {**compare(texts, outs[0], outs[1], ("pass1", "pass2")), "errors": errors, "server": identity(info),
            "resources": info.get("resources"), "aborted": mon.aborted}


def cmd_determinism(args) -> int:
    out = out_dir(args.out)
    specs = [parse_spec(x) for x in args.serve]
    if args.cpu and any(s["fmt"] != "gguf" for s in specs):
        raise SystemExit("--cpu applies to GGUF (llama.cpp) specs only")
    n = args.rows or cfg()["round6"]["dev"]["determinism_rows"]
    texts = request_texts(dev_path(), 0, n)
    dest = out / "determinism.json"
    if args.dry_run:
        say(f"determinism (dry run: nothing is started) -> {rel(dest)}")
        say(f"  per model: cool-down, pre-flight, start, 1 warm-up request, 2 passes over {rel(dev_path())} lines "
            f"0-{n - 1}, stop; max_tokens {max_tokens()}")
        for s in specs:
            constrained = args.constrained and s["fmt"] == "gguf"
            say(f"  {columns(s, args.prompt or default_prompt(s), constrained, args.cpu)['label']}")
            for line in describe_server(s, args.cpu):
                say(f"    {line}")
        say(cooldown_plan())
        return 0
    code, last_end = 0, None
    for s in specs:
        prompt, constrained = args.prompt or default_prompt(s), args.constrained and s["fmt"] == "gguf"
        cols = columns(s, prompt, constrained, args.cpu)
        if (why := local_llm.abort_reason()):
            say(f"ABORT marker present ({why}); stopping")
            return 3
        say(cols["label"])
        if (why := check_files(s)):
            say(f"  skipped: {why}")
            code = max(code, 1)
            continue
        start = cooldown(pause_left(last_end))
        rec = {**cols, "created": now(), "rows": f"{rel(dev_path())} lines 0-{n - 1}", "max_tokens": max_tokens(), **start}
        try:
            rec.update(two_passes(s, texts, prompt, constrained, args.cpu, out), error="")
        except LocalFailure as e:
            rec["error"] = str(e)
        last_end = time.time()
        upsert_json(dest, cols["label"], rec)
        if rec["error"]:
            say(f"  failed: {rec['error']}")
            code = max(code, 1)
            continue
        say(f"  identical: {rec['n_identical']}/{rec['n_compared']} ({rec['share_identical']}); errors: "
            f"{len(rec['errors'])}")
        if rec["aborted"]:
            say(f"MONITOR ABORT: {rec['aborted']}")
            return 3
        if rec["errors"]:
            code = max(code, 1)
    return 3 if local_llm.abort_reason() else code


# ----------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"          # never download or update a model during benchmarks
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default=None, help="results/<out>/ (default: round6.bench.out = round_6/stage_a)")
    common.add_argument("--dry-run", action="store_true", help="print what would run; start nothing")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="{llama-bench,http,parity,determinism}")
    spec_help = "role:model[:format[:quant[:adapter]]] as in serve.py"
    prompts = sorted(cfg()["reader_prompts"])

    p = sub.add_parser("llama-bench", parents=[common], help="llama-bench per GGUF model -> llama_bench.jsonl")
    p.add_argument("--keys", default="", help="comma-separated model keys (default: the GGUF size ladder)")
    p.add_argument("--quant", default=None, choices=sorted(cfg()["gguf_quants"]),
                   help="GGUF quant (default: q4_k_m; with the ladder, each rung's quant)")
    p.set_defaults(func=cmd_llama_bench)

    p = sub.add_parser("http", parents=[common], help="served models: latency, tokens/s, memory, energy -> bench.csv")
    p.add_argument("--serve", action="append", required=True, metavar="SPEC", help=spec_help + " (repeatable)")
    p.add_argument("--prompt", default=None, choices=prompts, help="reader prompt (default: round6.bench.http.prompt)")
    p.add_argument("--constrained", action="store_true", help="JSON-schema constrained decoding (llama.cpp only)")
    p.add_argument("--cpu", action="store_true", help="llama.cpp on CPU only (-ngl 0)")
    p.set_defaults(func=cmd_http)

    p = sub.add_parser("parity", parents=[common], help="in-process baseline reader vs mlx_lm.server -> parity.json")
    p.add_argument("--serve", default=None, metavar="SPEC",
                   help=spec_help + " (default: the in-process reader's base and adapter, reader condition srv)")
    p.add_argument("--rows", type=int, default=None, help="first N dev rows (default: round6.dev.parity_rows)")
    p.set_defaults(func=cmd_parity)

    p = sub.add_parser("determinism", parents=[common], help="two passes of a served model -> determinism.json")
    p.add_argument("--serve", action="append", required=True, metavar="SPEC", help=spec_help + " (repeatable)")
    p.add_argument("--prompt", default=None, choices=prompts,
                   help="reader prompt (default: finetuned with an adapter, else round6.bench.http.prompt)")
    p.add_argument("--constrained", action="store_true", help="JSON-schema constrained decoding (llama.cpp only)")
    p.add_argument("--rows", type=int, default=None, help="first N dev rows (default: round6.dev.determinism_rows)")
    p.add_argument("--cpu", action="store_true", help="llama.cpp on CPU only (-ngl 0)")
    p.set_defaults(func=cmd_determinism)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
