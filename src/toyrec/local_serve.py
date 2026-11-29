"""Start, supervise and stop local model servers safely (round 6).

    with serving("reader", "q35_2b", fmt="gguf", quant="q4_k_m") as info:
        ...                                   # local_llm.chat(..., role="reader") talks to it

serving():
1. Runs the pre-flight checks for this model's size (file + KV allowance + overhead vs budget and free memory).
2. Starts llama-server or mlx_lm.server with the safe flags from configs/local_models.yaml (127.0.0.1 only, one slot,
   context cap, no mlock, per-session API key for llama.cpp).
3. Writes logs/local_servers/<role>.json (the record local_llm reads) and supervises the process with
   local_monitor.Monitor, which aborts on battery power, critical memory pressure, wired memory or swap growth.
4. Waits for the server to answer (load timeout), and always stops it (and removes the record) on exit.
Pinned files come from configs/local_model_pins.yaml (scripts/local/fetch_models.py).
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .config import MODELS, ROOT, load
from .local_llm import LocalFailure, pins, runtime_of
from .local_monitor import Monitor, estimate_gb, preflight


def cfg() -> dict:
    return load("local_models")


def model_files(key: str, fmt: str, quant: str | None) -> tuple[Path, float, dict]:
    """(path to load, size in GB, pin) for a pinned model; MLX loads the folder, llama.cpp the first GGUF part."""
    pin = pins().get(key, {}).get(fmt)
    if not pin:
        raise LocalFailure(f"{key} has no pinned {fmt} files (run scripts/local/fetch_models.py --resolve/--download)")
    files = pin["files"]["all"] if fmt == "mlx" else pin["files"].get(quant or "q4_k_m", [])
    if not files:
        raise LocalFailure(f"{key}: no {fmt} files for quant {quant}")
    root = ROOT / pin["local_dir"]
    missing = [f["name"] for f in files if not (root / f["name"]).exists()]
    if missing:
        raise LocalFailure(f"{key}: files not downloaded: {missing[:3]}")
    size = sum(f["size"] or 0 for f in files) / 1024 ** 3
    return (root if fmt == "mlx" else root / files[0]["name"]), size, pin


def pinned_size_gb(key: str, fmt: str, quant: str | None) -> float:
    """Size of the pinned files (from the pins, so it works before the download finishes)."""
    pin = pins().get(key, {}).get(fmt)
    if not pin:
        raise LocalFailure(f"{key} has no pinned {fmt} files (run scripts/local/fetch_models.py --resolve)")
    files = pin["files"]["all"] if fmt == "mlx" else pin["files"].get(quant or "q4_k_m", [])
    if not files:
        raise LocalFailure(f"{key}: no {fmt} files for quant {quant}")
    return sum(f["size"] or 0 for f in files) / 1024 ** 3


def need_gb(key: str, fmt: str, quant: str | None, role: str, adapter: str | None = None) -> tuple[float, float]:
    size = pinned_size_gb(key, fmt, quant)
    if adapter:
        size += sum(f.stat().st_size for f in (MODELS / adapter).glob("adapters.safetensors")) / 1024 ** 3
    ctx = cfg()["roles"][role]["ctx"]
    kv = {int(k): v for k, v in cfg()["safety"]["kv_allowance_gb"].items()}
    est = estimate_gb(size, kv.get(ctx, max(kv.values())))
    sf = cfg()["safety"]["budgets_gb"]
    budget = sf["ceiling_server"] if cfg()["candidates"].get(key, {}).get("ceiling") else sf["small_server"]
    return est, budget


def _command(role: str, key: str, fmt: str, quant: str | None, adapter: str | None, cpu: bool, api_key: str) -> list[str]:
    path, _, _ = model_files(key, fmt, quant)
    rcfg, rt = cfg()["roles"][role], cfg()["runtimes"]
    kwargs = json.dumps(cfg()["candidates"].get(key, {}).get("chat_template_kwargs") or {})
    if fmt == "gguf":
        args = rt["llama_cpp"]["cpu_args"] if cpu else rt["llama_cpp"]["args"]
        cmd = [rt["llama_cpp"]["bin"], "-m", str(path), "--port", str(rcfg["port"]), "-c", str(rcfg["ctx"]), *args,
               "--api-key", api_key]
        if kwargs != "{}":
            cmd += ["--chat-template-kwargs", kwargs]
    else:
        cmd = [sys.executable, "-m", rt["mlx"]["module"], "--model", str(path), "--port", str(rcfg["port"]),
               *rt["mlx"]["args"], "--max-tokens", str(rt["mlx"].get("max_tokens", 512))]
        if adapter:
            cmd += ["--adapter-path", str(MODELS / adapter)]
        if kwargs != "{}":
            cmd += ["--chat-template-args", kwargs]
    host = cmd[cmd.index("--host") + 1] if "--host" in cmd else None
    if host != "127.0.0.1":                     # the servers must never listen beyond this machine
        raise LocalFailure(f"refusing to start a server on host {host!r} (configs/local_models.yaml runtimes)")
    return cmd


def _runtime_version(fmt: str) -> str:
    """The runtime's version string: llama.cpp's 'version: ...' line, or the mlx / mlx-lm package versions."""
    if fmt == "gguf":
        if not shutil.which("llama-server"):
            return ""
        out = subprocess.run(["llama-server", "--version"], capture_output=True, text=True, timeout=10)
        lines = (out.stdout + out.stderr).splitlines()
        return next((ln.strip() for ln in lines if ln.strip().startswith("version:")), "")
    from importlib import metadata
    return f"mlx {metadata.version('mlx')}, mlx-lm {metadata.version('mlx-lm')}"


@contextmanager
def serving(role: str, key: str, fmt: str = "gguf", quant: str | None = "q4_k_m", adapter: str | None = None,
            cpu: bool = False, run_id: str | None = None, out_dir: Path | None = None, check: bool = True):
    """Start a supervised local server for `role`; yields its record. Raises LocalFailure if it cannot start safely."""
    quant = quant if fmt == "gguf" else (quant or "4bit")
    rcfg = cfg()["roles"][role]
    est, budget = need_gb(key, fmt, quant if fmt == "gguf" else None, role, adapter)
    if check:
        ok, checks = preflight(need_gb=est, budget_gb=budget, port=rcfg["port"])
        if not ok:
            raise LocalFailure("pre-flight failed: " + "; ".join(f"{c['check']} ({c['detail']})" for c in checks if not c["ok"]))
    sdir = ROOT / cfg()["servers_dir"]
    sdir.mkdir(parents=True, exist_ok=True)
    if (sdir / "ABORT").exists():
        raise LocalFailure(f"ABORT marker present ({(sdir / 'ABORT').read_text().strip()}); fix the cause, then delete it")
    api_key = secrets.token_hex(16)
    cmd = _command(role, key, fmt, quant if fmt == "gguf" else None, adapter, cpu, api_key)
    run_id = run_id or f"{role}_{key}_{fmt}_{quant}{'_cpu' if cpu else ''}_{time.strftime('%Y%m%d_%H%M%S')}"
    log_path = sdir / f"{run_id}.log"
    # everything that can fail is computed BEFORE the server starts; once it runs, it is always supervised and stopped
    path, size_gb, pin = model_files(key, fmt, quant if fmt == "gguf" else None)
    info = {"role": role, "port": rcfg["port"], "api_key": api_key if fmt == "gguf" else None, "pid": None,
            "runtime": runtime_of(fmt), "model_key": key, "format": fmt, "quant": quant, "adapter": adapter,
            "repo": pin["repo"], "revision": pin["revision"], "file": str(path.relative_to(ROOT)),
            "sha256": None if fmt == "mlx" else next((f["sha256"] for f in pin["files"][quant]), None),
            "adapter_sha256": _sha256(MODELS / adapter / "adapters.safetensors") if adapter else None,
            "chat_template_kwargs": cfg()["candidates"].get(key, {}).get("chat_template_kwargs") or {},
            "runtime_version": _runtime_version(fmt), "ctx": rcfg["ctx"], "device": "cpu" if cpu else "gpu",
            "size_gb": round(size_gb, 3), "estimate_gb": round(est, 2), "log": str(log_path.relative_to(ROOT)),
            "run_id": run_id}
    rec = sdir / f"{role}.json"
    proc = mon = None
    with log_path.open("w") as log:
        try:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                                    env={**os.environ, "HF_HUB_OFFLINE": "1"})    # never fetch anything at serve time
            info["pid"] = proc.pid
            rec.write_text(json.dumps(info, indent=1))
            os.chmod(rec, 0o600)
            mon = Monitor(run_id, pid=proc.pid, out_dir=out_dir)
            mon.start()
            info["monitor"] = mon
            _wait_ready(proc, info, cfg()["safety"]["ladder"]["load_timeout_s"], mon)
            yield info
        finally:
            if proc is not None:
                _stop(proc)
            if mon is not None:
                mon.stop()
                info["resources"] = mon.summary()
            rec.unlink(missing_ok=True)
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            with (out_dir / "resources.jsonl").open("a") as f:
                f.write(json.dumps({**{k: v for k, v in info.items() if k not in ("monitor", "api_key")}}, default=str) + "\n")


def _sha256(path: Path) -> str | None:
    import hashlib
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _wait_ready(proc, info: dict, timeout_s: float, mon: Monitor) -> None:
    from .local_llm import health
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise LocalFailure(f"{info['role']} server exited with code {proc.returncode} while loading "
                               f"(see {info['log']}): {tail(ROOT / info['log'])}")
        if mon.aborted:
            raise LocalFailure(f"monitor abort while loading: {mon.aborted}")
        try:
            health(info["role"])
            info["load_s"] = round(time.time() - t0, 1)
            return
        except LocalFailure:
            time.sleep(1.0)
    raise LocalFailure(f"{info['role']} server did not answer within {timeout_s} s (see {info['log']})")


def _stop(proc) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def tail(path: Path, n: int = 6) -> str:
    try:
        return " | ".join(path.read_text(errors="replace").strip().splitlines()[-n:])
    except OSError:
        return ""
