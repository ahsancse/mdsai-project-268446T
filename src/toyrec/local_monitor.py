"""Hardware-safety guard for round 6 (local models on an Apple-silicon laptop): pre-flight checks and a run-time monitor.

Nothing here needs sudo. Sources: `pmset` (power, low-power mode, thermal warnings), `vm_stat` (free/inactive/wired
pages), `sysctl` (swap, memory-pressure level, iogpu wired limit), `ioreg` (battery temperature), `df`, and `macmon`
(sudoless CPU/GPU/system power and temperatures) when it is installed.

The monitor samples every second while a server, benchmark or training run is active. On an abort rule (battery power,
critical memory pressure, GPU-wired memory, swap growth) it writes logs/local_servers/ABORT, kills the supervised
process and records why; local_llm.chat() refuses to send requests while ABORT exists. Thresholds live in
configs/local_models.yaml (safety:).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

from .config import ROOT, load

GB = 1024 ** 3


def cfg() -> dict:
    return load("local_models")


def sh(*cmd: str, timeout: float = 10) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


# ----------------------------------------------------------------------------------------------- parsers (tested)
def parse_pmset_batt(text: str) -> dict:
    """`pmset -g batt` -> {"ac": bool, "battery_pct": int|None, "charging": bool}."""
    pct = re.search(r"(\d+)%", text)
    return {"ac": "AC Power" in text, "battery_pct": int(pct.group(1)) if pct else None,
            "charging": "charging" in text and "discharging" not in text}


def parse_vm_stat(text: str) -> dict:
    """`vm_stat` -> memory in GB. available = free + inactive + speculative + purgeable (what can be handed out
    without paging); wired = pages that cannot be swapped (includes GPU-wired model weights)."""
    size = re.search(r"page size of (\d+) bytes", text)
    page = int(size.group(1)) if size else 16384

    def pages(name: str) -> int:
        m = re.search(rf"^{re.escape(name)}:\s+(\d+)", text, re.M)
        return int(m.group(1)) if m else 0
    free, inactive = pages("Pages free"), pages("Pages inactive")
    spec, purge, wired = pages("Pages speculative"), pages("Pages purgeable"), pages("Pages wired down")
    return {"free_gb": free * page / GB, "inactive_gb": inactive * page / GB,
            "available_gb": (free + inactive + spec + purge) * page / GB, "wired_gb": wired * page / GB}


def parse_swapusage(text: str) -> dict:
    """`sysctl vm.swapusage` -> {"total_gb", "used_gb"}."""
    def val(name: str) -> float:
        m = re.search(rf"{name} = ([\d.]+)([MG])", text)
        if not m:
            return 0.0
        return float(m.group(1)) / (1024 if m.group(2) == "M" else 1)
    return {"total_gb": val("total"), "used_gb": val("used")}


def parse_lowpower(text: str) -> bool:
    """`pmset -g`: older Macs print 'lowpowermode 1'; Macs with High Power Mode print 'powermode' (0 automatic,
    1 Low Power, 2 High Power)."""
    m = re.search(r"\b(?:lowpowermode|powermode)\s+(\d)", text)
    return bool(m and m.group(1) == "1")


def parse_thermal_warning(text: str) -> bool:
    """`pmset -g therm`: True if a thermal or performance warning level is recorded."""
    return bool(re.search(r"(thermal|performance) warning level\s*[:=]?\s*[1-9]", text, re.I)) or \
        "CPU_Speed_Limit" in text and not re.search(r"CPU_Speed_Limit\s*=\s*100", text)


def parse_battery_temp_c(text: str) -> float | None:
    """`ioreg -rn AppleSmartBattery` -> battery temperature in degrees C (reported in 1/100 K or 1/100 C)."""
    m = re.search(r'"Temperature"\s*=\s*(\d+)', text)
    if not m:
        return None
    v = int(m.group(1)) / 100
    return v - 273.15 if v > 200 else v


def kv_cache_gb(n_kv_layers: int, n_kv_heads: int, head_dim: int, ctx: int, bytes_per: int = 2) -> float:
    """Keys + values for every attention layer that keeps a KV cache (hybrid models keep it in only some layers)."""
    return 2 * n_kv_layers * n_kv_heads * head_dim * ctx * bytes_per / GB


def estimate_gb(file_gb: float, kv_gb: float, overhead_gb: float | None = None) -> float:
    return file_gb + kv_gb + (cfg()["safety"]["overhead_gb"] if overhead_gb is None else overhead_gb)


# ----------------------------------------------------------------------------------------------- snapshot, preflight
def snapshot() -> dict:
    mem = parse_vm_stat(sh("vm_stat"))
    swap = parse_swapusage(sh("sysctl", "vm.swapusage"))
    level = sh("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip()
    wired_limit = sh("sysctl", "-n", "iogpu.wired_limit_mb").strip()
    du = shutil.disk_usage(ROOT)
    return {"power": parse_pmset_batt(sh("pmset", "-g", "batt")), "lowpower": parse_lowpower(sh("pmset", "-g")),
            "thermal_warning": parse_thermal_warning(sh("pmset", "-g", "therm")), "memory": mem, "swap": swap,
            "pressure_level": int(level) if level.isdigit() else None,
            "wired_limit_mb": int(wired_limit) if wired_limit.isdigit() else None,
            "disk_free_gb": du.free / GB, "battery_temp_c": parse_battery_temp_c(sh("ioreg", "-rn", "AppleSmartBattery"))}


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) != 0


def preflight(need_gb: float | None = None, budget_gb: float | None = None, port: int | None = None,
              snap: dict | None = None) -> tuple[bool, list[dict]]:
    """All checks must pass before a model is loaded. Returns (ok, [{check, ok, detail}])."""
    s, sf = snap or snapshot(), cfg()["safety"]
    checks = []

    def add(name: str, ok: bool, detail: str):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
    p = s["power"]
    g = sf.get("battery_grace") or {}
    on_grace = bool(g.get("max_minutes")) and (p["battery_pct"] or 0) >= g.get("min_battery_pct", 100)
    add("power", (p["ac"] or not sf["require_ac"] or on_grace) and (p["battery_pct"] or 0) >= sf["min_battery_pct"],
        f"AC={p['ac']}, battery {p['battery_pct']}% (need AC and >= {sf['min_battery_pct']}%"
        + (f"; on battery a run may go on for {g['max_minutes']} min while the battery is >= {g['min_battery_pct']}%)" if g.get("max_minutes") else ")"))
    add("low power mode off", not s["lowpower"], f"lowpowermode={int(s['lowpower'])}")
    add("no thermal warning", not s["thermal_warning"], "pmset -g therm")
    add("GPU wired limit untouched", s["wired_limit_mb"] in (0, None), f"iogpu.wired_limit_mb={s['wired_limit_mb']}")
    add("swap", s["swap"]["used_gb"] <= sf["max_swap_preflight_gb"],
        f"{s['swap']['used_gb']:.1f} GB used (max {sf['max_swap_preflight_gb']} GB; restart the Mac if higher)")
    add("memory pressure normal", s["pressure_level"] in (1, None), f"level {s['pressure_level']} (1 = normal)")
    if need_gb is not None:
        add("memory available", s["memory"]["available_gb"] >= need_gb + sf["reserve_after_load_gb"],
            f"{s['memory']['available_gb']:.1f} GB available, need {need_gb:.1f} + {sf['reserve_after_load_gb']} GB "
            f"left free after loading")
    if need_gb is not None and budget_gb is not None:
        add("within budget", need_gb <= budget_gb, f"estimate {need_gb:.1f} GB, budget {budget_gb} GB")
    add("disk", s["disk_free_gb"] >= sf["min_disk_free_gb"], f"{s['disk_free_gb']:.0f} GB free")
    if port is not None:
        add("port free", port_free(port), f"127.0.0.1:{port}")
    return all(c["ok"] for c in checks), checks


# ----------------------------------------------------------------------------------------------- run-time monitor
def abort_file() -> Path:
    return ROOT / cfg()["servers_dir"] / "ABORT"


def _macmon_cmd() -> list[str] | None:
    if not shutil.which("macmon"):
        return None
    help_text = sh("macmon", "--help")
    if "pipe" in help_text:
        return ["macmon", "pipe", "-i", "1000"]
    if "raw" in help_text:
        return ["macmon", "raw", "-i", "1000"]
    return None


def parse_macmon(line: str) -> dict:
    """One JSON sample from `macmon pipe` -> flat dict (field names differ between macmon versions)."""
    try:
        d = json.loads(line)
    except json.JSONDecodeError:
        return {}
    temp = d.get("temp") or {}
    gpu_mem = d.get("gpu_mem_in_use")
    out = {"cpu_temp_c": temp.get("cpu_temp_avg"), "gpu_temp_c": temp.get("gpu_temp_avg"),
           "cpu_w": d.get("cpu_power"), "gpu_w": d.get("gpu_power"), "ane_w": d.get("ane_power"),
           "sys_w": d.get("sys_power") or d.get("all_power"), "gpu_usage": (d.get("gpu_usage") or [None, None])[-1],
           "gpu_mem_gb": round(gpu_mem / GB, 3) if gpu_mem is not None else None, "plugged": d.get("battery_plugged")}
    return {k: v for k, v in out.items() if v is not None}


def battery_reason(on_battery_since: float | None, battery_pct: float | None, sf: dict, now: float | None = None) -> str | None:
    """Short power drops are tolerated (safety.battery_grace, set by the author on 2026-11-30): a run continues on
    battery for up to max_minutes while the battery stays at or above min_battery_pct, and is stopped beyond either."""
    if on_battery_since is None or not sf.get("require_ac", True):
        return None
    g = sf.get("battery_grace")
    if not g or not g.get("max_minutes"):
        return "running on battery"
    minutes = ((now or time.time()) - on_battery_since) / 60
    if battery_pct is not None and battery_pct < g["min_battery_pct"]:
        return f"running on battery at {battery_pct:.0f}% (below {g['min_battery_pct']}%)"
    if minutes >= g["max_minutes"]:
        return f"running on battery for {minutes:.0f} min (limit {g['max_minutes']} min)"
    return None


def swap_reason(growth_gb: float, pressure: int | None, ab: dict) -> str | None:
    """Swap growth stops a run when the machine is actually under memory stress (pressure above normal), or when it
    is large in any case (abort.swap_growth_hard_gb). Growth while macOS reports normal pressure is tolerated."""
    hard = ab.get("swap_growth_hard_gb", ab["swap_growth_gb"])
    if growth_gb >= hard:
        return f"swap grew by {growth_gb:.1f} GB"
    if growth_gb >= ab["swap_growth_gb"] and (pressure or 1) > 1:
        return f"swap grew by {growth_gb:.1f} GB under memory pressure level {pressure}"
    return None


class Monitor:
    """Context manager around a supervised process (a server, a benchmark, a training run)."""

    def __init__(self, run_id: str, pid: int | None = None, out_dir: Path | None = None, interval: float = 1.0):
        self.run_id, self.pid, self.interval = run_id, pid, interval
        self.out_dir = out_dir
        self.samples: list[dict] = []
        self.aborted: str | None = None
        self._stop = threading.Event()
        self._macmon = None
        self._last_mac: dict = {}
        self._hot_since: float | None = None
        self._on_battery_since: float | None = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def start(self):
        s = snapshot()
        self.swap0, self.t0 = s["swap"]["used_gb"], time.time()
        self._on_battery_since = None
        raw_dir = ROOT / cfg()["monitor_dir"]
        raw_dir.mkdir(parents=True, exist_ok=True)
        self._raw = (raw_dir / f"{self.run_id}.jsonl").open("a")
        if (cmd := _macmon_cmd()):
            self._macmon = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self._read_macmon, daemon=True).start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _read_macmon(self):
        for line in self._macmon.stdout:
            if self._stop.is_set():
                break
            if (m := parse_macmon(line)):
                self._last_mac = m

    def _rss_gb(self) -> float | None:
        if not self.pid:
            return None
        try:
            import psutil
            p = psutil.Process(self.pid)
            return (p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))) / GB
        except Exception:  # noqa: BLE001 - process gone or psutil missing
            return None

    def _loop(self):
        sf = cfg()["safety"]
        ab = sf["abort"]
        n = 0
        while not self._stop.is_set():
            mem = parse_vm_stat(sh("vm_stat"))
            swap = parse_swapusage(sh("sysctl", "vm.swapusage"))["used_gb"]
            level = sh("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip()
            rec = {"t": round(time.time() - self.t0, 1), "wired_gb": round(mem["wired_gb"], 2),
                   "available_gb": round(mem["available_gb"], 2), "swap_gb": round(swap, 2),
                   "pressure": int(level) if level.isdigit() else None, "rss_gb": self._rss_gb(), **self._last_mac}
            if n % 10 == 0:                                      # power source and battery temperature every 10 s
                power = parse_pmset_batt(sh("pmset", "-g", "batt"))
                rec["ac"], rec["battery_pct"] = power["ac"], power["battery_pct"]
                rec["battery_temp_c"] = parse_battery_temp_c(sh("ioreg", "-rn", "AppleSmartBattery"))
                self._on_battery_since = None if rec["ac"] is not False else (self._on_battery_since or time.time())
            self.samples.append(rec)
            self._raw.write(json.dumps(rec) + "\n")
            reason = None
            reason = battery_reason(self._on_battery_since, rec.get("battery_pct"), sf)
            if reason:
                pass
            elif rec["pressure"] is not None and rec["pressure"] >= ab["pressure_level"]:
                reason = f"memory pressure level {rec['pressure']}"
            elif rec["wired_gb"] >= ab["wired_gb"]:
                reason = f"GPU-wired memory {rec['wired_gb']:.1f} GB >= {ab['wired_gb']} GB"
            elif (why := swap_reason(swap - self.swap0, rec["pressure"], ab)):
                reason = why
            elif (rec.get("battery_temp_c") or 0) >= ab["battery_temp_c"]:
                reason = f"battery {rec['battery_temp_c']:.0f} C"
            hot = max(rec.get("cpu_temp_c") or 0, rec.get("gpu_temp_c") or 0) >= ab["temp_c"]
            self._hot_since = (self._hot_since or time.time()) if hot else None
            if self._hot_since and time.time() - self._hot_since >= ab["temp_sustained_s"]:
                reason = f"CPU/GPU above {ab['temp_c']} C for {ab['temp_sustained_s']} s"
            if reason:
                self.abort(reason)
                break
            n += 1
            self._stop.wait(self.interval)

    def abort(self, reason: str):
        self.aborted = reason
        f = abort_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.run_id}: {reason}\n")
        if self.pid:
            try:
                os.kill(self.pid, signal.SIGTERM)
                for _ in range(20):
                    time.sleep(0.5)
                    os.kill(self.pid, 0)
                os.kill(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def stop(self):
        self._stop.set()
        if self._macmon:
            self._macmon.terminate()
        if getattr(self, "_thread", None) and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
        if getattr(self, "_raw", None):
            self._raw.close()

    def summary(self, n_requests: int | None = None, idle_w: float | None = None) -> dict:
        s = self.samples
        if not s:
            return {"run_id": self.run_id, "aborted": self.aborted}

        def peak(k):
            vals = [x[k] for x in s if x.get(k) is not None]
            return round(max(vals), 2) if vals else None
        sys_w = [(x["t"], x["sys_w"]) for x in s if x.get("sys_w") is not None]
        energy = None
        if len(sys_w) > 1:
            energy = sum((t1 - t0) * max(0.0, w0 - (idle_w or 0.0)) for (t0, w0), (t1, _) in zip(sys_w, sys_w[1:], strict=False))
        out = {"run_id": self.run_id, "duration_s": s[-1]["t"], "peak_wired_gb": peak("wired_gb"), "peak_rss_gb": peak("rss_gb"),
               "swap_delta_gb": round(max(x["swap_gb"] for x in s) - self.swap0, 2), "max_cpu_temp_c": peak("cpu_temp_c"),
               "max_gpu_temp_c": peak("gpu_temp_c"), "max_battery_temp_c": peak("battery_temp_c"),
               "mean_sys_w": round(sum(w for _, w in sys_w) / len(sys_w), 2) if sys_w else None,
               "energy_j": round(energy, 1) if energy is not None else None, "aborted": self.aborted}
        if n_requests and energy is not None:
            out["energy_j_per_request"] = round(energy / n_requests, 2)
        return out
