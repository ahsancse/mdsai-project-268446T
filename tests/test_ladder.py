"""scripts/local/ladder.py (round 6, Stage A size ladder) with a fake serving() and a fake chat(): no server, no model,
no pre-flight command is run. Covers the outcome rules (OK, MLX_GPU_OOM, HANG, LOAD_FAIL, BUDGET), the gguf CPU retry,
machine-state stops, the KV-cache log parser, the long-prompt sizing, the cool-down and the ladder.json merge."""
import importlib.util
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

from toyrec import local_llm, local_monitor, local_serve  # noqa: E402
from toyrec.local_llm import LocalFailure  # noqa: E402

_spec = importlib.util.spec_from_file_location("ladder", REPO / "scripts" / "local" / "ladder.py")
ladder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ladder)

SIZES = {"q35_0p8b": 0.5, "nux2_2b": 0.92, "lfm3_1p7b": 1.02, "q35_2b": 1.19, "gr42_3b": 2.09, "q35_4b": 2.82,
         "q35_9b": 5.29, "q25_0p5b": 0.27, "q25_1p5b": 0.82}
KV_LOG = """llama_model_loader: loaded meta data
llama_kv_cache:      Metal KV buffer size =    24.00 MiB
llama_kv_cache: size =   24.00 MiB (  2048 cells,   6 layers,  1/1 seqs), K (f16):   12.00 MiB, V (f16):   12.00 MiB
llama_memory_recurrent:      Metal RS buffer size =    15.47 MiB
llama_memory_recurrent: size =   15.47 MiB (     1 cells,  24 layers,  1 seqs), R (f32):    0.47 MiB, S (f32):   15.00 MiB
main: server is listening on http://127.0.0.1:8091
"""
OOM_LOG = ("loading model\nlibc++abi: terminating due to uncaught exception of type std::runtime_error: [METAL] Command "
           "buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)\n")
OK_CHECKS = [{"check": "power", "ok": True, "detail": "AC"}, {"check": "within budget", "ok": True, "detail": "x"}]
TEMPLATE_TOKENS = 20


def tokens(messages) -> int:
    """A word-level stand-in tokenizer: words + full stops, plus a fixed chat-template overhead."""
    return TEMPLATE_TOKENS + sum(len(m["content"].split()) + m["content"].count(".") for m in messages)


class FakeMonitor:
    def __init__(self):
        self.aborted, self.stopped = None, False

    def stop(self):
        self.stopped = True


class World:
    """Scripted behaviour per (key, device): load errors, request errors, monitor aborts, logs."""

    def __init__(self, tmp_path):
        self.servers = tmp_path / "servers"
        self.servers.mkdir()
        self.serve_calls, self.chat_calls, self.killed, self.cooldowns = [], [], [], []
        self.load_error, self.request_error, self.aborted, self.logs, self.cleanup_error = {}, {}, {}, {}, {}
        self.alive = True
        self.current = None

    def serving(self):
        world = self

        @contextmanager
        def serving(role, key, fmt="gguf", quant="q4_k_m", adapter=None, cpu=False, run_id=None, out_dir=None,
                    check=True):
            dev = "cpu" if cpu else "gpu"
            world.serve_calls.append((role, key, fmt, quant, dev))
            (world.servers / f"{run_id}.log").write_text(world.logs.get((key, dev), KV_LOG if fmt == "gguf" else "mlx\n"))
            info = {"role": role, "port": 8091, "pid": 4242, "runtime": local_llm.runtime_of(fmt), "model_key": key,
                    "format": fmt, "quant": quant, "device": dev, "run_id": run_id, "runtime_version": "test 1",
                    "monitor": FakeMonitor()}
            world.current = (key, dev, fmt)
            try:
                if (key, dev) in world.load_error:
                    raise LocalFailure(world.load_error[(key, dev)])
                info["load_s"] = 1.5
                yield info
            finally:
                if (key, dev) in world.cleanup_error:
                    raise world.cleanup_error[(key, dev)]
                aborted = world.aborted.get((key, dev))
                if aborted:
                    (world.servers / "ABORT").write_text(f"t {run_id}: {aborted}\n")
                info["resources"] = {"run_id": run_id, "peak_wired_gb": 4.5, "aborted": aborted}
                out_dir.mkdir(parents=True, exist_ok=True)
                with (out_dir / "resources.jsonl").open("a") as f:
                    f.write(json.dumps({k: v for k, v in info.items() if k != "monitor"}) + "\n")
        return serving

    def chat(self, messages, *, role, max_tokens, schema=None, expect=None, extra_kwargs=None, timeout_s=None):
        key, dev, fmt = self.current
        content = messages[-1]["content"]
        probe = ("short" if content == "A toy for a 5 year old." else "calibrate" if content.startswith("Calibration.")
                 else "long" if content.startswith("The weather") else "reader")
        self.chat_calls.append({"key": key, "device": dev, "probe": probe, "schema": schema, "expect": expect,
                                "max_tokens": max_tokens, "tokens_in": tokens(messages)})
        err = self.request_error.get((key, dev, probe))
        if err:
            raise LocalFailure(err, {"latency_s": 30.0})
        text = '{"child_age_years": 5, "budget_max_lkr": null, "interests": [], "product_type": null, "avoid": []}' \
            if probe == "reader" else "ok"
        usage = {"tokens_in": tokens(messages), "tokens_out": 7, "latency_s": 0.25, "finish_reason": "stop",
                 "runtime": local_llm.runtime_of(fmt), "model_key": key, "reasoning_chars": 0}
        if fmt == "gguf":
            usage.update(prompt_ms=12.5, predicted_per_second=55.0)
        return text, usage


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = World(tmp_path)
    monkeypatch.setattr(ladder, "OUT_DIR", tmp_path / "stage_a")
    monkeypatch.setattr(local_llm, "servers_dir", lambda: w.servers)
    monkeypatch.setattr(local_serve, "serving", w.serving())
    monkeypatch.setattr(local_llm, "chat", w.chat)
    monkeypatch.setattr(local_serve, "model_files", lambda key, fmt, quant: (Path("/x"), SIZES[key], {}))
    monkeypatch.setattr(local_serve, "need_gb", lambda key, fmt, quant, role, adapter=None:
                        (SIZES[key] + 1.1, 9.0 if key == "q35_9b" else 5.0))
    monkeypatch.setattr(local_serve, "pinned_size_gb", lambda key, fmt, quant: SIZES[key])
    snap = {"memory": {"wired_gb": 3.0, "available_gb": 14.0}, "swap": {"used_gb": 0.5}}
    monkeypatch.setattr(local_monitor, "snapshot", lambda: snap)
    monkeypatch.setattr(local_monitor, "preflight", lambda need_gb=None, budget_gb=None, port=None, snap=None:
                        (True, OK_CHECKS))
    monkeypatch.setattr(ladder, "cooldown", lambda c, poll_s: w.cooldowns.append(c) or {"waited_s": 0.0})
    monkeypatch.setattr(ladder, "alive", lambda pid: w.alive)
    monkeypatch.setattr(ladder, "wait_exit", lambda pid, timeout_s: not w.alive)
    monkeypatch.setattr(ladder, "kill", lambda pid: w.killed.append(pid))
    monkeypatch.setattr(ladder, "provenance", lambda: {"git_commit": "test"})
    return w


def preflight_by_key(monkeypatch, w, results: dict):
    """Pre-flight results per model key (the fake learns the key from the need_gb estimate)."""
    by_need = {SIZES[k] + 1.1: v for k, v in results.items()}
    monkeypatch.setattr(local_monitor, "preflight", lambda need_gb=None, budget_gb=None, port=None, snap=None:
                        by_need.get(need_gb, (True, OK_CHECKS)))


def run(*argv) -> tuple[int, dict]:
    code = ladder.main(list(argv))
    path = ladder.OUT_DIR / "ladder.json"
    return code, (json.loads(path.read_text()) if path.exists() else {})


def rung(doc, key, device="gpu", runtime=None):
    hits = [r for r in doc["rungs"] if r["key"] == key and r["device"] == device and (runtime is None or r["runtime"] == runtime)]
    assert len(hits) == 1, (key, device, [(r["key"], r["device"]) for r in doc["rungs"]])
    return hits[0]


# ----------------------------------------------------------------------------------------------- pure helpers
def test_plan_keeps_ladder_order_and_rejects_unknown_names():
    steps = ladder.plan(["gguf", "mlx"], ["q35_2b", "q35_0p8b"])
    assert steps["gguf"] == [("q35_0p8b", "q4_k_m"), ("q35_2b", "q4_k_m")]
    assert steps["mlx"] == [("q35_0p8b", "4bit"), ("q35_2b", "4bit")]
    with pytest.raises(SystemExit):
        ladder.plan(["gguf", "vllm"])
    with pytest.raises(SystemExit):
        ladder.plan(["mlx"], ["q35_9b"])               # gguf-only model


def test_kv_cache_parser_reads_new_old_and_sliding_window_logs():
    mib, lines = ladder.parse_kv_cache(KV_LOG)
    assert mib == 24.0 and len(lines) == 2                         # the total, not total + buffer
    assert ladder.parse_recurrent_state(KV_LOG) == 15.47
    iswa = ("llama_kv_cache_unified_iswa: creating non-SWA KV cache, size = 2048 cells\n"
            "llama_kv_cache_unified:      Metal KV buffer size =    40.00 MiB\n"
            "llama_kv_cache_unified: size =   40.00 MiB (  2048 cells,   5 layers,  1/1 seqs), K (f16):   20.00 MiB\n"
            "llama_kv_cache_unified_iswa: creating     SWA KV cache, size = 768 cells\n"
            "llama_kv_cache_unified:      Metal KV buffer size =    75.00 MiB\n"
            "llama_kv_cache_unified: size =   75.00 MiB (   768 cells,  25 layers,  1/1 seqs), K (f16):   37.50 MiB\n")
    assert ladder.parse_kv_cache(iswa)[0] == 115.0
    old = ("llama_kv_cache_init:      Metal KV buffer size =   112.00 MiB\n"
           "llama_new_context_with_model: KV self size  =  112.00 MiB, K (f16):   56.00 MiB, V (f16):   56.00 MiB\n")
    assert ladder.parse_kv_cache(old)[0] == 112.0
    buffers_only = ("llama_kv_cache:      Metal KV buffer size =    20.00 MiB\n"
                    "llama_kv_cache:        CPU KV buffer size =     4.00 MiB\n")
    assert ladder.parse_kv_cache(buffers_only)[0] == 24.0
    assert ladder.parse_kv_cache("mlx server started\n") == (None, [])
    assert ladder.parse_recurrent_state(old) is None


@pytest.mark.parametrize("base", [0, 5, 20, 60, 120])
@pytest.mark.parametrize("per_rep", [8, 12, 16, 20])
@pytest.mark.parametrize("short", [6, 8, 12])
def test_long_prompt_lands_just_under_the_target_for_any_tokenizer(base, per_rep, short):
    s, ctx = ladder.settings(), 2048
    prefix = 2
    reps = ladder.long_reps(s, ctx, base + short, base + prefix + s["calibration_reps"] * per_rep)
    actual = base + reps * per_rep
    assert actual <= s["long_fill"] * ctx
    assert actual >= 0.85 * ctx


def test_long_prompt_without_token_counts_stays_well_inside_the_context():
    s = ladder.settings()
    reps = ladder.long_reps(s, 2048, 0, 0)
    assert 64 + reps * len(s["filler"]) / 2.5 <= 0.9 * 2048


@pytest.mark.parametrize("msg,fmt,phase,exited,log,outcome", [
    ("pre-flight failed: swap (10.4 GB used (max 4 GB; restart the Mac if higher))", "gguf", "load", False, "", "STOP"),
    ("pre-flight failed: power (AC=False, battery 14% (need AC and >= 30%))", "gguf", "load", False, "", "STOP"),
    ("pre-flight failed: within budget (estimate 9.5 GB, budget 9.0 GB)", "gguf", "load", False, "", "BUDGET"),
    ("pre-flight failed: memory available (6.0 GB available, need 6.4 + 3 GB left free after loading); within budget (x)", "mlx",
     "load", False, "", "BUDGET"),
    ("pre-flight failed: memory available (x); port free (127.0.0.1:8091)", "gguf", "load", False, "", "STOP"),
    ("ABORT marker present (t r: swap grew by 2.1 GB); fix the cause, then delete it", "gguf", "load", False, "", "STOP"),
    ("monitor abort while loading: GPU-wired memory 16.2 GB >= 16 GB", "mlx", "load", True, "", "BUDGET"),
    ("monitor abort: running on battery", "gguf", "request", True, "", "STOP"),
    ("q35_4b: files not downloaded: ['model.safetensors']", "mlx", "load", False, "", "MISSING"),
    ("reader server exited with code -6 while loading (see log): x", "mlx", "load", True, OOM_LOG, "MLX_GPU_OOM"),
    ("reader server exited with code -6 while loading (see log): x", "gguf", "load", True, OOM_LOG, "LOAD_FAIL"),
    ("reader server exited with code 1 while loading (see log): x", "mlx", "load", True, "error\n", "LOAD_FAIL"),
    ("reader server did not answer within 180 s (see log)", "gguf", "load", False, "", "LOAD_FAIL"),
    ("reader server request failed (ReadTimeout: timed out)", "gguf", "request", False, "", "HANG"),
    ("reader server request failed (ReadTimeout: timed out)", "gguf", "request", True, "", "LOAD_FAIL"),
    ("reader server request failed (RemoteProtocolError: closed)", "mlx", "request", True, OOM_LOG, "MLX_GPU_OOM"),
    ("reader server returned HTTP 500: template error", "gguf", "request", False, "", "LOAD_FAIL"),
])
def test_classify(msg, fmt, phase, exited, log, outcome):
    assert ladder.classify(msg, fmt, phase, exited, log)[0] == outcome


def test_cooldown_waits_the_fixed_pause_then_for_the_temperature():
    c = {"between_models_s": 120, "start_below_c": 70, "max_wait_s": 600}
    clock = {"t": 0.0}
    sleeps = []

    def sleep(x):
        sleeps.append(x)
        clock["t"] += x
    readings = iter([{"cpu_temp_c": 80.0, "gpu_temp_c": 75.0}, {"cpu_temp_c": 72.0, "gpu_temp_c": 69.0},
                     {"cpu_temp_c": 66.0, "gpu_temp_c": 64.0}])
    out = ladder.cooldown(c, 10.0, sleep=sleep, temps=lambda: next(readings), clock=lambda: clock["t"])
    assert sleeps == [120, 10.0, 10.0] and out["reached"] and out["waited_s"] == 140.0

    clock["t"], sleeps[:] = 0.0, []
    out = ladder.cooldown(c, 10.0, sleep=sleep, temps=lambda: None, clock=lambda: clock["t"])
    assert sleeps == [120] and out["temps"] is None                 # macmon missing: no temperature wait

    clock["t"], sleeps[:] = 0.0, []
    out = ladder.cooldown(c, 100.0, sleep=sleep, temps=lambda: {"cpu_temp_c": 90.0}, clock=lambda: clock["t"])
    assert out["waited_s"] == 600.0 and not out["reached"]           # never cooled: capped at max_wait_s in total


def test_read_temps_parses_one_macmon_sample(monkeypatch):
    monkeypatch.setattr(ladder.shutil, "which", lambda name: "/opt/homebrew/bin/macmon")
    sample = json.dumps({"temp": {"cpu_temp_avg": 63.5, "gpu_temp_avg": 58.0}, "sys_power": 9.1})
    calls = []
    monkeypatch.setattr(local_monitor, "sh", lambda *cmd, timeout=10: calls.append(cmd) or sample + "\n")
    assert ladder.read_temps() == {"cpu_temp_c": 63.5, "gpu_temp_c": 58.0}
    assert calls == [("macmon", "pipe", "-s", "1", "-i", "500")]
    monkeypatch.setattr(ladder.shutil, "which", lambda name: None)
    assert ladder.read_temps() is None


# ----------------------------------------------------------------------------------------------- the climb
def test_all_ok_records_every_measure(world):
    code, doc = run("--runtimes", "gguf", "--keys", "q35_0p8b,nux2_2b,lfm3_1p7b")
    assert code == 0
    assert [r["key"] for r in doc["rungs"]] == ["q35_0p8b", "nux2_2b", "lfm3_1p7b"]
    r = rung(doc, "lfm3_1p7b")
    assert r["outcome"] == "OK" and r["device"] == "gpu" and r["load_s"] == 1.5
    assert [q["probe"] for q in r["requests"]] == ["short"] + [f"reader_{i}" for i in range(1, 6)] + ["calibrate", "long"]
    assert r["reader_valid_forms"] == 5 and r["kv_cache_mib"] == 24.0 and r["recurrent_state_mib"] == 15.47
    assert r["predicted_per_second_mean"] == 55.0 and r["peak_wired_gb"] == 4.5 and r["wired_delta_gb"] == 1.5
    assert 0.85 <= r["long_prompt"]["fill"] <= 0.9
    assert r["monitor"]["peak_wired_gb"] == 4.5 and "log_tail" not in r
    assert doc["largest_safe"]["gguf"]["largest_safe_gb"] == 1.02 and doc["largest_safe"]["gguf"]["first_failure"] is None
    assert len(world.cooldowns) == 2                                  # between rungs, never before the first
    reader_calls = [c for c in world.chat_calls if c["probe"] == "reader"]
    assert all(c["schema"] is not None and c["max_tokens"] == 160 for c in reader_calls)
    assert world.chat_calls[0]["max_tokens"] == 32 and world.chat_calls[-1]["max_tokens"] == 16
    assert world.chat_calls[0]["expect"] == {"model_key": "q35_0p8b", "runtime": "llama_cpp", "quant": "q4_k_m",
                                             "adapter": None, "device": "gpu"}
    assert doc["runs"][-1]["attempts"] == ["gguf/q35_0p8b/q4_k_m/gpu: OK", "gguf/nux2_2b/q4_k_m/gpu: OK",
                                           "gguf/lfm3_1p7b/q4_k_m/gpu: OK"]
    assert doc["runs"][-1]["finished"] and doc["runs"][-1]["stopped"] is None


def test_mlx_requests_get_no_schema_and_no_kv_parse(world):
    code, doc = run("--runtimes", "mlx", "--keys", "q25_0p5b")
    assert code == 0
    assert all(c["schema"] is None for c in world.chat_calls)
    r = rung(doc, "q25_0p5b")
    assert r["kv_cache_mib"] is None and r["predicted_per_second_mean"] is None
    assert world.chat_calls[0]["expect"]["runtime"] == "mlx" and world.chat_calls[0]["expect"]["quant"] == "4bit"


def test_hang_is_killed_retried_on_cpu_and_ends_the_gguf_climb(world):
    world.request_error[("nux2_2b", "gpu", "long")] = "reader server request failed (ReadTimeout: timed out)"
    code, doc = run("--runtimes", "gguf", "--keys", "q35_0p8b,nux2_2b,lfm3_1p7b")
    assert code == 0
    hang = rung(doc, "nux2_2b")
    assert hang["outcome"] == "HANG" and hang["killed"] and hang["failed_probe"] == "long"
    assert world.killed == [4242] and hang["log_tail"]
    assert len(hang["requests"]) == 7                                 # short, 5 reader, calibrate - then the hang
    assert rung(doc, "nux2_2b", "cpu")["outcome"] == "OK"
    assert ("reader", "nux2_2b", "gguf", "q4_k_m", "cpu") in world.serve_calls
    assert not any(c[1] == "lfm3_1p7b" for c in world.serve_calls)   # not reached
    ls = doc["largest_safe"]["gguf"]
    assert ls["largest_safe"]["key"] == "q35_0p8b" and ls["first_failure"]["outcome"] == "HANG"
    assert ls["cpu_retries"] == [{"key": "nux2_2b", "quant": "q4_k_m", "size_gb": 0.92, "outcome": "OK"}]
    assert doc["runs"][-1]["not_reached"] == ["gguf/lfm3_1p7b/q4_k_m"]


def test_mlx_gpu_oom_while_loading_ends_the_mlx_climb_without_cpu_retry(world):
    world.load_error[("q35_2b", "gpu")] = "reader server exited with code -6 while loading (see log): x"
    world.logs[("q35_2b", "gpu")] = OOM_LOG
    code, doc = run("--runtimes", "mlx", "--keys", "q25_1p5b,q35_2b,gr42_3b")
    assert code == 0
    r = rung(doc, "q35_2b")
    assert r["outcome"] == "MLX_GPU_OOM" and r["gpu_oom_in_log"] and "fail_after_s" in r
    assert not [x for x in doc["rungs"] if x["device"] == "cpu"]
    assert not any(c[1] == "gr42_3b" for c in world.serve_calls)
    assert doc["largest_safe"]["mlx"]["largest_safe_gb"] == 0.82


def test_mlx_crash_during_a_request_with_oom_in_log(world):
    world.request_error[("q35_2b", "gpu", "long")] = "reader server request failed (RemoteProtocolError: closed)"
    world.logs[("q35_2b", "gpu")] = OOM_LOG
    world.alive = False
    code, doc = run("--runtimes", "mlx", "--keys", "q35_2b")
    assert rung(doc, "q35_2b")["outcome"] == "MLX_GPU_OOM" and world.killed == []


def test_server_exit_during_request_is_load_fail_and_not_killed(world):
    world.request_error[("q35_0p8b", "gpu", "short")] = "reader server request failed (ConnectError: refused)"
    world.alive = False
    code, doc = run("--runtimes", "gguf", "--keys", "q35_0p8b")
    r = rung(doc, "q35_0p8b")
    assert r["outcome"] == "LOAD_FAIL" and "exited while serving" in r["reason"] and world.killed == []
    assert rung(doc, "q35_0p8b", "cpu")["outcome"] == "OK"          # the error was scripted for the GPU run only


def test_not_ready_while_loading_is_load_fail(world):
    world.load_error[("q35_0p8b", "gpu")] = "reader server did not answer within 180 s (see log)"
    code, doc = run("--runtimes", "gguf", "--keys", "q35_0p8b")
    r = rung(doc, "q35_0p8b")
    assert r["outcome"] == "LOAD_FAIL" and r["reason"].startswith("not ready while loading")
    assert rung(doc, "q35_0p8b", "cpu")["outcome"] == "OK"


def test_machine_state_preflight_stops_the_whole_ladder(world, monkeypatch, capsys):
    bad = (False, [{"check": "swap", "ok": False, "detail": "10.4 GB used"}, *OK_CHECKS])
    monkeypatch.setattr(local_monitor, "preflight", lambda **kw: bad)
    code, doc = run("--keys", "q35_0p8b")
    assert code == 2 and world.serve_calls == [] and doc["rungs"] == []
    assert "swap" in doc["runs"][-1]["stopped"]["reason"] and doc["runs"][-1]["stopped"]["exit_code"] == 2
    assert "LADDER STOPPED" in capsys.readouterr().err


def test_budget_preflight_is_a_model_result_and_gets_the_cpu_retry(world, monkeypatch):
    over = (False, [{"check": "within budget", "ok": False, "detail": "estimate 9.5 GB, budget 9.0 GB"},
                    {"check": "power", "ok": True, "detail": "AC"}])
    preflight_by_key(monkeypatch, world, {"q35_9b": over})
    code, doc = run("--runtimes", "gguf", "--keys", "q35_4b,q35_9b")
    assert code == 0
    assert rung(doc, "q35_9b")["outcome"] == "BUDGET" and rung(doc, "q35_9b", "cpu")["outcome"] == "BUDGET"
    assert [c[1] for c in world.serve_calls] == ["q35_4b"]            # no server for a BUDGET rung
    assert len(world.cooldowns) == 1                                  # before q35_9b only: its BUDGET ran no server
    assert doc["largest_safe"]["gguf"]["largest_safe_gb"] == 2.82


def test_monitor_abort_is_budget_and_the_abort_marker_stops_the_ladder(world):
    world.aborted[("q35_2b", "gpu")] = "GPU-wired memory 16.2 GB >= 16 GB"
    code, doc = run("--keys", "q35_2b")
    assert code == 3
    r = rung(doc, "q35_2b", runtime="gguf")
    assert r["outcome"] == "BUDGET" and "GPU-wired" in r["reason"]
    assert [c[4] for c in world.serve_calls] == ["gpu"]               # no CPU retry and no mlx rung while ABORT exists
    assert "ABORT marker present" in doc["runs"][-1]["stopped"]["reason"]


def test_battery_abort_is_not_a_model_result(world):
    world.aborted[("q35_0p8b", "gpu")] = "running on battery"
    code, doc = run("--runtimes", "gguf", "--keys", "q35_0p8b")
    assert code == 3 and doc["rungs"] == []
    assert "running on battery" in doc["runs"][-1]["stopped"]["reason"]


def test_existing_abort_marker_refuses_to_start(world):
    (world.servers / "ABORT").write_text("earlier abort\n")
    code, doc = run("--keys", "q35_0p8b")
    assert code == 2 and world.serve_calls == [] and doc == {}


def test_missing_files_are_skipped_not_failed(world, monkeypatch):
    def files(key, fmt, quant):
        if key == "nux2_2b":
            raise LocalFailure("nux2_2b: files not downloaded: ['NuExtract-2.0-2B-Q4_K_M.gguf']")
        return Path("/x"), SIZES[key], {}
    monkeypatch.setattr(local_serve, "model_files", files)
    code, doc = run("--runtimes", "gguf", "--keys", "q35_0p8b,nux2_2b,lfm3_1p7b")
    assert code == 0 and [r["key"] for r in doc["rungs"]] == ["q35_0p8b", "lfm3_1p7b"]
    assert doc["runs"][-1]["missing"][0].startswith("gguf/nux2_2b/q4_k_m")


def test_unkillable_server_keeps_the_hang_and_stops(world):
    world.request_error[("q35_2b", "gpu", "short")] = "reader server request failed (ReadTimeout: timed out)"
    world.cleanup_error[("q35_2b", "gpu")] = subprocess.TimeoutExpired(["llama-server"], 10)
    code, doc = run("--runtimes", "gguf", "--keys", "q35_2b")
    assert code == 3
    r = rung(doc, "q35_2b")
    assert r["outcome"] == "HANG" and "would not stop" in r["reason"]
    assert "would not stop" in doc["runs"][-1]["stopped"]["reason"]


def test_rerun_with_keys_replaces_only_those_rungs(world):
    run("--runtimes", "gguf", "--keys", "q35_0p8b,nux2_2b,lfm3_1p7b")
    world.request_error[("nux2_2b", "gpu", "short")] = "reader server returned HTTP 500: boom"
    code, doc = run("--runtimes", "gguf", "--keys", "nux2_2b")
    assert code == 0 and len(doc["runs"]) == 2
    assert rung(doc, "nux2_2b")["outcome"] == "LOAD_FAIL" and rung(doc, "lfm3_1p7b")["outcome"] == "OK"
    ls = doc["largest_safe"]["gguf"]
    assert ls["largest_safe"]["key"] == "q35_0p8b" and ls["ok_above_failure"] == ["lfm3_1p7b"]
    # a full climb that stops drops older records above the failing rung
    code, doc = run("--runtimes", "gguf", "--keys", "q35_0p8b,nux2_2b,lfm3_1p7b")
    assert [(r["key"], r["device"]) for r in doc["rungs"]] == [("q35_0p8b", "gpu"), ("nux2_2b", "gpu"), ("nux2_2b", "cpu")]


def test_dry_run_starts_nothing(world, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("the dry run must not start or check anything")
    monkeypatch.setattr(local_serve, "serving", boom)
    monkeypatch.setattr(local_monitor, "preflight", boom)
    monkeypatch.setattr(local_monitor, "snapshot", boom)
    monkeypatch.setattr(local_llm, "chat", boom)
    code, doc = run("--dry-run")
    out = capsys.readouterr().out
    assert code == 0 and doc == {} and not ladder.OUT_DIR.exists()
    assert "q35_9b" in out and "q25_0p5b" in out and "1843 tokens" in out


def test_abort_on_the_last_rung_that_ran_still_exits_3(world, capsys):
    world.aborted[("q25_0p5b", "gpu")] = "swap grew by 2.1 GB"
    code, doc = run("--runtimes", "mlx", "--keys", "q25_0p5b")
    assert code == 3 and rung(doc, "q25_0p5b")["outcome"] == "BUDGET"
    assert doc["runs"][-1]["abort_marker"] and doc["runs"][-1]["stopped"] is None
    assert "monitor abort" in capsys.readouterr().err


def test_report_names_untested_runtimes(world, capsys):
    code, doc = run("--keys", "lfm3_1p7b")                           # gguf-only model: the mlx ladder has no rung
    out = capsys.readouterr().out
    assert code == 0 and "gguf: largest safe 1.02 GB (lfm3_1p7b q4_k_m)" in out and "mlx: no rung tested yet" in out
    assert doc["largest_safe"]["mlx"]["rungs_tested"] == 0
