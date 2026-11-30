"""Stage A bench script (scripts/local/bench.py): logic tested with mocks; no model, server or benchmark is started."""
import importlib.util
import json
import subprocess
import sys
import time
from contextlib import contextmanager

import pandas as pd
import pytest

from toyrec.config import EVAL, ROOT

BENCH = ROOT / "scripts" / "local" / "bench.py"
FORM = '{"child_age_years": 5.0, "budget_max_lkr": null, "interests": ["cars"], "product_type": null, "avoid": []}'


def _load():
    spec = importlib.util.spec_from_file_location("bench", BENCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = _load()


def usage(**kw):
    u = {"tokens_in": 900, "tokens_out": 40, "latency_s": 0.5, "finish_reason": "stop", "runtime": "llama_cpp",
         "model_key": "q35_0p8b", "reasoning_chars": 0, "prompt_ms": 20.0, "predicted_per_second": 100.0}
    return {**u, **kw}


class FakeMonitor:
    """Stands in for local_monitor.Monitor: samples on a 1 s grid, 12 W before t=50 and 32 W after."""

    def __init__(self, run_id="fake", pid=None, out_dir=None, interval=1.0):
        self.run_id, self.pid, self.aborted, self.t0 = run_id, pid, None, time.time()
        self.samples = [{"t": float(t), "sys_w": 12.0 if t < 50 else 32.0, "wired_gb": 6.0, "swap_gb": 0.5,
                         "rss_gb": 1.1, "gpu_mem_gb": 1.0} for t in range(0, 101)]
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def summary(self, n_requests=None, idle_w=None):
        return {"run_id": self.run_id, "peak_wired_gb": 7.5, "peak_rss_gb": 1.2, "swap_delta_gb": 0.0,
                "max_cpu_temp_c": 61.0, "max_gpu_temp_c": 56.0, "aborted": self.aborted}


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Everything that would touch the machine is stubbed (servers come with a FakeMonitor; tests that start a monitor
    themselves - llama-bench, the in-process parity pass - also patch local_monitor.Monitor); returns the calls."""
    calls = {"serving": [], "chat": [], "warm": 0}

    @contextmanager
    def fake_serving(role, key, fmt="gguf", quant="q4_k_m", adapter=None, cpu=False, run_id=None, out_dir=None,
                     check=True):
        calls["serving"].append({"role": role, "key": key, "fmt": fmt, "quant": quant, "adapter": adapter, "cpu": cpu,
                                 "out_dir": out_dir, "check": check})
        info = {"role": role, "model_key": key, "format": fmt, "quant": quant, "adapter": adapter, "run_id": run_id,
                "runtime": "llama_cpp" if fmt == "gguf" else "mlx", "load_s": 1.5, "size_gb": 0.5, "estimate_gb": 1.6,
                "runtime_version": "test", "monitor": FakeMonitor(run_id)}
        try:
            yield info
        finally:
            info["resources"] = {"run_id": run_id}

    def fake_chat(messages, *, role, max_tokens, schema=None, expect=None, extra_kwargs=None):
        calls["chat"].append({"messages": messages, "role": role, "max_tokens": max_tokens, "schema": schema,
                              "expect": expect, "extra": extra_kwargs})
        return FORM, usage()

    def fake_warm(role):
        calls["warm"] += 1

    monkeypatch.setattr(bench.local_serve, "serving", fake_serving)
    monkeypatch.setattr(bench.local_serve, "model_files", lambda key, fmt, quant: (tmp_path / "m.gguf", 0.5, {}))
    monkeypatch.setattr(bench.local_serve, "need_gb", lambda *a, **k: (1.6, 5.0))
    monkeypatch.setattr(bench.local_llm, "chat", fake_chat)
    monkeypatch.setattr(bench.local_llm, "warm", fake_warm)
    monkeypatch.setattr(bench.local_llm, "abort_reason", lambda: None)
    monkeypatch.setattr(bench.local_llm, "servers_dir", lambda: tmp_path / "logs")
    monkeypatch.setattr(bench.local_monitor, "sh", lambda *a, **k: "")
    monkeypatch.setattr(bench.local_monitor, "preflight", lambda **k: (True, []))
    monkeypatch.setattr(bench, "wait", lambda s: None)
    monkeypatch.setattr(bench, "temps", lambda: None)
    return calls


# ----------------------------------------------------------------------------------------------- import, CLI, dry run
def test_imports_and_dry_runs_without_heavy_modules():
    """CI installs no mlx/torch/psutil/huggingface_hub: the script must import (and dry-run parity) without them."""
    code = f"""
import importlib.abc, importlib.util, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in {{"mlx", "mlx_lm", "torch", "psutil", "huggingface_hub", "httpx2", "transformers"}}:
            raise ImportError("blocked " + name)
sys.meta_path.insert(0, Block())
spec = importlib.util.spec_from_file_location("bench", {str(BENCH)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod.main(["parity", "--dry-run", "--rows", "3"]) == 0
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert "revision unknown" in r.stdout


def test_help_lists_subcommands():
    r = subprocess.run([sys.executable, str(BENCH), "--help"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0
    for c in ("llama-bench", "http", "parity", "determinism"):
        assert c in r.stdout


def test_dry_runs_start_nothing_and_write_nothing(monkeypatch, tmp_path, capsys):
    def boom(*a, **k):
        raise AssertionError("started something in a dry run")
    monkeypatch.setattr(bench.local_serve, "serving", boom)
    monkeypatch.setattr(bench.subprocess, "Popen", boom)
    monkeypatch.setattr(bench.local_monitor, "Monitor", boom)
    monkeypatch.setattr(bench.local_monitor, "preflight", boom)
    out = tmp_path / "out"
    for argv in (["llama-bench", "--keys", "q35_0p8b"], ["http", "--serve", "reader:q35_0p8b:gguf:q4_k_m"],
                 ["parity", "--rows", "3"], ["determinism", "--serve", "reader:q35_0p8b:gguf", "--rows", "3"]):
        assert bench.main([*argv, "--dry-run", "--out", str(out)]) == 0
    assert not out.exists()
    text = capsys.readouterr().out
    assert "-p 512 -n 128 -fa on -ngl 99 -r 3 -o json" in text or "skipped" in text
    assert "rows 100-139" in text


def test_spec_parsing_matches_serve_py():
    assert bench.parse_spec("reader:q35_2b:gguf:q4_k_m") == {"role": "reader", "key": "q35_2b", "fmt": "gguf",
                                                            "quant": "q4_k_m", "adapter": None}
    s = bench.parse_spec("reader:q25_0p5b:mlx::extractor_lora_distil_v3")
    assert s["quant"] == "4bit" and s["adapter"] == "extractor_lora_distil_v3"
    for bad in ("judge", "nope:q35_2b", "reader:q35_2b:onnx", "reader:not_a_model"):
        with pytest.raises(SystemExit):
            bench.parse_spec(bad)


def test_cpu_flag_rejected_for_mlx(env, tmp_path):
    with pytest.raises(SystemExit):
        bench.main(["http", "--serve", "reader:q35_0p8b:mlx", "--cpu", "--out", str(tmp_path)])


def test_outputs_and_data_never_touch_eval():
    with pytest.raises(SystemExit):
        bench.out_dir(str(EVAL / "qrels"))
    with pytest.raises(SystemExit):
        bench.request_texts(EVAL / "queries" / "parent_requests.jsonl", 0, 1)
    assert bench.out_dir(None) == (ROOT / "results" / "round_6" / "stage_a").resolve()


def test_bench_texts_are_training_rows_100_to_139():
    texts = bench.bench_texts()
    assert [r for r, _ in texts] == list(range(100, 140))
    lines = (ROOT / "data" / "training" / "extractor_distil_v3" / "train.jsonl").read_text().splitlines()
    assert texts[0][1] == json.loads(lines[100])["messages"][1]["content"]
    fewshot = set(bench.cfg()["reader_prompts"]["guide_v3_fs4"]["fewshot_rows"])
    assert not fewshot & {r for r, _ in texts}               # benchmark texts are not the few-shot examples


# ----------------------------------------------------------------------------------------------- helpers
def test_compare_counts_identical_stripped_and_same_form():
    texts = [(0, "a"), (1, "b"), (2, "c"), (3, "d")]
    a = {0: FORM, 1: FORM, 2: FORM + "\n", 3: FORM}
    b = {0: FORM, 1: FORM.replace("5.0", "6.0"), 2: FORM}   # row 3 missing on b (an error): not compared
    r = bench.compare(texts, a, b, ("left", "right"))
    assert (r["n_rows"], r["n_compared"], r["n_identical"]) == (4, 3, 1)
    assert r["share_identical"] == round(1 / 3, 4)
    assert r["share_identical_stripped"] == round(2 / 3, 4)
    assert r["share_same_form"] == round(2 / 3, 4)
    assert [(d["row"], d["same_form"]) for d in r["differences"]] == [(1, False), (2, True)]
    assert r["differences"][0]["left"] == FORM and r["differences"][0]["text"] == "b"


def test_window_summary_energy_above_idle():
    mon = FakeMonitor()
    s = bench.window_summary(mon, 60, 70, n_requests=5, idle_w=12.0)
    assert s["energy_j"] == 200.0                            # 10 one-second intervals x (32 - 12) W
    assert s["energy_j_per_request"] == 40.0
    assert s["mean_sys_w"] == 32.0


def test_parse_bench_json_variants():
    objs = [{"n_prompt": 512, "n_gen": 0, "avg_ts": 900.0}, {"n_prompt": 0, "n_gen": 128, "avg_ts": 80.0}]
    assert bench.parse_bench_json(json.dumps(objs)) == objs
    assert bench.parse_bench_json("\n".join(json.dumps(o) for o in objs)) == objs               # -o jsonl
    assert bench.parse_bench_json("build: x\n" + json.dumps(objs, indent=2) + "\n") == objs    # noise around it
    assert bench.parse_bench_json("") == []


def test_upsert_csv_replaces_rows_of_the_same_label(tmp_path):
    p = tmp_path / "x.csv"
    bench.upsert_csv(p, [{"label": "a", "v": 1}, {"label": "b", "v": 2}])
    bench.upsert_csv(p, [{"label": "a", "v": 3, "w": 9}])
    df = pd.read_csv(p)
    assert sorted(zip(df["label"], df["v"], strict=True)) == [("a", 3), ("b", 2)]


def test_cooldown_waits_until_cool(monkeypatch):
    waits = []
    monkeypatch.setattr(bench, "wait", waits.append)
    readings = iter([(80.0, 60.0), (60.0, 75.0), (65.0, 60.0)])
    monkeypatch.setattr(bench, "temps", lambda: next(readings))
    r = bench.cooldown(5)
    assert waits == [5, 10.0, 10.0]
    assert r["start_cool"] is True and (r["start_cpu_temp_c"], r["start_gpu_temp_c"]) == (65.0, 60.0)
    assert r["cooldown_s"] == 25


def test_cooldown_gives_up_after_max_wait_and_flags_it(monkeypatch):
    waits = []
    monkeypatch.setattr(bench, "wait", waits.append)
    monkeypatch.setattr(bench, "temps", lambda: (90.0, 85.0))
    r = bench.cooldown(0)
    assert sum(waits) == bench.cfg()["safety"]["cooldown"]["max_wait_s"]
    assert r["start_cool"] is False


def test_cooldown_without_macmon_only_pauses(monkeypatch):
    waits = []
    monkeypatch.setattr(bench, "wait", waits.append)
    monkeypatch.setattr(bench.shutil, "which", lambda name: None)
    assert bench.cooldown(3)["start_cool"] is None and waits == [3]


def test_temps_reads_one_macmon_sample(monkeypatch):
    seen = []
    monkeypatch.setattr(bench.shutil, "which", lambda name: "/usr/local/bin/macmon")
    monkeypatch.setattr(bench.local_monitor, "sh", lambda *a, **k: seen.append(a) or
                        '{"temp": {"cpu_temp_avg": 64.5, "gpu_temp_avg": 61.0}, "sys_power": 20.0}\n')
    assert bench.temps() == (64.5, 61.0)
    assert seen == [("macmon", "pipe", "-s", "1", "-i", "500")]


def test_pause_left_counts_from_the_previous_model(monkeypatch):
    between = bench.cfg()["safety"]["cooldown"]["between_models_s"]
    assert bench.pause_left(None) == 0.0
    assert bench.pause_left(time.time()) == pytest.approx(between, abs=1)
    assert bench.pause_left(time.time() - between - 5) == 0.0


# ----------------------------------------------------------------------------------------------- subcommands
def test_http_writes_request_rows_and_one_summary(env, monkeypatch, tmp_path):
    ticks = iter([10.0, 40.0, 50.0, 90.0])                   # idle window 10-40 s, request window 50-90 s
    monkeypatch.setattr(bench, "clock", lambda mon: next(ticks))
    code = bench.main(["http", "--serve", "reader:q35_0p8b:gguf:q4_k_m", "--out", str(tmp_path)])
    assert code == 0
    assert env["serving"][0]["check"] is True and env["serving"][0]["out_dir"] == tmp_path.resolve()
    assert env["warm"] == 1
    req = pd.read_csv(tmp_path / "bench_requests.csv")
    assert len(req) == 40 and list(req["row"]) == list(range(100, 140))
    c = env["chat"][0]
    assert c["role"] == "reader" and c["schema"] is None and c["max_tokens"] == 160
    assert c["messages"][-1]["content"] == bench.bench_texts()[0][1] and c["messages"][0]["role"] == "system"
    assert c["expect"] == {"model_key": "q35_0p8b", "runtime": "llama_cpp", "quant": "q4_k_m", "adapter": None}
    s = pd.read_csv(tmp_path / "bench.csv").iloc[0]
    assert s["label"] == "reader:q35_0p8b:gguf:q4_k_m:-:gpu:guide_v3_fs4:free"
    assert (s["n_ok"], s["n_json_ok"], s["p50_latency_s"], s["p95_latency_s"]) == (40, 40, 0.5, 0.5)
    assert s["mean_decode_tokens_per_s"] == 100.0 and s["mean_e2e_tokens_per_s"] == 80.0
    assert s["idle_w"] == 12.0 and s["peak_wired_gb"] == 7.5 and s["peak_rss_gb"] == 1.2
    assert s["request_energy_j"] == 800.0 and s["energy_j_per_request"] == 20.0   # 40 s x 20 W above idle / 40
    # a re-run of the same condition replaces its rows
    monkeypatch.setattr(bench, "clock", lambda mon: 0.0)
    assert bench.main(["http", "--serve", "reader:q35_0p8b:gguf:q4_k_m", "--out", str(tmp_path)]) == 0
    assert len(pd.read_csv(tmp_path / "bench_requests.csv")) == 40 and len(pd.read_csv(tmp_path / "bench.csv")) == 1


def test_http_constrained_only_on_gguf_and_records_failures(env, monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "clock", lambda mon: 0.0)

    def failing(*a, **k):
        raise bench.LocalFailure("pre-flight failed: power (AC=False)")
    real = bench.local_serve.serving
    monkeypatch.setattr(bench.local_serve, "serving",
                        lambda role, key, fmt="gguf", *a, **k: failing() if fmt == "mlx" else real(role, key, fmt, *a, **k))
    code = bench.main(["http", "--serve", "reader:q35_0p8b:gguf", "--serve", "reader:q35_0p8b:mlx", "--constrained",
                       "--out", str(tmp_path)])
    assert code == 1
    assert env["chat"][0]["schema"] is not None                        # GGUF: JSON grammar
    s = pd.read_csv(tmp_path / "bench.csv").set_index("label")
    assert s.loc["reader:q35_0p8b:mlx:4bit:-:gpu:guide_v3_fs4:free", "error"].startswith("pre-flight failed")
    assert s.loc["reader:q35_0p8b:gguf:q4_k_m:-:gpu:guide_v3_fs4:json", "n_ok"] == 40


def test_http_stops_on_abort_marker(env, monkeypatch, tmp_path):
    monkeypatch.setattr(bench.local_llm, "abort_reason", lambda: "swap grew")
    assert bench.main(["http", "--serve", "reader:q35_0p8b:gguf", "--out", str(tmp_path)]) == 3
    assert env["serving"] == []


def fake_adapter(monkeypatch, tmp_path):
    """models/ is gitignored (absent in CI): point bench at a folder holding a stand-in baseline adapter."""
    models = tmp_path / "models"
    (models / "extractor_lora_distil_v3").mkdir(parents=True, exist_ok=True)
    (models / "extractor_lora_distil_v3" / "adapters.safetensors").write_bytes(b"stand-in")
    monkeypatch.setattr(bench, "MODELS", models)


def test_determinism_two_passes(env, monkeypatch, tmp_path):
    fake_adapter(monkeypatch, tmp_path)
    n = {"calls": 0}

    def chat(messages, **k):
        n["calls"] += 1
        text = messages[-1]["content"]
        second = n["calls"] > 5
        return (FORM.replace("cars", "trains") if second and text == first_texts[2] else FORM), usage()
    first_texts = [t for _, t in bench.request_texts(bench.dev_path(), 0, 5)]
    monkeypatch.setattr(bench.local_llm, "chat", chat)
    code = bench.main(["determinism", "--serve", "reader:q25_0p5b:mlx:4bit:extractor_lora_distil_v3", "--rows", "5",
                       "--out", str(tmp_path)])
    assert code == 0
    data = json.loads((tmp_path / "determinism.json").read_text())
    rec = data["reader:q25_0p5b:mlx:4bit:extractor_lora_distil_v3:gpu:finetuned:free"]
    assert (rec["n_compared"], rec["n_identical"], rec["share_identical"]) == (5, 4, 0.8)
    assert [d["row"] for d in rec["differences"]] == [2]
    assert rec["server"]["model_key"] == "q25_0p5b" and rec["error"] == ""


def test_parity_compares_inprocess_and_server(env, monkeypatch, tmp_path):
    fake_adapter(monkeypatch, tmp_path)
    monkeypatch.setattr(bench.local_monitor, "Monitor", FakeMonitor)
    texts = bench.request_texts(bench.dev_path(), 0, 4)
    monkeypatch.setattr(bench.local_llm, "chat", lambda messages, **k: (FORM, usage(tokens_in=30)))
    monkeypatch.setattr(bench.slm, "_model", lambda: None)
    outs = {t: FORM for _, t in texts}
    outs[texts[1][1]] = FORM.replace("cars", "trucks")
    monkeypatch.setattr(bench.slm, "generate_raw", lambda text: (outs[text], 30, 40))
    base = bench.load("extractor")["mlx_model"]               # pins stubbed: the test must not need the pin file
    monkeypatch.setattr(bench.local_llm, "pins", lambda: {"q25_0p5b": {"mlx": {"repo": base, "revision": "abc123"}}})
    monkeypatch.setattr(bench, "hf_cache_revision", lambda repo: "abc123")
    code = bench.main(["parity", "--rows", "4", "--out", str(tmp_path)])
    assert code == 0
    rec = json.loads((tmp_path / "parity.json").read_text())
    s = env["serving"][0]
    assert (s["key"], s["fmt"], s["quant"], s["adapter"]) == ("q25_0p5b", "mlx", "4bit", "extractor_lora_distil_v3")
    assert rec["same_base"] and rec["same_adapter"] and rec["same_revision"] is True
    assert (rec["n_compared"], rec["n_identical"], rec["share_identical"]) == (4, 3, 0.75)
    assert rec["differences"][0]["row"] == 1 and rec["differences"][0]["same_form"] is False
    assert rec["tokens_in_match"] == 1.0 and rec["errors"] == []


def test_parity_records_inprocess_failure(env, monkeypatch, tmp_path):
    fake_adapter(monkeypatch, tmp_path)
    monkeypatch.setattr(bench.local_monitor, "Monitor", FakeMonitor)
    monkeypatch.setattr(bench.slm, "_model", lambda: (_ for _ in ()).throw(FileNotFoundError("adapter missing")))
    monkeypatch.setattr(bench, "hf_cache_revision", lambda repo: None)
    assert bench.main(["parity", "--rows", "3", "--out", str(tmp_path)]) == 1
    rec = json.loads((tmp_path / "parity.json").read_text())
    assert rec["errors"][0]["side"] == "inprocess" and "adapter missing" in rec["errors"][0]["error"]
    assert rec["n_compared"] == 0


class FakeProc:
    def __init__(self, cmd, stdout=None, stderr=None, text=None, cwd=None, env=None, out="", code=0):
        self.cmd, self.env, self.pid, self.returncode, self._out = cmd, env, 4242, code, out

    def communicate(self, timeout=None):
        return self._out, None

    def poll(self):
        return self.returncode


def test_llama_bench_saves_raw_lines(env, monkeypatch, tmp_path):
    objs = [{"model_filename": "m.gguf", "n_prompt": 512, "n_gen": 0, "avg_ts": 900.0, "stddev_ts": 5.0},
            {"model_filename": "m.gguf", "n_prompt": 0, "n_gen": 128, "avg_ts": 80.0, "stddev_ts": 1.0}]
    procs = []
    monkeypatch.setattr(bench.local_monitor, "Monitor", FakeMonitor)
    monkeypatch.setattr(bench.shutil, "which", lambda name: f"/opt/bin/{name}")
    monkeypatch.setattr(bench.subprocess, "Popen",
                        lambda cmd, **k: procs.append(FakeProc(cmd, out=json.dumps(objs), **k)) or procs[-1])
    pin = {"repo": "org/m-GGUF", "revision": "abc", "files": {"q4_k_m": [{"name": "m.gguf", "sha256": "f00"}]}}
    monkeypatch.setattr(bench.local_serve, "model_files", lambda key, fmt, quant: (tmp_path / "m.gguf", 0.5, pin))
    for _ in range(2):                                       # a re-run replaces the model's lines
        assert bench.main(["llama-bench", "--keys", "q35_0p8b", "--out", str(tmp_path)]) == 0
    assert procs[0].cmd == ["/opt/bin/llama-bench", "-m", str(tmp_path / "m.gguf"), "-p", "512", "-n", "128", "-fa", "on",
                            "-ngl", "99", "-r", "3", "-o", "json"]
    assert procs[0].env["HF_HUB_OFFLINE"] == "1"
    lines = [json.loads(x) for x in (tmp_path / "llama_bench.jsonl").read_text().splitlines()]
    assert len(lines) == 2
    assert [x["avg_ts"] for x in lines] == [900.0, 80.0]
    assert all(x["label"] == "q35_0p8b:q4_k_m" and x["sha256"] == "f00" and x["error"] == "" for x in lines)
    assert lines[0]["resources"]["peak_wired_gb"] == 7.5


def test_llama_bench_records_failures_and_skips(env, monkeypatch, tmp_path):
    monkeypatch.setattr(bench.local_monitor, "Monitor", FakeMonitor)
    monkeypatch.setattr(bench.shutil, "which", lambda name: f"/opt/bin/{name}")
    monkeypatch.setattr(bench.subprocess, "Popen", lambda cmd, **k: FakeProc(cmd, out="", code=1, **k))
    pin = {"repo": "org/m-GGUF", "revision": "abc", "files": {"q4_k_m": [{"name": "m.gguf", "sha256": "f00"}]}}

    def files(key, fmt, quant):
        if key == "q35_2b":
            raise bench.LocalFailure("q35_2b: files not downloaded: ['x.gguf']")
        return tmp_path / "m.gguf", 0.5, pin
    monkeypatch.setattr(bench.local_serve, "model_files", files)
    assert bench.main(["llama-bench", "--keys", "q35_0p8b,q35_2b", "--out", str(tmp_path)]) == 1
    lines = [json.loads(x) for x in (tmp_path / "llama_bench.jsonl").read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["error"].startswith("exit code 1")


def test_llama_bench_preflight_failure_starts_nothing(env, monkeypatch, tmp_path):
    monkeypatch.setattr(bench.shutil, "which", lambda name: f"/opt/bin/{name}")
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: pytest.fail("started despite a failed pre-flight"))
    monkeypatch.setattr(bench.local_monitor, "preflight",
                        lambda **k: (False, [{"check": "power", "ok": False, "detail": "AC=False"}]))
    pin = {"repo": "r", "revision": "v", "files": {"q4_k_m": [{"name": "m.gguf", "sha256": None}]}}
    monkeypatch.setattr(bench.local_serve, "model_files", lambda key, fmt, quant: (tmp_path / "m.gguf", 0.5, pin))
    assert bench.main(["llama-bench", "--keys", "q35_0p8b", "--out", str(tmp_path)]) == 1
    line = json.loads((tmp_path / "llama_bench.jsonl").read_text())
    assert line["error"] == "pre-flight failed: power (AC=False)"
