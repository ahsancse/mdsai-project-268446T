"""Round 6 server launch: the command lines local_serve builds (loopback only, one slot, context cap, no mlock, API key
for llama.cpp, local MLX folder) and the serving() lifecycle with the pre-flight, model files, monitor and process all
faked - nothing is started and nothing is downloaded."""
import hashlib
import json
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from toyrec import local_llm, local_serve
from toyrec.config import MODELS
from toyrec.local_llm import LocalFailure

CFG = local_serve.cfg()
ROLES = CFG["roles"]
KEY = "q35_2b"
LORA = f"extractor_lora_r6_{KEY}"


def arg(cmd: list[str], flag: str) -> str:
    """The value after a flag that must appear exactly once."""
    assert cmd.count(flag) == 1, f"{flag} appears {cmd.count(flag)} times in {cmd}"
    return cmd[cmd.index(flag) + 1]


@pytest.fixture
def files(monkeypatch, tmp_path):
    """model_files() without downloaded files: a GGUF file or an MLX folder under tmp_path; records the calls."""
    calls = []

    def fake(key, fmt, quant):
        calls.append((key, fmt, quant))
        folder = tmp_path / "hf" / f"{key}-{fmt}"
        return (folder if fmt == "mlx" else folder / f"{key}-Q4_K_M.gguf"), 1.2, {"repo": f"org/{key}", "revision": "r" * 40}

    monkeypatch.setattr(local_serve, "model_files", fake)
    return calls


# ------------------------------------------------------------------------------------------------ llama.cpp command
@pytest.mark.parametrize("role", list(ROLES))
def test_llama_cpp_command_is_loopback_one_slot_with_the_role_context(files, role):
    cmd = local_serve._command(role, KEY, "gguf", "q4_k_m", None, False, "k" * 32)
    assert cmd[0] == CFG["runtimes"]["llama_cpp"]["bin"] and arg(cmd, "-m").endswith(f"{KEY}-Q4_K_M.gguf")
    assert arg(cmd, "--host") == "127.0.0.1" and arg(cmd, "-np") == "1"
    assert arg(cmd, "-c") == str(ROLES[role]["ctx"]) and arg(cmd, "--port") == str(ROLES[role]["port"])
    assert arg(cmd, "--api-key") == "k" * 32 and arg(cmd, "--seed") == "42"
    assert arg(cmd, "-ngl") != "0"                                     # GPU offload
    assert "--mlock" not in cmd and "0.0.0.0" not in cmd
    assert files == [(KEY, "gguf", "q4_k_m")]


def test_every_role_context_has_a_kv_allowance_and_its_own_port():
    # an unlisted context cap would silently get the 1 GB default in the memory estimate
    kv = {int(k) for k in local_serve.cfg()["safety"]["kv_allowance_gb"]}
    assert all(c["ctx"] in kv for c in ROLES.values())
    assert len({c["port"] for c in ROLES.values()}) == len(ROLES)


def test_llama_cpp_cpu_command(files):
    cmd = local_serve._command("reader", KEY, "gguf", "q8_0", None, True, "key")
    assert arg(cmd, "-ngl") == "0"                                     # no layer on the GPU
    assert arg(cmd, "--host") == "127.0.0.1" and arg(cmd, "-np") == "1" and arg(cmd, "-c") == "2048"
    assert arg(cmd, "--api-key") == "key" and "--mlock" not in cmd
    assert files == [(KEY, "gguf", "q8_0")]


def test_chat_template_kwargs_are_passed_only_when_set(files):
    thinking_off = CFG["candidates"][KEY]["chat_template_kwargs"]
    assert thinking_off == {"enable_thinking": False}
    gguf = local_serve._command("reader", KEY, "gguf", "q4_k_m", None, False, "k")
    assert json.loads(arg(gguf, "--chat-template-kwargs")) == thinking_off
    mlx = local_serve._command("reader", KEY, "mlx", None, None, False, "k")
    assert json.loads(arg(mlx, "--chat-template-args")) == thinking_off
    assert "--chat-template-kwargs" not in local_serve._command("reader", "nux2_2b", "gguf", "q4_k_m", None, False, "k")


# ------------------------------------------------------------------------------------------------ MLX command
def test_mlx_command_serves_the_local_folder_on_loopback(files):
    cmd = local_serve._command("reader", KEY, "mlx", None, None, False, "unused-key")
    assert cmd[:3] == [sys.executable, "-m", CFG["runtimes"]["mlx"]["module"]]
    model = arg(cmd, "--model")
    assert Path(model).is_absolute() and model.endswith(f"{KEY}-mlx")  # the downloaded folder, never a repo id
    assert arg(cmd, "--host") == "127.0.0.1" and arg(cmd, "--allowed-origins") == "http://127.0.0.1"
    assert arg(cmd, "--decode-concurrency") == "1" and arg(cmd, "--prompt-concurrency") == "1"
    assert arg(cmd, "--port") == str(ROLES["reader"]["port"]) and arg(cmd, "--temp") == "0"
    assert not {"--adapter-path", "--api-key", "--mlock", "unused-key"} & set(cmd)
    assert files == [(KEY, "mlx", None)]


def test_mlx_command_adds_the_adapter_only_when_given(files):
    cmd = local_serve._command("reader", KEY, "mlx", None, LORA, False, "k")
    assert arg(cmd, "--adapter-path") == str(MODELS / LORA)
    assert "--adapter-path" not in local_serve._command("writer", KEY, "mlx", None, None, False, "k")


# ------------------------------------------------------------------------------------------------ pinned files
PIN = {"repo": "org/m-GGUF", "revision": "r" * 40, "local_dir": "models/hf/m-gguf",
       "files": {"q4_k_m": [{"name": "m-Q4_K_M.gguf", "size": 2 * 1024 ** 3, "sha256": "a" * 64}]}}


def test_model_files_needs_a_pin_and_every_file(monkeypatch, tmp_path):
    monkeypatch.setattr(local_serve, "pins", lambda: {"m": {"gguf": PIN}})
    monkeypatch.setattr(local_serve, "ROOT", tmp_path)
    with pytest.raises(LocalFailure, match="files not downloaded"):
        local_serve.model_files("m", "gguf", "q4_k_m")
    with pytest.raises(LocalFailure, match="no pinned mlx files"):
        local_serve.model_files("m", "mlx", None)
    with pytest.raises(LocalFailure, match="no gguf files for quant q8_0"):
        local_serve.model_files("m", "gguf", "q8_0")
    (tmp_path / PIN["local_dir"]).mkdir(parents=True)
    (tmp_path / PIN["local_dir"] / "m-Q4_K_M.gguf").write_bytes(b"")
    path, size, pin = local_serve.model_files("m", "gguf", "q4_k_m")
    assert path == tmp_path / PIN["local_dir"] / "m-Q4_K_M.gguf" and size == pytest.approx(2.0) and pin is PIN


def test_need_gb_adds_the_kv_allowance_and_overhead(monkeypatch):
    monkeypatch.setattr(local_serve, "pins", lambda: {KEY: {"gguf": PIN}, "q35_9b": {"gguf": PIN}})
    sf = CFG["safety"]
    est, budget = local_serve.need_gb(KEY, "gguf", "q4_k_m", "reader")
    assert est == pytest.approx(2.0 + sf["kv_allowance_gb"][2048] + sf["overhead_gb"])
    assert budget == sf["budgets_gb"]["small_server"]
    est, budget = local_serve.need_gb("q35_9b", "gguf", "q4_k_m", "judge")       # the ceiling model, 8k context
    assert est == pytest.approx(2.0 + sf["kv_allowance_gb"][8192] + sf["overhead_gb"])
    assert budget == sf["budgets_gb"]["ceiling_server"]


# ------------------------------------------------------------------------------------------------ serving() lifecycle
class FakeProc:
    def __init__(self, cmd, kw, exit_code=None, log=""):
        self.cmd, self.kw, self.returncode, self.terminated = cmd, kw, exit_code, False
        self.pid = 999999
        if log:
            kw["stdout"].write(log)
            kw["stdout"].flush()

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated, self.returncode = True, -15

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9


class FakeMonitor:
    def __init__(self, run_id, pid=None, out_dir=None):
        self.run_id, self.pid, self.aborted, self.started, self.stopped = run_id, pid, None, False, False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def summary(self, n_requests=None, idle_w=None):
        return {"run_id": self.run_id, "peak_wired_gb": 2.0, "aborted": self.aborted}


@pytest.fixture
def life(monkeypatch, tmp_path):
    """serving() with every side effect faked; ROOT is tmp_path, so records and logs stay there."""
    state = SimpleNamespace(procs=[], preflight=[], exit_code=None, log="", root=tmp_path,
                            sdir=tmp_path / CFG["servers_dir"], models=tmp_path / "models")
    gguf = tmp_path / "models/hf/q35_2b-gguf/Qwen3.5-2B-Q4_K_M.gguf"
    pin = {"repo": "org/Qwen3.5-2B-GGUF", "revision": "r" * 40,
           "files": {"q4_k_m": [{"name": gguf.name, "size": 1, "sha256": "s" * 64}]}}

    def fake_files(key, fmt, quant):
        return (gguf.parent.parent / f"{key}-mlx" if fmt == "mlx" else gguf), 1.2, pin

    def fake_preflight(**kw):
        state.preflight.append(kw)
        return True, [{"check": "power", "ok": True, "detail": "AC"}]

    def fake_popen(cmd, **kw):
        p = FakeProc(cmd, kw, state.exit_code, state.log)
        state.procs.append(p)
        return p

    monkeypatch.setattr(local_serve, "ROOT", tmp_path)
    monkeypatch.setattr(local_serve, "MODELS", state.models)
    monkeypatch.setattr(local_serve, "need_gb", lambda key, fmt, quant, role, adapter=None: (3.1, 5.0))
    monkeypatch.setattr(local_serve, "preflight", fake_preflight)
    monkeypatch.setattr(local_serve, "model_files", fake_files)
    monkeypatch.setattr(local_serve, "_runtime_version", lambda fmt: "version: test")
    monkeypatch.setattr(local_serve, "Monitor", FakeMonitor)
    monkeypatch.setattr(local_serve, "subprocess", SimpleNamespace(Popen=fake_popen, STDOUT=subprocess.STDOUT,
                                                                    TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(local_llm, "health", lambda role, transport=None: {"runtime": "test"})
    return state


def test_serving_writes_a_private_record_and_always_cleans_up(life):
    out = life.root / "results" / "round_6" / "servers"
    rec_path = life.sdir / "reader.json"
    with local_serve.serving("reader", KEY, out_dir=out, run_id="t1") as info:
        rec = json.loads(rec_path.read_text())
        assert stat.S_IMODE(rec_path.stat().st_mode) == 0o600           # holds the API key
        assert local_llm.expected_identity({"local_model": KEY, "format": "gguf", "quant": "q4_k_m"}).items() <= rec.items()
        assert rec["api_key"] and rec["file"] == "models/hf/q35_2b-gguf/Qwen3.5-2B-Q4_K_M.gguf"
        assert rec["sha256"] == "s" * 64 and rec["ctx"] == ROLES["reader"]["ctx"] and rec["port"] == ROLES["reader"]["port"]
        proc = life.procs[0]
        assert arg(proc.cmd, "--api-key") == rec["api_key"] and arg(proc.cmd, "--host") == "127.0.0.1"
        assert proc.kw["env"]["HF_HUB_OFFLINE"] == "1"                   # never fetch anything at serve time
        assert info["monitor"].started and info["monitor"].pid == proc.pid and info["load_s"] >= 0
    assert life.preflight == [{"need_gb": 3.1, "budget_gb": 5.0, "port": ROLES["reader"]["port"]}]
    assert proc.terminated and info["monitor"].stopped and not rec_path.exists()
    lines = [json.loads(line) for line in (out / "resources.jsonl").open()]
    assert len(lines) == 1 and not {"api_key", "monitor"} & lines[0].keys()
    assert lines[0]["resources"]["run_id"] == "t1" and lines[0]["model_key"] == KEY


def test_serving_an_mlx_lora_reader_records_what_the_reader_expects(life):
    (life.models / LORA).mkdir(parents=True)
    (life.models / LORA / "adapters.safetensors").write_bytes(b"lora weights")
    with local_serve.serving("reader", KEY, fmt="mlx", quant=None, adapter=LORA, run_id="t2"):
        rec = json.loads((life.sdir / "reader.json").read_text())
        lora = {"local_model": KEY, "format": "mlx", "quant": "4bit", "adapter": LORA}
        assert local_llm.expected_identity(lora).items() <= rec.items()
        assert rec["api_key"] is None and rec["sha256"] is None
        assert rec["adapter_sha256"] == hashlib.sha256(b"lora weights").hexdigest()
        assert arg(life.procs[0].cmd, "--adapter-path") == str(life.models / LORA)


def test_serving_stops_the_server_when_the_caller_fails(life):
    with pytest.raises(RuntimeError, match="caller failed"):
        with local_serve.serving("writer", KEY, run_id="t3"):
            raise RuntimeError("caller failed")
    assert life.procs[0].terminated and not (life.sdir / "writer.json").exists()


def test_serving_reports_a_server_that_dies_while_loading(life):
    life.exit_code, life.log = 1, "llama_model_load: error loading model\n"
    with pytest.raises(LocalFailure, match="exited with code 1 while loading .*error loading model"):
        with local_serve.serving("reader", KEY, run_id="t4"):
            pytest.fail("the body must not run")
    assert not (life.sdir / "reader.json").exists()


def test_serving_refuses_to_start_when_the_preflight_fails(life, monkeypatch):
    checks = [{"check": "power", "ok": False, "detail": "AC=False, battery 64%"}, {"check": "disk", "ok": True, "detail": "x"}]
    monkeypatch.setattr(local_serve, "preflight", lambda **kw: (False, checks))
    with pytest.raises(LocalFailure, match=r"pre-flight failed: power \(AC=False, battery 64%\)$"):
        with local_serve.serving("reader", KEY):
            pytest.fail("the body must not run")
    assert life.procs == []


def test_serving_refuses_to_start_while_an_abort_marker_exists(life):
    life.sdir.mkdir(parents=True)
    (life.sdir / "ABORT").write_text("2026-01-01 10:00:00 reader_q35_2b: swap grew by 2.1 GB\n")
    with pytest.raises(LocalFailure, match="ABORT marker present .*swap grew by 2.1 GB"):
        with local_serve.serving("reader", KEY):
            pytest.fail("the body must not run")
    assert life.procs == []
