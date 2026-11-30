"""scripts/training/train_extractor.py without mlx or transformers: the generated mlx-lm config (unchanged by default,
round-6 bases with keys "auto"), overwrite protection, the serving-prompt template check on fake tokenizers, the
adapter layer check, stdout parsing and the probe / full-run flow with a mocked training subprocess."""
import ast
import hashlib
import importlib.util
import json
import re
import struct
from pathlib import Path

import pytest
import yaml

from toyrec.config import MODELS, ROOT
from toyrec.config import load as real_load

SCRIPT = Path(__file__).parents[1] / "scripts/training/train_extractor.py"
spec = importlib.util.spec_from_file_location("train_extractor", SCRIPT)
te = importlib.util.module_from_spec(spec)
spec.loader.exec_module(te)


def legacy_config(data: str, adapter: str) -> dict:
    """The dict the script generated before round 6 (copied from its last version)."""
    cfg = real_load("extractor")
    t = cfg["train"]
    return {
        "model": cfg["mlx_model"], "train": True, "data": data, "adapter_path": adapter,
        "fine_tune_type": "lora", "num_layers": -1, "batch_size": t["batch_size"], "iters": t["iters"],
        "learning_rate": t["learning_rate"], "max_seq_length": t["max_seq_length"], "mask_prompt": True,
        "steps_per_report": 50, "steps_per_eval": 100, "val_batches": -1, "save_every": 200, "seed": cfg["seed"],
        "lora_parameters": {"rank": t["lora_rank"], "scale": t["lora_alpha"] / t["lora_rank"], "dropout": t["dropout"],
                            "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]},
    }


PIN = {"repo": "org/base-mlx", "revision": "abc123", "local_dir": "models/hf/base-mlx",
       "files": {"all": [{"name": "config.json", "size": 2}]}}


@pytest.fixture
def round6(monkeypatch):
    """Fake configs/local_models.yaml and pins, so the tests do not depend on the machine's downloads."""
    local = {"round6": {"lora": {"keys": "auto", "batch_size": 4, "grad_accumulation_steps": 2, "grad_checkpoint": True}},
             "reader_conditions": {"lora": {"adapter": "extractor_lora_r6_{key}"}},
             "candidates": {"base": {"chat_template_kwargs": {"enable_thinking": False}}},
             "safety": {"budgets_gb": {"training": 10.0}}, "monitor_dir": "logs/local_monitor"}
    monkeypatch.setattr(te, "load", lambda name: local if name == "local_models" else real_load(name))
    monkeypatch.setattr(te, "pins", lambda: {"base": {"mlx": PIN}})
    return local


# ----------------------------------------------------------------------------------------------- config
@pytest.mark.parametrize("data,adapter", [("data/training/extractor_distil_v3", "models/extractor_lora_distil_v3"),
                                          (str(ROOT / "data" / "training" / "extractor"), str(MODELS / "extractor_lora"))])
def test_default_config_is_unchanged(data, adapter):
    got = te.build_config(None, data, adapter)
    assert got == legacy_config(data, adapter)
    assert yaml.safe_dump(got) == yaml.safe_dump(legacy_config(data, adapter))      # the file mlx-lm reads


def test_default_paths_are_unchanged():
    args = te.parse_args([])
    assert (args.data, args.adapter) == (str(ROOT / "data" / "training" / "extractor"), str(MODELS / "extractor_lora"))


def test_base_with_auto_keys_omits_keys(round6):
    got = te.build_config("base", "data/x", "models/a")
    legacy = legacy_config("data/x", "models/a")
    assert "keys" not in got["lora_parameters"]                       # mlx-lm then adapts every linear layer
    assert got["lora_parameters"] == {k: v for k, v in legacy["lora_parameters"].items() if k != "keys"}
    assert got["model"] == str(ROOT / "models/hf/base-mlx")
    assert (got["batch_size"], got["grad_accumulation_steps"], got["grad_checkpoint"]) == (4, 2, True)
    counts = ("iters", "steps_per_report", "steps_per_eval", "save_every")    # mlx-lm counts micro-batches
    same = {k: v for k, v in legacy.items() if k not in ("model", "batch_size", "lora_parameters", *counts)}
    assert {k: got[k] for k in same} == same                          # hyperparameters from configs/extractor.yaml
    assert {k: got[k] for k in counts} == {k: legacy[k] * 2 for k in counts}  # same optimizer steps (accumulation 2)


def test_base_explicit_keys_effective_batch_and_unknown_key(round6):
    round6["round6"]["lora"]["keys"] = ["self_attn.q_proj", "mlp.down_proj"]
    assert te.build_config("base", "d", "a")["lora_parameters"]["keys"] == ["self_attn.q_proj", "mlp.down_proj"]
    round6["round6"]["lora"].update(batch_size=4, grad_accumulation_steps=1)          # effective batch 4, not 8
    with pytest.raises(ValueError, match="effective batch"):
        te.build_config("base", "d", "a")
    with pytest.raises(ValueError, match="no pinned MLX base"):
        te.build_config("unknown", "d", "a")


def test_base_default_paths_and_argument_errors(round6):
    args = te.parse_args(["--base", "base"])
    assert args.data == str(ROOT / real_load("extractor")["train_data"])
    assert args.adapter == str(MODELS / "extractor_lora_r6_base")      # what the "lora" reader condition serves
    for bad in (["--probe-only"], ["--probe", "0"]):
        with pytest.raises(SystemExit):
            te.parse_args(bad)


def test_real_round6_configs_build():
    if not (ROOT / "configs" / "local_models.yaml").exists():
        pytest.skip("round-6 configs not present")
    pinned = sorted(k for k, m in te.pins().items() if m.get("mlx"))
    if not pinned:
        pytest.skip("no pinned MLX bases")
    lora = real_load("local_models")["round6"]["lora"]
    cfg = te.build_config(pinned[0], "data/x", "models/y")
    assert cfg["batch_size"] * cfg["grad_accumulation_steps"] == real_load("extractor")["train"]["batch_size"]
    assert cfg["model"] == str(ROOT / te.pins()[pinned[0]]["mlx"]["local_dir"])
    assert ("keys" in cfg["lora_parameters"]) == (lora["keys"] != "auto")


def test_script_imports_no_heavy_modules_at_top_level():
    top = set()
    for node in ast.parse(SCRIPT.read_text()).body:
        if isinstance(node, ast.Import):
            top |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            top.add(node.module.split(".")[0])
    assert not top & {"mlx", "mlx_lm", "torch", "transformers", "psutil", "huggingface_hub", "safetensors"}


# ----------------------------------------------------------------------------------------------- adapter folder
def test_refuses_existing_adapter_folder(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapters.safetensors").write_bytes(b"old")
    with pytest.raises(SystemExit, match="--force"):
        te.check_adapter_dir(adapter, force=False)
    te.check_adapter_dir(adapter, force=True)
    te.check_adapter_dir(tmp_path / "new", force=False)

    def must_not_run(*a, **k):
        raise AssertionError("must not run")
    monkeypatch.setattr(te, "preflight", must_not_run)
    monkeypatch.setattr(te, "run_training", must_not_run)
    with pytest.raises(SystemExit, match="--force"):                   # before the pre-flight or any training
        te.main(["--data", str(tmp_path), "--adapter", str(adapter)])
    assert [p.name for p in adapter.iterdir()] == ["adapters.safetensors"]


def test_force_replaces_only_training_files(tmp_path):
    adapter = tmp_path / "a"
    adapter.mkdir()
    for name in ("adapters.safetensors", "0000200_adapters.safetensors", "adapter_config.json", "lora_config.yaml",
                 "train_meta.json", "train.log", "notes.md"):
        (adapter / name).write_text("x")
    assert len(te.clear_adapter_artefacts(adapter)) == 6
    assert [p.name for p in adapter.iterdir()] == ["notes.md"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    adapter = tmp_path / "adapter"
    assert te.main(["--dry-run", "--data", "data/training/extractor_distil_v3", "--adapter", str(adapter)]) == 0
    printed = yaml.safe_load(capsys.readouterr().out)                  # the plan lines are YAML comments
    assert printed == te.build_config(None, "data/training/extractor_distil_v3", str(adapter))
    assert not adapter.exists()


# ----------------------------------------------------------------------------------------------- template check
class FakeTokenizer:
    """A ChatML-like chat template with configurable thinking behaviour: the generation prompt with thinking on /
    off, and what precedes the content of the last (trained) assistant turn."""

    def __init__(self, prompt_on: str = "", prompt_off: str = "", trained_prefix: str = "", think_vocab: bool = True):
        self.prompt_on, self.prompt_off, self.trained_prefix = prompt_on, prompt_off, trained_prefix
        self.vocab = {"<think>": 1, "</think>": 2} if think_vocab else {"hello": 1}

    def get_vocab(self):
        return self.vocab

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False, enable_thinking=True, **kwargs):
        assert tokenize is False                                       # only rendered text is compared
        out = ""
        for i, m in enumerate(messages):
            body = (self.trained_prefix if m["role"] == "assistant" and i == len(messages) - 1 else "") + m["content"]
            out += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + (self.prompt_on if enable_thinking else self.prompt_off)
        return out

    def encode(self, text, add_special_tokens=False):
        return re.findall(r"<\|[a-z_]+\|>|</?think>|\n+|[^\S\n]+|\w+|[^\w\s]", text)


CHATML = FakeTokenizer(think_vocab=False)                                              # Qwen2.5-like
QWEN35 = FakeTokenizer("<think>\n", "<think>\n\n</think>\n\n", "<think>\n\n</think>\n\n")
GRANITE = FakeTokenizer("<think>\n", "<think></think>", "<think></think>")             # reads enable_thinking only
LATE_MASK = FakeTokenizer("<think>\n\n</think>\n\n", "", "")                           # thinking adds to the prompt only
MSGS = [{"role": "system", "content": "Fill the form as JSON."}, {"role": "user", "content": "Example request text."},
        {"role": "assistant", "content": '{"a": 1}'}]


def test_template_prefix_helper():
    ok, completion = te.template_prefix_ok(CHATML, MSGS)
    assert ok and completion == '{"a": 1}<|im_end|>\n'
    ok, detail = te.template_prefix_ok(GRANITE, MSGS, {"enable_thinking": True}, {"enable_thinking": True})
    assert not ok and "differs at character" in detail
    ok, completion = te.template_prefix_ok(GRANITE, MSGS, {"enable_thinking": False}, {"enable_thinking": True})
    assert ok and completion.startswith('{"a": 1}')


def test_loss_mask_check():
    assert te.loss_mask_ok(CHATML, MSGS, {"enable_thinking": False}, {"enable_thinking": False}) == (True, "exact")
    ok, note = te.loss_mask_ok(QWEN35, MSGS, {"enable_thinking": True}, {"enable_thinking": False})
    assert ok and note == "the loss also covers 2 prompt-tail tokens"
    ok, why = te.loss_mask_ok(LATE_MASK, MSGS, {"enable_thinking": True}, {"enable_thinking": False})
    assert not ok and "into the completion" in why


def test_check_template_verdicts():
    rows = [(0, MSGS), (7, MSGS)]
    assert te.has_thinking_tokens(QWEN35) and not te.has_thinking_tokens(CHATML)
    assert te.check_template(CHATML, rows, {})["ok"]
    res = te.check_template(QWEN35, rows, {"enable_thinking": False})
    assert res["ok"] and res["example"] == {"row": 0, "trained_completion": '{"a": 1}<|im_end|>\n'}
    wrong = te.check_template(GRANITE, rows, {"thinking": False})     # a variable the template does not read
    assert not wrong["ok"] and [f["row"] for f in wrong["variants"]["serving"]["failures"]] == [0, 7]
    fixed = te.check_template(GRANITE, rows, {"enable_thinking": False})
    assert fixed["ok"] and not fixed["variants"]["plain"]["ok"]       # plain is information only
    assert fixed["variants"]["loss_mask"]["notes"] == ["exact"]
    late = te.check_template(LATE_MASK, rows, {"enable_thinking": False})
    assert late["variants"]["serving"]["ok"] and not late["variants"]["loss_mask"]["ok"] and not late["ok"]


def test_run_template_check_writes_record(tmp_path, monkeypatch, round6):
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text("\n".join(json.dumps({"messages": MSGS}) for _ in range(8)) + "\n")
    monkeypatch.setattr(te, "load_tokenizer", lambda source: QWEN35)
    assert te.main(["--base", "base", "--check-template", "--data", str(data), "--out", str(tmp_path / "out")]) == 0
    rec = json.loads((tmp_path / "out" / "template_base.json").read_text())
    assert rec["ok"] and len(rec["rows"]) == te.TEMPLATE_ROWS and rec["serving_kwargs"] == {"enable_thinking": False}


# ----------------------------------------------------------------------------------------------- outputs
def write_adapter(path: Path, names: list[str]) -> None:
    """A minimal .safetensors file: 8-byte header length, JSON header, data."""
    header = {n: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]} for n in names}
    header["__metadata__"] = {"format": "mlx"}
    blob = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * 4)


def test_layer_check(tmp_path):
    names = [f"model.layers.{i}.{m}.lora_{ab}" for i in (0, 2) for m in ("self_attn.q_proj", "mlp.down_proj") for ab in "ab"]
    write_adapter(tmp_path / "adapters.safetensors", names)
    assert sorted(te.safetensors_names(tmp_path / "adapters.safetensors")) == sorted(names)
    cov = te.layer_coverage(names, 3)
    assert cov["missing"] == [1] and cov["ok"] is False and cov["modules"] == ["mlp.down_proj", "self_attn.q_proj"]
    full = te.layer_coverage(names + ["language_model.model.layers.1.linear_attn.in_proj_qkvz.lora_a"], 3)
    assert full["ok"] and full["modules_per_layer"] == {"min": 1, "max": 2}
    assert te.layer_coverage(names, None)["ok"] is None                # number of decoder layers unknown
    (tmp_path / "a.json").write_text(json.dumps({"num_hidden_layers": 24}))
    (tmp_path / "b.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": {"num_hidden_layers": 32}}))
    assert [te.n_decoder_layers(tmp_path / n) for n in ("a.json", "b.json", "missing.json")] == [24, 32, None]


def test_parse_train_output():
    lines = ["Loading pretrained model\n", "Trainable parameters: 0.297% (1.466M/494.033M)\n",
             "  \x1b[38;2;128;128;128m   1\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m2.345\x1b[0m    \x1b[2m1.23s\x1b[0m\n",
             "    50    \x1b[1;32m1.234 ▼\x1b[0m    1,234     12.3k\n",
             "  save  0000200_adapters.safetensors\n",
             "Iter 100: Val loss 0.456, Val took 2.000s\n",
             "Iter 100: Train loss 0.400, Learning Rate 2.000e-04, It/sec 1.0, Tokens/sec 900.0, Trained Tokens 9000, "
             "Peak mem 3.210 GB\n"]
    out = te.parse_train_output(lines)
    assert out["trainable_parameters"] == "Trainable parameters: 0.297% (1.466M/494.033M)"
    assert out["val_losses"] == [{"iter": 1, "val_loss": 2.345}, {"iter": 100, "val_loss": 0.456}]
    assert out["train_losses"] == [{"iter": 50, "train_loss": 1.234}, {"iter": 100, "train_loss": 0.4}]
    assert out["mlx_peak_mem_gb"] == 3.21


def test_probe_rows_and_verdict(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    rows = [{"messages": [{"role": "user", "content": "x" * n}]} for n in (5, 50, 10, 40, 30)]
    for split in ("train", "valid"):
        (src / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert te.write_probe_data(src, tmp_path / "probe", n_train=3, n_valid=2) == (3, 2)
    kept = (tmp_path / "probe" / "train.jsonl").read_text().splitlines()
    assert [len(json.loads(ln)["messages"][0]["content"]) for ln in kept] == [50, 40, 30]   # longest, file order
    mem = te.peak_memory({"peak_rss_gb": 3.0, "peak_wired_gb": 12.5}, 4.0)
    assert mem["wired_growth_gb"] == 8.5 and mem["peak_gb"] == 8.5
    run = {"returncode": 0, "aborted": None, "memory": mem, "log": "x"}
    assert te.probe_verdict(run, 10.0, {"ok": True})[0]
    assert not te.probe_verdict(run, 8.0, {"ok": True})[0]
    assert not te.probe_verdict(run, 10.0, {"ok": False, "missing": [3]})[0]
    assert not te.probe_verdict({**run, "aborted": "swap grew by 2.1 GB"}, 10.0, None)[0]
    assert not te.probe_verdict({**run, "returncode": 1}, 10.0, None)[0]
    assert not te.probe_verdict({**run, "memory": te.peak_memory({}, None)}, 10.0, None)[0]


# ----------------------------------------------------------------------------------------------- probe and full run
@pytest.fixture
def flow(tmp_path, monkeypatch, round6):
    """main() with the training subprocess, pre-flight and ABORT marker mocked; peaks[i] is the i-th run's peak."""
    data = tmp_path / "data"
    data.mkdir()
    for split in ("train", "valid"):
        (data / f"{split}.jsonl").write_text(
            "\n".join(json.dumps({"messages": [{"role": "user", "content": "x" * (i + 1)}]}) for i in range(12)) + "\n")
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "config.json").write_text(json.dumps({"num_hidden_layers": 2}))
    state = {"calls": [], "peaks": [5.0, 5.0], "data": data, "adapter": tmp_path / "adapter", "out": tmp_path / "out"}

    def fake_run(config_path, run_id, log_path, out_dir, offline):
        cfg = yaml.safe_load(Path(config_path).read_text())
        state["calls"].append({"cfg": cfg, "offline": offline,
                               "rows": len((Path(cfg["data"]) / "train.jsonl").read_text().splitlines())})
        write_adapter(Path(cfg["adapter_path"]) / "adapters.safetensors",
                      [f"model.layers.{i}.mlp.down_proj.lora_{ab}" for i in range(2) for ab in "ab"])
        peak = state["peaks"][len(state["calls"]) - 1]
        return {"run_id": run_id, "returncode": 0, "aborted": None, "wall_time_s": 1.0,
                "memory": te.peak_memory({"peak_rss_gb": peak, "peak_wired_gb": 6.0}, 4.0), "monitor": {},
                "log": str(log_path), "trainable_parameters": "Trainable parameters: 1.000% (1.000M/100.000M)",
                "val_losses": [{"iter": 1, "val_loss": 2.0}, {"iter": 2, "val_loss": 1.5}], "train_losses": [],
                "mlx_peak_mem_gb": None}
    monkeypatch.setattr(te, "run_training", fake_run)
    monkeypatch.setattr(te, "preflight", lambda **kw: (True, []))
    monkeypatch.setattr(te, "abort_file", lambda: tmp_path / "ABORT")
    monkeypatch.setattr(te, "check_base_files", lambda key: [])
    monkeypatch.setattr(te, "model_dir_for", lambda model: tmp_path / "base")
    state["argv"] = ["--base", "base", "--data", str(data), "--adapter", str(state["adapter"]), "--out", str(state["out"])]
    return state


def test_full_run_writes_config_and_meta(flow):
    assert te.main(flow["argv"]) == 0
    adapter = flow["adapter"]
    assert yaml.safe_load((adapter / "lora_config.yaml").read_text()) == te.build_config("base", str(flow["data"]), str(adapter))
    assert [c["offline"] for c in flow["calls"]] == [True]            # pinned base: no downloads at train time
    meta = json.loads((adapter / "train_meta.json").read_text())
    assert meta["base"] == "org/base-mlx@abc123" and meta["keys"] == "auto"
    assert meta["data_sha256"]["train.jsonl"] == hashlib.sha256((flow["data"] / "train.jsonl").read_bytes()).hexdigest()
    assert meta["trainable_parameters"].startswith("Trainable parameters") and meta["val_losses"][-1]["val_loss"] == 1.5
    assert meta["layers"]["ok"] is True and meta["layers"]["n_layers"] == 2
    assert set(meta["versions"]) == {"mlx", "mlx-lm"} and "commit" in meta["git"] and meta["probe"] is None
    assert json.loads((flow["out"] / "train_adapter.json").read_text())["status"] == "ok"


def test_probe_then_full_run(flow):
    assert te.main([*flow["argv"], "--probe", "2"]) == 0
    probe, full = flow["calls"]
    assert probe["cfg"]["iters"] == 2 and probe["rows"] == 2 * 4      # N iterations x batch 4 longest rows
    assert probe["cfg"]["adapter_path"] != str(flow["adapter"]) and probe["cfg"]["data"] != str(flow["data"])
    assert full["cfg"] == te.build_config("base", str(flow["data"]), str(flow["adapter"]))
    assert json.loads((flow["adapter"] / "train_meta.json").read_text())["probe"]["ok"] is True
    assert json.loads((flow["out"] / "probe_adapter.json").read_text())["layers"]["ok"] is True


def test_probe_over_budget_refuses_full_run(flow):
    flow["peaks"][0] = 12.0                                            # budget 10 GB
    with pytest.raises(SystemExit, match="refusing the full run"):
        te.main([*flow["argv"], "--probe", "2"])
    assert len(flow["calls"]) == 1 and not flow["adapter"].exists()
    assert json.loads((flow["out"] / "probe_adapter.json").read_text())["ok"] is False


def test_probe_only_stops_after_the_probe(flow):
    flow["adapter"].mkdir()
    (flow["adapter"] / "adapters.safetensors").write_bytes(b"keep")    # untouched: the probe uses a temporary folder
    assert te.main([*flow["argv"], "--probe", "2", "--probe-only"]) == 0
    assert len(flow["calls"]) == 1 and [p.name for p in flow["adapter"].iterdir()] == ["adapters.safetensors"]


def test_resume_config(tmp_path):
    cfg = {"iters": 8000, "grad_accumulation_steps": 8, "batch_size": 1}
    got, rec = te.resume_config(cfg, tmp_path / "0001600_adapters.safetensors", tmp_path / "a")
    assert got["iters"] == 6400 and got["resume_adapter_file"] == str(tmp_path / "a" / "resumed_from_0001600.safetensors")
    assert (rec["iters_done"], rec["iters_total"], rec["iters_remaining"]) == (1600, 8000, 6400)
    assert cfg["iters"] == 8000                                          # the input config is not changed
    for bad in ("adapters.safetensors", "0008000_adapters.safetensors", "0001604_adapters.safetensors"):
        with pytest.raises(ValueError):                                  # no count, end of run, not on an optimizer step
            te.resume_config(cfg, tmp_path / bad, tmp_path / "a")
    assert not te.CHECKPOINT.fullmatch("resumed_from_0001600.safetensors")   # the kept copy survives the clean-up
