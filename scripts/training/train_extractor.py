#!/usr/bin/env python
"""Fine-tune the small request reader with LoRA (MLX). Hyperparameters come from configs/extractor.yaml (train:).

    python scripts/training/train_extractor.py --data data/training/extractor_distil_v3 --adapter models/extractor_lora_distil_v3
    python scripts/training/train_extractor.py --base q35_2b --check-template   # serving prompt vs training rendering
    python scripts/training/train_extractor.py --base q35_2b --probe 20          # memory probe, then the full run
    python scripts/training/train_extractor.py --base q35_2b --dry-run           # print the config and the plan only

Without --base the mlx-lm config is the one used since round 3 (configs/extractor.yaml mlx_model, Qwen2-style LoRA
keys). Round 6: --base <key> trains on the pinned MLX base (configs/local_model_pins.yaml models[key].mlx.local_dir,
loaded offline). LoRA keys, batch size, gradient accumulation and checkpointing come from configs/local_models.yaml
round6.lora ("auto" = every linear layer); the effective batch must stay configs/extractor.yaml train.batch_size.
Defaults with --base: --data = configs/extractor.yaml train_data, --adapter = models/<reader_conditions.lora.adapter>.

A run refuses an existing adapter folder unless --force. It runs the hardware pre-flight and trains under the resource
monitor (toyrec.local_monitor: aborts on battery power, memory pressure, wired memory, swap growth, heat). It writes
<adapter>/lora_config.yaml and <adapter>/train.log. After a successful run it checks that every decoder layer has
adapter weights and writes <adapter>/train_meta.json: base repo@revision, data sha256, keys, trainable parameters,
validation losses, wall time, peak memory, versions and git commit.
--probe N first trains N iterations on the longest training rows (an upper bound for the per-step peak) in a temporary
folder. The full run starts only if the peak (the larger of process RSS and wired-memory growth) is within
configs/local_models.yaml safety.budgets_gb.training. Records go to results/round_6/training/ (--out).
--check-template loads only the tokenizer and renders 5 training rows. It passes when the prompt the server builds
(with the model's chat_template_kwargs) is a prefix of the rendering mlx-lm trains on, and mlx-lm's loss mask ends no
later than that prompt. The plain check (no template arguments) is reported as information.
--resume-from <dir>/NNNNNNN_adapters.safetensors continues a stopped run from its checkpoint saved after NNNNNNN
iterations: the checkpoint is copied into the adapter folder as resumed_from_NNNNNNN.safetensors, the stopped run's
files are replaced, and mlx-lm trains the remaining iterations from those weights. mlx-lm restarts the optimizer
state (Adam moments) and the data order, so a resumed run is close to, but not the same as, an uninterrupted run;
train_meta.json records the resume (file, sha256, iterations done).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from toyrec.config import MODELS, RESULTS, ROOT, load
from toyrec.local_llm import pins
from toyrec.local_monitor import Monitor, abort_file, preflight, snapshot

# Fixed since round 3; kept so the default config stays byte-for-byte what it was.
LEGACY_KEYS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
TEMPLATE_ROWS = 5                                  # training rows rendered by --check-template
ARTEFACTS = ("adapters.safetensors", "adapter_config.json", "lora_config.yaml", "train_meta.json", "train.log")
CHECKPOINT = re.compile(r"\d+_adapters\.safetensors")
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
# mlx-lm passes enable_thinking=<vocabulary has one of these pairs> to the chat template (TokenizerWrapper, 0.32)
THINK_TOKENS = (("<think>", "</think>"), ("<longcat_think>", "</longcat_think>"), ("<|think:start|>", "<|think:end|>"),
                ("<|channel>", "<channel|>"))
# mlx-lm stdout: rich console lines (0.32) and the older "Iter N: ..." lines
VAL_LINE = (re.compile(r"^(\d+)\s+val\s+(\S+)\s+[\d.]+s$"), re.compile(r"^Iter (\d+): Val loss (\S+?),"))
TRAIN_LINE = (re.compile(r"^(\d+)\s+(\S+)\s+[▼▲]\s+[\d,]+\s+[\d.]+k$"), re.compile(r"^Iter (\d+): Train loss (\S+?),"))
PEAK_MEM = re.compile(r"Peak mem ([\d.]+) GB")


# ----------------------------------------------------------------------------------------------- config
def pinned_mlx(key: str) -> dict:
    pin = (pins().get(key) or {}).get("mlx")
    if not pin or not pin.get("local_dir"):
        raise ValueError(f"{key!r} has no pinned MLX base in configs/local_model_pins.yaml "
                         "(scripts/local/fetch_models.py --resolve, then --download)")
    return pin


def build_config(base_key: str | None, data: str, adapter: str) -> dict:
    """The mlx-lm LoRA config. No base: exactly the config used since round 3. A base key: the pinned MLX folder and
    configs/local_models.yaml round6.lora (keys, batch, accumulation, checkpointing). Hyperparameters always come
    from configs/extractor.yaml."""
    cfg = load("extractor")
    t = cfg["train"]
    lora = {"rank": t["lora_rank"], "scale": t["lora_alpha"] / t["lora_rank"], "dropout": t["dropout"]}
    accum = 1
    if base_key is None:
        model, batch, keys, extra = cfg["mlx_model"], t["batch_size"], LEGACY_KEYS, {}
    else:
        r6 = load("local_models")["round6"]["lora"]
        model = str(ROOT / pinned_mlx(base_key)["local_dir"])
        batch, accum = int(r6["batch_size"]), int(r6["grad_accumulation_steps"])
        if batch * accum != t["batch_size"]:
            raise ValueError(f"round6.lora batch_size x grad_accumulation_steps = {batch} x {accum} must equal the "
                             f"effective batch of configs/extractor.yaml train.batch_size ({t['batch_size']})")
        keys, extra = r6["keys"], {"grad_accumulation_steps": accum, "grad_checkpoint": bool(r6["grad_checkpoint"])}
    if keys not in ("auto", None):               # "auto": no keys, so mlx-lm adapts every linear layer of every block
        lora["keys"] = list(keys)
    # mlx-lm counts micro-batches as iterations and steps the optimizer every `accum` of them, so with accumulation the
    # iteration, report, evaluation and save counts are scaled: the same number of optimizer steps (train.iters) on
    # the same number of rows as an un-accumulated run with the effective batch.
    return {
        "model": model, "train": True, "data": data, "adapter_path": adapter,
        "fine_tune_type": "lora", "num_layers": -1, "batch_size": batch, "iters": t["iters"] * accum,
        "learning_rate": t["learning_rate"], "max_seq_length": t["max_seq_length"], "mask_prompt": True,
        "steps_per_report": 50 * accum, "steps_per_eval": 100 * accum, "val_batches": -1, "save_every": 200 * accum,
        "seed": cfg["seed"], "lora_parameters": lora, **extra,
    }


def default_paths(base_key: str | None) -> tuple[str, str | None]:
    """(data, adapter) when not given: unchanged without a base; with a base, the final training data and the adapter
    name the round-6 "lora" reader condition serves (None if configs/local_models.yaml does not name one)."""
    if base_key is None:
        return str(ROOT / "data" / "training" / "extractor"), str(MODELS / "extractor_lora")
    pattern = (load("local_models").get("reader_conditions", {}).get("lora") or {}).get("adapter")
    return str(ROOT / load("extractor")["train_data"]), (str(MODELS / pattern.format(key=base_key)) if pattern else None)


# ----------------------------------------------------------------------------------------------- files and models
def check_adapter_dir(adapter: Path, force: bool) -> None:
    if adapter.exists() and not adapter.is_dir():
        raise SystemExit(f"{adapter} exists and is not a folder")
    if adapter.is_dir() and any(adapter.iterdir()) and not force:
        raise SystemExit(f"{adapter} already exists; pass --force to overwrite it (its adapter and training files are "
                         "replaced) or choose another --adapter")


def clear_adapter_artefacts(adapter: Path) -> list[str]:
    """--force: remove the files an earlier run wrote (stale checkpoints or metadata must not survive); keep others."""
    removed = []
    for p in sorted(adapter.glob("*")) if adapter.is_dir() else []:
        if p.is_file() and (p.name in ARTEFACTS or CHECKPOINT.fullmatch(p.name)):
            p.unlink()
            removed.append(p.name)
    return removed


RESUMED = re.compile(r"(\d+)_adapters\.safetensors")


def resume_config(lora_cfg: dict, checkpoint: Path, adapter: Path) -> tuple[dict, dict]:
    """(config for the remaining iterations, resume record). The checkpoint's iteration count comes from its name
    (mlx-lm writes NNNNNNN_adapters.safetensors after NNNNNNN micro-batch iterations); it must lie inside the run and
    on an optimizer step (a multiple of the accumulation steps)."""
    m = RESUMED.fullmatch(checkpoint.name)
    if not m:
        raise ValueError(f"{checkpoint.name}: expected a checkpoint named NNNNNNN_adapters.safetensors")
    done, accum = int(m.group(1)), int(lora_cfg.get("grad_accumulation_steps", 1))
    if not 0 < done < lora_cfg["iters"]:
        raise ValueError(f"checkpoint after {done} iterations is outside the run of {lora_cfg['iters']} iterations")
    if done % accum:
        raise ValueError(f"checkpoint after {done} iterations is not on an optimizer step (accumulation {accum})")
    kept = adapter / f"resumed_from_{done:07d}.safetensors"
    cfg = {**lora_cfg, "iters": lora_cfg["iters"] - done, "resume_adapter_file": str(kept)}
    return cfg, {"checkpoint": str(checkpoint), "kept_as": str(kept), "iters_done": done,
                 "iters_total": lora_cfg["iters"], "iters_remaining": lora_cfg["iters"] - done,
                 "note": "optimizer state and data order restart in the resumed run (mlx-lm --resume-adapter-file)"}


def check_base_files(key: str) -> list[str]:
    """Pinned MLX files that are missing or have the wrong size (an unfinished download)."""
    pin = pinned_mlx(key)
    root, files = ROOT / pin["local_dir"], (pin.get("files") or {}).get("all") or []
    problems = [] if files else ["no pinned files"]
    for f in files:
        p = root / f["name"]
        if not p.exists():
            problems.append(f"{f['name']} missing")
        elif f.get("size") is not None and p.stat().st_size != f["size"]:
            problems.append(f"{f['name']} is {p.stat().st_size} bytes, pinned {f['size']}")
    return problems


def hf_cache_snapshot(repo: str) -> tuple[str | None, Path | None]:
    """(revision, snapshot folder) of refs/main in the Hugging Face cache, read without huggingface_hub."""
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface"), "hub")
    base = Path(hub) / f"models--{repo.replace('/', '--')}"
    try:
        rev = (base / "refs" / "main").read_text().strip()
    except OSError:
        return None, None
    snap = base / "snapshots" / rev
    return rev, (snap if snap.is_dir() else None)


def candidate_for_repo(repo: str) -> str | None:
    """The round-6 model key whose pinned MLX repo is `repo` (the default base is pinned as the baseline)."""
    return next((k for k, m in pins().items() if (m.get("mlx") or {}).get("repo") == repo), None)


def model_dir_for(model: str) -> Path | None:
    """Local folder of a model given as a path or a repo id (Hugging Face cache snapshot, else its pinned folder)."""
    if Path(model).is_dir():
        return Path(model)
    _, snap = hf_cache_snapshot(model)
    if snap:
        return snap
    key = candidate_for_repo(model)
    folder = ROOT / pins()[key]["mlx"]["local_dir"] if key else None
    return folder if folder and folder.is_dir() else None


def base_identity(base_key: str | None, model: str) -> dict:
    if base_key:
        pin = pinned_mlx(base_key)
        return {"base_repo": pin["repo"], "base_revision": pin["revision"], "base_path": pin["local_dir"]}
    rev, snap = hf_cache_snapshot(model)               # the default base is loaded by repo id from the cache
    return {"base_repo": model, "base_revision": rev, "base_path": str(snap) if snap else None}


def n_decoder_layers(config_json: Path) -> int | None:
    """Number of decoder blocks from a model's config.json (multimodal configs keep it in text_config)."""
    try:
        c = json.loads(Path(config_json).read_text())
    except (OSError, ValueError):
        return None
    for sub in (c, c.get("text_config") or {}, c.get("language_config") or {}, c.get("llm_config") or {}):
        n = sub.get("num_hidden_layers", sub.get("n_layers"))
        if isinstance(n, int):
            return n
    return None


def safetensors_names(path: Path) -> list[str]:
    """Tensor names from a .safetensors header (8-byte little-endian length + JSON); no weights are loaded."""
    with Path(path).open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return [k for k in header if k != "__metadata__"]


def layer_coverage(names: list[str], n_layers: int | None) -> dict:
    """Which decoder blocks have adapter weights; ok is None when the number of blocks is unknown."""
    per: dict[int, set[str]] = {}
    for name in names:
        if (m := LAYER.search(name)):
            per.setdefault(int(m.group(1)), set()).add(m.group(2).rsplit(".", 1)[0])
    expected = n_layers if n_layers is not None else (max(per) + 1 if per else 0)
    missing = [i for i in range(expected) if i not in per]
    counts = [len(v) for v in per.values()]
    return {"n_layers": n_layers, "layers_with_adapters": len(per), "missing": missing,
            "ok": (bool(per) and not missing) if n_layers is not None else None,
            "modules": sorted(set().union(*per.values())) if per else [],
            "modules_per_layer": {"min": min(counts), "max": max(counts)} if counts else None}


def adapter_layer_check(adapter_file: Path, model: str) -> dict:
    if not Path(adapter_file).exists():
        return {"ok": False, "missing": None, "error": f"{adapter_file} not written"}
    folder = model_dir_for(model)
    n = n_decoder_layers(folder / "config.json") if folder else None
    return {**layer_coverage(safetensors_names(adapter_file), n), "config": str(folder / "config.json") if folder else None}


def file_sha256(path: Path) -> str | None:
    if not Path(path).exists():
        return None
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_hashes(data: str) -> dict:
    return {name: file_sha256(Path(data) / name) for name in ("train.jsonl", "valid.jsonl")}


def versions() -> dict:
    from importlib import metadata
    out = {}
    for pkg in ("mlx", "mlx-lm"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def git_info() -> dict:
    def run(*cmd: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(ROOT), *cmd], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"commit": run("rev-parse", "HEAD") or None,
            "uncommitted_code_changes": bool(run("status", "--porcelain", "src", "configs", "scripts"))}


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def write_record(out_dir: Path, name: str, rec: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(json.dumps(rec, indent=1, default=str))
    return path


# ----------------------------------------------------------------------------------------------- template check
def load_tokenizer(source: str):
    """The tokenizer only (transformers, imported here so the script runs without it), from local files."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(source, local_files_only=True)


def tokenizer_source(base_key: str | None) -> str:
    if base_key:
        return str(ROOT / pinned_mlx(base_key)["local_dir"])
    model = load("extractor")["mlx_model"]
    folder = model_dir_for(model)
    return str(folder) if folder else model


def serving_kwargs(base_key: str | None) -> dict:
    """chat_template_kwargs the local server is started with for this model (configs/local_models.yaml candidates)."""
    key = base_key or candidate_for_repo(load("extractor")["mlx_model"])
    return dict((load("local_models").get("candidates", {}).get(key) or {}).get("chat_template_kwargs") or {})


def has_thinking_tokens(tokenizer) -> bool:
    try:
        vocab = tokenizer.get_vocab()
    except (AttributeError, NotImplementedError):
        return False
    return any(a in vocab and b in vocab for a, b in THINK_TOKENS)


def _render(tokenizer, messages: list[dict], prompt: bool, kwargs: dict) -> str:
    if prompt:                                     # every message but the last + the generation prompt
        return tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False, **kwargs)
    return tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)


def template_prefix_ok(tokenizer, messages: list[dict], prompt_kwargs: dict | None = None,
                       full_kwargs: dict | None = None) -> tuple[bool, str]:
    """Is the serving prompt (every message but the last + the generation prompt; = messages[:2] for the
    system/user/assistant training rows) a prefix of the training rendering of the whole conversation? mask_prompt
    trains only on what follows the prompt, so a mismatch means the model is trained after a different prompt than
    the one it is served with. Returns (True, the trained completion) or (False, where the two differ)."""
    prompt = _render(tokenizer, messages, True, prompt_kwargs or {})
    full = _render(tokenizer, messages, False, full_kwargs or {})
    if full.startswith(prompt):
        return True, full[len(prompt):]
    i = next((k for k, (a, b) in enumerate(zip(prompt, full, strict=False)) if a != b), min(len(prompt), len(full)))
    return False, (f"differs at character {i}: serving {prompt[max(0, i - 30):i + 30]!r} vs training "
                   f"{full[max(0, i - 30):i + 30]!r}")


def loss_mask_ok(tokenizer, messages: list[dict], train_kwargs: dict, serve_kwargs: dict) -> tuple[bool, str]:
    """Token level: the served prompt's tokens start the trained tokens, and mlx-lm's loss mask (the token length of
    its own prompt rendering) ends no later than the served prompt, so every completion token is trained."""
    def enc(text: str) -> list:
        return list(tokenizer.encode(text, add_special_tokens=False))
    served = enc(_render(tokenizer, messages, True, serve_kwargs))
    trained = enc(_render(tokenizer, messages, False, train_kwargs))
    offset = len(enc(_render(tokenizer, messages, True, train_kwargs)))
    if trained[:len(served)] != served:
        return False, "the served prompt's tokens are not a prefix of the trained tokens"
    if offset > len(served):
        return False, f"the loss mask ends {offset - len(served)} tokens into the completion"
    return True, f"the loss also covers {len(served) - offset} prompt-tail tokens" if offset < len(served) else "exact"


REQUIRED_TEMPLATE_CHECKS = ("serving", "loss_mask")


def check_template(tokenizer, rows: list[tuple[int, list[dict]]], serve_kwargs: dict) -> dict:
    """Template checks on training rows. Information only: "plain" (no template arguments - the literal check) and
    "mlx_lm_training" (how mlx-lm renders training rows: enable_thinking = whether the vocabulary has thinking
    tokens; mlx-lm 0.32 cannot pass other template arguments while training). Required: "serving" (the prompt the
    server builds with its chat_template_kwargs is a prefix of the rendering that is trained on) and "loss_mask"."""
    think = {"enable_thinking": has_thinking_tokens(tokenizer)}
    serve = {**think, **serve_kwargs}
    checks = {"plain": (lambda m: template_prefix_ok(tokenizer, m), "no template arguments"),
              "mlx_lm_training": (lambda m: template_prefix_ok(tokenizer, m, think, think), think),
              "serving": (lambda m: template_prefix_ok(tokenizer, m, serve, think), serve),
              "loss_mask": (lambda m: loss_mask_ok(tokenizer, m, think, serve), "token level")}
    out, example = {}, None
    for name, (fn, args) in checks.items():
        fails, notes = [], set()
        for idx, msgs in rows:
            try:
                ok, detail = fn(msgs)
            except Exception as e:  # noqa: BLE001 - a template that cannot render a training row is a failure
                ok, detail = False, f"template error: {e}"
            if not ok:
                fails.append({"row": idx, "detail": detail})
            elif name == "serving" and example is None:
                example = {"row": idx, "trained_completion": detail}
            elif name == "loss_mask":
                notes.add(detail)
        out[name] = {"required": name in REQUIRED_TEMPLATE_CHECKS, "template_args": args, "rows": len(rows),
                     "failures": fails, "ok": not fails, "notes": sorted(notes)}
    return {"ok": all(out[n]["ok"] for n in REQUIRED_TEMPLATE_CHECKS), "variants": out, "example": example}


def sample_rows(path: Path, k: int, seed: int) -> list[tuple[int, list[dict]]]:
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    idx = sorted(random.Random(seed).sample(range(len(lines)), min(k, len(lines))))
    return [(i, json.loads(lines[i])["messages"]) for i in idx]


def run_template_check(base_key: str | None, data: str, out_dir: Path) -> bool:
    source = tokenizer_source(base_key)
    rows = sample_rows(Path(data) / "train.jsonl", TEMPLATE_ROWS, load("extractor")["seed"])
    try:
        tok = load_tokenizer(source)
    except Exception as e:  # noqa: BLE001 - files missing or tokenizer unsupported: report and stop
        raise SystemExit(f"cannot load the tokenizer from {source}: {e}") from e
    serve = serving_kwargs(base_key)
    res = check_template(tok, rows, serve)
    name = base_key or "default"
    print(f"template check: {name}, tokenizer {source}, {len(rows)} rows of {Path(data) / 'train.jsonl'}")
    for vname, v in res["variants"].items():
        a = v["template_args"]
        args = ", ".join(f"{k}={val}" for k, val in a.items()) if isinstance(a, dict) else a
        detail = (f"; row {v['failures'][0]['row']}: {v['failures'][0]['detail']}" if v["failures"]
                  else f"; {', '.join(v['notes'])}" if v["notes"] else "")
        print(f"  {vname:<16} {'ok' if v['ok'] else 'FAIL':<5} {v['rows'] - len(v['failures'])}/{v['rows']}   "
              f"{'required' if v['required'] else 'info'}: {args}{detail}")
    if res["example"]:
        print(f"  trained completion (row {res['example']['row']}): {res['example']['trained_completion'][:160]!r}")
    path = write_record(out_dir, f"template_{name}.json", {"kind": "template_check", "base_key": base_key,
                                                           "tokenizer": source, "data": data, "rows": [i for i, _ in rows],
                                                           "serving_kwargs": serve, **res})
    print(f"{'PASS' if res['ok'] else 'FAIL'} ({rel(path)})")
    return res["ok"]


# ----------------------------------------------------------------------------------------------- training runs
def parse_train_output(lines: list[str]) -> dict:
    """The 'Trainable parameters' line and the validation / training losses mlx-lm prints."""
    out = {"trainable_parameters": None, "val_losses": [], "train_losses": [], "mlx_peak_mem_gb": None}
    for raw in lines:
        for line in ANSI.sub("", raw).split("\r"):
            line = line.strip()
            if line.startswith("Trainable parameters"):
                out["trainable_parameters"] = line
            elif (m := VAL_LINE[0].match(line) or VAL_LINE[1].match(line)):
                out["val_losses"].append({"iter": int(m.group(1)), "val_loss": _num(m.group(2))})
            elif (m := TRAIN_LINE[0].match(line) or TRAIN_LINE[1].match(line)):
                out["train_losses"].append({"iter": int(m.group(1)), "train_loss": _num(m.group(2))})
                if (p := PEAK_MEM.search(line)):           # older mlx-lm only (10^9 bytes)
                    out["mlx_peak_mem_gb"] = max(out["mlx_peak_mem_gb"] or 0.0, float(p.group(1)))
    return out


def _num(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def peak_memory(summary: dict, wired_before: float | None) -> dict:
    """Peak of the training process: the larger of its RSS and the growth of wired memory (MLX wires GPU buffers)."""
    rss, wired = summary.get("peak_rss_gb"), summary.get("peak_wired_gb")
    growth = round(wired - wired_before, 2) if wired is not None and wired_before is not None else None
    vals = [v for v in (rss, growth) if v is not None]
    return {"peak_rss_gb": rss, "peak_wired_gb": wired, "wired_before_gb": wired_before, "wired_growth_gb": growth,
            "peak_gb": max(vals) if vals else None}


def run_training(config_path: Path, run_id: str, log_path: Path, out_dir: Path, offline: bool) -> dict:
    """mlx-lm LoRA training in a subprocess supervised by the resource monitor; stdout is echoed, logged and parsed."""
    cmd = [sys.executable, "-m", "mlx_lm", "lora", "-c", str(config_path)]
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    if offline:
        env["HF_HUB_OFFLINE"] = "1"                    # the pinned base is a local folder: never download at train time
    wired_before = round(snapshot()["memory"]["wired_gb"], 2)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                            encoding="utf-8", errors="replace", bufsize=1)
    mon = Monitor(run_id, pid=proc.pid, out_dir=out_dir)
    try:
        mon.start()
        with log_path.open("w") as log:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                clean = ANSI.sub("", line)
                log.write(clean)
                lines.append(clean)
        rc = proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        mon.stop()
    summary = mon.summary()
    return {"run_id": run_id, "returncode": rc, "aborted": mon.aborted, "wall_time_s": round(time.time() - t0, 1),
            "memory": peak_memory(summary, wired_before), "monitor": summary, "log": rel(log_path),
            **parse_train_output(lines)}


def longest_rows(path: Path, n: int) -> list[str]:
    """The n longest rows (characters of all messages) in file order: their batches bound the per-step peak."""
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]

    def size(ln: str) -> int:
        msgs = json.loads(ln).get("messages")
        return sum(len(str(m.get("content") or "")) for m in msgs) if msgs else len(ln)
    keep = sorted(range(len(lines)), key=lambda i: (-size(lines[i]), i))[:n]
    return [lines[i] for i in sorted(keep)]


def write_probe_data(src: Path, dst: Path, n_train: int, n_valid: int) -> tuple[int, int]:
    dst.mkdir(parents=True, exist_ok=True)
    counts = []
    for split, n in (("train", n_train), ("valid", n_valid)):
        rows = longest_rows(src / f"{split}.jsonl", n)
        (dst / f"{split}.jsonl").write_text("\n".join(rows) + "\n")
        counts.append(len(rows))
    return counts[0], counts[1]


def probe_verdict(run: dict, budget_gb: float, layers: dict | None) -> tuple[bool, str]:
    if run.get("aborted"):
        return False, f"monitor abort: {run['aborted']}"
    if run.get("returncode") != 0:
        return False, f"probe run failed (exit {run.get('returncode')}; see {run.get('log')})"
    peak = (run.get("memory") or {}).get("peak_gb")
    if peak is None:
        return False, "no memory measurement (resource monitor unavailable)"
    if peak > budget_gb:
        return False, f"peak {peak:.2f} GB exceeds the training budget of {budget_gb} GB"
    if layers is not None and layers.get("ok") is False:
        return False, f"decoder layers without adapter weights: {layers.get('missing')}"
    return True, f"peak {peak:.2f} GB within the training budget of {budget_gb} GB"


def run_probe(lora_cfg: dict, iters: int, data: str, base_key: str | None, name: str, out_dir: Path) -> dict:
    """N iterations on the longest rows into a temporary adapter folder, under the monitor; the same config otherwise."""
    lm = load("local_models")
    budget = lm["safety"]["budgets_gb"]["training"]
    run_id = f"probe_{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    with tempfile.TemporaryDirectory(prefix="train_probe_") as tmp:
        tmp = Path(tmp)
        rows = write_probe_data(Path(data), tmp / "data", iters * lora_cfg["batch_size"], lora_cfg["batch_size"])
        cfg = {**lora_cfg, "data": str(tmp / "data"), "adapter_path": str(tmp / "adapter"), "iters": iters}
        (tmp / "lora_config.yaml").write_text(yaml.safe_dump(cfg))
        run = run_training(tmp / "lora_config.yaml", run_id, ROOT / lm["monitor_dir"] / f"{run_id}.log", out_dir,
                           offline=base_key is not None)
        layers = (adapter_layer_check(tmp / "adapter" / "adapters.safetensors", lora_cfg["model"])
                  if run["returncode"] == 0 and not run["aborted"] else None)
    ok, reason = probe_verdict(run, budget, layers)
    return {"kind": "probe", "adapter_name": name, "base_key": base_key, "iters": iters,
            "rows": {"train": rows[0], "valid": rows[1]}, "budget_gb": budget, "ok": ok, "reason": reason,
            "layers": layers, **run}


def guard_machine(need_gb: float | None = None) -> None:
    """No training while an ABORT marker exists or the pre-flight fails (with the probe's peak once it is known)."""
    marker = abort_file()
    if marker.exists():
        raise SystemExit(f"ABORT marker present ({marker.read_text().strip()}); fix the cause, then delete {marker}")
    budget = load("local_models")["safety"]["budgets_gb"]["training"] if need_gb is not None else None
    ok, checks = preflight(need_gb=need_gb, budget_gb=budget)
    if not ok:
        raise SystemExit("pre-flight failed: " + "; ".join(f"{c['check']} ({c['detail']})" for c in checks if not c["ok"]))


def _gb(x: float | None) -> str:
    return f"{x:.2f}" if x is not None else "n/a"


def describe_memory(m: dict) -> str:
    growth = m.get("wired_growth_gb")
    return (f"peak RSS {_gb(m.get('peak_rss_gb'))} GB, wired {_gb(m.get('peak_wired_gb'))} GB "
            f"({f'{growth:+.2f}' if growth is not None else 'n/a'} GB over {_gb(m.get('wired_before_gb'))} GB before)")


def describe_layers(layers: dict | None) -> str:
    if not layers:
        return "layer check not run"
    if layers.get("error"):
        return layers["error"]
    if layers.get("ok") is None:
        return f"{layers['layers_with_adapters']} layers with adapters (number of decoder layers unknown)"
    return (f"{layers['layers_with_adapters']}/{layers['n_layers']} decoder layers with adapters"
            + (f", missing {layers['missing']}" if layers["missing"] else ""))


def print_plan(args, lora_cfg: dict) -> None:
    adapter = Path(args.adapter)
    print(f"# mlx-lm config -> {adapter / 'lora_config.yaml'}")
    print(yaml.safe_dump(lora_cfg), end="")
    print(f"# command: {sys.executable} -m mlx_lm lora -c {adapter / 'lora_config.yaml'}")
    if adapter.is_dir() and any(adapter.iterdir()):
        print(f"# {adapter} exists: a real run " + ("replaces its training files (--force)" if args.force
                                                     else "keeps the checkpoint and replaces the stopped run's files"
                                                     if getattr(args, "resume_from", None) else "refuses without --force"))
    if args.base:
        problems = check_base_files(args.base)
        print(f"# base files ({pinned_mlx(args.base)['local_dir']}): " + ("complete" if not problems else "; ".join(problems)))
    if args.probe is not None:
        budget = load("local_models")["safety"]["budgets_gb"]["training"]
        print(f"# probe: {args.probe} iterations on the {args.probe * lora_cfg['batch_size']} longest training rows in "
              f"a temporary folder; the full run starts only if the peak is <= {budget} GB"
              + (" (--probe-only: stop after the probe)" if args.probe_only else ""))
    if args.check_template:
        print(f"# template check: {TEMPLATE_ROWS} rows of {Path(args.data) / 'train.jsonl'}, tokenizer "
              f"{tokenizer_source(args.base)}, serving chat_template_kwargs {serving_kwargs(args.base)}")
    print("# dry run: nothing written, no pre-flight, nothing started")


# ----------------------------------------------------------------------------------------------- main
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=None, metavar="KEY",
                    help="round-6 base model key with a pinned MLX folder (configs/local_model_pins.yaml); "
                         "default: configs/extractor.yaml mlx_model with the round-3 LoRA keys")
    ap.add_argument("--data", default=None, help="folder with train.jsonl and valid.jsonl (default: data/training/extractor; "
                                                 "with --base: configs/extractor.yaml train_data)")
    ap.add_argument("--adapter", default=None, help="output adapter folder (default: models/extractor_lora; with "
                                                    "--base: models/ + configs/local_models.yaml reader_conditions.lora.adapter)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing adapter folder (removes the adapter, "
                                                         "checkpoints and metadata of the earlier run)")
    ap.add_argument("--probe", type=int, default=None, metavar="N",
                    help="first train N iterations on the longest rows in a temporary folder under the resource "
                         "monitor; the full run starts only if the peak memory is within configs/local_models.yaml "
                         "safety.budgets_gb.training")
    ap.add_argument("--probe-only", action="store_true", help="stop after the probe")
    ap.add_argument("--accept-checkpoint", default=None, metavar="CHECKPOINT",
                    help="no training: make a saved checkpoint of a stopped run the adapter (checks every layer, writes "
                         "train_meta.json with early_stop); give the iterations it stands for with --iters-done")
    ap.add_argument("--iters-done", type=int, default=None, help="with --accept-checkpoint: total iterations trained")
    ap.add_argument("--resume-from", default=None, metavar="CHECKPOINT",
                    help="continue a stopped run from its NNNNNNN_adapters.safetensors checkpoint (see above)")
    ap.add_argument("--check-template", action="store_true",
                    help=f"only check on {TEMPLATE_ROWS} training rows that the served prompt is a prefix of the "
                         "trained rendering and the loss mask covers the whole completion (loads the tokenizer only)")
    ap.add_argument("--dry-run", action="store_true", help="print the config and the plan; write and start nothing")
    ap.add_argument("--out", default="round_6/training", help="records go to results/<out>/ (default round_6/training)")
    args = ap.parse_args(argv)
    if args.probe is not None and args.probe < 1:
        ap.error("--probe N needs N >= 1")
    if args.probe_only and args.probe is None:
        ap.error("--probe-only needs --probe N")
    if args.resume_from and (args.probe_only or args.check_template):
        ap.error("--resume-from trains; it cannot be combined with --probe-only or --check-template")
    if args.data is None or args.adapter is None:
        data, adapter = default_paths(args.base)
        args.data = args.data if args.data is not None else data
        args.adapter = args.adapter if args.adapter is not None else adapter
        if args.adapter is None:
            ap.error("configs/local_models.yaml names no reader_conditions.lora.adapter; pass --adapter")
    for name, value in (("--adapter", args.adapter), ("--out", args.out)):   # never write next to the evaluation data
        if value and Path(value).parts[:1] == ("eval",):
            ap.error(f"{name} {value!r} points into eval/ (evaluation requests and judgments are read-only)")
    return args


def accept_checkpoint(args, lora_cfg: dict, out_dir: Path) -> int:
    """A run stopped before its last iteration (e.g. by the monitor): make its last saved checkpoint the adapter and
    record that honestly. No model is loaded. The adapter folder must hold the checkpoint and adapter_config.json."""
    adapter, ckpt = Path(args.adapter), Path(args.accept_checkpoint)
    if not ckpt.is_file() or not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"{ckpt} or {adapter / 'adapter_config.json'} is missing")
    if args.iters_done is None or not 0 < args.iters_done <= lora_cfg["iters"]:
        raise SystemExit(f"--iters-done must be between 1 and {lora_cfg['iters']}")
    final = adapter / "adapters.safetensors"
    if ckpt.resolve() != final.resolve():
        final.write_bytes(ckpt.read_bytes())
    layers = adapter_layer_check(final, lora_cfg["model"])
    if layers.get("ok") is False:
        raise SystemExit(f"{final}: {describe_layers(layers)}")
    ident = base_identity(args.base, lora_cfg["model"])
    accum = int(lora_cfg.get("grad_accumulation_steps", 1))
    log = adapter / "train.log"
    val = parse_train_output(log.read_text().splitlines())["val_losses"] if log.exists() else []
    meta = {"adapter": args.adapter, "base_key": args.base, "base": f"{ident['base_repo']}@{ident['base_revision'] or 'unknown'}",
            **ident, "data": args.data, "data_sha256": data_hashes(args.data), "keys": lora_cfg["lora_parameters"].get("keys", "auto"),
            "config": lora_cfg, "layers": layers, "adapter_sha256": file_sha256(final), "versions": versions(), "git": git_info(),
            "early_stop": {"checkpoint": ckpt.name, "iters_done": args.iters_done, "iters_planned": lora_cfg["iters"],
                           "optimizer_steps_done": args.iters_done // accum, "optimizer_steps_planned": lora_cfg["iters"] // accum,
                           "val_losses_of_last_run": val,
                           "note": "the run was stopped before its last iteration; this checkpoint is the adapter"},
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (adapter / "train_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    rec = write_record(out_dir, f"train_{adapter.name}.json", {"kind": "train", "status": "accepted_checkpoint", **meta})
    print(f"accepted {ckpt.name} as {final} ({args.iters_done} of {lora_cfg['iters']} iterations; {describe_layers(layers)})\n"
          f"record: {rel(rec)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        lora_cfg = build_config(args.base, args.data, args.adapter)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    out_dir = RESULTS / args.out
    if args.accept_checkpoint:
        return accept_checkpoint(args, lora_cfg, out_dir)
    resume = None
    if args.resume_from:
        ckpt = Path(args.resume_from)
        if not ckpt.is_file():
            raise SystemExit(f"{ckpt}: no such checkpoint")
        try:
            lora_cfg, resume = resume_config(lora_cfg, ckpt, Path(args.adapter))
        except ValueError as e:
            raise SystemExit(str(e)) from e
        resume["checkpoint_sha256"] = file_sha256(ckpt)
    if args.dry_run:
        print_plan(args, lora_cfg)
        if resume:
            print(f"# resume: {resume['iters_done']} of {resume['iters_total']} iterations done; "
                  f"{resume['iters_remaining']} to go from {resume['checkpoint']} (kept as {resume['kept_as']})")
        return 0
    if args.check_template:
        return 0 if run_template_check(args.base, args.data, out_dir) else 1
    adapter, name = Path(args.adapter), Path(args.adapter).name
    if resume is None and not args.probe_only:
        check_adapter_dir(adapter, args.force)
    if args.base and (problems := check_base_files(args.base)):
        raise SystemExit(f"{args.base}: pinned MLX files not ready: {'; '.join(problems[:4])}")
    guard_machine()
    probe = None
    if args.probe is not None:
        probe = run_probe(lora_cfg, args.probe, args.data, args.base, name, out_dir)
        rec = write_record(out_dir, f"probe_{name}.json", probe)
        print(f"\nprobe: {probe['iters']} iterations on the {probe['rows']['train']} longest rows in {probe['wall_time_s']} s "
              f"(exit {probe['returncode']}); {describe_memory(probe['memory'])}; {describe_layers(probe['layers'])}\n"
              f"probe {'OK' if probe['ok'] else 'FAILED'}: {probe['reason']} ({rel(rec)})")
        if not probe["ok"]:
            raise SystemExit(f"refusing the full run: {probe['reason']}")
        if args.probe_only:
            return 0
        guard_machine(need_gb=probe["memory"]["peak_gb"])
    adapter.mkdir(parents=True, exist_ok=True)
    if resume:                                   # keep the checkpoint under a name the clean-up never removes
        kept = Path(resume["kept_as"])
        if Path(resume["checkpoint"]).resolve() != kept.resolve():
            kept.write_bytes(Path(resume["checkpoint"]).read_bytes())
        if file_sha256(kept) != resume["checkpoint_sha256"]:
            raise SystemExit(f"copy of the checkpoint {kept} does not match its source")
    if (args.force or resume) and (removed := clear_adapter_artefacts(adapter)):
        print(f"{'--resume-from' if resume else '--force'}: removed {len(removed)} files of the earlier run from {adapter}")
    cfg_path = adapter / "lora_config.yaml"
    cfg_path.write_text(yaml.safe_dump(lora_cfg))
    run = run_training(cfg_path, f"train_{name}_{time.strftime('%Y%m%d_%H%M%S')}", adapter / "train.log", out_dir,
                       offline=args.base is not None)
    trained = run["returncode"] == 0 and not run["aborted"]
    layers = adapter_layer_check(adapter / "adapters.safetensors", lora_cfg["model"]) if trained else None
    ident = base_identity(args.base, lora_cfg["model"])
    meta = {"adapter": args.adapter, "base_key": args.base, "base": f"{ident['base_repo']}@{ident['base_revision'] or 'unknown'}",
            **ident, "data": args.data, "data_sha256": data_hashes(args.data),
            "keys": lora_cfg["lora_parameters"].get("keys", "auto"), "trainable_parameters": run["trainable_parameters"],
            "val_losses": run["val_losses"], "train_losses": run["train_losses"], "wall_time_s": run["wall_time_s"],
            "peak_memory": run["memory"], "mlx_peak_mem_gb": run["mlx_peak_mem_gb"], "monitor": run["monitor"],
            "returncode": run["returncode"], "aborted": run["aborted"], "versions": versions(), "git": git_info(),
            "layers": layers, "config": lora_cfg, "run_id": run["run_id"], "log": run["log"],
            "probe": {k: probe[k] for k in ("run_id", "iters", "rows", "ok", "reason", "memory", "wall_time_s")} if probe else None,
            "resumed": resume, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    status = ("aborted" if run["aborted"] else "failed" if run["returncode"] != 0
              else "layers_missing" if layers and layers.get("ok") is False else "ok")
    if trained:
        (adapter / "train_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    rec = write_record(out_dir, f"train_{name}.json", {"kind": "train", "status": status, **meta})
    vl = run["val_losses"]
    print(f"\n{status}: {args.adapter} in {run['wall_time_s']} s (exit {run['returncode']})"
          + (f"; monitor abort: {run['aborted']}" if run["aborted"] else "")
          + f"\n{run['trainable_parameters'] or 'Trainable parameters: not reported'}"
          + (f"; validation loss {vl[0]['val_loss']} (iter {vl[0]['iter']}) -> {vl[-1]['val_loss']} (iter {vl[-1]['iter']})" if vl else "")
          + f"\n{describe_memory(run['memory'])}; {describe_layers(layers)}\nrecord: {rel(rec)}")
    if trained and (cool := load("local_models").get("safety", {}).get("cooldown", {}).get("after_training_s")):
        print(f"cool down {cool} s before timed runs (configs/local_models.yaml safety.cooldown.after_training_s)")
    if run["aborted"]:
        return 3
    if run["returncode"] != 0:
        return run["returncode"] if run["returncode"] > 0 else 1
    return 4 if status == "layers_missing" else 0


if __name__ == "__main__":
    sys.exit(main())
