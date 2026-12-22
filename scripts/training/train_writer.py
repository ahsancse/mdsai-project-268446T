#!/usr/bin/env python
"""Fine-tune the explanation writer (round 8): LoRA on the 4-bit Qwen2.5-1.5B writer with mlx-lm, on the teacher
answers of data/training/writer_distil_v1 (chat-time prompt -> answer; the loss is on the answer only).

    python scripts/training/train_writer.py [--dry-run] [--force]
Settings: configs/explain.yaml (writer_train, finetuned_small_writer). The run is supervised by the resource monitor
and starts only after the hardware pre-flight (helpers shared with scripts/training/train_extractor.py). Writes
models/<adapter>/ (weights, lora_config.yaml, train.log, train_meta.json) and results/round_8/training/.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import yaml

from toyrec.config import MODELS, RESULTS, ROOT, load

_spec = importlib.util.spec_from_file_location("train_extractor", Path(__file__).with_name("train_extractor.py"))
te = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(te)


def build_config() -> dict:
    ex = load("explain")
    t, w = ex["writer_train"], ex["finetuned_small_writer"]
    accum = int(t["grad_accumulation_steps"])
    return {"model": w["slm_model"], "train": True, "data": str(ROOT / t["data"]), "adapter_path": str(MODELS / w["adapter"]),
            "fine_tune_type": "lora", "num_layers": -1, "batch_size": int(t["batch_size"]), "iters": int(t["optimizer_steps"]) * accum,
            "learning_rate": float(t["learning_rate"]), "max_seq_length": int(t["max_seq_length"]), "mask_prompt": True,
            "steps_per_report": 50 * accum, "steps_per_eval": 100 * accum, "val_batches": 25, "save_every": 200 * accum,
            "seed": int(t["seed"]), "grad_accumulation_steps": accum, "grad_checkpoint": True,
            "lora_parameters": {"rank": t["lora_rank"], "scale": t["lora_alpha"] / t["lora_rank"], "dropout": t["dropout"],
                                "keys": list(te.LEGACY_KEYS)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing adapter folder")
    args = ap.parse_args()
    cfg = build_config()
    adapter, data = Path(cfg["adapter_path"]), Path(cfg["data"])
    n = {s: sum(1 for _ in (data / f"{s}.jsonl").open()) for s in ("train", "valid")}
    print(yaml.safe_dump(cfg), f"rows: {n}")
    if args.dry_run:
        return 0
    if (adapter / "adapters.safetensors").exists() and not args.force:
        raise SystemExit(f"{adapter} exists (use --force to retrain)")
    te.guard_machine()
    adapter.mkdir(parents=True, exist_ok=True)
    if args.force:
        te.clear_adapter_artefacts(adapter)
    (adapter / "lora_config.yaml").write_text(yaml.safe_dump(cfg))
    out_dir = RESULTS / "round_8" / "training"
    run = te.run_training(adapter / "lora_config.yaml", f"train_{adapter.name}_{time.strftime('%Y%m%d_%H%M%S')}",
                          adapter / "train.log", out_dir, offline=False)
    ok = run["returncode"] == 0 and not run["aborted"] and (adapter / "adapters.safetensors").exists()
    meta = {"adapter": adapter.name, "ok": ok, "base_model": cfg["model"], "rows": n, "data": te.data_hashes(cfg["data"]),
            "config": cfg, "run": run, "adapter_sha256": te.file_sha256(adapter / "adapters.safetensors") if ok else None,
            "versions": te.versions(), "git": te.git_info()}
    (adapter / "train_meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    te.write_record(out_dir, f"train_{adapter.name}.json", meta)
    print(f"{'trained' if ok else 'FAILED'}: {adapter} in {run['wall_time_s']} s; {te.describe_memory(run['memory'])}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
