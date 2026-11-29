#!/usr/bin/env python
"""Fine-tune the small extractor with LoRA (MLX) using configs/extractor.yaml.

    python scripts/training/train_extractor.py [--data data/extractor] [--adapter models/extractor_lora]
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import yaml

from toyrec.config import MODELS, ROOT, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "extractor"))
    ap.add_argument("--adapter", default=str(MODELS / "extractor_lora"))
    args = ap.parse_args()
    cfg = load("extractor")
    t = cfg["train"]
    lora_cfg = {
        "model": cfg["mlx_model"], "train": True, "data": args.data, "adapter_path": args.adapter,
        "fine_tune_type": "lora", "num_layers": -1, "batch_size": t["batch_size"], "iters": t["iters"],
        "learning_rate": t["learning_rate"], "max_seq_length": t["max_seq_length"], "mask_prompt": True,
        "steps_per_report": 50, "steps_per_eval": 100, "val_batches": -1, "save_every": 200, "seed": cfg["seed"],
        "lora_parameters": {"rank": t["lora_rank"], "scale": t["lora_alpha"] / t["lora_rank"], "dropout": t["dropout"],
                            "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]},
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / "extractor_lora_config.yaml"
    path.write_text(yaml.safe_dump(lora_cfg))
    sys.exit(subprocess.call([sys.executable, "-m", "mlx_lm", "lora", "-c", str(path)]))


if __name__ == "__main__":
    main()
