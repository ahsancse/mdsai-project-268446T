#!/usr/bin/env python
"""Hardware-safety pre-flight for running a local model (round 6). Prints PASS/FAIL per check; exit 1 on any FAIL.

    python scripts/local/preflight.py                                   # machine state only
    python scripts/local/preflight.py --model q35_4b --format gguf --quant q4_k_m --role reader

Checks: AC power and battery level, low-power mode off, no thermal warning, GPU wired limit untouched, swap, memory
pressure, free memory for this model (file + KV allowance + overhead, plus a reserve that must stay free after loading), the model's
memory budget, free disk, and the role's port. Thresholds: configs/local_models.yaml (safety:).
"""
from __future__ import annotations

import argparse
import sys

from toyrec.local_monitor import preflight
from toyrec.local_serve import need_gb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--format", default="gguf", choices=["gguf", "mlx"])
    ap.add_argument("--quant", default="q4_k_m")
    ap.add_argument("--role", default="reader", choices=["reader", "writer", "judge"])
    ap.add_argument("--adapter", default=None)
    args = ap.parse_args()
    est = budget = None
    if args.model:
        est, budget = need_gb(args.model, args.format, args.quant if args.format == "gguf" else None, args.role, args.adapter)
    ok, checks = preflight(need_gb=est, budget_gb=budget)
    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'}  {c['check']:<28} {c['detail']}")
    print("PASS" if ok else "FAIL - do not start a model until every check passes (see llm-internals/notes/round6_runbook.md)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
