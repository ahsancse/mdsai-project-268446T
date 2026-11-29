#!/usr/bin/env python
"""Run a command while supervised local model servers are up (round 6); the servers always stop afterwards.

    python scripts/local/serve.py --serve reader:q35_2b:gguf:q4_k_m -- \
        .venv/bin/python scripts/evaluation/run_eval.py --round round_6/parts/q35_2b --systems M6_q35_2b_fs_json_ret --no-judge
    python scripts/local/serve.py --serve reader:q35_2b:mlx:4bit:extractor_lora_r6_q35_2b      # serve until Ctrl-C

A spec is role:model[:format[:quant[:adapter]]] (format gguf|mlx; quant q4_k_m|q8_0 for GGUF, 4bit for MLX).
At most 2 servers at once (configs/local_models.yaml safety.max_servers); every server is started only after its
pre-flight passes and is watched by the resource monitor. Resource summaries go to --out (default results/round_6/servers).
"""
from __future__ import annotations

import argparse
import contextlib
import signal
import subprocess
import sys
import time

from toyrec.config import RESULTS, load
from toyrec.local_llm import LocalFailure
from toyrec.local_serve import serving


def parse_spec(spec: str) -> dict:
    parts = spec.split(":")
    if len(parts) < 2:
        raise SystemExit(f"bad --serve spec {spec!r} (role:model[:format[:quant[:adapter]]])")
    role, key, fmt = parts[0], parts[1], parts[2] if len(parts) > 2 else "gguf"
    quant = parts[3] if len(parts) > 3 and parts[3] else ("q4_k_m" if fmt == "gguf" else "4bit")
    adapter = parts[4] if len(parts) > 4 and parts[4] else None
    return {"role": role, "key": key, "fmt": fmt, "quant": quant, "adapter": adapter}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="append", required=True, help="role:model[:format[:quant[:adapter]]]")
    ap.add_argument("--cpu", action="store_true", help="llama.cpp on CPU only (-ngl 0)")
    ap.add_argument("--out", default="round_6/servers", help="results/<out>/resources.jsonl")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command to run while the servers are up")
    args = ap.parse_args()
    specs = [parse_spec(s) for s in args.serve]
    if len(specs) > load("local_models")["safety"]["max_servers"]:
        raise SystemExit(f"at most {load('local_models')['safety']['max_servers']} servers at once")
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    out = RESULTS / args.out
    with contextlib.ExitStack() as stack:
        try:
            infos = [stack.enter_context(serving(s["role"], s["key"], s["fmt"], s["quant"], s["adapter"], cpu=args.cpu,
                                                 out_dir=out)) for s in specs]
        except LocalFailure as e:
            raise SystemExit(f"could not start safely: {e}") from e
        for i in infos:
            print(f"serving {i['role']}: {i['model_key']} ({i['format']} {i['quant']}{', ' + i['adapter'] if i['adapter'] else ''}) "
                  f"on 127.0.0.1:{i['port']} - loaded in {i.get('load_s')} s, estimate {i['estimate_gb']} GB")
        if cmd:
            code = subprocess.run(cmd).returncode
        else:
            print("Ctrl-C to stop")
            code = 0
            try:
                signal.pause()
            except KeyboardInterrupt:
                pass
        aborted = [i["monitor"].aborted for i in infos if i["monitor"].aborted]
    time.sleep(0.2)
    if aborted:
        print(f"MONITOR ABORT: {aborted}")
        sys.exit(3)
    sys.exit(code)


if __name__ == "__main__":
    main()
