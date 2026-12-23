#!/bin/bash
# Start the Lamaa World chat assistant (natural chat, v2) on this machine: http://127.0.0.1:8000
#
#   final2/chat-system/run_chat.sh                 # local dataset: 0.5B reader trained for the local context (round 10)
#   SYSTEM=M6_r final2/chat-system/run_chat.sh     # the fine-tuned Qwen3.5-4B reader (default on the Amazon dataset)
#   SYSTEM=M10_final      final2/chat-system/run_chat.sh   # 0.5B reader trained with requests modelled for the local context (round 10)
#   SYSTEM=M_slm_si_final final2/chat-system/run_chat.sh   # 0.5B reader trained with Sinhala and Singlish rows
#   SYSTEM=M_slm_final    final2/chat-system/run_chat.sh   # 0.5B reader, in-process (no model server)
#   SYSTEM=M_rules_final  final2/chat-system/run_chat.sh   # no language model at all (rules + evidence template)
#   DATASET=amazon PORT=8001 final2/chat-system/run_chat.sh
#   WRITER=finetuned DATASET=amazon final2/chat-system/run_chat.sh   # fine-tuned writer (round 8), rule checks only
#   WRITER=model DATASET=amazon final2/chat-system/run_chat.sh   # demonstration: the base writer behind the three checks
#                                                         # (default in configs/chat.yaml: the evidence template)
#
# The reader of the first two systems runs on a local model server (MLX, 127.0.0.1 only). It is started through
# scripts/local/serve.py, which runs the hardware pre-flight (power, memory, swap), watches the machine while the
# server is up and always stops the server when the app exits.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export TOYREC_DATASET=${DATASET:-local}
# default reader: on the local dataset the 0.5B reader trained for the local context (adopted in round 10, confirmed on a
# fresh local test set); on the Amazon dataset the fine-tuned 4B reader
if [ "$TOYREC_DATASET" = "local" ]; then DEFAULT_SYSTEM=M10b_final; else DEFAULT_SYSTEM=M6_r; fi
export TOYREC_CHAT_SYSTEM=${SYSTEM:-$DEFAULT_SYSTEM}
PORT=${PORT:-8000}
export TOYREC_CHAT_WRITER=${WRITER:-}
APP=("$PY" -m uvicorn server:app --app-dir final2/chat-system --host 127.0.0.1 --port "$PORT" --log-level warning)
[ -e logs/local_servers/ABORT ] && { echo "ABORT marker present (logs/local_servers/ABORT) - not starting"; exit 1; }
case "$TOYREC_CHAT_SYSTEM" in
  M6_r)           SPEC="reader:q35_4b:mlx:4bit:extractor_lora_r6_q35_4b" ;;
  M_slm_si_final) SPEC="reader:q25_0p5b:mlx:4bit:extractor_lora_distil_v4_si" ;;
  M10_final)      SPEC="reader:q25_0p5b:mlx:4bit:extractor_lora_local_v5" ;;
  M10b_final)     SPEC="reader:q25_0p5b:mlx:4bit:extractor_lora_local_v5b" ;;
  *)              SPEC="" ;;
esac
echo "Lamaa World chat assistant: system $TOYREC_CHAT_SYSTEM on the $TOYREC_DATASET dataset -> http://127.0.0.1:$PORT"
if [ -n "$SPEC" ]; then
  exec caffeinate -i -s "$PY" scripts/local/serve.py --serve "$SPEC" --out system/servers -- "${APP[@]}"
else
  "$PY" scripts/local/preflight.py
  exec caffeinate -i -s "${APP[@]}"
fi
