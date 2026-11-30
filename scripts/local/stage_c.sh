#!/bin/bash
# Round 6, Stage C: the chosen local reader and writer on the 90 evaluation requests - run once, after the Stage B
# decisions (results/round_6/stage_b/*_decision.json) and with configs/local_models.yaml round6.systems filled in:
#   M6_r      chosen reader + the M2 writer        M6_final  chosen reader + chosen writer
#
#   scripts/local/stage_c.sh <reader_key> <reader_condition> <writer_key> [extra reader conditions ...]
#   e.g. scripts/local/stage_c.sh q35_4b lora q35_2b fs_json
#
# Each model session runs under scripts/local/serve.py (pre-flight, resource monitor, servers always stopped), one
# session at a time with the configured cool-down between them. Local runs go to results/round_6/parts/<name>/ without
# judging and with fresh model calls (no extraction cache, so the latencies are real); the merge re-scores every system on one judged pool (Claude judge, cached in eval/qrels/), then the
# explanations are judged, the stress test is run and the pre-registered adoption rules are applied.
set -euo pipefail
cd "$(dirname "$0")/../.."
R=$1; C=$2; W=$3; shift 3; EXTRA=("$@")
PY=.venv/bin/python
COOL=$($PY -c "from toyrec.config import load; print(load('local_models')['safety']['cooldown']['between_models_s'])")
[ -e logs/local_servers/ABORT ] && { echo "ABORT marker present - not starting"; exit 1; }

reader_spec() {   # serve.py spec of a reader condition: reader:key:format:quant[:adapter]
  $PY -c "
from toyrec.config import load
c = dict(load('local_models')['reader_conditions']['$2'])
print(':'.join(['reader', '$1', c['format'], c['quant'], (c.get('adapter') or '').format(key='$1')]).rstrip(':'))"
}
session() {       # session <part> <systems> <serve specs...>: one supervised run, then the cool-down
  local part=$1 systems=$2; shift 2
  local args=(); for s in "$@"; do args+=(--serve "$s"); done
  echo "== $part: $systems ($*) $(date +%H:%M:%S)"
  caffeinate -i -s $PY scripts/local/serve.py "${args[@]}" --out round_6/stage_c -- \
    $PY scripts/evaluation/run_eval.py --round "round_6/parts/$part" --systems "$systems" --no-judge --no-extract-cache
  sleep "$COOL"
}

RSPEC=$(reader_spec "$R" "$C"); WSPEC="writer:$W:gguf:q4_k_m"
READERS="M6_${R}_${C}_ret"; PARTS="round_6/parts/reader"
session reader "M6_${R}_${C}_ret" "$RSPEC"
for X in "${EXTRA[@]:-}"; do
  [ -z "$X" ] && continue
  session "reader_$X" "M6_${R}_${X}_ret" "$(reader_spec "$R" "$X")"
  READERS="$READERS,M6_${R}_${X}_ret"; PARTS="$PARTS,round_6/parts/reader_$X"
done
session writer "M6w_$W" "$WSPEC"
session r "M6_r" "$RSPEC"
echo "== final: M6_final + stress ($RSPEC $WSPEC) $(date +%H:%M:%S)"
caffeinate -i -s $PY scripts/local/serve.py --serve "$RSPEC" --serve "$WSPEC" --out round_6/stage_c -- bash -c "
  $PY scripts/evaluation/run_eval.py --round round_6/parts/final --systems M6_final --no-judge --no-extract-cache &&
  $PY scripts/evaluation/stress_test.py --round round_6/parts/final --systems M6_final"
sleep "$COOL"
$PY scripts/evaluation/stress_test.py --round round_6/parts/m2 --systems M_slm_final      # the reference, in-process

echo "== merge and relevance judging $(date +%H:%M:%S)"
ALL="B0_bm25,M_rules_final,M_slm_final,L_llm_final,$READERS,M6w_$W,M6_r,M6_final"
$PY scripts/evaluation/run_eval.py --round round_6/stage_c --systems "$ALL" --ref M_slm_final \
  --reuse-from "$PARTS,round_6/parts/writer,round_6/parts/r,round_6/parts/final,round_final"
$PY -c "
import pandas as pd
pd.concat([pd.read_csv('results/round_6/parts/m2/stress.csv'), pd.read_csv('results/round_6/parts/final/stress.csv')]
          ).to_csv('results/round_6/stage_c/stress.csv', index=False)"

echo "== explanation judging (three shards in parallel) $(date +%H:%M:%S)"
$PY scripts/evaluation/eval_explanations.py --round round_6/stage_c --systems "M_slm_final,L_llm_final" --tag ref &
$PY scripts/evaluation/eval_explanations.py --round round_6/stage_c --systems "M6w_$W" --tag writer &
$PY scripts/evaluation/eval_explanations.py --round round_6/stage_c --systems "M6_r,M6_final" --tag pipeline &
wait
$PY scripts/evaluation/eval_explanations.py --round round_6/stage_c --merge

$PY scripts/evaluation/round6_decide.py final --reader "M6_${R}_${C}_ret" --writer "M6w_$W" --pipeline M6_final
echo "Stage C done $(date +%H:%M:%S)"
