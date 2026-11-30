#!/bin/bash
# Round 6, Stage C: the chosen local reader and writer on the 90 evaluation requests - run once, after the Stage B
# decisions (results/round_6/stage_b/*_decision.json) and with configs/local_models.yaml round6.systems filled in:
#   M6_r      chosen reader + the M2 writer        M6_final  chosen reader + chosen writer
#
#   scripts/local/stage_c.sh <reader_key> <reader_condition> <writer_key> [extra reader conditions ...]
#   e.g. scripts/local/stage_c.sh q35_4b lora q35_2b fs_json
#
# Restartable: a session whose result file exists is skipped, so a stopped run (e.g. the monitor stopping on battery
# power) continues where it was. Each model session runs under scripts/local/serve.py (pre-flight, resource monitor, servers always stopped), one
# session at a time with the configured cool-down between them. Local runs go to results/round_6/parts/<name>/ without
# judging and with fresh model calls (no extraction cache, so the latencies are real); the merge re-scores every system on one judged pool (Claude judge, cached in eval/qrels/), then the
# explanations are judged, the stress test is run and the pre-registered adoption rules are applied.
#
# The same sessions on the held-out test set (each system once; no stress test, no adoption decision - those are
# pre-registered on the development requests):
#   SPLIT=test scripts/local/stage_c.sh <reader_key> <reader_condition> <writer_key> [extra reader conditions ...]
# which writes results/round_test/parts/ and results/round_test/final/ and also runs the M2 pipeline in-process;
# the keyword baseline, rules + template and the large-model version come from results/round_test/parts/cloud.
set -euo pipefail
cd "$(dirname "$0")/../.."
R=$1; C=$2; W=$3; shift 3; EXTRA=("$@")
PY=.venv/bin/python
SPLIT=${SPLIT:-dev}
if [ "$SPLIT" = test ]; then BASE=round_test; MERGED=round_test/final; else BASE=round_6; MERGED=round_6/stage_c; fi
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
  if [ -f "results/$BASE/parts/$part/per_query.csv" ]; then echo "== $part: already run - skipped"; return 0; fi
  local args=(); for s in "$@"; do args+=(--serve "$s"); done
  echo "== $part: $systems ($*) $(date +%H:%M:%S)"
  caffeinate -i -s $PY scripts/local/serve.py "${args[@]}" --out round_6/stage_c -- \
    $PY scripts/evaluation/run_eval.py --split "$SPLIT" --round "$BASE/parts/$part" --systems "$systems" --no-judge --no-extract-cache
  sleep "$COOL"
}

RSPEC=$(reader_spec "$R" "$C"); WSPEC="writer:$W:gguf:q4_k_m"
READERS="M6_${R}_${C}_ret"; PARTS="$BASE/parts/reader"
session reader "M6_${R}_${C}_ret" "$RSPEC"
for X in "${EXTRA[@]:-}"; do
  [ -z "$X" ] && continue
  session "reader_$X" "M6_${R}_${X}_ret" "$(reader_spec "$R" "$X")"
  READERS="$READERS,M6_${R}_${X}_ret"; PARTS="$PARTS,$BASE/parts/reader_$X"
done
session writer "M6w_$W" "$WSPEC"
session r "M6_r" "$RSPEC"
if [ "$SPLIT" = dev ] && [ ! -f "results/$BASE/parts/r/stress.csv" ]; then   # stress test of the new reader in the M2 pipeline
  caffeinate -i -s $PY scripts/local/serve.py --serve "$RSPEC" --out round_6/stage_c -- \
    $PY scripts/evaluation/stress_test.py --round "$BASE/parts/r" --systems M6_r
  sleep "$COOL"
fi
echo "== final: M6_final ($RSPEC $WSPEC) $(date +%H:%M:%S)"
STRESS=""; [ "$SPLIT" = dev ] && STRESS="&& $PY scripts/evaluation/stress_test.py --round $BASE/parts/final --systems M6_final"
FINAL=M6_final; FPART=",$BASE/parts/final"
if [ "${SKIP_FINAL:-0}" = 1 ]; then
  # reader and writer servers together put this machine under memory pressure in the development run
  # (monitor stop, 2026-11-30), and the writer was not adopted, so the combined system is not run
  echo "== final: skipped (SKIP_FINAL=1)"; FINAL=""; FPART=""
elif [ -f "results/$BASE/parts/final/per_query.csv" ] && { [ "$SPLIT" != dev ] || [ -f "results/$BASE/parts/final/stress.csv" ]; }; then
  echo "== final: already run - skipped"
elif [ -e logs/local_servers/ABORT ]; then
  echo "ABORT marker present - not starting"; exit 1
elif ! caffeinate -i -s $PY scripts/local/serve.py --serve "$RSPEC" --serve "$WSPEC" --out round_6/stage_c -- bash -c "
  $PY scripts/evaluation/run_eval.py --split $SPLIT --round $BASE/parts/final --systems M6_final --no-judge --no-extract-cache $STRESS"; then
  # e.g. the pre-flight refuses the second server (not enough free memory for both models): reported, not forced
  echo "!! M6_final could not be run (reader and writer servers together) - continuing without it"
  FINAL=""; FPART=""
fi
sleep "$COOL"
ALL="B0_bm25,M_rules_final,M_slm_final,L_llm_final,$READERS,M6w_$W,M6_r${FINAL:+,$FINAL}"
if [ "$SPLIT" = dev ]; then
  [ -f results/round_6/parts/m2/stress.csv ] || $PY scripts/evaluation/stress_test.py --round round_6/parts/m2 --systems M_slm_final   # the reference, in-process
  REUSE="$PARTS,$BASE/parts/writer,$BASE/parts/r$FPART,round_final"
else
  [ -f results/round_test/parts/m2/per_query.csv ] || $PY scripts/evaluation/run_eval.py --split test --round round_test/parts/m2 --systems M_slm_final --no-judge --no-extract-cache
  REUSE="$PARTS,$BASE/parts/writer,$BASE/parts/r$FPART,round_test/parts/m2,round_test/parts/cloud"
fi

echo "== merge and relevance judging $(date +%H:%M:%S)"
$PY scripts/evaluation/run_eval.py --split "$SPLIT" --round "$MERGED" --systems "$ALL" --ref M_slm_final \
  --pairs "M_rules_final:M_slm_final,L_llm_final:M6_r" --reuse-from "$REUSE"
if [ "$SPLIT" = dev ]; then
  $PY -c "
import pandas as pd, pathlib
parts = [p for p in ('results/round_6/parts/m2/stress.csv', 'results/round_6/parts/r/stress.csv', 'results/round_6/parts/final/stress.csv') if pathlib.Path(p).exists()]
pd.concat([pd.read_csv(p) for p in parts]).to_csv('results/round_6/stage_c/stress.csv', index=False)"
fi

echo "== explanation judging (three shards in parallel) $(date +%H:%M:%S)"
$PY scripts/evaluation/eval_explanations.py --split "$SPLIT" --round "$MERGED" --systems "M_slm_final,L_llm_final" --tag ref &
$PY scripts/evaluation/eval_explanations.py --split "$SPLIT" --round "$MERGED" --systems "M6w_$W" --tag writer &
$PY scripts/evaluation/eval_explanations.py --split "$SPLIT" --round "$MERGED" --systems "M6_r${FINAL:+,$FINAL}" --tag pipeline &
wait
$PY scripts/evaluation/eval_explanations.py --split "$SPLIT" --round "$MERGED" --merge

if [ "$SPLIT" = dev ]; then
  $PY scripts/evaluation/round6_decide.py final --reader "M6_${R}_${C}_ret" --writer "M6w_$W" --pipeline "${FINAL:-M6_r}"
fi
echo "Stage C ($SPLIT) done $(date +%H:%M:%S)"
