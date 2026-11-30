#!/bin/bash
# The four-system comparison on the local-context dataset (TOYREC_DATASET=local; requests: eval/queries/lamaa_requests.jsonl
# in Sinhala, Singlish and Sri Lankan English). Restartable: a session whose result file exists is skipped.
#
#   scripts/local_data/run_local_study.sh <new_reader_key> <new_reader_condition>
#
# Systems: keyword baseline, rules + template and the large-model version (results/round_local/parts/cloud, API / CPU
# only); the small-model pipeline as built on the Amazon data (M_slm_final); the same pipeline with the reader
# retrained on Sinhala and Singlish rows (M_slm_si_final); the round-6 reader in the same pipeline (M6_r). Local-model
# sessions run under scripts/local/serve.py (pre-flight, resource monitor), one at a time. Then one judged pool
# (Claude judge), explanation judging and paired tests against M_slm_final -> results/round_local/final/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export TOYREC_DATASET=local
R=$1; C=$2
PY=.venv/bin/python
COOL=$($PY -c "from toyrec.config import load; print(load('local_models')['safety']['cooldown']['between_models_s'])")
[ -e logs/local_servers/ABORT ] && { echo "ABORT marker present - not starting"; exit 1; }
RSPEC=$($PY -c "
from toyrec.config import load
c = dict(load('local_models')['reader_conditions']['$C'])
print(':'.join(['reader', '$R', c['format'], c['quant'], (c.get('adapter') or '').format(key='$R')]).rstrip(':'))")
run() { $PY scripts/evaluation/run_eval.py --split lamaa --round "round_local/parts/$1" --systems "$2" --no-judge --no-extract-cache; }
done_part() { [ -f "results/round_local/parts/$1/per_query.csv" ]; }

done_part m2 || run m2 M_slm_final
sleep "$COOL"
done_part si || caffeinate -i -s $PY scripts/local/serve.py --serve reader:q25_0p5b:mlx:4bit:extractor_lora_distil_v4_si --out round_local -- \
  $PY scripts/evaluation/run_eval.py --split lamaa --round round_local/parts/si --systems M_slm_si_final --no-judge --no-extract-cache
sleep "$COOL"
NEW=""
if done_part new || caffeinate -i -s $PY scripts/local/serve.py --serve "$RSPEC" --out round_local -- \
  $PY scripts/evaluation/run_eval.py --split lamaa --round round_local/parts/new --systems M6_r --no-judge --no-extract-cache; then NEW=",M6_r"; fi
sleep "$COOL"
PROMPTED=""                                        # exploratory: the same model prompted (few-shot + JSON grammar), reading only
if done_part prompted || caffeinate -i -s $PY scripts/local/serve.py --serve "reader:$R:gguf:q4_k_m" --out round_local -- \
  $PY scripts/evaluation/run_eval.py --split lamaa --round round_local/parts/prompted --systems "M6_${R}_fs_json_ret" --no-judge --no-extract-cache; then
  PROMPTED=",M6_${R}_fs_json_ret"; fi
[ -e logs/local_servers/ABORT ] && { echo "ABORT marker present - stopping before the merge"; exit 1; }

ALL="B0_bm25,M_rules_final,M_slm_final,M_slm_si_final${NEW}${PROMPTED},L_llm_final"
$PY scripts/evaluation/run_eval.py --split lamaa --round round_local/final --systems "$ALL" --ref M_slm_final \
  --pairs "M_rules_final:L_llm_final,M_slm_si_final:L_llm_final" \
  --reuse-from "round_local/parts/cloud,round_local/parts/m2,round_local/parts/si${NEW:+,round_local/parts/new}${PROMPTED:+,round_local/parts/prompted}"
$PY scripts/evaluation/eval_explanations.py --split lamaa --round round_local/final --systems "M_slm_final,M_slm_si_final" --tag small &
$PY scripts/evaluation/eval_explanations.py --split lamaa --round round_local/final --systems "L_llm_final${NEW}" --tag other &
wait
$PY scripts/evaluation/eval_explanations.py --split lamaa --round round_local/final --merge
echo "local study done $(date +%H:%M:%S)"
