#!/usr/bin/env bash
# Ordered commands behind the final Milestone 2 results (results/summary.md, results/figures/, docs/cost_and_dependencies.md,
# docs/data/requests_vs_training.md); earlier rounds' tables come from the stored results/round_*/ files. Needs data/amazon/processed (scripts/data/run_all.sh) and, for
# anything not already cached in eval/qrels/ and results/cache/, ANTHROPIC_API_KEY (comparison system and judges).
# Each round writes results/<round>/run_meta.json (git commit, models, prompt, writer settings).
set -euo pipefail
cd "$(dirname "$0")"
. .venv/bin/activate

# 1) Small-model reader: training labels (guide v3, cached in data/training/extractor_distil_v3) and the LoRA adapter (~5 min)
#    python scripts/training_data/relabel_distilled.py --src data/training/extractor_distil_clean --out data/training/extractor_distil_v3   # ~$2, optional
# (training refuses to overwrite an existing adapter; pass --force to retrain on purpose)
[ -f models/extractor_lora_distil_v3/adapters.safetensors ] || \
  python scripts/training/train_extractor.py --data data/training/extractor_distil_v3 --adapter models/extractor_lora_distil_v3

# 2) Round 5 writer comparison (committed results used the v2 reader/prompt - see results/round_5/run_meta.json;
#    set configs/extractor.yaml adapter=extractor_lora_distil_v2 and PROMPT_VERSION v2 to reproduce them exactly)
#    python scripts/evaluation/run_eval.py --round round_5 --systems B0_bm25,M_rules_final,M_slm_w05_v1,M_slm_w05_v2,M_slm_w15_v2,L_llm_final
#    python scripts/evaluation/eval_explanations.py --round round_5 --systems M_slm_w05_v1,M_slm_w05_v2,M_slm_w15_v2,L_llm_final,M_rules_final,B0_bm25 \
#        --ablation M_slm_w05_v1,M_slm_w15_v2,L_llm_final
python scripts/evaluation/eval_gates.py --round round_5          # offline re-gating of the stored round-5 outputs
python scripts/evaluation/rescore_grounding.py --round round_5   # one judgment-cache snapshot for all round-5 tables

# 3) Final round: final systems + error-analysis systems, explanations, stress test
python scripts/evaluation/run_eval.py --round round_final --ref M_slm_final \
  --systems B0_bm25,M_rules_final,M_slm_final,L_llm_final,M_slm_ret,L_llm_ret,O_gold_ret,X_slm_llmint_ret,X_llm_slmint_ret,M_slm_ret_demote
python scripts/evaluation/eval_explanations.py --round round_final --systems M_slm_final,L_llm_final,M_rules_final,B0_bm25
python scripts/evaluation/rescore_grounding.py --round round_final
python scripts/evaluation/stress_test.py --round round_final --systems M_rules_final,M_slm_final,L_llm_final

# 4) Reports and figures
python scripts/evaluation/judge_audit_stats.py
python scripts/reports/make_summary.py --round round_final --expl-round round_5
python scripts/reports/make_figures.py --final round_final --expl round_5
python scripts/reports/cost_report.py --final round_final
python scripts/reports/compare_requests_training.py --train data/training/extractor_distil_v3

# Working system (final/chat-system): start the chat assistant, then test it through its API in a second terminal.
#   final/chat-system/run_chat.sh                                   # pre-flight, model server, http://127.0.0.1:8000
#   python scripts/evaluation/system_eval.py                        # -> results/system/<system>/ (local-context requests)
#   DATASET=amazon final/chat-system/run_chat.sh
#   TOYREC_DATASET=amazon python scripts/evaluation/system_eval.py --split test --parts requests,concurrency

# Later rounds (not re-run by this script; each is restartable and reuses the cached judgments in eval/qrels/):
#   python scripts/training/train_extractor.py --base q35_4b                 # fine-tuned Qwen3.5-4B reader (about 3 h)
#   python scripts/evaluation/local_screen.py ...; python scripts/evaluation/round6_decide.py reader|writer|quant|final
#   scripts/local/stage_c.sh q35_4b lora q35_2b fs_json                      # model selection run -> results/round_6/stage_c
#   SPLIT=test scripts/local/stage_c.sh q35_4b lora q35_2b fs_json           # held-out test set   -> results/round_test/final
#   python scripts/training_data/translate_extractor_data.py                 # Sinhala and Singlish training rows
#   scripts/local_data/run_local_study.sh q35_4b lora                        # local-context study -> results/round_local/final
# Details: docs/iterations/round_6.md, round_7.md and docs/methodology.md.
