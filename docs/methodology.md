# Methodology and engineering workflow

How the project was carried out, step by step, for the two datasets. Each step names the code that does it, what it
writes and where to look at the result. Commands run from the repository root with the project environment
(`uv venv --python 3.11 && uv pip install -r requirements-lock.txt && uv pip install -e .`); every threshold is in
`configs/*.yaml` and the seed is 42.

![Data engineering pipeline](../architecture/02_data_engineering_pipeline.png)

## 1 Data engineering

| | Amazon research dataset | Lamaa World local-context dataset |
|---|---|---|
| Source | Amazon Reviews'23, Toys_and_Games (McAuley Lab): 5-core interactions, product metadata, review text | the store's product catalogue export and one month of WhatsApp conversation exports |
| Code | `scripts/data/01_download.py` ... `06_map_lamaa_categories.py` (`scripts/data/run_all.sh`), `configs/data.yaml` | `scripts/lamaa/01_parse_chats.py` (parsing, anonymisation), `scripts/local_data/build_local_dataset.py` (`profile`, `catalogue`, `reviews`, `build`) |
| Steps | ingest → de-duplicate → clean reviews → clean products → parse age, price, pieces → children's scope → evidence depth 15-20 → stratified sample → split | parse → anonymise → language profile → clean catalogue → enrich and extend → review table → validate and freeze |
| Output | `data/amazon/processed/{products,reviews,interactions}.parquet`, `stats.json` (33,952 products, 648,752 reviews) | `data/local/processed/{products,reviews}.parquet`, `stats.json` (598 products, 10,410 reviews), `data/local/style_profile.json` |
| Notebook | [`01_amazon_data_engineering.ipynb`](../notebooks/01_amazon_data_engineering.ipynb) | [`03_lamaa_data_engineering.ipynb`](../notebooks/03_lamaa_data_engineering.ipynb) |
| Documentation | [`data/README.md`](../data/README.md), [data card](data/data_card.md) | [evaluation sets and local dataset card](data/evaluation_sets_card.md) |

Both datasets have the same tables and columns, so every later step runs on either one: `TOYREC_DATASET=amazon`
(default) or `TOYREC_DATASET=local`.

## 2 Exploratory data analysis

| | Amazon | Lamaa World |
|---|---|---|
| Notebook (executed) | [`02_amazon_eda.ipynb`](../notebooks/02_amazon_eda.ipynb) | [`04_lamaa_eda.ipynb`](../notebooks/04_lamaa_eda.ipynb) |
| Figures | `docs/data/figures/` | `docs/data/figures/local/` |
| Design decisions it led to | age as a hard filter; unknown prices pass the budget filter and are measured; ranking by request and content, not rating | local-language reader training; language is the main test, not data completeness |

## 3 Training data for the request reader

![Training and fine-tuning pipeline](../architecture/03_model_training_and_finetuning_pipeline.png)

| Step | Code | Output |
|---|---|---|
| Template requests with known forms | `scripts/training_data/make_extractor_data.py` | `data/training/extractor*/` |
| Paraphrases | `paraphrase_extractor_data.py` | `data/training/extractor_v2/`, `_v3/` |
| Distillation: realistic requests written and labelled by a large model | `distill_extractor_data.py` | `data/training/extractor_distil/` |
| Relabelling with the final label guide | `relabel_distilled.py` | `data/training/extractor_distil_v3/` (final: 4,485 + 498 rows) |
| Sinhala and Singlish rows | `translate_extractor_data.py` | `data/training/extractor_distil_v4_si/` (+ 810 rows) |
| Leakage check against the evaluation requests | `src/toyrec/eval/leakage.py` (called by every script above) | [`docs/data/requests_vs_training.md`](data/requests_vs_training.md) |

## 4 Fine-tuning

```bash
python scripts/local/preflight.py                      # hardware safety check before any local-model run
python scripts/training/train_extractor.py --data data/training/extractor_distil_v3 --adapter models/extractor_lora_distil_v3
python scripts/training/train_extractor.py --base q35_4b    # Qwen3.5-4B reader (micro-batches, gradient checkpointing)
```
LoRA rank 16, alpha 32, learning rate 2e-4, 1,000 optimiser steps on 4-bit weights with MLX (`configs/extractor.yaml`,
`configs/local_models.yaml`). Training records: `results/round_6/training/`.

## 5 Model selection

| Step | Code | Output |
|---|---|---|
| Pin and verify model files | `scripts/local/fetch_models.py` | `configs/local_model_pins.yaml` |
| Feasibility on the benchmark hardware (load, speed, memory) | `scripts/local/ladder.py`, `bench.py` | `results/round_6/stage_a/` |
| Screen readers and writers on development rows | `scripts/evaluation/local_screen.py` | `results/round_6/stage_b/` |
| Decision under rules fixed in advance (incl. quantisation check) | `scripts/evaluation/round6_decide.py`, `configs/local_models.yaml` (`decision:`) | `results/round_6/stage_b/*_decision.*`, `stage_c/adoption.json` |
| Report | - | [`docs/iterations/round_6.md`](iterations/round_6.md) |

## 6 Evaluation

![Evaluation methodology](../architecture/06_evaluation_methodology.png)

| Request set | Command | Results |
|---|---|---|
| Development (90) | `python scripts/evaluation/run_eval.py --round round_final --systems B0_bm25,M_rules_final,M_slm_final,L_llm_final --ref M_slm_final` | `results/round_final/`, `results/summary.md` |
| Held-out test (120) | `SPLIT=test scripts/local/stage_c.sh q35_4b lora q35_2b` | `results/round_test/final/` |
| Local context (90) | `scripts/local_data/run_local_study.sh q35_4b lora` | `results/round_local/final/` |
| Explanations (claim support) | `scripts/evaluation/eval_explanations.py`, `rescore_grounding.py`, `risk_coverage.py` | `explanations_*.csv`, `results/analysis/` |
| Quality checks | `judge_audit_stats.py`, `annotation_agreement.py`, `author_check_stats.py`, `stress_test.py` | `results/judge_audit/`, `results/test_set/` |

Systems are defined in `src/toyrec/systems.py`; request sets and gold forms are in `eval/queries/`; cached judgments
are in `eval/qrels/`.

## 7 Results, figures and documents

| What | Code | Output |
|---|---|---|
| Summary tables | `scripts/reports/make_summary.py` | `results/summary.md` |
| Figures | `scripts/reports/make_figures.py` | `results/figures/` |
| Cost report | `scripts/reports/cost_report.py` | [`docs/cost_and_dependencies.md`](cost_and_dependencies.md) |
| Results notebook | - | [`05_results_baseline_vs_improved.ipynb`](../notebooks/05_results_baseline_vs_improved.ipynb) |
| Round reports | - | [`docs/iterations/`](iterations/) (rounds 1-7) |
| Milestone 2 report, slides, video | - | [`milestone2-doc/`](../milestone2-doc/) |

## 8 Target deployment (next step)

![Target deployment](../architecture/05_deployment_aws_vllm_n8n.png)

The selected models will be served with vLLM on an AWS EC2 CPU instance behind a recommendation API, and connected to
the store's WhatsApp Business webhook through an n8n workflow. The pipeline's model client (`src/toyrec/local_llm.py`)
already uses the OpenAI-style chat interface that vLLM, llama.cpp and MLX servers expose.
