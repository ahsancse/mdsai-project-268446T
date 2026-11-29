# Scripts

Command-line entry points, grouped by stage. The reusable logic lives in `src/toyrec/`; these scripts wire it to data
and results. `reproduce.sh` (repository root) runs them in order. Settings come from `configs/`.

## `data/` - build the research dataset
| Script | What it does | Input -> output |
|---|---|---|
| `01_download.py` | downloads the 5-core interaction file and product metadata | Hugging Face -> `data/raw/` |
| `02_build_products.py` | product table with parsed ages, prices, details | `data/raw/` -> `data/interim/products_5core.parquet` |
| `03_stream_reviews.py` | streams the 7.3 GB review dump, keeps 5-core rows | Hugging Face -> `data/interim/reviews_5core/` |
| `04_build_research_subset.py` | children's scope, quality filters, review cap, review budget, splits | `data/interim/` -> `data/processed/` |
| `05_eda_report.py` | data card and overview figures | `data/processed/` -> `docs/data/` |
| `06_map_lamaa_categories.py` | maps products to Lamaa World store categories | `data/processed/` -> `products_lamaa_map.csv` |
| `run_all.sh` | runs 01-06 | |

## `training_data/` - training data for the small request reader
| Script | What it does | Output |
|---|---|---|
| `make_extractor_data.py` | template requests built from catalogue attributes (labels known by construction) | `data/extractor*/` |
| `paraphrase_extractor_data.py` | rewrites a share of them in natural parent language with the cloud LLM; fact-checked | in place |
| `distill_extractor_data.py` | the cloud LLM writes and labels realistic requests seeded by catalogue products | `data/extractor_distil/` |
| `relabel_distilled.py` | relabels the distilled requests with the current label guide | `data/extractor_distil_v*/` |
All four run a phrase-level leakage check against the evaluation requests (`src/toyrec/eval/leakage.py`).

## `training/`
| Script | What it does | Output |
|---|---|---|
| `train_extractor.py` | LoRA fine-tuning of Qwen2.5-0.5B with MLX (`configs/extractor.yaml`) | `models/<adapter>/` |

## `evaluation/` - produce the numbers
| Script | What it does | Output |
|---|---|---|
| `run_eval.py` | runs named systems (`src/toyrec/systems.py`) on the 90 requests, judges the pooled top-10, computes metrics, CIs and paired tests | `results/<round>/` |
| `eval_explanations.py` | unsupported-claim rates of explanations (raw, shown, no-evidence ablation); shards + `--merge` | `explanations_eval.csv`, `explanations_summary.csv` |
| `eval_gates.py` | re-gates stored explanations offline (rule check, constraint rule, NLI) | `gates_eval.csv`, `gates_summary.csv` |
| `rescore_grounding.py` | recomputes grounding tables from one judgment-cache snapshot; judge test-retest | rescored tables |
| `stress_test.py` | adversarial inputs; reports "no exception" and "behaved as expected" separately | `stress.csv` |
| `judge_audit_stats.py` | agreement between the relevance judge and blind double annotation | `results/judge_audit/` |

## `reports/` - documents and figures (read result files only; no number is typed by hand)
| Script | What it does | Output |
|---|---|---|
| `make_summary.py` | final comparison, RQ tables, ablations, error analysis | `results/summary.md` |
| `update_readme_results.py` | the results block of the README | `README.md` |
| `make_figures.py` | result figures | `results/figures/` |
| `make_architecture_figure.py` | system architecture diagram | `docs/figures/architecture.png` |
| `cost_report.py` | API spend by role, per-request cost, dependency risks | `docs/cost_and_dependencies.md` |
| `compare_requests_training.py` | evaluation requests vs training data | `docs/data/requests_vs_training.md` |
