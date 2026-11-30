# Scripts

Command-line entry points, grouped by stage. The reusable logic lives in `src/toyrec/`; these scripts wire it to data
and results. `reproduce.sh` (repository root) runs them in order. Settings come from `configs/`.

## `data/` - build the research dataset
| Script | What it does | Input -> output |
|---|---|---|
| `01_download.py` | downloads the 5-core interaction file and product metadata | Hugging Face -> `data/amazon/raw/` |
| `02_build_products.py` | product table with parsed ages, prices, details | `data/amazon/raw/` -> `data/amazon/interim/products_5core.parquet` |
| `03_stream_reviews.py` | streams the 7.3 GB review dump, keeps 5-core rows | Hugging Face -> `data/amazon/interim/reviews_5core/` |
| `04_build_research_subset.py` | children's scope, quality filters, review cap, review budget, splits | `data/amazon/interim/` -> `data/amazon/processed/` |
| `05_eda_report.py` | data card and overview figures | `data/amazon/processed/` -> `docs/data/` |
| `06_map_lamaa_categories.py` | maps products to Lamaa World store categories | `data/amazon/processed/` -> `products_lamaa_map.csv` |
| `run_all.sh` | runs 01-06 | |

## `training_data/` - training data for the small request reader
| Script | What it does | Output |
|---|---|---|
| `make_extractor_data.py` | template requests built from catalogue attributes (labels known by construction) | `data/training/extractor*/` |
| `paraphrase_extractor_data.py` | rewrites a share of them in natural parent language with the cloud LLM; fact-checked | in place |
| `distill_extractor_data.py` | the cloud LLM writes and labels realistic requests seeded by catalogue products | `data/training/extractor_distil/` |
| `relabel_distilled.py` | relabels the distilled requests with the current label guide | `data/training/extractor_distil_v*/` |
All four run a phrase-level leakage check against the evaluation requests (`src/toyrec/eval/leakage.py`).

## `local/` - round 6: local open-weight models (llama.cpp / MLX), run safely on the laptop
Every script runs the hardware pre-flight first and supervises each server with the resource monitor
(`src/toyrec/local_monitor.py`); settings and safety thresholds are in `configs/local_models.yaml`, model pins in
`configs/local_model_pins.yaml`. Each script has `--dry-run`.
| Script | What it does | Output |
|---|---|---|
| `fetch_models.py` | resolves the candidate models to pinned revisions and checksums (`--resolve`), downloads and verifies them (`--download`, `--verify`) | `configs/local_model_pins.yaml`, `models/hf/` |
| `preflight.py` | the safety checks (power, swap, memory pressure, free memory for a model, wired limit, disk) | PASS / FAIL |
| `serve.py` | runs a command while supervised servers are up (127.0.0.1 only, one slot, context cap) | `results/<out>/resources.jsonl` |
| `ladder.py` | Stage A size ladder: loads models in order of size, detects GPU out-of-memory / hangs, CPU retry | `results/round_6/stage_a/ladder.json` |
| `stage_c.sh` | Stage C: the chosen reader and writer on the 90 requests, run once - supervised model sessions, merge on one judged pool, explanation judging, stress test, adoption rules | `results/round_6/parts/`, `results/round_6/stage_c/` |
| `bench.py` | Stage A speed, memory and energy (`llama-bench`, HTTP suite), server/in-process parity, determinism | `results/round_6/stage_a/` |

## `training/`
| Script | What it does | Output |
|---|---|---|
| `train_extractor.py` | LoRA fine-tuning with MLX (`configs/extractor.yaml`): the baseline Qwen2.5-0.5B by default; round 6 `--base <model>` trains a pinned newer base (every linear layer), with `--check-template`, a memory `--probe N` under the resource monitor and `--dry-run`; refuses to overwrite an adapter (`--force`) | `models/<adapter>/` (+ `lora_config.yaml`, `train_meta.json`) |

## `evaluation/` - produce the numbers
| Script | What it does | Output |
|---|---|---|
| `run_eval.py` | runs named systems (`src/toyrec/systems.py`) on the 90 requests, judges the pooled top-10, computes metrics, CIs and paired tests | `results/<round>/` |
| `eval_explanations.py` | unsupported-claim rates of explanations (raw, shown, no-evidence ablation); shards + `--merge` | `explanations_eval.csv`, `explanations_summary.csv` |
| `eval_gates.py` | re-gates stored explanations offline (rule check, constraint rule, NLI) | `gates_eval.csv`, `gates_summary.csv` |
| `rescore_grounding.py` | recomputes grounding tables from one judgment-cache snapshot; judge test-retest | rescored tables |
| `stress_test.py` | adversarial inputs; reports "no exception" and "behaved as expected" separately | `stress.csv` |
| `local_screen.py` | round 6 Stage B: screens local readers and writers on development data only (never the 90 requests) | `results/round_6/stage_b/` |
| `local_judge_study.py` | round 6 Stage D: agreement of local judges with the Claude judge (audit pairs, cached grades, claim support) | `results/round_6/stage_d/` |
| `round6_decide.py` | round 6: applies the pre-registered choice rules (`configs/local_models.yaml` `decision:`) to the Stage B summaries - eligibility, the chosen reader and writer, the LoRA shortlist | `results/round_6/stage_b/*_decision.{csv,json}` |
| `judge_audit_stats.py` | agreement between the relevance judge and blind double annotation | `results/judge_audit/` |

## `local_data/` and `lamaa/` - the local-context study (round 7)
| Script | What it does | Output |
|---|---|---|
| `lamaa/01_parse_chats.py` | parses the store's WhatsApp exports locally and masks personal data; the messages are used only for the language profile | `data/lamaa/` (gitignored) |
| `local_data/build_local_dataset.py` | language profile; store catalogue with modelled attributes, modelled local-market products and reviews; tables with the columns of the Amazon dataset | `data/local/` |
| `local_data/run_local_study.sh` | the system comparison on the local-context dataset (`TOYREC_DATASET=local`, `--split lamaa`) | `results/round_local/` |
| `local_data/english_regression.py` | checks that the reader retrained with Sinhala / Singlish rows keeps its English accuracy | `results/round_local/si_reader_english.csv` |
| `training_data/translate_extractor_data.py` | Sinhala and Singlish versions of training rows (fact- and leakage-checked) | `data/training/extractor_distil_v4_si/` |
| `evaluation/annotation_agreement.py` | agreement of the two annotators of the held-out and Lamaa-style request sets | `results/test_set/`, `results/local/` |
| `evaluation/author_check_stats.py` | the author's check of 100 test items (filled `eval/queries/author_check_sheet.xlsx`): agreement with the gold forms | `eval/queries/author_check.csv`, `results/test_set/author_check.json` |
| `evaluation/risk_coverage.py` | risk-coverage analysis of the explanation gates | `results/analysis/` |

## `reports/` - documents and figures (read result files only; no number is typed by hand)
| Script | What it does | Output |
|---|---|---|
| `make_summary.py` | final comparison, RQ tables, ablations, error analysis | `results/summary.md` |
| `make_figures.py` | result figures | `results/figures/` |
| `cost_report.py` | API spend by role, per-request cost, dependency risks | `docs/cost_and_dependencies.md` |
| `compare_requests_training.py` | evaluation requests vs training data | `docs/data/requests_vs_training.md` |
