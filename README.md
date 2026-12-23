# Small Language Models for Cost-Effective Toy Recommendation on Small-Business Hardware

**CS5998 Capstone (MDSAI) · Final submission · student 268446T**

Parents message [Lamaa World](https://lamaaworld.lk), an online toy store in Sri Lanka, on WhatsApp in Sinhala,
Singlish and English: *"my son is 5 and loves cars, something he can learn from, under Rs 5,000, nothing with small
parts"*. This project evaluates how far **small language models (SLMs) on one modest machine** can answer such requests
instead of a paid large-model service: a fine-tuned SLM reads the request, hybrid retrieval with hard filters finds the
toys, and every recommendation is explained only from product facts and customer reviews, behind automatic checks.

![The business problem and the solution](architecture/01_business_problem_and_solution.png)

Benchmark hardware: one machine with an Apple M5 Pro chip and 24 GB of unified memory, the class of machine a small
business can own. All fine-tuning and evaluation of the small models ran on it.

## Final submission
The final deliverables are in [`final5/`](final5/) (start with [`final5/README.md`](final5/README.md)): a data science
problem from the founder's own business, an intelligent messaging assistant on small language models, built and proven
on the WhatsApp channel as the first step towards one assistant for every sales channel.

| Deliverable | Where |
|---|---|
| **Final report** | [`final5/268446T-final-report.pdf`](final5/268446T-final-report.pdf) (Word: `.docx`, source: `.md`) |
| **Presentation** (17 slides, demo video embedded, speaker notes) | [`final5/268446T-final-presentation.pptx`](final5/268446T-final-presentation.pptx) |
| **Demo video** (97 s) | [`final5/268446T-final-demo-video.mp4`](final5/268446T-final-demo-video.mp4) |
| **Working chat system** | [`chat-system/`](chat-system/) - web chat served by fine-tuned small models on the benchmark hardware |
| Fine-tuned adapters | [`models/`](models/) (versions in [`models/README.md`](models/README.md)) |
| Improvement rounds | [`docs/iterations/`](docs/iterations/) |

## Milestone 2 deliverables
| Requirement (Student Guide) | Where |
|---|---|
| **Report** (29 pages) | [`milestone2-doc/268446T-milestone2-report.pdf`](milestone2-doc/268446T-milestone2-report.pdf) (source: `.md`) |
| **Presentation** (20 slides) | [`milestone2-doc/268446T-milestone2-presentation.pptx`](milestone2-doc/268446T-milestone2-presentation.pptx) |
| **Demo video** (under 6 minutes) | [`milestone2-doc/268446T-milestone2-demo-video.mp4`](milestone2-doc/268446T-milestone2-demo-video.mp4) (narration script and subtitles beside it) |
| Data preprocessing completed | Amazon: [`notebooks/01_amazon_data_engineering.ipynb`](notebooks/01_amazon_data_engineering.ipynb), `scripts/data/`, `configs/data.yaml` · Lamaa World: [`notebooks/03_lamaa_data_engineering.ipynb`](notebooks/03_lamaa_data_engineering.ipynb), `scripts/lamaa/`, `scripts/local_data/` |
| Exploratory data analysis | [`notebooks/02_amazon_eda.ipynb`](notebooks/02_amazon_eda.ipynb) · [`notebooks/04_lamaa_eda.ipynb`](notebooks/04_lamaa_eda.ipynb) (executed, with outputs) |
| Baseline + improved method | keyword baseline → hybrid retrieval → rules → fine-tuned SLM pipeline → newer 4B reader; [`notebooks/05_results_baseline_vs_improved.ipynb`](notebooks/05_results_baseline_vs_improved.ipynb), round reports in [`docs/iterations/`](docs/iterations/) |
| System architecture diagrams | [`architecture/`](architecture/) - problem and solution, data engineering, training and fine-tuning, inference, target deployment, evaluation |
| Code or system link | this repository (branch `milestone2`); demo app: `streamlit run app/streamlit_app.py` |
| Own pipeline logic, comparison, failure modes | `src/toyrec/` (reader, retrieval, filters, evidence, checks); four systems on three request sets; [`docs/failure_modes.md`](docs/failure_modes.md) |

## Repository structure
```
final5/              final submission: report (PDF, Word, source), presentation with the embedded demo, demo video
chat-system/         the working chat assistant: web page, API server and the start script (run_chat.sh)
architecture/        twelve diagrams (PNG + SVG) and their index
milestone2-doc/      Milestone 2 report (PDF + source), presentation, demo video
notebooks/           01 Amazon data engineering · 02 Amazon EDA · 03 Lamaa World data engineering · 04 Lamaa World EDA
                     · 05 results: baseline against improved methods (all executed)
data/
  amazon/            Amazon Reviews'23 Toys & Games: raw/ interim/ processed/ indexes/ (large files rebuilt by script)
  local/             Lamaa World local-context dataset: processed/ (products, reviews), language profile, statistics
  training/          request -> preference-form pairs for fine-tuning the reader (all versions)
scripts/
  data/              Amazon data engineering, steps 01-06
  lamaa/, local_data/  Lamaa World data engineering: conversation parsing, language profile, dataset build
  training_data/     training-data generation (templates, paraphrases, distillation, relabelling, local languages)
  training/          LoRA fine-tuning of the readers and the writer
  local/             local model serving, pre-flight safety check, benchmarks
  evaluation/        evaluation runs, explanation judging, model screening and selection, statistics
  reports/           summary tables and figures from the result files
src/toyrec/          the pipeline package: extract/ retrieval/ recommend/ explain/ eval/ pipeline.py systems.py chat.py
models/              the fine-tuned adapters (Git LFS) with checksums
configs/             every threshold and hyper-parameter (seed 42)
eval/                request sets with gold forms (development 90, held-out 120, local-context 90 and 120), cached judgments
results/             one folder per round, figures, cost log; summary.md is generated
docs/                methodology, data cards, round reports, failure modes, judge audit
app/                 Streamlit demo of Milestone 2 (the final system is chat-system/)
tests/               697 unit tests
```

## Engineering workflow
The same steps were followed for both datasets; details and commands are in [`docs/methodology.md`](docs/methodology.md).

| Step | Amazon research dataset | Lamaa World local-context dataset | Output |
|---|---|---|---|
| 1 Data engineering | `scripts/data/01-06`, notebook 01 | `scripts/lamaa/`, `scripts/local_data/`, notebook 03 | `data/amazon/processed/`, `data/local/processed/` |
| 2 Exploratory analysis | notebook 02 | notebook 04 | `docs/data/figures/`, data cards |
| 3 Training data | `scripts/training_data/` (templates, distillation, relabelling) | `translate_extractor_data.py` (Sinhala and Singlish rows) | `data/training/` |
| 4 Fine-tuning | `scripts/training/train_extractor.py` (LoRA, MLX) | same script, local-language rows | adapters in `models/` |
| 5 Model selection | `scripts/local/`, `scripts/evaluation/local_screen.py`, `round6_decide.py` | - | `results/round_6/` |
| 6 Evaluation | `scripts/evaluation/run_eval.py --split dev\|test` | `scripts/local_data/run_local_study.sh` (`--split lamaa`) | `results/round_final/`, `round_test/`, `round_local/` |
| 7 Results and figures | `scripts/reports/`, notebook 05 | same | `results/summary.md`, `results/figures/` |

## How the system works
![Inference pipeline](architecture/04_whatsapp_inference_pipeline.png)

1. **Read** - a fine-tuned small model (Qwen2.5-0.5B or Qwen3.5-4B with a LoRA adapter) fills a preference form
   {age, budget in LKR, interests, product type, things to avoid}. Invalid output falls back to a rule reader.
2. **Find** - BM25 + bge-small embeddings fused by reciprocal rank; age, budget and avoid filters; if fewer than 10 toys
   survive, avoid and then budget are relaxed (age never is).
3. **Select evidence** - product facts plus the most relevant review sentences (rules, no model).
4. **Explain and check** - a fine-tuned small writer (Qwen2.5-1.5B with a LoRA adapter) writes 2-3 sentences from that
   evidence only; quote repair replaces a sentence that strays from its review quote, rule checks follow, and a failed
   answer becomes an evidence template. Singlish and Sinhala messages get reasons built from the listed facts and the
   original review quote.

The training and fine-tuning pipeline, the evaluation design and the data engineering are drawn in
[`architecture/`](architecture/).

## Results
See [`results/summary.md`](results/summary.md) (generated by `scripts/reports/make_summary.py` from the result files; no number
is typed by hand), [`notebooks/05_results_baseline_vs_improved.ipynb`](notebooks/05_results_baseline_vs_improved.ipynb) and the round reports in [`docs/iterations/`](docs/iterations/).

![NDCG@10 on the three request sets](results/figures/three_sets_ndcg.png)

<!-- RESULTS:START -->

Development requests (`round_final`, 90 requests used in every improvement round, 95% CIs; all tables, paired tests and the error analysis in [`results/summary.md`](results/summary.md); numbers from `results/round_final/`):

| | Keyword baseline (store today) | Rules + template | **Small-model pipeline** | Large-model version |
|---|---|---|---|---|
| NDCG@10 | 0.619 [0.562, 0.676] | 0.735 [0.688, 0.780] | 0.745 [0.702, 0.786] | 0.805 [0.769, 0.839] |
| Top-10 items breaking a stated constraint | 7.0% | 3.6% | 2.1% | 1.0% |
| Top-10 items with no price (budgeted requests) | 55% | 52% | 51% | 48% |
| Reading the request: field accuracy (age, budget, type, avoid) | 0.900 | 0.900 | 0.903 | 0.969 |
| Unsupported claims in shown explanations | 0.0% | 0.0% | 1.0% | 1.0% |
| Explanations showing the model's own text | 0% (template) | 0% (template) | 7% | 86% |
| Unsupported claims within the model's own shown text | - (template) | - (template) | 12.4% (13/105 claims) | 1.1% (14/1,300 claims) |
| Cloud tokens / local tokens per request | 0 / 0 | 0 / 0 | 0 / 1,539 | 3,612 / 0 |
| Median latency (incl. 3 explanations) | 0.01 s | 0.02 s | 1.46 s | 4.17 s |
| Cloud cost per 1,000 requests | $0.00 | $0.00 | $0.00 | $11.45 |

- Small-model pipeline vs keyword baseline: NDCG +0.126 [+0.082, +0.169], p < 0.0001.
- vs rules + template: NDCG +0.009 [-0.018, +0.037], p = 0.21.
- Large-model version vs small-model pipeline: NDCG +0.060 [+0.038, +0.084], p < 0.0001.

![Final quality](results/figures/final_quality.png)
![Grounding](results/figures/grounding.png)

Held-out test set (120 requests, each system run once; `results/round_test/final/`):

| System | NDCG@10 | Constraint violations | Reading (form_score5) | Own text shown | Median latency |
|---|---|---|---|---|---|
| Keyword baseline | 0.354 [0.302, 0.407] | 21.8% | 0.628 | - | 0.01 s |
| Rules + template | 0.536 [0.485, 0.588] | 20.3% | 0.628 | - | 0.02 s |
| Small-model pipeline | 0.656 [0.607, 0.704] | 8.7% | 0.795 | 2% | 1.56 s |
| Qwen3.5-4B fine-tuned reader + small writer | 0.689 [0.643, 0.734] | 4.6% | 0.862 | 2% | 2.08 s |
| Large-model version | 0.719 [0.678, 0.760] | 1.5% | 0.936 | 67% | 4.46 s |

- Small-model pipeline vs rules + template: NDCG +0.119 [+0.079, +0.160], p < 0.0001.

- Large-model version vs small-model pipeline: NDCG +0.063 [+0.024, +0.103], p = 0.03.

Local-context dataset (90 requests in Sinhala, Singlish and English; modelled Sri Lankan catalogue and reviews; `results/round_local/final/`):

| System | NDCG@10 | Constraint violations | Reading (form_score5) | Own text shown | Median latency |
|---|---|---|---|---|---|
| Keyword baseline | 0.282 [0.217, 0.351] | 33.7% | 0.539 | - | 0.00 s |
| Rules + template | 0.336 [0.272, 0.402] | 54.6% | 0.539 | - | 0.01 s |
| Small-model pipeline | 0.447 [0.372, 0.522] | 36.8% | 0.574 | 18% | 1.37 s |
| Small-model pipeline, reader retrained with Sinhala / Singlish rows | 0.491 [0.417, 0.568] | 17.0% | 0.691 | 18% | 1.42 s |
| Qwen3.5-4B fine-tuned reader + small writer | 0.556 [0.480, 0.628] | 13.8% | 0.665 | 15% | 1.89 s |
| Large-model version | 0.805 [0.761, 0.846] | 1.1% | 0.935 | 68% | 5.79 s |

- Large-model version vs small-model pipeline: NDCG +0.358 [+0.275, +0.440], p < 0.0001.

<!-- RESULTS:END -->

## Target deployment (next step)
![Target deployment](architecture/05_deployment_aws_vllm_n8n.png)

The evaluated pipeline is designed to be served as an API: the selected models behind vLLM on an AWS EC2 CPU instance,
a recommendation REST API around the pipeline, and an n8n workflow that connects the store's WhatsApp Business webhook
to it, with hand-off to staff. The models, retrieval, checks and evaluation in this repository are implemented and
evaluated; the hosting and the WhatsApp integration are the next step.

## Quick start
```bash
uv venv --python 3.11 && uv pip install -r requirements-lock.txt && uv pip install -e .   # exact versions used
cp .env.example .env                            # only needed for the comparison system / judges (ANTHROPIC_API_KEY)
scripts/data/run_all.sh                         # ~20 min: builds data/amazon/processed/ (1.2 GB download + 7.3 GB streamed)
python scripts/training/train_extractor.py --data data/training/extractor_distil_v3 --adapter models/extractor_lora_distil_v3   # ~5 min
streamlit run app/streamlit_app.py              # demo
pytest -q                                       # 656 tests
```
`./reproduce.sh` lists the ordered commands behind the results; relevance and grounding judgments are cached in
`eval/qrels/` and extraction forms in `results/cache/`, so tables can be recomputed without new API calls. Seed 42
everywhere (`configs/*.yaml`).

## Use of AI tools
AI tools were used in line with the course rules; the deployed small-model pipeline makes no cloud call. Every call
made by the project code is logged with tokens and cost (`results/llm_costs.jsonl`); details in
[`docs/cost_and_dependencies.md`](docs/cost_and_dependencies.md).

| Role | Model | When | Effect on validity |
|---|---|---|---|
| Deployed reader and writer | Qwen2.5-0.5B + LoRA, Qwen2.5-1.5B base, NLI cross-encoder (all local) | every request | the proposed system |
| Comparison system | Claude Sonnet 5.5 | evaluation only | the "large-model version" |
| Teacher for training labels | Claude Sonnet 5.5 | offline: paraphrasing (round 3b), distillation (3e), relabelling (4b, then v3) | the small model learned the LLM's labelling conventions |
| Judge | Claude Opus 5.5 | relevance grades, claim support | all quality numbers depend on it (audited) |
| Local open-weight candidates (round 6, RQ5) | Qwen3.5-0.8B/2B/4B, Granite-4.2-3B, LFM3-1.7B, NuExtract-2.0-2B (llama.cpp / MLX, on one 24 GB machine; pinned files) | round-6 screening on development data and one run on the 90 requests | candidate readers and writers, adopted only under rules fixed in advance ([`docs/iterations/round_6.md`](docs/iterations/round_6.md)) |
| Local judge (study only) | Qwen3.5-4B (llama.cpp, on the same machine) | round 6, Stage D | agreement with the Claude judge measured; its grades never enter `eval/qrels/` or any reported quality number |
| Writers and annotators of the evaluation requests | Claude (coding agent, Claude Opus 5.5 and independent Claude annotator agents) | 2026-11-28 to 2026-11-30 | requests and gold forms are LLM-written and LLM-annotated under written protocols (double annotation, adjudication, agreement statistics); Claude Sonnet 5.5, the comparison system, took no part in the held-out sets |
| Writer of the local-context dataset | Claude Opus 5.5 | 2026-11-30 | modelled product attributes, local-market products and reviews; results on this dataset are expectations under those assumptions |
| Coding agent | Claude Code | development: the 26 Sep 2026 work (data pipeline, Milestone 1 report) and all work from 2026-11-28 | from 2026-11-28 it wrote most of the code, documents and figures, and the notebooks, under the author's direction; the author must be able to explain every decision |


## Notes on data and evaluation
- **Request sets.** The three request sets and their gold forms were written and annotated with language models under
  written protocols ([`eval/queries/ANNOTATION_GUIDELINES.md`](eval/queries/ANNOTATION_GUIDELINES.md)): double annotation on
  different models, blinded adjudication and a checksum freeze before any system run. The author checked 100 test forms
  and judged 98 fully correct (`results/test_set/author_check.json`). Details: [evaluation sets card](docs/data/evaluation_sets_card.md).
- **Lamaa World local-context dataset** (`data/local/`). Modelled on the store's product catalogue and on the language
  of its customer conversations; the conversations themselves are not part of the dataset, and no customer message is in
  any file of this repository. It has the same tables and columns as the Amazon dataset (598 products, 10,410 reviews).
- **Judging.** Relevance and claim support are judged by Claude Opus 5.5; a blind double-annotation audit gives a
  weighted kappa of 0.86 against consensus ([`docs/judge_audit.md`](docs/judge_audit.md)).
- **Selection.** Development rounds used the 90 development requests; the held-out test set, run once, gives the final
  comparison.
- **History and tooling.** Work done before this repository existed (26 Sep 2026) was imported on 28 Nov with per-file
  times and checksums in `docs/provenance/import_manifest.csv`. Claude Code wrote most of the code, documents, figures
  and notebooks under the author's direction (commits carry a `Co-Authored-By` trailer); the generator scripts for
  notebooks, diagrams, documents and the evaluation-request files are kept outside this repository. The earlier final
  report and paper draft are on the `main` branch.
