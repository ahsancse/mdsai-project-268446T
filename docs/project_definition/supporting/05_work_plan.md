# 05 - Work plan (12 weeks)

| Week | Work | Deliverable / evidence in GitHub |
|---|---|---|
| 1-2 | Project idea, guide analysis, dataset selection | Repo created (public), README |
| 3 | Data pipeline: download filtered inputs, stream reviews, build research dataset, EDA, data card | `Dataset/` pipeline, `reports/data_card.md` (DONE) |
| **4** | **Milestone 1: Project Definition report** | This report |
| 5 | BM25 index (B0), dense index (B1), evaluation harness with metrics and bootstrap CIs | `retrieval/`, `eval/` modules, unit tests |
| 6 | Training data generation (extractor requests, verifier pairs, embedding pairs, ranker candidates); base-SLM selection; fine-tune embeddings | `train/data/`, tuned embedding model |
| 6-7 | E1 query generation + leakage check; E2 query grid; run B0 and B1 on E1/E2 | `eval/queries/`, first results table |
| 7 | Fine-tune SLM extractor adapter (LoRA) and train LambdaMART ranker; rule-based and LLM extractors for comparison; router v1; structured filters, hybrid fusion (M1); E3 gold set | `pipeline/extract.py`, `pipeline/retrieve.py`, results for M1 |
| **8** | **Milestone 2: Technical Checkpoint** - preprocessing, EDA, B0 vs M1, architecture diagram, Streamlit demo, 6-minute video | Checkpoint pack |
| 9 | Evidence selection; distil ~2,000 grounded explanations with the LLM; fine-tune SLM verifier and explainer adapters; router v2 with verifier feedback; fallback template (M2) | `pipeline/explain.py`, `pipeline/verify.py` |
| 10 | Run all experiments E1-E5 and ablations; latency and cost logging; human labelling (E2, E4 audit) | `results/` with CSVs and figures |
| 11 | Error analysis, statistics, report writing (methods, results, discussion, limitations); stretch: Odoo export + Lamaa World pilot set-up | Draft report; `lamaa/` module |
| **12** | **Milestone 3: Final report (25-30 pages), code, reproducibility checklist**; stretch: 30-question staff-judged pilot on the store catalogue | Final submission |

Buffer: Week 10 experiments are designed so that E1-E3 alone already answer RQ1-RQ2 if E4 slips.

## Effort estimate
Roughly 12-15 hours per week. LLM API budget cap: USD 100 for the whole project (see 08).

## Definition of done for Week 8 (checkpoint)
- Dataset and EDA in repo (done).
- B0 and B1 results on E1 and E2 with confidence intervals.
- M1 implemented; at least one ablation (hybrid vs single retriever).
- Architecture diagram; Streamlit demo showing query -> extracted JSON -> ranked products.
- Documented failure modes (invalid JSON, empty results, timeouts) with handling.
