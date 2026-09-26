# 00 - Final scope decision (reduced scope, 26 Sep 2026)

The Milestone 1 report commits to a **reduced scope** so that a working, reproducible pipeline and a quantitative
comparison are guaranteed within 12 weeks. Documents 03, 04, 12, 13 and 14 describe the fuller SLM-first design
(router, verifier, distilled explainer, learning-to-rank, deployment). They remain as **future-work design notes**;
only the items below are committed.

## Committed (in scope)
| Item | Detail |
|---|---|
| Data | Prepared Amazon Toys & Games subset (31,913 toys, 609,590 reviews); done |
| Baseline | Structured filters (age, budget) + BM25 |
| Improved retrieval | Sentence embeddings + hybrid BM25 / semantic retrieval |
| SLM | One open-weight 0.5-3B model, LoRA fine-tuned for preference extraction (age, interest, budget, type, constraints); rule-based fallback; few-shot fallback if fine-tuning is impractical |
| Recommendation | Transparent hybrid score: retrieval score, age match, budget match, rating |
| Evidence-grounded response | Written only from selected product facts and review quotes; same SLM without extra training, or a template |
| Comparison | Keyword baseline vs SLM-first vs LLM baseline (Claude) on the same evidence |
| Evaluation | 60-100 hand-written parent queries (rubric, second judge on a sample); automatic held-out-purchase set as a low-cost retrieval check; Recall@10, NDCG@10, extraction accuracy, unsupported-claim rate, tokens, latency, cost |
| Transfer test | Small Lamaa World catalogue export (public product fields only), run without retraining, only if it causes no delay |
| Repository | Public, reproducible: setup, dependencies, config, seeds, result scripts |

## Future work only (excluded)
Multi-model SLM routing; multiple SLM sizes or adapters; separately trained verifier or distilled explainer; complex
learning-to-rank; WhatsApp/Odoo production integration; live personalisation; Sinhala/Tamil adaptation; real-user A/B
testing; autonomous checkout; large-scale Sri Lankan customer-data collection.

## Budget (single cap USD 100)
| Item | Expected | Allocation |
|---|---|---|
| Rented GPU hours for a 3B fine-tune and evaluation runs (0.5-1.5B on the laptop) | ~USD 10 | 15 |
| One-off paraphrasing of training requests (Haiku 4.5) | ~USD 3 | 5 |
| LLM baseline runs and claim judging (Sonnet 5 main; Opus 5 on a small subset) | ~USD 20 | 25 |
| Reserve | - | 55 |

## Completion criterion
Minimum viable pipeline + quantitative comparison + error/failure analysis + reproducible artefacts.
