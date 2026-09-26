# 08 - Cost and dependency disclosure

## Components and dependencies
| Component | Model / library | Cost | Dependency |
|---|---|---|---|
| Data pipeline | Python, DuckDB, PyArrow | Free | Local |
| BM25 retrieval (B0) | bm25s | Free | Local |
| Dense retrieval (B1) | BAAI/bge-small-en-v1.5 (Hugging Face, MIT licence) | Free | Local, one-time download (~130 MB) |
| Preference extraction | Claude Opus 5 (primary); Sonnet 5, Haiku 4.5 (tiers) | Measured per run | External API (Anthropic) |
| Explanation generation | same as above | Measured per run | External API |
| Claim judge | Claude Sonnet 5 | Measured per run | External API |
| Prototype | Streamlit | Free | Local |

## Token and cost estimate per query (planning figures; actual usage will be logged from API responses)
Assumed tokens: extraction ~600 in / 150 out; explanation ~3,500 in / 400 out (5 products x 5 snippets).
Total ~4,100 input + 550 output tokens per full M2 query.

| Model (list price per 1M tokens, in / out) | Cost per query | Per 100 queries | Per 1,000 queries |
|---|---|---|---|
| Claude Opus 5 ($5 / $25) | ~$0.034 | ~$3.4 | ~$34 |
| Claude Sonnet 5 ($2 / $10) | ~$0.014 | ~$1.4 | ~$14 |
| Claude Haiku 4.5 ($1 / $5) | ~$0.007 | ~$0.7 | ~$7 |

Prices as listed by Anthropic in June 2026; they will be re-checked and recorded at run time.

## SLM-first configurations (planning figures; token model in 12_slm_design_and_training.md)
| Configuration | Cloud calls per conversation | Estimated cost per 1,000 conversations |
|---|---|---|
| LLM-only (extract + explain with Claude Opus 5) | 2 | ~$34 |
| SLM-first (SLM extractor, verifier and explainer; ~25% routed to Sonnet 5) | ~0.4 | ~$4-6 |
| SLM-only (no cloud) | 0 | $0 API; quality measured |
| One-off: distillation of ~2,000 training explanations + paraphrasing 3,000 requests | - | ~$15 |

## Total project budget: USD 100 (GPU hours + LLM API + pilot serving)
| Item | Where | Estimate | Allocation |
|---|---|---|---|
| Data pipeline, indexes, ranker, evaluation code; 0.5B and 1.5B adapters | laptop (Apple M5 Pro, 24 GB) | 0 | USD 0 |
| 3B adapters + evaluation grid (~30 GPU-hours on L4/A10G at ~USD 0.5-0.8/h) | rented cloud GPU, Colab as fallback | ~USD 20 | USD 25 |
| One-off training data: paraphrase 3,000 requests (Haiku 4.5), distil 2,000 cited explanations (Sonnet 5) | Anthropic API | ~USD 12 | USD 15 |
| LLM comparisons and judging: Sonnet 5 on all 360 test queries (~USD 5), Opus 5 on a 100-query subset as upper bound (~USD 4), Haiku 4.5 on all (~USD 3), claim judging ~1,200 short calls (~USD 3), extraction runs (~USD 2) | Anthropic API | ~USD 17 | USD 30 |
| Re-runs and mistakes; pilot serving on the laptop or a free tier | reserve | - | USD 30 |
| **Total** | | **~USD 50 expected** | **USD 100 cap** |
Rules: response cache so nothing runs twice; develop on Haiku 4.5 and 0.5B models; spend is logged per run and checked weekly; the 7B size sweep is out of scope unless the reserve is untouched by Week 10.

## Dependency risks and mitigation
- API unavailable -> fallback path (rule-based extraction + BM25 + template explanation), measured fallback rate.
- Price or model changes -> model ID and price recorded in every result file.
- Rate limits -> exponential backoff, batch evaluation runs off-peak, response cache.
