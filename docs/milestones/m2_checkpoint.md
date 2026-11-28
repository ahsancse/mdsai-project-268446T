# Milestone 2 - Technical Checkpoint (CS5998, Week 8)

**Project:** Small Models, Big Trust - evidence-grounded toy recommendations with small language models
**Student:** 268446T · **Repository:** this GitHub repository · **Numbers:** generated into `results/summary.md`

## Deliverables (Student Guide, Milestone 2)
| Required | Status | Evidence |
|---|---|---|
| Data preprocessing completed | Done | `scripts/data/01-06`, `configs/data.yaml`; 33,952 children's products and 648,752 reviews from Amazon Reviews'23 Toys & Games; an age-parsing bug affecting 11.5% of products found and fixed; [data card](../data/data_card.md) |
| Exploratory Data Analysis | Done | [`notebooks/01_eda.ipynb`](../../notebooks/01_eda.ipynb) (executed, 15 figures): funnel, price (27% missing), age ranges, 5-star skew (67%), Lamaa World coverage (41%), implications for the design |
| Baseline + improved method | Done | keyword baseline (BM25 + filters) -> hybrid retrieval (+0.10 NDCG) -> small-model pipeline; five evaluate-analyse-improve rounds with 3e/4b/5b sub-rounds in [`docs/iterations/`](../iterations/) |
| System architecture diagram | Done | [`docs/architecture.md`](../architecture.md), `docs/figures/architecture.png` |
| Code or system link | Done | this repository; demo `streamlit run app/streamlit_app.py` |
| Demo video (max 6 min) | Script ready - author records | [`m2_demo_video_script.md`](m2_demo_video_script.md) |

LLM-based project requirements at the Technical Checkpoint (guide, "How this is enforced"):
| Required | Evidence |
|---|---|
| Own pipeline logic | rule reader, LoRA-fine-tuned small extractor, hybrid retrieval, negation-aware constraint filters, relax-on-empty, evidence selection, claim checks and a local NLI verifier - all local code/models; the cloud LLM is only the comparison system and the judge |
| At least one comparison or ablation | retrieval ablation (BM25 / dense / hybrid, round 2); reader comparison and training-data ablations (rounds 3a-3e, 4b); scorer component ablation (round 4); writer ablation with/without evidence and four gate variants (round 5/5b) |
| Evidence of understanding failure modes | [`docs/failure_modes.md`](../failure_modes.md) (15 failure modes with handling and measurements), stress test (39/39 cases), [`docs/judge_audit.md`](../judge_audit.md) |

## Research questions - state at the checkpoint (`round_final`, 90 requests)
| RQ | Answer so far |
|---|---|
| RQ1 Does the small model read requests as accurately as the large model? | On the four hard fields, nearly: field accuracy 0.914 vs 0.956 (age 0.978 vs 1.000, budget 1.000 both, avoid 0.967 vs 1.000, product type 0.711 vs 0.822). It is far behind on open-vocabulary interests (F1 0.407 vs 0.877). Distilled realistic training data, not model size, closed most of the gap (round 3). |
| RQ2 Does the pipeline find the right toys at least as well as keyword search and the large-model version? | Much better than keyword search (NDCG 0.745 vs 0.620, p < 0.001; violations 2.1% vs 7.0%); level with a well-engineered rule reader (+0.008, p = 0.92); below the large-model version (-0.050, p < 0.001), mostly from reading interests. |
| RQ3 Does writing only from evidence reduce untrue claims? | Yes for the large model (38.5% -> 0.7% unsupported claims); only partly for base small models (0.5B 43% -> 34%, 1.5B 36% -> 25%). A constraint-claim rule plus a small local NLI verifier make what the parent sees honest (1.2% unsupported, vs 1.4% for the large-model version in the same run) - mostly by falling back to the evidence template. |
| RQ4 How much smaller are tokens, time and cost? | Reading the request: 37 vs 1,427 input tokens (38x). Whole request: 1,541 local tokens and $0 vs 3,627 cloud tokens and $11.47 per 1,000 requests; median latency 1.51 s vs 3.77 s. |

## How the evaluation itself was checked
- **Pooled relevance judging** (Claude Opus 5.5, 0/1/2) with a **blind double-annotation audit**: weighted kappa 0.86 vs
  consensus, judge errs strict. Grounding-judge test-retest: 93.4% agreement on 487 texts judged twice.
- **Evaluation set review:** three independent AI reviewers per batch + adjudicator + global critic; 63 accepted changes,
  10 gap-covering requests added; every change logged (`eval/queries/review_log.jsonl`). Status `ai_reviewed`.
- **Adversarial code review:** 86 agents, 33 confirmed findings (e.g. a substring avoid filter removing 32% of the catalogue,
  capped recall reported as recall, a wrong-sign summary caption, eval phrases leaking into training data), all fixed with
  regression tests (263 tests).

## Limitations and next steps (Milestone 3)
- **Author review of the 90 requests is pending** (`eval/queries/export_for_review.py`); results must be re-run after it.
- All rounds used the same requests (selection bias) -> a fresh held-out test set and the Lamaa World catalogue test.
- Honesty is measured; helpfulness/fluency of explanations is not -> the human check promised in Milestone 1.
- The judge and annotator agents are the same model family as the comparison system.
- Interests remain the small model's weak point; more distilled data or a slightly larger extractor are candidates.

## Cost of the project's LLM use so far
All calls are logged in `results/llm_costs.jsonl` ($34.62 by the end of the checkpoint work: judging, training-data
paraphrasing/distillation/relabelling, the comparison system).
