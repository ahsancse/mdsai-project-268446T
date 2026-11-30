# Milestone 2 - Technical Checkpoint (CS5998, Week 8)

**Project:** Small Models, Big Trust - evidence-grounded toy recommendations with small language models
**Student:** 268446T · **Repository:** this GitHub repository · **Numbers:** generated into `results/summary.md`
**AI use:** Claude Code was already used for the 26 Sep 2026 work (data pipeline, Milestone 1 report, design notes and
figures); from 2026-11-28 the coding agent wrote most of the code, documents and figures, and the EDA notebook, under
the author's direction; every AI role is listed in the README ("Where AI models were used").

## Deliverables (Student Guide, Milestone 2)
| Required | Status | Evidence |
|---|---|---|
| Data preprocessing completed | Done | `scripts/data/01-06`, `configs/data.yaml`; 33,952 children's products and 648,752 reviews from Amazon Reviews'23 Toys & Games; an age-parsing bug affecting 11.5% of products found and fixed; [data card](../data/data_card.md) |
| Exploratory Data Analysis | Done | [`notebooks/02_amazon_eda.ipynb`](../../notebooks/02_amazon_eda.ipynb) (executed, 15 figures): funnel, price (27% missing), age ranges, 5-star skew (67%), Lamaa World coverage (41%), implications for the design |
| Baseline + improved method | Done | keyword baseline (BM25 + filters) -> hybrid retrieval (+0.10 NDCG) -> small-model pipeline; five evaluate-analyse-improve rounds with 3b-3e, 4b and 5b sub-rounds in [`docs/iterations/`](../iterations/) |
| System architecture diagram | Done | [`docs/architecture.md`](../architecture.md), `docs/figures/architecture.png` |
| Code or system link | Done | this repository; demo `streamlit run app/streamlit_app.py` |
| Demo video (max 6 min) | To be recorded by the author | - |

LLM-based project requirements at the Technical Checkpoint (guide, "How this is enforced"):
| Required | Evidence |
|---|---|
| Own pipeline logic | rule reader, LoRA-fine-tuned small extractor, hybrid retrieval, negation-aware constraint filters, relax-on-empty, evidence selection, claim checks and a local NLI verifier - all local code/models, with no cloud call at request time. The cloud LLM is the comparison system (Claude Sonnet 5.5) and the judge (Claude Opus 5.5); offline, Claude Sonnet 5.5 was also the teacher for the small model's training labels (paraphrasing, distillation, relabelling: 520 calls, $9.03) |
| At least one comparison or ablation | retrieval ablation (BM25 / dense / hybrid, round 2); reader comparison and training-data ablations (rounds 3a-3e, 4b); scorer component ablation (round 4); writer ablation with/without evidence and four gate variants (round 5/5b) |
| Evidence of understanding failure modes | [`docs/failure_modes.md`](../failure_modes.md) (failure modes with handling and measurements); stress test: 39/39 cases without an exception, written expectations met 13/13 (large model), 11/13 (rules), 11/13 (small model); [`docs/judge_audit.md`](../judge_audit.md); [`docs/code_review_findings.md`](../code_review_findings.md) |

## Research questions - state at the checkpoint (`round_final`, 90 requests; numbers from `results/summary.md`)
| RQ | Answer so far |
|---|---|
| RQ1 Does the small model read requests as accurately as the large model? | Not yet. Field accuracy 0.903 vs 0.969 (age 0.956 vs 1.000, budget 1.000 both, avoid 0.978 vs 1.000, product type 0.678 vs 0.878 - McNemar 1 vs 19 requests, p < 0.001); interests F1 0.589 vs 0.911. Against the rule reader no field differs significantly (McNemar p >= 0.25). Distilled realistic training data, not model size, was what moved the small model (round 3). |
| RQ2 Does the pipeline find the right toys at least as well as keyword search and the large-model version? | Much better than keyword search (NDCG 0.745 vs 0.619, +0.126, p < 0.0001; violations 2.1% vs 7.0%); level with a well-engineered rule reader (+0.009, p = 0.21); below the large-model version (-0.060, p < 0.0001). Error analysis: swapping in the large model's interests recovers +0.034 of the gap (p = 0.008) and swapping the small model's interests into the large-model form costs it 0.036 - interests explain roughly 55-60% of the gap. |
| RQ3 Does writing only from evidence reduce untrue claims? | Yes for the large model (38.5% -> 0.7% unsupported claims, round 5); only partly for base small models (0.5B 43% -> 34%, 1.5B 36% -> 25%). With a constraint-claim rule and a small local NLI verifier what the parent sees is equally honest in both pipelines (1.0% vs 1.0% unsupported - 13/1,243 vs 14/1,466 claims; difference -0.0008, p = 0.67) - but the small pipeline shows its own text in only 7% of explanations (the large model 86%); the rest is the evidence template. Within the model-written text that was shown, 12.4% of the small writer's claims are unsupported (13/105) against 1.1% for the large model (14/1,300; `results/summary.md`), so the gates make the pipeline honest mainly by falling back to the template. |
| RQ4 How much smaller are tokens, time and cost? | Reading the request: 37 vs 1,412 input tokens (38x). Whole request: 1,539 local tokens and $0 vs 3,612 cloud tokens and $11.45 per 1,000 requests; median latency 1.46 s vs 4.17 s. |

## Changes since Milestone 1 (the approved scope)
| Milestone 1 commitment | What exists now | Why | Evidence |
|---|---|---|---|
| One small model (0.5-3B), fine-tuned to fill the form; the same model writes explanations without extra training | Reader: Qwen2.5-0.5B + LoRA. Writer: Qwen2.5-1.5B base (no extra training) behind a rule check, a constraint-claim rule and a small NLI cross-encoder (~142M parameters) | The base 0.5B writer with instructions only almost never cited a review (11 of 270 texts, so the template was shown 96.7% of the time) and the base 0.5B writers left about 34% of their claims unsupported; honesty needed a stronger writer and a verifier | rounds 5 and 5b |
| Filter and rank with a simple, visible score | Ranking by the fused retrieval rank; the score components are shown in the demo but not used to re-rank | The scorer never helped and amplified the small model's reading errors | rounds 4 and 4b |
| The large model is used only as a comparison and as a judge | Also the teacher for the small model's training labels (paraphrasing, distillation, relabelling) | Distillation closed the synthetic-to-real gap on the structured fields | rounds 3b-3e, 4b, final |
| 60-100 realistic parent requests written and checked by hand | 90 requests generated by the AI coding agent and reviewed by AI agents against written guidelines | Time; the author's review is pending | `eval/queries/`, README honesty notes |
| Training examples checked by hand | Automatic fact checks (paraphrases) and phrase-level leakage checks; not hand-checked | Volume (4,485 rows) | `scripts/training_data/`, `src/toyrec/eval/leakage.py` |
| A human check of relevance and honesty | Not yet; the LLM judges were audited by AI agents (blind double annotation, test-retest) | Planned with the author's review | `docs/judge_audit.md` |
| Training and test splits | The dataset's leave-last-out interaction splits exist but the request-based evaluation does not use them | The research questions are about parent requests, not purchase histories | `data/README.md` |
| Small Lamaa World catalogue test | Not yet | Scheduled for Milestone 3 ("only if it causes no delay") | - |

## Still open
- Author review of the 90 requests and their gold forms; then re-run the final round.
- Human labels: blind grading of the 120 audit pairs, and claim-support labels for a sample of explanations.
- Demo video and pushing the repository (all work is committed locally).
- A fresh held-out test set; the Lamaa World catalogue test; pinned Hugging Face revisions; published adapters.

## How the evaluation itself was checked
- **Pooled relevance judging** (Claude Opus 5.5, 0/1/2) with a **blind double-annotation audit**: weighted kappa 0.86 vs
  consensus, judge errs strict. Grounding-judge test-retest: 93.4% agreement on 487 texts judged twice.
- **Evaluation set review:** three independent AI reviewers per batch + adjudicator + global critic; 63 accepted changes
  (50 decided by the adjudicators, 13 by the main coding-agent session - which also drafted the requests - ruling on the
  critic's proposals), 10 gap-covering requests added; every change logged with its reason
  (`eval/queries/review_log.jsonl`; summary in [`docs/iterations/round_4.md`](../iterations/round_4.md)). Status `ai_reviewed`.
- **Adversarial code reviews:** 86 + 54 agents; 33 + 11 confirmed code findings (e.g. a substring avoid filter removing 32%
  of the catalogue, capped recall reported as recall, a wrong-sign summary caption, evaluation phrases copied into the label guide that served as the comparison prompt and relabelled the small model's
  training data - K4) and 13 number errors in the documents - all fixed, with regression tests (268 tests).
- **Documentation audit:** a final multi-agent audit of the documents; 22 confirmed documentation errors corrected (`7e183a4`).

## Limitations and next steps (Milestone 3)
- **Author review of the 90 requests is pending**; results must be re-run after it.
- All rounds used the same requests (selection bias) -> a fresh held-out test set and the Lamaa World catalogue test.
- Honesty is measured; helpfulness/fluency of explanations is not -> the human check promised in Milestone 1.
- The judge and annotator agents are the same model family as the comparison system.
- Interests remain the small model's weak point; more distilled data or a slightly larger extractor are candidates.

## Cost of the project's LLM use so far
Every call made by the project code is logged in `results/llm_costs.jsonl`; totals by role are in
[`docs/cost_and_dependencies.md`](../cost_and_dependencies.md) (generated). The coding agent's own usage is not included.
