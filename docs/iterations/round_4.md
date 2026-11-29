# Round 4 - Transparent scoring, on an AI-reviewed eval set and corrected code

**Date:** 2026-11-28 · **Results:** [`round_4`](../../results/round_4/), [`round_4b`](../../results/round_4b/)

## What changed before this round (and why earlier numbers are not directly comparable)
Round 4 is the first round on an **AI-reviewed** evaluation set (`ai_reviewed`) and on code corrected by an
**adversarial code review**. Earlier rounds are kept as they were run; every system that is compared here was re-run.

1. **Eval set review** (`eval/queries/review_log.jsonl`, `ANNOTATION_GUIDELINES.md`). Three independent AI reviewers per
   batch (gold labels, realism, cross-request consistency), one adjudicator per batch and a global critic: 63 accepted
   changes (difficulty, interests, product type; no text edits; 50 decided by the adjudicators, 13 by the main
   coding-agent session - the one that drafted the requests - ruling on the critic's 14 proposals), clarified
   conventions written into the guidelines, and
   **10 requests added** (q081-q090) to cover gaps the critic found: no age, over 12, '/-' and range budgets, typos,
   Sinhala-English code-mixing, siblings. All 90 are `ai_reviewed`; author review is still pending.
2. **Code review** (86 agents: 4 finders, every finding checked by 2 refute-by-default skeptics): 33 confirmed
   findings, fixed with regression tests (260 tests). The ones that move reported numbers:
   - The avoid filter matched substrings ("app" in "happy") and negated mentions ("screen-free"), and its lists contained
     the requested objects ("music"): the screens filter removed 32% of the catalogue (now 4%), and violation@10 was
     inflated for every system that did not filter.
   - "Recall@10" was capped recall (= P@10 on almost every query). Both are now reported: standard pooled recall and
     R-cap@10.
   - The rule extractor read "he is a big fan" as age 1, "baby doll" as age 0.75 and "500 pieces" as Rs 500, and missed
     plural product words. The rules baseline is now **stronger**: the fixes make the comparison harder for the
     small model, not easier.
   - Relaxed items could outrank compliant ones; Preschool products (34%) never matched their real type in the scorer;
     the interest bonus matched "cars" in "cards"; age tolerance was 10% (2 months counted as "newborn").
   - Planned summary table would have shown violation differences with the wrong sign.
3. **Leakage.** A clause from eval request q066 had been used as an example in the distillation prompt; 14 training
   rows reused evaluation phrases. They were removed with a phrase-level (content 4-gram) check and the adapter
   retrained (`extractor_lora_distil_clean`). The skeptics measured no effect on q066's prediction.
4. **Interests metric v2**: token-stem matching ("ride on" ~ "ride-on"), no whole-string substring false positives.

## Hypothesis
A visible score - fused retrieval rank + product-type match + interest match + rating - ranks better than the
fused retrieval rank alone, because it uses the form directly.

## Results (90 requests, shared judged pool, 95% bootstrap CIs)
| System | NDCG@10 | Recall@10 | P@10 | Violations@10 (age / budget / avoid) | Latency p50 |
|---|---|---|---|---|---|
| B0_bm25 (store baseline) | 0.621 [0.564, 0.677] | 0.357 | 0.766 | 0.070 (0.018 / 0.000 / 0.052) | 6 ms |
| B2_hybrid | 0.733 [0.684, 0.780] | 0.406 | 0.862 | 0.068 (0.016 / 0.000 / 0.052) | 8 ms |
| M_rules | 0.738 [0.691, 0.782] | 0.426 | 0.898 | 0.036 (0.017 / 0.000 / 0.019) | 9 ms |
| M_rules_scored | 0.735 [0.688, 0.781] | 0.426 | 0.894 | 0.038 | 12 ms |
| M_slm | 0.725 [0.678, 0.769] | 0.413 | 0.874 | 0.037 (0.021 / 0.000 / 0.016) | 217 ms |
| M_slm_scored | 0.723 [0.671, 0.772] | 0.406 | 0.866 | 0.042 | 217 ms |
| L_llm | 0.794 [0.753, 0.832] | 0.448 | 0.938 | 0.011 (0.000 / 0.000 / 0.011) | 1,467 ms |
| L_llm_scored | **0.800** [0.758, 0.837] | 0.447 | 0.938 | 0.012 | 1,457 ms |

Scorer effect (paired, scored minus unscored): rules -0.003 [-0.019, +0.014] p = 0.31; small model -0.001
[-0.026, +0.023] p = 0.61; large model +0.006 [-0.013, +0.027] p = 0.42.

Component ablation on L_llm_scored (difference = ablated minus full):

| Ablation | NDCG@10 | Diff [95% CI] | Wilcoxon p |
|---|---|---|---|
| no type match | 0.795 | -0.004 [-0.014, +0.004] | 0.71 |
| no interest match | 0.792 | -0.007 [-0.026, +0.010] | 0.98 |
| no rating | 0.806 | +0.007 [+0.002, +0.012] | 0.022 |

Reading the request (same run):

| Field | Rules | SLM (clean adapter) | LLM (prompt v1) |
|---|---|---|---|
| Age | 0.933 | 0.956 | 1.000 |
| Budget | 1.000 | 1.000 | 1.000 |
| Product type | 0.722 | **0.689** | 0.856 |
| Avoid | 0.944 | 0.944 | 0.978 |
| Interests F1 (v2) | 0.386 | 0.452 | 0.851 |
| Field accuracy | 0.900 | 0.897 | 0.958 |

## Analysis
1. **The scorer does not improve ranking** for any reader (all |diff| < 0.01, p > 0.3). The form already shapes the
   query and the filters, so type and interest bonuses add little on top of the fused rank. In the ablation only
   "no rating" shows an effect, and p = 0.022 does not survive a Bonferroni correction for the 9 paired tests of this
   round (threshold 0.0056). The weights stay as set a priori (no tuning on the evaluation set); the scorer is kept
   because it costs ~3 ms and makes each rank explainable ("type match, interest match, rating").
2. **Headline comparisons (scored systems):** small-model pipeline vs store baseline NDCG **+0.102** [+0.046, +0.156],
   p = 0.0001; large-model vs small-model +0.076 [+0.038, +0.117], p = 0.0003; small model vs (corrected) rules -0.012,
   p = 0.63.
3. **New finding: convention drift.** The small model's product-type accuracy fell from 0.788 (round 3e, draft
   gold) to 0.689, while the large model's rose to 0.856. The review tightened the product-type convention (gift
   requests, learning goals, themes and multi-type kinds -> null; 39% of the gold is now null, 35 of 90). The small model learned
   the old conventions from its training labels: its errors are mostly over-assigning a type (null -> stem 7,
   null -> vehicles 5), with zero invalid outputs. The large model reads its instructions at inference time; the small
   model only knows what its labels taught it.

## Decision -> Round 4b
Align the training labels with the published guidelines (not with any eval instance): one label guide (v2) carrying
the clarified conventions, used by both the comparison extractor and a relabelling of the distilled training data;
retrain the small model; re-run the readers. The prompt version is part of the extraction-cache key so v1 forms are
never reused for v2.

## Round 4b - aligning training labels and the comparison prompt with the guidelines

> **Correction (final code review, K4).** Label guide v2 illustrated its rules with hard cases copied from specific
> evaluation requests ("almost 4", "turns 3 next week", "something he can learn from", "dinosaur toys", ride-ons, spy
> kits, "puts everything in his mouth", "not electronic"). Because v2 drove both the comparison extractor and the
> relabelling of the small model's training data, the 4b-5 results below are kept as recorded but are **not** used for
> the final comparison: label guide **v3** uses generic examples only (no 3- or 4-gram shared with any eval request), the
> comparison extractor and the training labels were regenerated with it, the small model retrained, and the final round
> re-run (see round 5 and `results/round_final/`).
**Change:** label guide v2 (`extract/llm.py`, the clarified conventions) used (a) by the comparison extractor and
(b) to relabel the 1,984 distilled training messages; small model retrained (`extractor_lora_distil_v2`). Rules and
baselines were reused from round 4 (same requests and texts; re-scored on the grown pool).

**Label drift measured on the training data:** product type changed for 433 of 1,984 rows (22%), 399 of them from a
type to null - the old labels over-assigned types, the same error pattern seen on the eval set. Interests changed in
1,799 rows (wording: the parent's words, kind + topic), avoid in 96, age in 15. Relabelling cost $1.92 (100 calls).

| Field | Rules | SLM (v2 labels) | LLM (prompt v2) |
|---|---|---|---|
| Age | 0.933 | 0.978 | 1.000 |
| Budget | 1.000 | 1.000 | 1.000 |
| Product type | 0.722 | 0.711 | 0.822 |
| Avoid | 0.944 | 0.956 | 1.000 |
| Interests F1 (v2) | 0.386 | 0.407 | 0.877 |
| Field accuracy | 0.900 | **0.911** | 0.956 |
| Input tokens per request | 0 | 37 | 1,427 |

| System | NDCG@10 | Violations@10 |
|---|---|---|
| M_rules | 0.736 [0.689, 0.781] | 0.036 |
| M_slm (v2 labels) | 0.738 [0.692, 0.781] | **0.027** |
| M_slm_scored | 0.714 [0.663, 0.763] | 0.028 |
| L_llm (prompt v2) | 0.795 [0.757, 0.830] | 0.010 |
| L_llm_scored | 0.807 [0.769, 0.842] | 0.007 |

Paired, same pool: SLM with v2 labels minus SLM with old labels: NDCG +0.015 [-0.007, +0.039] (p = 0.72), field
accuracy +0.014 (p = 0.42), product type +0.022 (p = 0.73). SLM vs rules NDCG +0.001 (p = 0.66). Scorer effect: small
model -0.024 [-0.048, -0.002] (p = 0.068), large model +0.012 [-0.004, +0.029] (p = 0.29). Large vs small model
(scored): NDCG +0.093 [+0.058, +0.131], p < 0.001.

**Analysis.**
1. Realignment helped a little, not significantly. The product-type convention ("only if the request clearly asks for
   that kind of toy") needs judgement that 4.5k examples do not teach a 0.5B model reliably; the large model applies it
   from the instructions (0.822 vs 0.711).
2. The scorer amplifies the reader: its type and interest bonuses help a little when the form is accurate (LLM) and
   hurt when it is not (SLM). Combined with round 4 (no significant gain for any reader), **the final pipelines drop the
   scorer** and rank by the fused retrieval rank; the visible components stay in the demo as explanation metadata.
3. The guideline-length prompt raised the large model's input from ~1,040 to 1,427 tokens per request (+37%) for no
   accuracy gain - relevant to RQ4's cost comparison.
4. **Limitation:** every decision in rounds 2-4b was taken on the same evaluation requests (no held-out split), so the
   final comparison carries some selection bias for all systems. A fresh test set (author-written requests and the Lamaa
   World catalogue test) is planned for Milestone 3.

## Decisions for Round 5
- Final pipelines: form-driven hybrid retrieval, filters, relax-on-empty, no scorer; small model = `extractor_lora_distil_v2`,
  comparison = Claude Sonnet 5.5 with prompt v2.
- Round 5 measures the explanation step (RQ3): the base small model writing from evidence (v1 instructions as in the
  Milestone 1 scope, v2 with one worked example, and the 1.5B base model), the large-model writer, the template, and a
  no-evidence ablation; plus the stress test and the demo.
