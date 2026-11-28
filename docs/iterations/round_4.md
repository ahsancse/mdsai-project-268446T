# Round 4 - Transparent scoring, on a reviewed eval set and corrected code

**Date:** 2026-11-28 · **Results:** [`round_4`](../../results/round_4/), [`round_4b`](../../results/round_4b/)

## What changed before this round (and why earlier numbers are not directly comparable)
Round 4 is the first round on a **reviewed** evaluation set and on code corrected by an **adversarial code review**.
Earlier rounds are kept as they were run; every system that is compared here was re-run.

1. **Eval set review** (`eval/queries/review_log.jsonl`, `ANNOTATION_GUIDELINES.md`). Three independent AI reviewers per
   batch (gold labels, realism, cross-request consistency), one adjudicator per batch and a global critic: 63 accepted
   changes (difficulty, interests, product type; no text edits), clarified conventions written into the guidelines, and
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
| B0_bm25 (store baseline) | 0.621 [0.564, 0.677] | 0.356 | 0.766 | 0.070 (0.018 / 0.000 / 0.052) | 6 ms |
| B2_hybrid | 0.733 [0.684, 0.780] | 0.406 | 0.862 | 0.068 (0.016 / 0.000 / 0.052) | 8 ms |
| M_rules | 0.738 [0.691, 0.782] | 0.426 | 0.898 | 0.036 (0.017 / 0.000 / 0.019) | 9 ms |
| M_rules_scored | 0.735 [0.688, 0.781] | 0.426 | 0.894 | 0.038 | 12 ms |
| M_slm | 0.725 [0.678, 0.769] | 0.413 | 0.874 | 0.037 (0.021 / 0.000 / 0.016) | 217 ms |
| M_slm_scored | 0.723 [0.671, 0.772] | 0.406 | 0.866 | 0.042 | 217 ms |
| L_llm | 0.794 [0.753, 0.832] | 0.448 | 0.938 | 0.011 (0.000 / 0.000 / 0.011) | 1,467 ms |
| L_llm_scored | **0.799** [0.758, 0.837] | 0.447 | 0.938 | 0.012 | 1,457 ms |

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
   requests, learning goals, themes and multi-type kinds -> null; 31% of the gold is now null). The small model learned
   the old conventions from its training labels: its errors are mostly over-assigning a type (null -> stem 7,
   null -> vehicles 5), with zero invalid outputs. The large model reads its instructions at inference time; the small
   model only knows what its labels taught it.

## Decision -> Round 4b
Align the training labels with the published guidelines (not with any eval instance): one label guide (v2) carrying
the clarified conventions, used by both the comparison extractor and a relabelling of the distilled training data;
retrain the small model; re-run the readers. The prompt version is part of the extraction-cache key so v1 forms are
never reused for v2.
