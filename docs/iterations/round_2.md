# Round 2 - Meaning-based retrieval and a fixed evaluation pool

**Date:** 2026-11-28 · **Results:** [`results/round_2/`](../../results/round_2/)

## Hypothesis
Sentence embeddings will find toys that match what the parent *means* ("loves cars" -> race tracks, trucks)
where BM25 matches incidental words. Fusing both should be at least as good as either alone.

## Changes
1. **Harness fix (from Round 1):** the judged pool is now the union of every system's top-10 (691 new
   judgments, 1,491 in total), and all systems are scored on the shared pool.
2. `B1_dense`: bge-small-en-v1.5 embeddings (384-d, cosine) over title + category + description.
3. `B2_hybrid`: reciprocal rank fusion (k = 60) of BM25 and dense lists.
The filters and rule-based extractor are unchanged, so only the retriever differs.

## Results (80 requests, shared pool, 95% bootstrap CIs)
| System | NDCG@10 | Recall@10 | P@10 | Violation@10 |
|---|---|---|---|---|
| B0_bm25 | 0.689 [0.635, 0.741] | 0.809 | 0.799 | 0.109 |
| B1_dense | 0.791 [0.745, 0.832] | 0.915 | 0.904 | 0.095 |
| B2_hybrid | 0.792 [0.747, 0.835] | 0.897 | 0.884 | 0.106 |

Paired differences vs B0 (Wilcoxon):
- dense: NDCG **+0.102** [+0.049, +0.155], p < 0.001
- hybrid: NDCG **+0.103** [+0.067, +0.139], p < 0.001
- hybrid vs dense: +0.001 [-0.033, +0.035], p = 0.89 (no difference)

By difficulty, hybrid improves easy (0.694 -> 0.820) and medium (0.708 -> 0.813) requests most. Hard
requests improve less (0.644 -> 0.703).

## Analysis
1. **Round 1's numbers were inflated, as suspected.** On the shared pool, B0's NDCG falls from 0.849 to
   0.689. Round 1 is kept for the record, but only shared-pool numbers are compared from now on.
2. **Meaning-based retrieval is the single biggest gain so far** (about +0.10 NDCG, significant).
3. **Hybrid does not beat dense on this set.** Hybrid is kept as the default because it has the
   narrower CI and gives BM25 a say on exact product words (brands, "marble run", "walkie talkie"). The
   tie is reported, not hidden.
4. **Constraint violations did not move** (about 10%). Better retrieval doesn't help a system obey "no
   small parts" or "not electronic". Constraints have to be understood and applied, which is the job of
   the extractor.
5. **Data note (from the EDA):** `batteries_required` is missing for 99.8% of products, so "no batteries"
   can only be checked from product text.

## Decisions for Round 3
- Keep hybrid retrieval. Let the preference form drive the search query (interests + product type) and
  apply avoid-constraints as filters.
- Compare three readers of the request on the same retrieval: rules, the fine-tuned small model and the
  large model.
