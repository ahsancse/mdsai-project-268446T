# Round 1 - End-to-end baseline (B0)

**Date:** 2026-11-28 · **Results:** [`results/round_1/`](../../results/round_1/)

## Hypothesis
A store-style baseline (keyword search + age/budget filters) gives usable but noisy results. We need a
working end-to-end loop and an evaluation harness before trying anything better.

## What was built
- `B0_bm25`: BM25 (bm25s, k1=1.5, b=0.75, English stemming) over title + category + description;
  age and budget filters read from the request by the rule-based extractor; template explanation with one
  review quote chosen by word overlap.
- Evaluation harness: 80 draft parent requests (`eval/queries/`), pooled relevance judging (Claude Opus 5.5,
  grades 0/1/2, top-10 per system), NDCG@10, Recall@10, P@10, constraint-violation@10 against the gold
  form, extraction accuracy per field, bootstrap 95% CIs.

## Results (80 requests)
| System | NDCG@10 | Recall@10 | P@10 | Violation@10 | Latency p50 |
|---|---|---|---|---|---|
| B0_bm25 | 0.849 [0.810, 0.885] | 0.988 | 0.799 | 0.109 | 5 ms |

Rule-based extraction (used for the filters):

| Field | Accuracy |
|---|---|
| Age | 0.962 |
| Budget | 1.000 |
| Product type | 0.625 |
| Avoid constraints | 0.962 |
| Interests (soft F1) | 0.400 |
| All four hard fields exact | 0.575 |

By difficulty: violation@10 is 0.000 (easy), 0.081 (medium), **0.365 (hard)**.

## Analysis
1. **The numbers are inflated: this is a harness problem.** Only B0 was judged, so the "ideal" ranking
   used by NDCG and Recall is B0's own list re-sorted. Recall@10 of 0.988 is therefore meaningless.
   Pooled metrics only make sense when several systems add products to the pool.
2. **Keyword search latches onto incidental words.** q001 ("my son is 5 and loves cars ... nothing with
   small parts") returns a tarot deck, fidget toys and a "Wooden Son Doll" because they match "son",
   "small" and "learn". P@10 = 0.3.
3. **Constraint words are matched, not obeyed.** q055 ("drawing tablet that is not electronic, no
   batteries") returns only LCD tablets: P@10 = 0, violation = 1.0. Negation is invisible to BM25.
4. **Rules read numbers well and meaning badly.** Age and budget are nearly perfect, but product type
   (0.63) and interests (0.40) are weak: "microscope", "bath toys", "marble run" and "superheroes" don't
   map to a type without world knowledge. Caveat: the rules and the draft requests were both written by the
   AI coding agent, so the age and budget scores are optimistic.

## Decisions for Round 2
- Fix the harness: judge the union of all systems' top-10 and re-score every system on the shared pool.
  Report earlier systems again on the larger pool.
- Add meaning-based retrieval (sentence embeddings) and fuse it with BM25. Keep the same filters, so the
  only change is the retriever.
