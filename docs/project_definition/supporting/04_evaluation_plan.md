# 04 - Evaluation plan

All experiments use the fixed dataset splits and seed 42. Every metric is computed per query, then
averaged, with a 95% confidence interval from a paired bootstrap (1,000 resamples). System differences
are tested with the Wilcoxon signed-rank test (alpha = 0.05).

## E1 - Retrieval quality on automatically built queries (300 queries)
- **Source:** 300 held-out test items from the leave-last-out cohort, stratified by subcategory.
- **Query construction:** an LLM writes a parent-style request from the product's *attributes*
  (age band, subcategory, 2 features) without seeing the product title or brand. Queries are checked
  by hand for leakage (no brand or model names).
- **Relevance labels:** the source product = 2 (fully relevant); other products with the same leaf
  category and overlapping age band = 1 (partially relevant); everything else = 0.
- **Metrics:** Recall@10, NDCG@10, MRR. Systems: B0, B1, M1.

## E2 - Retrieval quality on realistic hand-written queries (60 queries)
- **Source:** 60 queries written from a template grid: 6 age bands x 5 budget levels x 10 interests,
  sampled and edited to sound natural (e.g. "birthday gift for a 7 year old who is into space, under $40").
- **Labels:** pooled top-10 results from all systems judged 0/1/2 with a written rubric by the
  student; 20 queries also judged by a second person, reporting Cohen's kappa.
- **Metrics:** Precision@5, NDCG@10. Systems: B0, B1, M1.

## E3 - Preference extraction accuracy (100 queries)
- **Source:** the 60 E2 queries + 40 synthetic queries with deliberately missing or conflicting fields.
- **Gold:** hand-written JSON for each query.
- **Metrics:** per-field accuracy (age, budget, product type), interests F1, exact-match rate,
  invalid-JSON rate. Systems: rule-based fallback vs Haiku 4.5 vs Sonnet 5 vs Opus 5.

## E4 - Explanation faithfulness (100 explanations)
- **Source:** top-1 recommendation for each E2 query and 40 E1 queries, for M2 and M2-noEV.
- **Method:** split explanations into claims; judge model labels each claim; 30 explanations
  re-labelled by hand to measure judge agreement.
- **Metrics:** support rate, hallucination rate, share of explanations that needed regeneration or
  fell back to the template.

## E5 - System behaviour (all E1 + E2 queries)
- **Metrics:** latency p50 / p95 per stage and end-to-end; API cost per query and per 100 / 1,000
  queries (from token counts and published prices); failure rate (timeouts, invalid JSON,
  empty results); fallback trigger rate.
- **Systems:** M2 with each LLM tier.

## E6 - SLM versus LLM, and dependence
- Extractor: rule-based vs fine-tuned SLM vs LLM on the E3 set; routed share under the confidence threshold.
- Explainer: SLM draft vs LLM explanation: verifier pass rate, human support rate, fluency rating (1-5) on 100 items.
- Tokens per conversation and cost per 1,000 conversations for LLM-only, SLM-first, SLM-only.
- Ranker: RRF score vs LambdaMART on held-out purchases (NDCG@10, MRR).
- Embeddings: off-the-shelf vs fine-tuned on E1/E2.
- Verifier: lexical overlap vs fine-tuned SLM verifier vs LLM judge against 300 hand labels (accuracy, F1, Cohen's kappa).
- Base-model size sweep (0.5B / 1.5B / 3B) for the extractor adapter; 7B only if the budget reserve is untouched by Week 10.
- Latency p50/p95 per configuration.

## Ablations (planned, at least two required by the guide at Week 8)
1. M1 without structured filters (retrieval only) - value of the filters.
2. Hybrid vs BM25-only vs dense-only inside M1 - value of fusion.
3. M2 vs M2-noEV - value of evidence grounding.
4. LLM tier sweep (Haiku 4.5 / Sonnet 5 / Opus 5) - cost-accuracy curve.

## Error analysis
For each system, 30 worst queries by NDCG@10 are categorised (age mismatch, budget mismatch,
vocabulary gap, missing metadata, ambiguous query). Reported as a table with examples.
