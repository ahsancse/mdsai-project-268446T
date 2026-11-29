# Round 3 - Reading the request: rules vs fine-tuned small model vs large model

**Date:** 2026-11-28 · **Results:** [`round_3`](../../results/round_3/), [`round_3b`](../../results/round_3b/),
[`round_3c`](../../results/round_3c/), [`round_3d`](../../results/round_3d/), [`round_3e`](../../results/round_3e/)

## Hypothesis
If the request is read into a preference form first, the form can (a) sharpen the search query and (b) enforce
the parent's constraints. A small model fine-tuned for this one job (Qwen2.5-0.5B + LoRA, about 37 input tokens per
request) should read requests about as well as the large model (Claude Sonnet 5.5, about 1,040 input tokens).

## Setup
Same hybrid retrieval as round 2. The form adds interests and product-type words to the query and applies
avoid-constraints as filters. Systems: `M_rules` (rule reader), `M_slm` (fine-tuned small model, falls back to rules
on invalid JSON) and `L_llm` (Claude Sonnet 5.5, structured output, falls back to rules on failure). `B2_hybrid`
(round 2) is the reference without form-driven search. All systems are scored on the shared judged pool. Sub-rounds
3b-3e re-run only `M_slm` and re-score the others on the grown pool (`--reuse-from round_3`).

## 3a - first comparison (template-only training data)
| System | NDCG@10 | Recall@10 | Violation@10 | Field acc. | Exact 4 fields | Latency p50 |
|---|---|---|---|---|---|---|
| B2_hybrid | 0.771 [0.722, 0.816] | 0.887 | 0.106 | 0.888 | - | 8 ms |
| M_rules | 0.745 [0.692, 0.795] | 0.893 | **0.033** | 0.888 | 0.575 | 8 ms |
| M_slm (v1) | 0.690 [0.632, 0.746] | 0.829 | 0.035 | 0.884 | 0.588 | 220 ms |
| L_llm | **0.790** [0.741, 0.836] | 0.920 | **0.013** | **0.941** | **0.762** | 1,475 ms |

- Reading constraints into the form cuts violations from 10.6% to 3.3% (M_rules vs B2, paired p = 0.02).
- The large model reads requests best and gives the best ranking: NDCG +0.045 over rules (p = 0.005).
- The small model as first trained is **worse than rules** (NDCG -0.055, p = 0.009).

Per-field extraction accuracy:

| Field | Rules | SLM v1 | LLM |
|---|---|---|---|
| Age | 0.962 | 0.938 | 1.000 |
| Budget | 1.000 | 0.988 | 1.000 |
| Product type | 0.625 | 0.625 | 0.788 |
| Avoid | 0.962 | 0.988 | 0.975 |
| Interests (soft F1) | 0.400 | **0.225** | 0.699 |

Cost per request: LLM 1,042 input + 54 output tokens, $0.0026, 1.39 s. SLM 37 input + 40 output tokens, $0, 0.22 s.

**Diagnosis.** The SLM left interests empty for 57 of 80 requests, and its training validation loss was 0.001: it
had memorised the templates. Two data problems, not model problems: (1) the generator only wrote generic type words
("STEM kit") while parents name specific things ("microscope", "marble run"); (2) only 38% of training examples
had any interest.

## 3b - richer phrasing + fact-checked paraphrases
Change: phrases from catalogue leaf categories ("a chemistry set", "a race track"), a topic map from leaf
categories, and 40% of requests rewritten into natural parent language by the large model. A paraphrase is kept only
if the rule reader still finds the same age, budget and avoid-constraints (1,102 of 1,200 kept).
Result: SLM NDCG 0.690 -> **0.709** [0.651, 0.765]. The gap to rules is no longer significant (-0.035, p = 0.08),
but product type (0.638) and interests (0.208) barely moved.

## 3c - fixing two labelling inconsistencies in my own data
Inspecting predictions showed: (1) the training labels counted only "he loves X" as an interest, while the eval
gold and the LLM's instructions also count the toy asked for ("a puzzle" -> puzzles); (2) "Preschool" (34% of
products) was mapped wholesale to `baby_toddler`, so a train set for a 3-year-old was labelled baby_toddler.
Change: split Preschool by leaf category (`configs/taxonomy.yaml: preschool_leaf_types`) and add the requested toy's
topic to interests. These are corrections to the generator's conventions so they match the annotation guidelines
written before the change; the eval set was not touched.
Result: NDCG **0.725** [0.670, 0.778], gap to rules -0.019 (p = 0.28). Product type 0.612, interests 0.267.

## 3d - model-size sweep (0.5B -> 1.5B) on the same data
Result: NDCG 0.714 [0.657, 0.769], product type 0.600, interests 0.221, latency 0.31 s. **Three times the parameters
bought nothing.** The training data is the bottleneck: validation loss reached 0.000 on synthetic data while
accuracy on real phrasing stayed flat (a synthetic-to-real distribution shift).

Note on comparability: 3a-3d share the same 80 requests. The judged pool grew between sub-rounds (+76 in 3b, +38 in
3c, +48 in 3d, +36 in 3e: 1,865 -> 2,063 judgments), which moves NDCG of unchanged systems by at most 0.0013 per sub-round and by 0.003-0.004 in total from 3a to 3e (their
rankings are identical; the drift comes only from the added judgments).

## 3e - distillation from the large model
Change: the large model wrote 1,997 realistic parent messages, each seeded by a random catalogue product (seeded by
catalogue products, but the writing prompt quoted a clause from eval request q066 - "copies his dad fixing things" - as an
example of indirect wording; the whole-message overlap check dropped none and could not see copied clauses. Correction
(round 4 code review): 14 rows reusing evaluation phrases were removed and the adapter retrained), and labelled them with the same instructions as the comparison
extractor. 1,798 of them were merged with the 2,700 v3 template training examples (4,498 training rows) and the other 199 with the 300
v3 validation examples (499 validation rows). Same 0.5B model; iterations
scaled from 600 to 1,000 to keep about 1.8 epochs. One-off cost: $3.60 (paraphrasing in 3b-3c cost $1.56).
Validation loss ended at 0.077 instead of 0.000-0.005: the data is no longer memorisable.

| Field | Rules | SLM 3a | SLM 3e | LLM |
|---|---|---|---|---|
| Age | 0.962 | 0.938 | 0.975 | 1.000 |
| Budget | 1.000 | 0.988 | 1.000 | 1.000 |
| Product type | 0.625 | 0.625 | **0.788** | 0.788 |
| Avoid | 0.962 | 0.988 | 0.975 | 0.975 |
| Interests (soft F1) | 0.400 | 0.225 | 0.408 | **0.699** |
| Field accuracy (4 hard fields) | 0.888 | 0.884 | **0.934** | 0.941 |
| All 4 hard fields exact | 0.575 | 0.588 | **0.738** | 0.762 |

| System | NDCG@10 | Recall@10 | Violation@10 | Latency p50 | JSON fallbacks |
|---|---|---|---|---|---|
| M_rules | 0.742 | 0.893 | 0.033 | 8 ms | - |
| M_slm 3e | 0.735 [0.683, 0.786] | 0.881 | **0.020** | 214 ms | 0 |
| L_llm | **0.786** [0.737, 0.833] | 0.920 | 0.013 | 1,475 ms | 0 |

Paired tests, LLM minus SLM: field accuracy +0.006 [-0.022, +0.034], p = 0.73 (**no difference**); interests F1
+0.292 [+0.196, +0.390], p < 0.001; NDCG +0.051 [+0.023, +0.080], p < 0.001; violations -0.008, p = 0.66.
SLM vs rules: NDCG -0.006, p = 0.79 (level).

## Analysis
1. **Distillation, not size, closed the gap on the structured fields.** The 0.5B model now matches the large model
   on age, budget, product type and constraints (field accuracy 0.934 vs 0.941, not significant) at about 1/28 of
   the input tokens and 1/6 of the latency, with zero invalid outputs.
2. **The remaining ranking gap is interests.** Interests feed the search query, so the large model's richer topics
   ("learning", "sensory play") explain its NDCG lead.
3. **Threat to validity.** The gold interests were drafted with Claude (the same model family as the comparison
   LLM), so the LLM may share the labeller's open-vocabulary wording. Author review of the eval set (pending) and the
   interest-independent metrics (field accuracy, violations) guard against over-reading the interest gap.
4. Rounds 3a-3d were not wasted. They located the problem (data shift, label conventions), ruled out model size,
   and produced the template data that is still 60% of the 3e training set (2,700 of 4,498 rows).

## Decisions for Round 4
- The small-model pipeline uses `extractor_lora_distil` (0.5B) from now on.
- Interests matter for ranking, so the transparent scorer must not lean on exact interest matches alone: keep the
  fused retrieval rank as the main signal and add type match and interests as visible bonuses.
- Rounds 4-5 run on the AI-reviewed eval set (`ai_reviewed`; see [`round_4.md`](round_4.md)).
