# Code-review findings and their fixes

Two adversarial code reviews were run with Claude Code workflows: each finding came from one of several finder agents
with a distinct lens and was kept only if **both** of two independent refute-by-default skeptics confirmed it.
Regression tests for the fixes are in `tests/`. File paths below reflect the repository layout after `scripts/` was
regrouped into `data/`, `training_data/`, `training/`, `evaluation/` and `reports/` (2026-11-29). `apply_review` (S2) is
part of the evaluation-set tooling, which is kept outside the repository since the same date.

## Review 1 - before round 4 (86 agents: 4 finders, 82 skeptics)

| ID | Lens | File | Finding | Severity | Fixed in |
|---|---|---|---|---|---|
| C1 | metrics-stats | `scripts/reports/make_summary.py` | Final paired-difference table says "positive = better", but for violation@10 a positive value means more violations | high | 3c437de |
| C2 | metrics-stats | `scripts/evaluation/run_eval.py` | violation@10 is scored with the systems' own negation-blind substring avoid filter, so compliant products count as violations | medium | 3c437de |
| C3 | metrics-stats | `src/toyrec/eval/metrics.py` | "Recall@10" divides by min(/rel/, k), which makes it P@10 for almost every query | medium | 3c437de |
| C4 | metrics-stats | `scripts/evaluation/run_eval.py` | --reuse-from keeps old form_* scores and old runs when the eval set changes | medium | 3c437de |
| C5 | metrics-stats | `scripts/evaluation/eval_explanations.py` | eval_explanations crashes on rows whose explanations are null, and reused systems lose their explanations | low | 3c437de |
| C6 | metrics-stats | `src/toyrec/eval/metrics.py` | 10% relative age tolerance counts wrong ages as exact (±1.2 months for infants, ±1 year at ages 10-12) | low | 3c437de |
| C7 | metrics-stats | `scripts/evaluation/eval_explanations.py` | Explanation-metric CIs resample individual explanations, not queries | low | 3c437de |
| C8 | eval-validity | `scripts/evaluation/run_eval.py` | violation@10 reuses the systems' own substring keyword filter: false positives for baselines, and 0 by construction for systems that filter | medium | 3c437de |
| C9 | eval-validity | `scripts/evaluation/run_eval.py` | --reuse-from keeps stale form_* and difficulty columns and reuses runs made for old texts or configs | medium | 3c437de |
| C10 | eval-validity | `src/toyrec/eval/metrics.py` | Reported Recall@10 is capped recall and equals P@10 on 95-97.5% of queries | low | 3c437de |
| C11 | eval-validity | `src/toyrec/pipeline.py` | Model and index load time is timed as request latency and frozen into the cache | low | 3c437de |
| C12 | eval-validity | `scripts/evaluation/eval_explanations.py` | Reused and non-explainer systems are written with null explanations, so eval_explanations crashes or drops them | low | 3c437de |
| C13 | eval-validity | `src/toyrec/extract/llm.py` | Failed LLM calls are billed in the cost log but reported as $0 per request | low | 778bf97 |
| C14 | pipeline | `src/toyrec/retrieval/filters.py` | Avoid filter (and violation@10) matches unanchored substrings and ignores negation | high | 778bf97 |
| C15 | pipeline | `src/toyrec/pipeline.py` | Relaxed (constraint-breaking) candidates are re-scored together with compliant ones and push them out of the top-10 | high | 3c437de |
| C16 | pipeline | `src/toyrec/recommend/scorer.py` | Scorer type_match ignores preschool_leaf_types, so 34% of the catalogue never matches its real type | medium | 3c437de |
| C17 | pipeline | `configs/taxonomy.yaml` | Avoid term lists include the object the parent asked for, so the filter removes the requested products | medium | 778bf97 |
| C18 | pipeline | `src/toyrec/catalog.py` | age_hi treats degenerate ranges (max == min) as real, so a product fits only one exact age | low | 3c437de |
| C19 | pipeline | `src/toyrec/recommend/scorer.py` | Interest regex strips every trailing 's' and anchors only the start, so it over-matches and misses plurals | low | 3c437de |
| C20 | pipeline | `src/toyrec/pipeline.py` | relaxed flag is set even when relaxing adds nothing | low | 3c437de |
| C21 | extract-explain | `src/toyrec/extract/rules.py` | Rule age pattern reads 'is a ...' as age 1 and overrides a stated age | high | 778bf97 |
| C22 | extract-explain | `src/toyrec/extract/rules.py` | Age patterns: months tried first, first match only, 'a month/year ago' read as the age | medium | 778bf97 |
| C23 | extract-explain | `src/toyrec/extract/schema.py` | Schema has no age/budget bounds: small model's age 40 empties results | medium | 3c437de |
| C24 | extract-explain | `src/toyrec/extract/rules.py` | Product-type keywords need an exact word, so plurals miss; rules baseline understated | medium | 778bf97 |
| C25 | extract-explain | `src/toyrec/extract/rules.py` | Rule budget reads piece counts as rupees and keeps only the first match | medium | 778bf97 |
| C26 | extract-explain | `src/toyrec/extract/rules.py` | Age word 'baby' fires on 'baby doll' / 'Baby Shark' and sets age 0.75 | medium | 778bf97 |
| C27 | extract-explain | `src/toyrec/explain/writer.py` | Claim check always allows 1/2/3/5 and request numbers; promised age check missing | medium | 778bf97 |
| C28 | extract-explain | `src/toyrec/llm.py` | Unparsable structured output escapes as ValidationError: no fallback, cost not logged | medium | 778bf97 |
| C29 | extract-explain | `src/toyrec/extract/slm.py` | Missing LoRA adapter silently runs the base model and caches it under the adapter key | medium | 3c437de |
| C30 | extract-explain | `src/toyrec/explain/evidence.py` | Review quotes keep raw HTML (<br />, &#34;) and are not split at line breaks | low | 778bf97 |
| C31 | extract-explain | `src/toyrec/explain/evidence.py` | Quote ranking: filler-word overlap beats rating, so negative reviews become R1 | low | 778bf97 |
| C32 | extract-explain | `src/toyrec/extract/rules.py` | Avoid regexes lack word boundaries and negation scope | low | 778bf97 |
| C33 | extract-explain | `src/toyrec/extract/slm.py` | First-call model load is cached as small-model extraction latency | low | 3c437de |

Split verdicts (one skeptic upheld): S1: Explanations the judge skipped, and explanations with zero claims, both score as 0% unsupported; S2: Relevance cache is keyed only by (qid, asin), and apply_review detects text changes against the draft text; S3: Grounding judge: skipped or zero-claim explanations score 0% unsupported. S1/S3 (skipped or zero-claim explanations counted as grounded) were fixed in 3c437de; S2 (relevance grades not tied to request text) was fixed in 3c437de with text hashes.

Refuted by both skeptics (kept for the record): The distillation prompt quotes eval request q066 and 18 leaked rows reached the final adapter's training set; the leakage check cannot detect this; Explanations the grounding judge skips are scored as perfectly grounded; Extraction cache key ignores adapter weights and presence and the prompt; SLM fallbacks are cached; Judge grades with non-exact ids are dropped, and unjudged products silently count as non-relevant; Small vs large writer compared on different products and evidence. The q066 leakage item was refuted on *impact* (no effect on the prediction), but the contamination was real and was removed anyway (14 rows, adapter retrained).

## Review 2 - final verification (54 agents: 4 number auditors, 1 deliverables critic, 2 code finders, skeptics)

| ID | Lens | File | Finding | Severity | Fixed in |
|---|---|---|---|---|---|
| K1 | correctness | `src/toyrec/explain/writer.py` | The NLI gate rejects texts because of how citation tags are removed, not because of their content | medium | final-verification commit |
| K2 | correctness | `src/toyrec/explain/writer.py` | The constraint-claim rule treats disclaimers ('doesn't say whether it is ... battery-free') as unsupported claims | medium | final-verification commit |
| K3 | correctness | `src/toyrec/explain/writer.py` | The constraint-claim rule misses 'not electronic' / 'non-electronic', so a false claim about the parent's constraint passes both gates | medium | final-verification commit |
| K4 | correctness | `src/toyrec/extract/llm.py` | Label guide v2, used as the LLM extractor prompt and to relabel the small model's training data, copies phrases from evaluation requests | medium | final-verification commit |
| K5 | correctness | `src/toyrec/explain/writer.py` | The keep_entailed gate (G3) returns the kept sentences without re-running the rule check, so it can show uncited fragments | low | final-verification commit |
| K6 | correctness | `src/toyrec/pipeline.py` | The budget guard only catches dollar budgets under $100 that were read as rupees | low | final-verification commit |
| K7 | eval-scripts | `scripts/evaluation/eval_gates.py` | G3 / keep_entailed shows text that no longer passes the rule check (citation, minimum length) | medium | final-verification commit |
| K8 | eval-scripts | `scripts/evaluation/eval_explanations.py` | --merge rebuilds round_5 tables from shard CSVs that were never rescored, so the README reproduction step undoes rescore_grounding | medium | final-verification commit |
| K9 | eval-scripts | `src/toyrec/explain/writer.py` | The constraint-claim rule (G1) ignores negation: a warning in the evidence lets the opposite safety claim through | medium | final-verification commit |
| K10 | eval-scripts | `scripts/reports/make_summary.py` | Writer-ablation table says 'same retrieval', but the large-model row uses its own LLM-based retrieval | low | final-verification commit |
| K11 | eval-scripts | `scripts/evaluation/eval_explanations.py` | No-evidence ablation for the '+ worked example' writers drops the example, so the 0.5B v2 row repeats v1 | low | final-verification commit |

The same verification confirmed 13 number errors in the documents (all corrected) and listed 15 deliverable gaps, addressed in the README, `docs/milestones/m2_checkpoint.md` ('Changes since Milestone 1' and 'Still open') and the documents named there.
