# Round 5 - Honest explanations (RQ3), hardening and the final configuration

**Date:** 2026-11-28 · **Results:** [`round_5`](../../results/round_5/) (`explanations_summary.csv`,
`gates_summary.csv`, `stress.csv`), [`round_final`](../../results/round_final/)

## Hypothesis
Writing only from selected evidence (product facts + review quotes) keeps explanations honest; a rule claim check plus
a template fallback catches what the writer still invents. The small model can write these explanations without
extra training (Milestone 1 scope).

## Setup
All small-model variants share the same retrieval (form from the round-4b adapter, no scorer, relax-on-empty), so only
the writer differs. Writers: template (no model); the base Qwen2.5-0.5B with instructions only (the Milestone 1
specification); 0.5B with one worked example (local tokens only); the 1.5B base model with the example; Claude Sonnet
5.5. Each writes 2-3 sentences for the top-3 toys of all 90 requests (270 explanations per writer). Ablation: the same
model sees only the product title (no facts, no reviews) and no worked example (the example itself states facts), so both
0.5B rows share one ablation run. Claude Opus 5.5 splits each text into factual claims and
labels each supported/unsupported against the selected evidence (`src/toyrec/eval/grounding.py`) - exactly what the
writer saw, except in the no-evidence ablation, whose texts are judged against the same full evidence.
CIs resample requests (cluster bootstrap).

## Results - unsupported claims (claim-weighted share of claims; 3,780 judged texts, 0 skipped)
| Writer | No evidence (ablation) | With evidence, raw text | Shown after rule check | Template fallback |
|---|---|---|---|---|
| Template (no model) | - | - | **0.0%** | - |
| Base 0.5B, instructions only (M1 spec) | 43.3% | 33.7% | 0.7% | 96.7% |
| Base 0.5B + worked example | 43.3% (same run as above) | 34.0% | 24.8% | 25.2% |
| Base 1.5B + worked example | 35.8% | 24.7% | 12.8% | 35.6% |
| Claude Sonnet 5.5 | 38.5% | **0.7%** | 0.7% | 9.3% |

Explanations with at least one unsupported claim (raw, with evidence): 0.5B 83-85%, 1.5B 74%, Sonnet 4.1%
[1.5%, 7.0%]. Without evidence: 84-93% for every writer.

Cost of the explanation step per request (3 explanations): 0.5B 735-1,218 local input tokens, 0.67-0.73 s; 1.5B 1,218
local tokens, 1.35 s; Sonnet 1,673 cloud input + 466 output tokens, $0.008, 2.77 s.

## Analysis
1. **Evidence works - fully for the large model, partly for small ones.** Grounding cuts Sonnet's unsupported claims
   from 38.5% to 0.7%. The base small models improve far less (0.5B 43% -> 34%, 1.5B 36% -> 25%): given the same evidence
   they still invent about a quarter to a third of their claims.
2. **The Milestone 1 specification looks honest only because it almost never speaks.** The 0.5B model with
   instructions alone almost never cites a review (11 of 270 texts), so 96.7% of its texts fail the rule check and the
   template is shown; the 3.3% that pass all cite reviews.
3. **The rule check is necessary but not sufficient.** With a worked example the 0.5B model passes the check 75% of the
   time - and a quarter of the claims it then shows are unsupported. The worst kind: **the parent's constraints restated as
   product facts** ("has no small parts", "no batteries needed", "safe for newborns", "not noisy") - safety claims made from
   the request, not the evidence.

## Round 5b - a small local verifier
Changes (`src/toyrec/explain/writer.py`, `configs/explain.yaml`):
- **G1 constraint-claim rule:** a claim about small parts, batteries, noise, screens, mess or safety must also appear in
  the evidence.
- **G2 local NLI verifier** (`cross-encoder/nli-deberta-v3-small`, ~44M backbone / ~142M parameters in total, no cloud call): every sentence must be
  entailed by the evidence (softmax P >= 0.5, set a priori), otherwise the template is shown.
- **G3:** as G2 but only the non-entailed sentences are dropped.
Because the writers are deterministic, the stored outputs were re-gated offline (`scripts/evaluation/eval_gates.py`); only texts
not judged before were sent to the judge.

| Writer | G0 rule check | G1 + constraint rule | G2 + NLI reject | G3 + NLI keep entailed |
|---|---|---|---|---|
| 0.5B + example | 24.8% / 75% | 23.5% / 72% | 1.0% / 4% | 7.2% / 40% |
| 1.5B + example | 12.8% / 64% | 10.0% / 55% | **1.1% / 7%** | 5.1% / 42% |
| Sonnet 5.5 | 0.7% / 91% | **0.6% / 87%** | 0.4% / 4% | 0.5% / 53% |

(unsupported claims, claim-weighted / share of explanations showing the model's own text; recomputed after the final code
review fixed four gate bugs: citation fragments in the NLI check, warning polarity, hedged sentences and "not electronic"
in the constraint rule, and the missing rule re-check of G3's kept text)

- The constraint rule removes the most dangerous error class at a small cost in shown model text.
- The NLI verifier is the step that makes small-model text trustworthy (12.8% -> 1.1%) - but it accepts only 7% of it:
  the base small model rarely writes a fully supported paragraph. Keeping only entailed sentences (G3) shows more model
  text but leaves 5-7% unsupported claims (NLI misses misattributed review content).

**Judge stability.** Parallel judging shards judged 487 identical texts twice: agreement on "has an unsupported claim"
93.4%, mean absolute difference in unsupported rate 0.071 per text (`results/judge_audit/grounding_test_retest.json`). The
cache now keeps the first judgment and every table is computed from one snapshot (`scripts/evaluation/rescore_grounding.py`).

## Decision - final configuration
Rule (trust first): a configuration must keep unsupported claims <= 2%; among those, show the model's own text as often as
possible. This rule was set after seeing the results on the same requests (see the selection-bias limitation in round 4).
- **Small-model pipeline:** 1.5B base writer + worked example + G1 + G2 (1.1% unsupported, model text 7%, otherwise the
  evidence template).
- **Large-model version:** Sonnet 5.5 + G1 (0.6%, model text 87%). The constraint rule applies to every writer as a safety
  rule.

## Hardening - stress test (`scripts/evaluation/stress_test.py`, 13 adversarial cases x 3 systems)
39/39 cases ran without an exception. Observed behaviour:
- Large model: read Sinhala script correctly (age 5, cars), ignored a prompt injection, left "$15" as no budget.
- Small model (out of distribution): read "$15" as Rs 15 (silently returning only unpriced toys), read 4 of the 5 avoid values (missing
  "nothing messy", like the rule reader) but also copied batteries, small_parts and screens into interests (and so into the
  search query), took "size 8" (a uniform) as age 8.
- Rules: converted "$15" to Rs 4,500; could not read Sinhala.
Fixes: model budgets below Rs 100 (and any budget in a request that mentions dollars) defer to the rule reading;
interests that are literally avoid values move to avoid; interests without letters are dropped. On the evaluation set this
changed one small-model form (q080, found while checking the guard's effect - disclosed here). After the final code review
the stress test checks each written expectation instead of only "no exception": on the final systems
(`results/round_final/stress.csv`) all 39 cases run without an exception and the expectations are met in 13/13 (large
model), 11/13 (rules: misses "nothing messy" and "undr 3k") and 11/13 (small model: reads "newborn" as age 0 and reads only two (batteries, small parts)
of the five avoid values).

## Limits
Honesty is measured, helpfulness and fluency are not (the template is honest but plain); the human check of relevance
and honesty promised in Milestone 1 is part of the author's review. The judge is the same model family as the comparison
writer.
