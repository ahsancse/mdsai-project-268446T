# Failure modes and how the system handles them

The CS5998 guide asks LLM-based projects to show their own pipeline logic, at least one comparison or
ablation, and evidence that they understand failure modes. This page lists the failures seen during the
improvement rounds (`docs/iterations/`) and what the code does about each one.

| # | Failure | Where it was seen | Handling in code | Measured as |
|---|---|---|---|---|
| F1 | Small model returns invalid JSON or values outside the schema | SLM extractor | `parse_form` returns `None`, then the rule extractor fills the form (`extract/slm.py`) | `extract_fallbacks` in `summary.csv` |
| F2 | Cloud LLM times out, is rate-limited, refuses, is cut off at max_tokens, or returns output that does not validate | LLM extractor / explainer | the call is logged first, then `LLMFailure` (carrying the billed usage) is raised; the extractor falls back to rules and the explainer to the template, and the real cost is still reported (`llm.py`, `extract/llm.py`, `explain/writer.py`). Server-side model fallbacks are deliberately off so the compared model never changes silently | `extract_fallback`, explanation `source`, `llm_usd` |
| F3 | LLM spend grows unnoticed | any cloud call | every call logged with tokens and USD; soft warning past `warn_usd`; optional `hard_cap_usd` raises `BudgetExceeded` | `results/llm_costs.jsonl` |
| F4 | Keyword search matches incidental words ("son", "small") | B0, round 1 (q001: tarot deck for a car request) | dense + hybrid retrieval; the query is built from the extracted form | NDCG@10, P@10 |
| F5 | Negated constraints are ignored ("not electronic", "no batteries") | B0/B2, round 1 (q055: P@10 = 0) | constraints are read into `avoid` and applied as text filters | violation@10 |
| F5b | The avoid filter itself misfires: substrings ('app' in 'happy'), negated mentions ('screen-free'), and terms that are the requested object ('music' for a musical toy) | eval critic + code review (C14/C17) | word-bounded, negation-aware regexes over product text; terms the parent asks for are not applied (screens filter removed 32% of the catalogue before, 4% after) | catalogue share removed, violation@10 |
| F6 | `batteries_required` is missing for 99.8% of products | EDA | "no batteries" is checked against product text instead ('No'/'Yes' honoured where present); residual risk documented | violation@10 |
| F7 | Filters remove every candidate (very low budget + narrow age) | 1 request in round 3a | relax step by step (avoid, then budget; age is never relaxed); relaxed items are ranked after every compliant item and the result is flagged | `empty_results`, `relaxed` |
| F7b | A model returns an impossible age (e.g. 40 for "my 40 year old husband") and empties the results | stress test + code review (C23) | ages outside 0-16 / non-positive budgets are replaced by the rule reading (which may be none) | `guarded` |
| F8 | Explanation states a number, age, price or feature not in the evidence | SLM/LLM writer | rule claim check (`explain/writer.check`): invented numbers (citation labels and rating scales stripped first), ages outside the product's range, budget restated as price, missing or unknown citations -> template; the LLM judge measures unsupported claims the rules cannot see | unsupported-claim rate, fallback rate |
| F9 | Extractor learns training-data conventions instead of parent language (synthetic-to-real shift) | SLM, rounds 3a-3d | training-data fixes, label-convention alignment, distilled realistic requests (round 3e) | form accuracy per field |
| F10 | Evaluation pool too shallow inflates NDCG/Recall | harness, round 1 | pooled judging across all systems; earlier systems re-scored on the grown pool | `unjudged@10` |
| F12 | Evaluation phrases leak into training data (a clause from q066 was quoted in the distillation prompt) | code review | phrase-level (content 4-gram) leakage check in every data script; 14 rows removed and the adapter retrained | rows removed |
| F13 | Harness bugs change reported numbers (wrong sign in a summary caption, capped recall shown as recall, stale scores on reuse) | adversarial code review, 33 confirmed findings | fixed with regression tests (260 tests); see `docs/iterations/round_4.md` | - |
| F11 | Judge errors (LLM grades relevance) | evaluation | fixed rubric, cached grades; blind double-annotation audit of 120 pairs (kappa 0.86 vs consensus, judge errs strict) - see `docs/judge_audit.md`; author spot-check pending | weighted kappa, confusion matrix |
