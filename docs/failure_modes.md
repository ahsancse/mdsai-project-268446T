# Failure modes and how the system handles them

The CS5998 guide asks LLM-based projects to show their own pipeline logic, at least one comparison or
ablation, and evidence that they understand failure modes. This page lists the failures seen during the
improvement rounds (`docs/iterations/`) and what the code does about each one.

| # | Failure | Where it was seen | Handling in code | Measured as |
|---|---|---|---|---|
| F1 | Small model returns invalid JSON or values outside the schema | SLM extractor | `parse_form` returns `None`, then the rule extractor fills the form (`extract/slm.py`) | `extract_fallbacks` in `summary.csv` |
| F2 | Cloud LLM times out, is rate-limited, refuses, or returns no parsed output | LLM extractor / explainer | `LLMFailure` is raised; the extractor falls back to rules and the explainer to the template (`llm.py`, `extract/llm.py`, `explain/writer.py`) | `extract_fallback`, explanation `source` |
| F3 | LLM spend grows unnoticed | any cloud call | every call logged with tokens and USD; soft warning past `warn_usd`; optional `hard_cap_usd` raises `BudgetExceeded` | `results/llm_costs.jsonl` |
| F4 | Keyword search matches incidental words ("son", "small") | B0, round 1 (q001: tarot deck for a car request) | dense + hybrid retrieval; the query is built from the extracted form | NDCG@10, P@10 |
| F5 | Negated constraints are ignored ("not electronic", "no batteries") | B0/B2, round 1 (q055: P@10 = 0) | constraints are read into `avoid` and applied as text filters | violation@10 |
| F6 | `batteries_required` is missing for 99.8% of products | EDA | "no batteries" is checked against product text instead; residual risk documented | violation@10 |
| F7 | Filters remove every candidate (very low budget + narrow age) | 1 request in round 3a | relax filters step by step (avoid, then budget) and mark the result as relaxed (round 5) | `empty_results` |
| F8 | Explanation states a number, age or feature not in the evidence | SLM/LLM writer | rule claim check (`explain/writer.check`); failing text is replaced by the template; LLM judge measures unsupported claims | unsupported-claim rate, fallback rate |
| F9 | Extractor learns training-data conventions instead of parent language (synthetic-to-real shift) | SLM, rounds 3a-3d | training-data fixes, label-convention alignment, distilled realistic requests (round 3e) | form accuracy per field |
| F10 | Evaluation pool too shallow inflates NDCG/Recall | harness, round 1 | pooled judging across all systems; earlier systems re-scored on the grown pool | `unjudged@10` |
| F11 | Judge errors (LLM grades relevance) | evaluation | fixed rubric, cached grades; blind double-annotation audit of 120 pairs (kappa 0.86 vs consensus, judge errs strict) - see `docs/judge_audit.md`; author spot-check pending | weighted kappa, confusion matrix |
