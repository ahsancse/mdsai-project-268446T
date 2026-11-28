# CLAUDE.md - working conventions for this repository

CS5998 capstone "Small Models, Big Trust": evidence-grounded toy recommendation with a small language model.
Read `docs/milestones/m1_project_definition.pdf` for scope; `docs/iterations/` for what has been tried.

## Layout
- `scripts/data/` - dataset build (01-06), thresholds in `configs/data.yaml`. Large data is gitignored.
- `src/toyrec/` - pipeline package: `extract/` (rules, slm, llm), `retrieval/`, `recommend/`, `explain/`, `eval/`.
- `src/toyrec/systems.py` - every evaluated system is a named `System`; add new variants there.
- `scripts/run_eval.py --round round_N --systems A,B --ref A [--pairs A:B]` writes `results/round_N/`; reuse
  (`--reuse-from`) only works when requests and texts are unchanged.
- Final systems: `B0_bm25`, `M_rules_final`, `M_slm_final`, `L_llm_final`; final numbers come from `results/round_final/`
  via `scripts/make_summary.py` (never edit `results/summary.md` by hand).
- Explanations: `scripts/eval_explanations.py` (shards + `--merge`), `scripts/eval_gates.py`, `scripts/rescore_grounding.py`.
- `eval/queries/` - parent requests with gold forms (built by `build_parent_requests.py` + `apply_review.py` from
  `review_log.jsonl`); `eval/qrels/` - cached relevance grades (tied to request-text hashes) and grounding judgments.

## Rules
- Never backdate commits or invent results. Numbers in docs must come from files in `results/`.
- Every tunable value goes in `configs/*.yaml`; seed 42.
- The cloud LLM is the comparison system, the judge and (offline) the training-label teacher; never put it in the
  small-model pipeline at request time.
  All calls go through `toyrec.llm.parse` (cost log, soft warning, optional hard cap in `configs/llm.yaml`).
- Each improvement round gets `docs/iterations/round_N.md`: hypothesis, change, results with CIs, failures, decision.
- Re-score earlier systems when the judged pool grows (pooled metrics depend on the pool).
- Never use evaluation requests to design components or training data; data scripts run a phrase-level leakage check.
- Bump `PROMPT_VERSION` (extract/llm.py) when the label guide changes - it is part of the extraction-cache key. Label-guide
  examples must be generic: check them with `toyrec.eval.leakage` (no 3/4-gram shared with any evaluation request).
- README results come from `scripts/update_readme_results.py` (between the RESULTS markers) - never type them by hand.
- `pytest -q` and `ruff check src scripts tests --exclude scripts/data` must pass before committing.
