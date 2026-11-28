# CLAUDE.md - working conventions for this repository

CS5998 capstone "Small Models, Big Trust": evidence-grounded toy recommendation with a small language model.
Read `docs/milestones/m1_project_definition.pdf` for scope; `docs/iterations/` for what has been tried.

## Layout
- `scripts/data/` - dataset build (01-06), thresholds in `configs/data.yaml`. Large data is gitignored.
- `src/toyrec/` - pipeline package: `extract/` (rules, slm, llm), `retrieval/`, `recommend/`, `explain/`, `eval/`.
- `src/toyrec/systems.py` - every evaluated system is a named `System`; add new variants there.
- `scripts/run_eval.py --round round_N --systems A,B --ref A` writes `results/round_N/`.
- `eval/queries/` - parent requests with gold forms; `eval/qrels/judgments.jsonl` - cached LLM relevance grades.

## Rules
- Never backdate commits or invent results. Numbers in docs must come from files in `results/`.
- Every tunable value goes in `configs/*.yaml`; seed 42.
- The cloud LLM is only the comparison system and the judge; never put it in the small-model pipeline.
  All calls go through `toyrec.llm.parse` (cost log, soft warning, optional hard cap in `configs/llm.yaml`).
- Each improvement round gets `docs/iterations/round_N.md`: hypothesis, change, results with CIs, failures, decision.
- Re-score earlier systems when the judged pool grows (pooled metrics depend on the pool).
- `pytest -q` and `ruff check src scripts tests --exclude scripts/data` must pass before committing.
