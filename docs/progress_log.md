# Progress log

An honest record of when work was done. The 26 Sep 2026 work was imported on 28 Nov in six commits whose author date is
the time of one of their files (some files are up to 3.5 hours newer; per-file times in
`docs/provenance/import_manifest.csv`); committer dates show when work was added to this repository. Everything else
was committed as it was done. Claude Code was already used for the 26 Sep work (data pipeline, Milestone 1 report,
design notes and figures); from 28 Nov the work was done with the Claude Code coding agent (README, "Where AI models
were used").

| Date | Work | Where |
|---|---|---|
| 2026-09-26 | Data pipeline built locally (download, product table, review streaming, research subset, EDA report, Lamaa World category mapping); Milestone 1 design notes, figures and Project Definition Report (with Claude Code) | commits marked "Import ..." (author date 2026-09-26) |
| 2026-11-28 | Prior work imported (author dates from the 26 Sep file times); repository restructured for Milestone 2 | `scripts/data/`, `configs/`, `docs/` |
| 2026-11-28 | Age-range parsing bug found (11.5% of products) and fixed; dataset rebuilt (33,952 products / 648,752 reviews) | `scripts/data/02_build_products.py`, `data/README.md` |
| 2026-11-28 | Pipeline package, evaluation harness, draft evaluation requests; rounds 1-3e (baseline, hybrid retrieval, small-model extractor and its training-data iterations, distillation) | `src/toyrec/`, `docs/iterations/round_1-3.md` |
| 2026-11-28 | Independent multi-agent review of the evaluation set (17 + 4 agents; 63 accepted changes, 13 of them ruled on by the coding agent), 10 gap-covering requests added, guidelines clarified; blind audit of the relevance judge (kappa 0.86) | `eval/queries/`, `docs/judge_audit.md` |
| 2026-11-28 | Adversarial code review (86 agents, 33 confirmed findings) and fixes with regression tests; leakage of eval phrases into training data found and removed | `docs/iterations/round_4.md`, `docs/failure_modes.md` |
| 2026-11-28 | Rounds 4-5b (scorer, label realignment, explanation honesty with a local NLI verifier), stress test, final comparison, figures, README and checkpoint documents | `docs/iterations/round_4-5.md`, `results/` |
| 2026-11-28/29 | Final verification (54 agents): 13 number errors and 11 code defects confirmed and fixed; label guide v2 found to contain evaluation examples -> guide v3, training labels regenerated, small model retrained, final round re-run; error analysis (oracle and interest swaps), unpriced-items metric, executable stress expectations, provenance manifest, cost report, reproduce.sh | `docs/code_review_findings.md`, `docs/cost_and_dependencies.md`, `results/round_final/` |
| 2026-11-29 | Final documentation audit (multi-agent): 22 confirmed documentation errors corrected | commit `7e183a4` |
| 2026-11-29 | Repository tidied to the deliverables: scripts grouped by stage, build artefacts removed; tool configuration, the helper scripts used to write deliverables (notebook builder, eval-set builder and review tooling, README results writer, diagram and Milestone 1 report builders) and the demo-video notes moved out of the repository; checked by a multi-agent audit and fact-check, confirmed findings fixed (e.g. the review log stays, AI-use statements made explicit) | `scripts/README.md`, README "Honesty notes" |

## Still to do (author)
- Review the evaluation requests and their gold forms, apply corrections, re-run the final round.
- Spot-check the 20 judge/annotator disagreements in `results/judge_audit/items.csv`.
- Human check of relevance and honesty on a sample of final recommendations (Milestone 1 promise).
- Record the demo video.
- Milestone 3: fresh held-out test requests, Lamaa World catalogue test, final report.
