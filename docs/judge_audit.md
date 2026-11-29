# Relevance-judge reliability audit

All ranking metrics depend on Claude Opus 5.5 grading (request, product) pairs 0/1/2. This audit checks those grades.

**Method.** 120 judged pairs were drawn at random, stratified by the judge's grade (40 each of 0, 1, 2; 62 different
requests; seed 42; `eval/qrels/audit/sample_blind.jsonl`). Two independent annotator agents graded every pair
**blind** (they saw the same product card as the judge and the same rubric, but not the judge's grade, and the
answer key was kept outside the repository until grading finished). A third annotator graded only the 5 pairs the
first two disagreed on. Consensus = the two annotators' grade if they agree, else the tie-breaker's if it matches one
of them, else the median. Statistics: `scripts/evaluation/judge_audit_stats.py` -> `results/judge_audit/summary.json`.

**Results**

| Measure | Value |
|---|---|
| Inter-annotator exact agreement / quadratic-weighted kappa | 0.958 / 0.971 |
| Judge vs consensus, exact agreement | 0.833 |
| Judge vs consensus, quadratic-weighted kappa | **0.862** |
| Judge vs consensus, within one grade | 0.992 |
| Agreement on relevant (>= 1) vs not relevant | 0.925 |
| Judge stricter than annotators / more lenient | 14.2% / 2.5% |

Confusion (rows = judge, columns = annotator consensus):

| | 0 | 1 | 2 |
|---|---|---|---|
| **0** | 34 | 6 | 0 |
| **1** | 2 | 27 | 11 |
| **2** | 1 | 0 | 39 |

**Reading.** The judge is consistent with careful blind re-annotation (kappa 0.86) and errs on the strict side (it gave
1 where annotators gave 2 in 11 of 120 pairs, e.g. a wooden train set for a "wooden if possible" request), so if
anything NDCG is slightly understated, equally for all systems. The single 2-vs-0 disagreement (a070) is a judgment
call about whether a take-apart car kit with screws breaks "nothing with small parts".

**Limits.** The annotators are Claude agents, the same model family as the judge, so this measures consistency
under the rubric, not agreement with independent human raters; shared blind spots would not show up. The sample is
stratified, so exact agreement is not a population estimate. An author spot-check of the 20 disagreement rows in
`results/judge_audit/items.csv` is the recommended next step.
