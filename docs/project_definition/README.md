# Project Definition Report (CS5998 Milestone 1, Week 4)

**Small Models, Big Trust: Honest Toy Recommendations From a Small AI Model**

> Scope note: the report commits to the reduced scope in `supporting/00_scope_decision_reduced.md`. Supporting docs 03, 04, 12, 13 and 14 describe the fuller design and are kept as future-work notes.

The proposal tells the Lamaa World story (https://lamaaworld.lk): the research on public Amazon toy data is the engine for an AI chat assistant on the student's own Sri Lankan toy store. Graded results come from the public data; the store pilot is a Week 11-12 stretch goal.

| File | What it is |
|---|---|
| `Project_Definition_Report.pdf` | The 3-page submission: a plain-English, visual project proposal (5 figures: the problem, the idea, the data funnel, the scorecard, the timeline). Written in a passive reporting voice under the guide's five template headings (problem statement, data sources, intended methods linked to modules, expected outputs, key risks and assumptions), with a feasibility check inside the risks section |
| `Project_Definition_Report.docx` | Same content in Word, for editing |
| `build_report.py` | Regenerates both files from one content definition (`../Dataset/.venv/bin/python build_report.py`); prints the page count |
| `supporting/_build_report_template_version.py.bak` | Earlier, table-heavy version that answered the template point by point (kept for reference) |
| `supporting/_build_report_narrative_version.py.bak` | Earlier, more technical narrative version (kept for reference) |
| `supporting/_build_report_visual_generic_version.py.bak` | Visual version before the Lamaa World story was added |
| `supporting/_build_report_lamaa_v1.py.bak` | Lamaa World version before the local-first redesign |
| `supporting/_build_report_localfirst_v2.py.bak` | Local-first version before the SLM reframing |
| `supporting/_build_report_slm_v3.py.bak` | SLM version before the research-pitch sharpening |
| `supporting/_build_report_research_v4.py.bak` | Prose research-pitch version before the bullet-and-table rewrite |
| `supporting/_build_report_bullets_v5.py.bak` | First-person bullet version before the passive, template-ordered rewrite |
| `supporting/_build_report_passive_full_v6.py.bak` | Passive full-scope version (router, verifier, explainer) before the reduced-scope rewrite |
| `supporting/_build_report_reduced_v7.py.bak` | Reduced-scope version at 9 pt before the plain-language 11 pt rewrite |
| `supporting/_build_report_plain_v8.py.bak` | Plain-language 11 pt version before the formatting pass (info strip, dark table headers, footer, scope table) |
| `make_proposal_figures.py` | Draws the six proposal figures in `supporting/figures/` (problem, idea, data_funnel, lamaa_path, scorecard, timeline); `lamaa_path` reads counts from `../Dataset/data/processed/lamaa_category_counts.json` |
| `make_architecture_figure.py` | Draws the technical architecture diagram `supporting/figures/architecture.png` (used in the supporting docs) |
| `supporting/` | Detailed material behind every section of the report (see below) |

## Supporting documents
| # | File | Use it for |
|---|---|---|
| 00 | `00_scope_decision_reduced.md` | Final committed scope, exclusions, budget split, completion criterion |
| 01 | `01_scope_and_research_question.md` | Research question, sub-questions, bounded scope, LLM role statement, in/out of scope |
| 02 | `02_dataset_summary.md` | Dataset facts, filtering funnel, final tables, limitations |
| 03 | `03_methodology_and_architecture.md` | Pipeline steps, system variants B0/B1/M1/M2, fixed component decisions, prompt outlines, hallucination definition |
| 04 | `04_evaluation_plan.md` | Experiments E1-E5, query-set construction, metrics, statistics, ablations, error analysis |
| 05 | `05_work_plan.md` | Week-by-week plan, Week 8 definition of done |
| 06 | `06_risk_register.md` | Twelve risks with mitigations; seven assumptions |
| 07 | `07_module_mapping.md` | Methods linked to MDSAI modules |
| 08 | `08_cost_and_dependency.md` | Models, token and cost estimates per 100/1,000 queries, USD 100 budget |
| 09 | `09_reproducibility_checklist.md` | Appendix A checklist, tracked from Day 1 |
| 10 | `10_glossary.md` | Plain-language definitions |
| 11 | `11_lamaa_world_integration.md` | Store facts, why Amazon data first, category coverage, Odoo integration path, privacy |
| 13 | `13_research_positioning_and_publication.md` | Conference-grade framing: RQ1-RQ4, contributions, related-work anchors, target venues, paper skeleton, reviewer risks |
| 14 | `14_end_to_end_feasibility.md` | Train-deploy-serve feasibility: memory and time on the M5 Pro, latency budget by hardware, deployment options and costs for the store, verdict |
| 12 | `12_slm_design_and_training.md` | The SLM-first design: base-model candidates, the three LoRA adapters (extractor, verifier, explainer), router, fine-tuning recipe, token and cost model, deliverable model card |
| - | `figures/architecture.png`, `figures/overview.png`, `figures/catalogue.png` | Architecture diagram and dataset EDA figures |

## Before submitting
1. Replace the GitHub placeholder URL in `build_report.py` (CONTENT, third line) with the real public repo and rebuild.
2. Confirm module codes/titles in Section 3 against the programme handbook (only CS5803 is verified).
3. Re-check the index number and date in the header line.
4. Rebuild: `../Dataset/.venv/bin/python ../Dataset/scripts/06_map_lamaa_categories.py && ../Dataset/.venv/bin/python make_proposal_figures.py && ../Dataset/.venv/bin/python build_report.py` (prints the page count; must be 3).
