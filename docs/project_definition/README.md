# Project Definition Report (CS5998 Milestone 1, Week 4)

**Small Models, Big Trust: Building Evidence-Grounded Toy Recommendations with Small Language Models**

> Scope note: the report commits to the reduced scope in `supporting/00_scope_decision_reduced.md`. Supporting docs 03, 04, 12, 13 and 14 describe the fuller design and are kept as future-work notes.

The proposal tells the Lamaa World story (https://lamaaworld.lk): the research on public Amazon toy data is the engine for an AI chat assistant on the student's own Sri Lankan toy store. Graded results come from the public data; the store pilot is a Week 11-12 stretch goal.

The submitted 3-page report is [`docs/milestones/m1_project_definition.pdf`](../milestones/m1_project_definition.pdf),
written under the guide's five template headings (problem statement, data sources, intended methods linked to
programme modules, expected outputs, key risks and assumptions). This folder holds the design notes behind it
(`supporting/`) and the figures drawn for the proposal (`supporting/figures/`).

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
| - | `figures/` | Used in the submitted report: `problem` (Figure 1) and `idea` (Figure 2). Drawn for the proposal but not used in the submitted version: `data_funnel`, `lamaa_path`, `scorecard`, `timeline`. Also the Milestone 1 architecture diagram (`architecture`) and dataset EDA figures (`overview`, `catalogue`) |
