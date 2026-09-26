# 06 - Risk register and assumptions

## Risks
| # | Risk | Likelihood | Impact | Mitigation (decided now) |
|---|---|---|---|---|
| R1 | Total spend (GPU hours + LLM API + pilot) exceeds USD 100 | Medium | Medium | Cache every response; laptop-first compute; Haiku 4.5 and 0.5B models for development; Opus 5 only on a 100-query subset; spend logged per run, USD 30 reserve, weekly check |
| R2 | LLM outages, rate limits or timeouts during demo/eval | Medium | Medium | Rule-based extraction + BM25 + template explanation fallback; retries with backoff; cached demo queries |
| R3 | Hallucinated product facts in explanations | High (without grounding) | High | Evidence-only prompt with citations; claim-level support check; regenerate once, else template |
| R4 | Relevance judgements are subjective | Medium | Medium | Written rubric; graded labels; second annotator on 20 queries with Cohen's kappa; automatic E1 set complements manual E2 |
| R5 | Synthetic E1 queries leak product names (inflated scores) | Medium | High | Generate from attributes only; automated brand/title check; manual review of all 300 |
| R6 | Missing metadata (27% no price) weakens filters | Certain | Low | Soft filters; report coverage; keep unpriced products but rank lower when a budget is given |
| R7 | Dataset skew (67% five-star) hides negative evidence | Certain | Low | Evidence selection includes at least one <= 3-star review when available; discuss in limitations |
| R8 | Scope creep (multi-turn, Sinhala, integrations) | Medium | High | Optional items listed explicitly as out of core scope; no new features after Week 8 |
| R9 | Time pressure: solo project, 12 weeks | Medium | High | Working pipeline first (Week 5-7), improvements later; Week 10 buffer; results for RQ1-RQ2 independent of E4 |
| R10 | Viva: must explain every decision | Certain | High | Decision log in repo; all thresholds in config; own implementation of retrieval, fusion, metrics; weekly commits |
| R11 | Model deprecation or price change during the project | Low | Low | Model IDs and prices recorded per run; pipeline is model-agnostic behind one interface |
| R13 | Transfer gap: US Amazon catalogue vs Sri Lankan store (brands, prices in Rs, no reviews yet) | Certain | Medium | Method is catalogue-agnostic behind one product form; staff-judged pilot measures transfer; differences reported |
| R14 | Customer privacy in the store pilot | Medium | High | Anonymise questions; store no identifiers; nothing identifying sent to the model provider |
| R15 | Store development competes with research time | Medium | High | Store pilot is a stretch goal in Weeks 11-12 only; graded results come from public data |
| R12 | Compute too slow or too expensive | Low | Low | 0.5-1.5B adapters train on the laptop; 3B and the evaluation grid on rented GPUs (~30 h, ~USD 20 of a USD 25 allocation); Colab as backup |

## Assumptions
- A1: Amazon Reviews'23 remains publicly available under its research licence for the project duration.
- A2: Product titles, features and descriptions are a fair proxy for what a real store would index.
- A3: Manufacturer recommended age is accurate enough to act as ground truth for the age filter.
- A4: Anthropic API access with a personal key and budget of about USD 100 is sufficient for all runs.
- A5: The student's own relevance judgements, supported by a rubric and a second annotator sample, are acceptable for a capstone-scale evaluation.
- A6: Parent queries can be represented well by the schema {age, budget, interests, product type, constraints}.
- A8: The Lamaa World Odoo catalogue can be exported by the owner (the student) for the pilot.
- A7: A MacBook Pro (Apple M5 Pro, 24 GB RAM) is sufficient hardware; no GPU training is required.
