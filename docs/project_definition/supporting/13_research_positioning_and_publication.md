# 13 - Research positioning: SLM-first agentic commerce and the token economy

## The research pitch in three sentences
Agentic AI systems call language models many times per task, mostly for narrow, repetitive sub-tasks; paying
frontier-LLM prices and latencies for each call is the "token economy" problem. NVIDIA Research (Belcak et al.,
2025) argues that small language models (SLMs) should carry most of these calls, but there is little end-to-end
evidence on a real, trust-critical task with measured quality, faithfulness, tokens and cost. This project builds
that evidence on conversational product recommendation for children's toys: a decomposed agent (understand ->
retrieve -> rank -> verify -> explain) in which each language-model role is filled by a fine-tuned SLM adapter
with a router to a frontier LLM, evaluated on a public benchmark I construct and validated on a live store.

## Research questions (paper-ready)
| RQ | Question | Primary measurement |
|---|---|---|
| RQ1 Task fit | For which roles of an evidence-grounded recommendation agent do fine-tuned 0.5-3B SLMs reach parity with a frontier LLM, and where do they fail? | Per-role quality vs LLM, 95% CIs, by base-model size (0.5B/1.5B/3B) |
| RQ2 Token economy | What routing policy gives the best quality-versus-tokens frontier, and how much of the LLM-only spend can be removed at a fixed quality loss? | Pareto curve: NDCG@10 / support rate vs tokens and USD per 1,000 conversations; routed share |
| RQ3 Faithfulness | Does grounded drafting plus an SLM verifier keep unsupported claims below a target, and how does the SLM verifier compare with an LLM judge against human labels? | Hallucination rate; verifier accuracy, F1, Cohen's kappa vs 300 human labels |
| RQ4 Transfer | Do the adapters, trained on public US data, transfer to a small Sri Lankan catalogue with no reviews, without retraining? | Staff-judged pilot on Lamaa World; routed share and verifier pass rate in the wild |

## Contributions (what a reviewer should find new)
1. **A decomposed public benchmark for conversational product recommendation** built from Amazon Reviews'23 Toys &
   Games: 300 leakage-controlled attribute-derived queries with graded relevance, 60 hand-written parent queries with
   pooled judgements, 100 gold requirement checklists, and 300 human-labelled claim-evidence pairs. Released with code.
2. **An SLM-first agent architecture** where every language-model role is a LoRA adapter on one shared small base
   (extractor, verifier, explainer) with a confidence-and-rules router to a frontier LLM; classic IR and learning-to-rank
   handle retrieval and ranking.
3. **Empirical results on task fit and the token economy**: per-role SLM/LLM parity, the quality-tokens Pareto
   frontier, base-size sweep, and the cost of faithfulness (verifier overhead vs hallucination reduction).
4. **An artefact**: the adapter family, router, model card and reproducible pipeline, plus a transfer case study on
   a real store.

## Related work anchors (to verify and extend during Weeks 5-6)
- SLMs for agents: Belcak et al., "Small Language Models are the Future of Agentic AI", arXiv:2506.02153 (2025).
- Routing and cascades: Chen, Zaharia, Zou, "FrugalGPT", arXiv:2305.05176 (2023); Ong et al., "RouteLLM", arXiv:2406.18665 (2024);
  surveys of dynamic routing/cascading (2025-2026).
- Attributed / grounded generation and its evaluation: Gao et al., "Enabling LLMs to Generate Text with Citations (ALCE)", EMNLP 2023;
  Min et al., "FActScore", EMNLP 2023.
- Conversational and LLM-based recommendation: Jannach et al., "A Survey on Conversational Recommender Systems", ACM CSUR 2021;
  Hou et al., "Bridging Language and Items for Retrieval and Recommendation" (the dataset paper), 2024.
- Distillation of task-specific small models from LLM outputs (e.g., "Distilling step-by-step", Hsieh et al., 2023).
Positioning sentence: prior work routes between *general* LLMs or studies grounding in QA; this work decomposes a
*recommendation agent* into narrow roles, fills each with a fine-tuned SLM, and measures faithfulness and token
economy jointly on a public, reproducible benchmark with a real-store transfer test.

## Target venues (check the current call for papers; cycles below are typical)
| Venue | Track | Typical deadline | Fit |
|---|---|---|---|
| ACM RecSys 2027 | Main / Reproducibility / Industry | ~April 2027 | Recommendation focus, values reproducibility and industry transfer - primary target |
| SIGIR 2027 / SIGIR-AP | Short paper / Resource | ~Jan 2027 (full), later for AP | Retrieval, grounding, benchmark resource |
| CIKM 2027 | Applied research | ~May 2027 | Applied ML systems with cost analysis |
| EMNLP / ACL 2027 | Industry track | ~June 2027 / ~Jan 2027 | SLM fine-tuning, routing, faithfulness |
| ECIR 2028 | Full / IR-for-good | ~Oct 2027 | Reproducibility and evaluation |
Workshops as stepping stones: RecSys workshops on LLMs for recommendation; NLP workshops on efficient / small models.
Timeline: capstone final in Week 12 (late November 2026) -> paper draft December-January -> SIGIR short or RecSys 2027.

## Paper skeleton (8 pages + appendix)
1 Introduction (token economy of agentic commerce; trust in children's products) - 2 Related work - 3 Benchmark
construction - 4 SLM-first architecture and router - 5 Experimental setup - 6 Results: task fit, Pareto frontier,
faithfulness, base-size sweep - 7 Transfer to a live store - 8 Limitations and ethics (synthetic data, single domain,
English) - 9 Conclusion. Appendix: prompts, hyperparameters, model card, reproducibility checklist.

## What makes it "leading conference" quality (and what would sink it)
Strengths reviewers reward: public benchmark with human labels and agreement scores; controlled comparisons with
CIs; joint quality-cost analysis; released artefacts; a real deployment check. Weaknesses to pre-empt: synthetic
query generation (mitigated by hand-written set and leakage audit); single domain (state as scope; method is
domain-agnostic); small human-label sets (report power and agreement); dependence on one LLM vendor for the
upper bound (add one open large model, e.g., a 70B class model via API, if budget allows).
