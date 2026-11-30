# System architecture

> The Milestone 2 diagrams (problem and solution, data engineering, training and fine-tuning, inference, target deployment, evaluation) are in [`../architecture/`](../architecture/). This page describes the components in more detail.

![Architecture](figures/architecture.png)

## Request path (what runs for every parent message)

```mermaid
flowchart LR
    R[Parent request] --> U[1 Understand<br/>SLM + LoRA -> preference form<br/>fallback: rule reader]
    U --> F[2 Find<br/>BM25 + dense, RRF fusion<br/>filters: age, budget, avoid]
    F -->|fewer than 10 left| X[relax: drop avoid, then budget<br/>age is never relaxed]
    X --> S
    F --> S[3 Select evidence<br/>product facts + review quotes<br/>chosen by rules]
    S --> W[4 Respond<br/>1.5B base model writes from evidence<br/>rule + constraint-claim + local NLI checks<br/>-> template fallback]
    W --> O[Top-10 toys + explanations + evidence]
```

| Stage | Module | What it does | Model? |
|---|---|---|---|
| 1 Understand | `extract/slm.py` (`rules.py` fallback, `llm.py` comparison) | Turns the request into `PreferenceForm` {age, budget LKR, interests, product type, avoid} | Qwen2.5 + LoRA (local, MLX) |
| 2 Find | `retrieval/bm25.py`, `dense.py`, `hybrid.py`, `filters.py` | BM25 (bm25s) and bge-small embeddings, fused by reciprocal rank; hard filters from the form; relax-on-empty | embeddings only |
| (3 Score) | `recommend/scorer.py` | tested in round 4: `w_retrieval*rank + w_type*type_match + w_interest*interest_match + w_rating*bayes_rating`; **not used in the final pipelines** (no gain; amplified reading errors). Its components are still shown in the demo | none |
| 3 Evidence | `explain/evidence.py` | Product facts + up to 3 review sentences ranked by overlap with the request, helpfulness, rating, verified purchase | none |
| 4 Respond | `explain/writer.py`, `template.py` | Qwen2.5-1.5B base (one worked example, no extra training) writes from the evidence; rule check (numbers, product ages, price slot, citations), constraint-claim rule, local NLI verifier (`cross-encoder/nli-deberta-v3-small`); the template is the fallback | base SLM + NLI cross-encoder |

## Offline components
| Component | Where | Notes |
|---|---|---|
| Research dataset | `scripts/data/01-06`, `configs/data.yaml` | Amazon Reviews'23 Toys & Games -> 33,952 children's products, 648,752 reviews |
| Indexes | `data/amazon/indexes/` (gitignored) | rebuilt automatically on first use |
| Extractor training data | `scripts/training_data/make_extractor_data.py`, `paraphrase_extractor_data.py`, `distill_extractor_data.py` | template + paraphrase + distilled pairs; leakage check against the eval set |
| Extractor training | `scripts/training/train_extractor.py`, `configs/extractor.yaml` | MLX LoRA on Apple silicon |
| Evaluation | `scripts/evaluation/run_eval.py`, `scripts/evaluation/eval_explanations.py`, `src/toyrec/eval/` | pooled LLM relevance judging, bootstrap CIs, paired tests, unsupported-claim judging |

## Where the cloud LLM is (and is not) used
- **Not** in the small-model pipeline at request time. The deployed loop makes no cloud call.
- As the **comparison system** (Claude Sonnet 5.5 reads the request and writes explanations from the same evidence).
- As the **judge** (Claude Opus 5.5 grades relevance and checks claims; audited in `docs/judge_audit.md`).
- As the **teacher for the small model's training labels**, offline: paraphrasing (3b-3c), distillation (3e) and
  relabelling (4b; regenerated with label guide v3 for the final round).
- The evaluation requests were generated and reviewed by Claude agents (see the README honesty notes).
- Every call made by the project code goes through `toyrec.llm.parse`, which logs tokens, latency and cost to
  `results/llm_costs.jsonl` (see `docs/cost_and_dependencies.md`).
