# 12 - SLM-first design: a custom small-model family, a router, and the LLM for the rest

## Principle
Narrow, repetitive tasks with little variation go to **small language models (SLMs)** fine-tuned by me and run
on my machine. Open-ended or unusual requests go to the **large language model (LLM)** in the cloud. A router
decides per request, and the routed share, tokens, cost and quality are measured. This follows the position
argued by NVIDIA Research (Belcak et al., 2025, "Small Language Models are the Future of Agentic AI",
arXiv:2506.02153) and the direction of vendors such as H2O.ai (open Danube SLMs, Apache 2.0; Enterprise LLM
Studio fine-tuning-as-a-service, 2025).

## Candidate base models (open weights, run locally)
| Model | Size | Licence | Why considered |
|---|---|---|---|
| Qwen 2.5 Instruct | 0.5B / 1.5B / 3B | Apache 2.0 | strong JSON following at small size; 3B is the upper end of the size sweep |
| Llama 3.2 Instruct | 1B / 3B | Llama licence | widely supported; good English |
| H2O Danube 3 | 500M / 4B | Apache 2.0 | vendor the user follows; designed for fine-tuning and offline use |
| SmolLM2 | 1.7B | Apache 2.0 | fully open training recipe |
Decision rule: run the extractor task on all candidates with the same 3,000 examples; pick the smallest model
within 2 points of the best on the held-out test. One base model, several LoRA adapters (one per task), so the
"custom model" is a family of adapters that share weights and memory.

## The tasks and their adapters
| Adapter | Input -> output | Training data (from the research dataset) | Test | LLM counterpart |
|---|---|---|---|---|
| A1 Extractor | parent request -> JSON {age, budget, interests[], product_type, constraints[]} | ~3,000 requests generated from product attributes with templates, paraphrased once by the LLM, hand-checked; gold JSON known by construction | 100 hand-written + 200 held-out synthetic; field accuracy, exact match, invalid-JSON rate | Claude with structured output |
| A2 Verifier | (claim sentence, 5 quotes + product facts) -> supported / not supported | pairs made by taking real review quotes and product facts, with true claims (paraphrased from the evidence) and false claims (altered age, price, feature, or from another product); ~4,000 pairs | 300 hand-labelled pairs; accuracy, F1, Cohen's kappa vs my labels | Claude as judge |
| A3 Explainer | (checklist, product facts, 5 quotes) -> 2-3 sentences, each with a citation tag | distillation: the LLM writes ~2,000 grounded explanations for training triples once, filtered by the verifier and by rules (every sentence cited); the SLM learns to imitate | 100 explanations: verifier pass rate, human support rate, fluency rating | Claude writes the explanation |
| Router | request features + A1 confidence -> SLM / LLM | rules (length > 60 words, > 1 child, non-English, missing fields) plus A1 token-probability confidence < 0.7; threshold tuned on the valid set | routed share, quality of routed vs non-routed | - |
Classic models stay classic: BM25, fine-tuned bge-small embeddings, LightGBM LambdaMART ranker (see 03/04).

## Fine-tuning recipe (planning values; final values in config)
- LoRA rank 16, alpha 32, dropout 0.05, on attention and MLP projections; learning rate 2e-4; 3 epochs; batch 8 with
  gradient accumulation; max sequence 1,024 tokens (A3) / 512 (A1, A2); seed 42.
- Framework: MLX-LM on the laptop for 0.5B and 1.5B; Hugging Face PEFT on rented cloud GPUs (L4/A10G, ~USD 0.5-0.8 per hour, GPU allocation USD 25 of the USD 100 total) for 3B and the evaluation grid.
- Expected time: on the M5 Pro (24 GB): A1 < 40 min, A2 < 40 min, A3 < 90 min for 1.5B. On an L4/A10G at 3B: A1 ~30 min, A2 ~30 min, A3 ~60 min.
- Inference: MLX or Ollama, 4-bit quantised, ~1-2 s per extraction, ~3-5 s per explanation draft.

## Token and cost model (planning figures)
| Task | LLM-only tokens (in / out) | SLM tokens (in / out) | Notes |
|---|---|---|---|
| Understand | ~600 / 150 | ~120 / 60 | SLM needs no instructions or examples |
| Explain | ~3,500 / 400 | ~1,200 / 150 | SLM prompt is evidence only |
| Check | ~800 / 10 per claim (LLM judge) | ~400 / 2 | verifier answers one token |
| Configuration | LLM calls per conversation | API cost per 1,000 conversations |
|---|---|---|
| LLM-only (Opus 5 upper bound; Sonnet 5 as the main LLM comparison) | 2 + judging | ~$34 (Opus) / ~$14 (Sonnet) |
| SLM-first (routed share 25%, Sonnet 5 for escalations) | ~0.4 | ~$4-6 |
| SLM-only (no cloud) | 0 | $0 API; quality measured |

## What is measured (E6)
Per task: SLM vs LLM quality on the same test set with 95% CIs. Per system: tokens per conversation, latency p50/p95,
API cost per 1,000 conversations, routed share, verifier pass rate, hallucination rate. Ablations: no router (all SLM),
no verifier, LLM explainer with SLM extractor, and base-model size sweep (0.5B / 1.5B / 3B).

## Deliverable: the custom model
`lamaa-toy-slm`: one base model + three LoRA adapters + router config + training scripts and data generators, with
a model card (data, intended use, limits, evaluation). Weights or a download script in the repository.
