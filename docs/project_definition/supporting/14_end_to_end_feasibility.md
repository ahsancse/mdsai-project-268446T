# 14 - End-to-end feasibility: train locally, deploy, serve

Scope note: the graded project covers the research problem (benchmark, SLM-first architecture, evaluation). This
document checks that the *whole* solution - training, deployment, inference at Lamaa World - is realistic, so the
research is not a dead end. Only the pilot (Weeks 11-12) touches the store.

## 1. Training feasibility - laptop first, rented cloud GPU for the rest (GPU allocation: USD 25 of the USD 100 total)

### 1a. Cloud GPU options (indicative hourly prices, September 2026; check current rates)
| Provider / GPU | VRAM | ~USD per hour | What it fits |
|---|---|---|---|
| RunPod / Vast.ai / Lambda: NVIDIA L4 or A10G | 24 GB | 0.4-0.8 | LoRA on 0.5-3B in bf16; QLoRA on 7B |
| Same providers: A100 40/80 GB | 40-80 GB | 1.2-2.5 | full-precision LoRA on 7B; faster sweeps |
| Google Colab Pro (T4/L4/A100 by availability) | 16-40 GB | ~USD 10-50/month subscription | convenient notebooks; less control |
| Modal / serverless GPU | per-second | 0.6-1.5 equivalent | short bursts, evaluation jobs |

### 1b. Planned GPU use (about 30 GPU-hours, ~USD 20; 0.5B and 1.5B adapters train on the laptop)
| Job | GPU | Hours | Est. USD |
|---|---|---|---|
| Extractor, verifier and explainer adapters at 3B | L4/A10G | ~8 | ~5 |
| Embedding fine-tune (100K pairs) | L4 | ~1 | ~1 |
| Evaluation inference for all configurations and the 0.5B/1.5B/3B sweep | L4/A10G | ~12 | ~8 |
| Re-runs and mistakes | | ~9 | ~6 |
| **Total** | | **~30** | **~20, allocation 25** |
7B is out of scope unless the USD 30 reserve is untouched by Week 10.

### 1c. Laptop baseline (MacBook Pro, Apple M5 Pro, 24 GB unified memory) - everything below also works locally for 0.5-3B
| Item | Estimate | Basis |
|---|---|---|
| Memory, LoRA on 1.5B (bf16 weights ~3 GB) | 6-8 GB peak | weights + LoRA params + activations at seq 512-1,024, batch 8 |
| Memory, LoRA on 3B (bf16 ~6 GB) | 10-14 GB peak | same; 4-bit QLoRA halves weights if needed |
| Time, extractor adapter (3,000 examples x 3 epochs) | 20-40 min (1.5B), ~1 h (3B) | MLX-LM LoRA throughput on M-series, short sequences |
| Time, verifier adapter (4,000 pairs) | 30-45 min | short sequences, one-token answers |
| Time, explainer adapter (2,000 distilled examples, seq ~1,024) | 60-90 min (1.5B) | longer sequences |
| Embedding fine-tune (100K pairs, bge-small) | < 1 h | sentence-transformers on MPS |
| LambdaMART ranker | < 10 min | LightGBM on ~1M candidate rows |
| Backup | Google Colab T4/L4 | same scripts via PEFT + bitsandbytes |
Verdict: 0.5B and 1.5B adapters train on the laptop in an evening each; 3B adapters and the evaluation grid run on rented GPUs for about USD 20; the whole adapter family can be retrained in one working day either way.

## 2. Inference and latency budget (per conversation, target <= 8 s end-to-end on the SLM path)
| Stage | Tokens (in / out) | 1.5B 4-bit on Apple M-series (~60-100 tok/s) | 1.5B 4-bit on a 4-8 vCPU server (~10-25 tok/s) | Small GPU (T4/L4, ~60-120 tok/s) |
|---|---|---|---|---|
| Understand (extractor) | 120 / 60 | ~1 s | 3-6 s | ~1 s |
| Retrieve + rank (BM25, embeddings, LightGBM) | - | < 0.3 s | < 0.5 s | < 0.3 s |
| Verify (5 products x ~3 claims, batched, 1 output token each) | 15 x 400 / 1 | ~1-2 s | 3-6 s | ~1 s |
| Draft explanations (5 x 150 out, batched or streamed) | 1,200 / 750 | 4-8 s (stream first product in ~1 s) | 30-60 s (too slow: use 0.5B or LLM for drafts) | 3-6 s |
| LLM path (escalation) | 600+3,500 / 550 | 6-15 s network-bound | same | same |
Conclusion: Apple-silicon or a small GPU meets the budget; a CPU-only VPS is fine for extraction and verification but
too slow for five drafts, so a CPU deployment would draft with a 0.5B adapter or route drafting to the LLM. Streaming the
first product's explanation hides most of the wait.

## 3. Deployment options for Lamaa World (Odoo store, low traffic: tens to low hundreds of chats per day)
| Option | One-off | Monthly | Latency | Notes |
|---|---|---|---|---|
| A. Mac mini (M4, 16-24 GB) in the shop running Ollama/MLX server + FastAPI, tunnelled to the website | ~USD 600-1,000 | electricity + ~USD 5 tunnel | best | fits the store's scale; the same machine hosts the vector index; single point of failure -> LLM fallback covers outages |
| B. Cloud CPU VPS (8 vCPU, 16 GB) | 0 | ~USD 40-80 | acceptable for extraction/verify; drafts via 0.5B or LLM | simplest ops; llama.cpp GGUF 4-bit |
| C. Serverless GPU (per-second billing) | 0 | ~USD 20-60 at this traffic | good, cold starts 5-20 s | pay only when used; cold start hidden by keyword results shown first |
| D. Always-on small GPU instance | 0 | ~USD 250-600 | best | over-provisioned for current traffic |
| E. LLM-only via API (baseline for comparison) | 0 | ~USD 34 per 1,000 conversations at Opus 5 prices, ~USD 14 at Sonnet 5 | network-bound | zero ops, full dependence |
Break-even: at 3,000 conversations a month, LLM-only (Sonnet 5) is ~USD 42/month; option A pays back in ~2 years on
API cost alone but wins on latency, privacy and independence; option B or C wins on cost from month one at this
traffic. Recommendation for the pilot: option B or C; for the store long-term: A or C. Decision deferred to Week 11
based on measured routed share and latency.

## 4. Integration path (unchanged from doc 11)
Odoo product export -> shared product form -> indexes -> FastAPI assistant service -> chat snippet on the Odoo website.
Checkout and payments untouched. Anonymous conversation logs for evaluation. Sinhala/Tamil later.

## 5. Operations and monitoring (minimal, but designed in)
Routed share, verifier pass rate, fallback rate, p50/p95 latency, tokens and USD per day; weekly retraining is possible
because the whole adapter set trains in a day; model card and version pinned per deployment.

## 6. Feasibility risks specific to deployment
| Risk | Mitigation |
|---|---|
| 4-bit quantisation hurts adapter quality | evaluate quantised vs full adapters on the same tests (part of E6) |
| Concurrency spikes on a single small machine | queue with keyword results shown immediately; LLM path as overflow |
| Base-model licence limits | prefer Apache-2.0 bases (Qwen 2.5, Danube 3, SmolLM2) for the deployed variant |
| Model drift as catalogue changes | retrieval indexes rebuild nightly; adapters are catalogue-agnostic |

## Verdict
Training: feasible on the laptop for 0.5-1.5B and on rented cloud GPUs (about 30 GPU-hours, roughly USD 20) for 3B and the evaluation grid, inside a USD 100 total project budget shared with the LLM API. Inference: feasible within an 8-second budget on Apple silicon or a small GPU, and
on CPU with a smaller drafting model or LLM drafting. Deployment: several options under USD 100/month at the store's
traffic, each cheaper or more independent than LLM-only. The research scope stays the benchmark, the architecture and
the evaluation; deployment is documented and exercised only through the Week 11-12 pilot.
