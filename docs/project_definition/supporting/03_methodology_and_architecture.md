# 03 - Methodology and architecture

> SLM-first update (26 Sep 2026): fine-tuned small language models (one base, three LoRA adapters: extractor, verifier, explainer) handle the narrow tasks on my machine; a router sends open-ended or low-confidence requests to the LLM. Full detail in 12_slm_design_and_training.md. The pipeline below is unchanged in shape; the component table shows the local/cloud split.

## Pipeline (one query, left to right)
```
Parent's text query
   |
   v
[1] Preference extraction (LLM, JSON schema)  --fails--> fallback: rule-based extraction (regex for age/price)
   |  {child_age, budget_max, interests[], product_type, constraints[]}
   v
[2] Structured filters (my code): age band compatible, price <= budget (soft if price missing)
   |
   v
[3] Hybrid retrieval (my code): BM25 over doc_text  +  dense embeddings (bge-small-en-v1.5)
   |  fused with Reciprocal Rank Fusion -> top-50 candidates
   v
[4] Ranking (my code): fusion score + rating prior + constraint match -> top-5
   |
   v
[5] Evidence selection (my code): for each product, 5 review snippets by helpfulness x similarity to query
   |
   v
[6] Grounded explanation (LLM): explain each product using ONLY the evidence; cite snippet IDs
   |
   v
[7] Support check (my code + judge model): every claim must map to a cited snippet or a product field
   |  unsupported claim -> regenerate once -> else template explanation
   v
Recommendations + explanations + evidence shown in Streamlit
```

## System variants compared (this is the experimental design)
| ID | Name | Steps used | Purpose |
|---|---|---|---|
| B0 | BM25 baseline | raw query -> BM25 -> top-K | Non-LLM baseline (required by guide) |
| B1 | Dense baseline | raw query -> embeddings -> top-K | Shows the value of semantics without an LLM |
| M1 | Extraction + hybrid | [1] [2] [3] [4] | Tests RQ1 / RQ2 |
| M2 | Full grounded system | [1]-[7] | Tests RQ3 / RQ4 |
| M2-noEV | Ablation: M2 without evidence selection and support check | [1]-[4] + free explanation | Measures how much grounding reduces hallucination |

## Component decisions (fixed now, so there is no ambiguity later)
| Component | Decision | Reason |
|---|---|---|
| Retrieval corpus | `products.doc_text` = title + features + description (31,913 docs) | One document per product; reviews are evidence, not the index |
| Lexical retrieval | BM25 (bm25s library, k1=1.5, b=0.75) | Standard, fast, interpretable baseline |
| Dense retrieval | BAAI/bge-small-en-v1.5 (384-d, runs on CPU/MPS), cosine similarity, exact search with numpy | Free, local, strong for short queries; 31.9K vectors need no ANN index |
| Fusion | Reciprocal Rank Fusion (k=60) | Simple, no tuning, robust in the literature |
| Structured filters | age: product range overlaps child age +/-1 year; budget: price <= 1.1 x budget; products without price kept but down-weighted | Real filters a parent would apply; soft to avoid emptying results |
| LLM (primary) | Claude Opus 5 via Anthropic API, temperature 0, JSON via structured outputs | Quality reference; deterministic settings for reproducibility |
| LLM (cost tiers) | Claude Sonnet 5, Claude Haiku 4.5 | Cost-accuracy ablation (RQ4) |
| Judge model | Claude Sonnet 5 (different from generator) + manual check of 30 explanations | Reduces self-preference bias; manual check calibrates the judge |
| Evidence per product | 5 snippets, <= 60 words each | Fits the prompt budget; enough to support 2-3 claims |
| Caching | Cache LLM responses by (model, prompt hash); embed catalogue once | Keeps re-runs cheap and deterministic |
| Fallback | LLM timeout (10 s) or invalid JSON -> rule-based extraction + BM25 + template explanation ("Recommended because: matches age 3-5, under budget, rated 4.7 by 2,300 buyers") | System never crashes; fallback rate is measured |

## Prompts (outline; full text will be versioned in the repo)
- **Extraction prompt:** system message defines the JSON schema and rules (do not guess age if absent,
  budget in USD, interests as lowercase nouns). One-shot example included.
- **Explanation prompt:** system message: "Use only the evidence below. Every sentence must cite a
  snippet ID like [E2] or a product field like [price]. If evidence is insufficient, say so."
- **Judge prompt:** given a claim and the evidence, answer SUPPORTED / NOT SUPPORTED / UNCLEAR.

## What "hallucination" means here (operational definition)
An explanation is split into atomic claims (one fact per sentence clause). A claim is *supported* if
the judge (and, for the audited subset, the human) finds it entailed by a cited review snippet or a
product field. **Support rate** = supported claims / all claims. **Hallucination rate** = 1 - support rate.
