# Round 10 - local-language quick test: modelled local requests for the reader, multilingual search

Status: **pre-registered** (this section and `configs/round10.yaml` were committed before the data was generated and
before any system was run). Results are added below when the runs are complete.

## Why
The largest limitation of the study is the customers' own languages: on the 90 local-context requests the selected
system reaches NDCG@10 0.556 against 0.805 for the cloud model, the embedding model is English-only, and the only
local-language training rows (810, round 7) are English requests rewritten into Sinhala and Singlish. The founder
asked for a practical way to model local data and to fine-tune models for the local context, starting with a quick
test before a full round.

## Hypotheses
- H1 (reader data): requests written from scratch for the Sri Lankan context (Singlish, Sinhala script, mixed and Sri
  Lankan English; short and long; seeded by products of both catalogues; labelled with the label guide) improve the
  0.5B reader's reading score on local requests over the reader trained with translated rows only.
- H2 (search): a multilingual embedding model in place of the English one improves ranking on local requests with
  the same reader.

## Change
- Data: `scripts/training_data/make_local_extractor_data.py` writes `data/training/extractor_local_v5`: the round-7
  set plus new modelled rows (asked: 1,300 training, 130 validation). The teacher (Claude Sonnet 5.5, offline) writes
  each request for a seed product and a specification drawn from a seeded grid; a second call labels it; a row is kept
  only if the label agrees with the specification (age, budget), the script matches the language and no distinctive
  wording is shared with any evaluation request. Inputs: the two product catalogues and the aggregate language profile
  (`data/local/style_profile.json`, word counts only). No customer message, no evaluation request and no external
  dataset is used.
- Reader: Qwen2.5-0.5B, 4-bit, LoRA with the hyperparameters of `extractor_lora_distil_v4_si` (rank 16, alpha 32,
  learning rate 2e-4, 1,000 steps, batch 8, seed 42) -> `models/extractor_lora_local_v5`.
- Search: `intfloat/multilingual-e5-small` (MIT licence, revision `614241f6`, safetensors weights, Sinhala in its
  language list) as the dense model of hybrid retrieval (`configs/retrieval.yaml`, `dense_variants.ml`); BM25, fusion
  and filters unchanged.

## Systems and measures
Retrieval-only systems on the 90 local-context requests (`eval/queries/lamaa_requests.jsonl`), one judged pool
(Claude Opus 5.5), paired tests against the reference:

| System | Reader | Dense model |
|---|---|---|
| `M_slm_si_final` (reference) | 0.5B, translated rows (round 7) | English (bge-small-en) |
| `M10_v5` | 0.5B, + modelled local rows | English |
| `M10_si_ml` | 0.5B, translated rows | multilingual (mE5-small) |
| `M10_v5_ml` | 0.5B, + modelled local rows | multilingual |

Measures: reading score (`form_score5`) and its fields, NDCG@10, violations@10, by language.

## Decision rule (fixed in advance)
- Reader criterion: `form_score5` of `M10_v5` minus the reference, paired bootstrap CI above zero.
- Search criterion: NDCG@10 of `M10_si_ml` minus the reference, paired bootstrap CI above zero.
- English guard: the new reader's `form_score5` on the development and held-out English requests is not lower than
  the original 0.5B reader's by more than 0.01.
- Go to the full round (4B reader on this data, local-language writer, a fresh frozen local test set) if at least one
  criterion is met, with the English guard if the reader criterion is the one met. Otherwise the result is reported as
  negative and the 4B reader is not trained on this data.

## Caveat stated in advance
The 90 local requests were used in rounds 7 to 9, so this is a development result, not a held-out one. A fresh local
test set belongs to the full round.
