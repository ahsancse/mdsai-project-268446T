# Round 10 - local-language quick test: modelled local requests for the reader, multilingual search

Status: **complete**. The plan below and `configs/round10.yaml` were committed (`d6cba9f`) before the data was generated
and before any system was run; the results follow at the end.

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

## Results
**Data.** 1,430 requests were written; 1,155 were kept (208 shared wording with an evaluation
request, 63 were in the wrong script, 3 had a label that disagreed with the specification).
By language: singlish 532, sinhala 370, sl_english 175, mixed 78. The training set has 6,345 rows
(1,050 new), the validation set 691. Teacher cost: $2.77. Training took 7 minutes; validation
loss 3.466 -> 0.121.

**Local-context requests (90; one judged pool, 346 new judged pairs).** Numbers from `results/round_10/final/`.

| System | NDCG@10 [95% CI] | Violations | Reading | Interests F1 | Kind of toy | NDCG@10 English / Singlish / Sinhala |
|---|---|---|---|---|---|---|
| 0.5B reader, translated rows (reference) | 0.472 [0.400, 0.547] | 17.0% | 0.691 | 0.424 | 0.389 | 0.607 / 0.547 / 0.283 |
| **0.5B reader, + modelled local rows** | 0.622 [0.549, 0.695] | 10.3% | 0.777 | 0.718 | 0.478 | 0.717 / 0.718 / 0.431 |
| reference reader, multilingual embeddings | 0.502 [0.431, 0.573] | 16.9% | 0.691 | 0.424 | 0.389 | 0.593 / 0.571 / 0.350 |
| new reader, multilingual embeddings | 0.624 [0.552, 0.694] | 10.8% | 0.777 | 0.718 | 0.478 | 0.701 / 0.723 / 0.440 |
| 4B reader (selected system of the report) | 0.538 [0.464, 0.610] | 13.8% | 0.665 | 0.248 | 0.400 | 0.698 / 0.565 / 0.397 |
| large cloud model | 0.786 [0.741, 0.829] | 1.1% | 0.935 | 0.954 | 0.733 | 0.753 / 0.761 / 0.842 |

Paired differences:
- New reader minus the reference: reading +0.086 [+0.042, +0.129] (p = 0.0001); NDCG@10 +0.150 [+0.085, +0.218] (p = 0.0002).
- Multilingual embeddings minus the reference: NDCG@10 +0.030 [-0.004, +0.062] (p = 0.1424).
- Multilingual embeddings on top of the new reader: NDCG@10 +0.002 [-0.018, +0.022] (p = 0.7795).
- New 0.5B reader minus the selected 4B reader: reading +0.112 [+0.064, +0.158] (p = 0.0000); NDCG@10 +0.084 [+0.016, +0.155] (p = 0.0705).
- Large cloud model minus the new reader: NDCG@10 +0.164 [+0.091, +0.241] (p = 0.0013).

**English guard** (`results/round_10/v5_reader_english.csv`): the new reader's reading score is 0.871 against
0.840 for the original 0.5B reader on the development requests (+0.031 [+0.006, +0.057]) and
0.827 against 0.795 on the held-out requests (+0.032 [+0.008, +0.057]).

## Decision
- Reader criterion: **met** (reading gain with an interval above zero).
- English guard: **met** (English reading is higher, not lower).
- Search criterion: **not met** (the interval of the multilingual model's gain includes zero, and it adds nothing on top
  of the new reader).
- Outcome: go to the full round with this data; the multilingual embedding model is not adopted.

## What this means
- Requests written from scratch for the local context did what translated requests had not: the interests field, the
  largest reading gap, rose from 0.424 to 0.718 F1, and ranking on local requests rose from 0.472 to 0.622. The gap to
  the cloud model (0.786) narrowed from 0.314 to 0.164.
- The small reader with this data now ranks above the selected 4B reader on local requests, at a fifth of the reading
  time and without loss in English. Model size was again not the lever; data written for the context was.
- Sinhala script remains the weak spot (NDCG@10 0.431 against 0.718 for Singlish): reading improved less there, and the
  catalogue text is English.

## Failures and caveats
- This is a development result: the 90 local requests were used in rounds 7 to 9, and the comparison with the 4B
  reader was not part of the rule fixed in advance. A fresh local test set is needed to confirm it.
- One training run, one seed.
- The first training attempt was stopped by the resource monitor after 21 seconds (swap grew by 2.4 GB under memory
  pressure from other applications); it was repeated after memory was freed. Peak wired memory during training was
  14.2 GB, far above the earlier 0.5B runs, because Sinhala-script rows are long in tokens.
- The evaluation runs started without the 10-minute cool-down after training, so the latencies of this round are not
  used.
- A file of WhatsApp lead conversations provided by the founder during this round was not used for training: its own
  labels describe it as simulated, it has 138 distinct customer texts and they are mostly store questions. It was used
  to check the chat's routing rules (commit `5542baa`).

## Round 10b - follow-up fragments, and a confirmation test on a fresh local set
### What the chat showed
The round-10 reader was put into the chat (`M10_final`) and tested through the API (`results/system_v2/M10_final_ftwriter`).
Single requests were read better and answered faster, but scripted conversations got worse (56 of 63 turns correct
against 61 of 63 with the 4B reader). The cause was specific: for a follow-up that is only a fragment ("under 4000"),
the reader invented interests, and the chat replaced the topic. Its training data had two requests of four words or
fewer.

### Change
`scripts/training_data/add_fragment_rows.py` adds 462 follow-up fragments (a budget, an age, both, a constraint, or
"something else") in English, Singlish and Sinhala script, composed from phrase lists with seeded values; the form of a
fragment holds only what it states. No model and no API call. Reader retrained with the same settings ->
`models/extractor_lora_local_v5b` (`M10_v5b`; in the chat `M10b_final`).

### Confirmation test, fixed before any system saw the new set
The 90 local requests have now been used in rounds 7 to 10, and the fragment rows were designed after looking at the
chat's scripted conversations. A fresh set gives a clean check: `eval/queries/lamaa2_requests.jsonl`, 120 requests
written by Claude Opus 5.5 from a seeded scenario grid (`../llm-internals/eval_set/build_lamaa2_requests.py`), with a
fourth language class (mixed script), kinds of toy, age bands and budget amounts in the shares of the founder's lead
file (aggregate counts only), no customer message shown to the writer, near-duplicates of training and earlier
evaluation requests rejected, two independent annotators and an adjudicator, frozen by checksum.

- Primary system: `M10_v5b`; reference: `M_slm_si_final`; also run: keyword baseline, rules, `M10_v5`, the selected
  4B reader (`M6_r`) and the cloud model.
- Confirmed if reading score and NDCG@10 of the primary minus the reference both have paired bootstrap intervals above
  zero.
- Adopted as the reader of the local chat if confirmed, and NDCG@10 is not lower than the 4B reader's (the interval of
  the difference is not entirely below zero), and violations are not higher than the 4B reader's by more than 0.02.
  Otherwise the 4B reader stays the default of the local chat.
- Each system is run once on this set.
- Annotation of the new set: the two annotators agreed on age for 98.3% of the requests, budget 100%, kind of toy
  91.7% and things to avoid 99.2%; 34 of the 120 forms differed (mostly in the interests) and were adjudicated.
- Overlap with training data, stated before the run: no request is nearly identical to a training row (word overlap
  of 0.8 or more was rejected when the set was written), but 26 of the 120 requests (21 Singlish, 5 mixed) share a
  three-word phrase of everyday Singlish with some training row ("kiyala kiyanna puluwanda", "podi kalli nathi").
  The result is therefore also reported on the 94 requests without such a phrase, as a sensitivity check.
