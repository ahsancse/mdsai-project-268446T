# Round 7 - Held-out test set and the local context (RQ6)

**Date:** 2026-11-30 · **Results:** [`round_test/final`](../../results/round_test/final/),
[`round_local/final`](../../results/round_local/final/), `results/round_local/si_reader_english.csv` · **Data:**
[data card](../data/evaluation_sets_card.md) · numbers below are written from the result files by script

## Why this round
Every earlier round used the same 90 requests, so its numbers carry selection bias, and all data was English and
American. This round (a) reports every system once on a held-out test set that was written, double-annotated and frozen
before any run, and (b) asks what the same pipeline would achieve in the store's own context: requests in Sinhala
script, Singlish and Sri Lankan English, and a local catalogue with local-language reviews (a modelled dataset built
on the store's catalogue and an aggregate language profile of its chats).

## Hypotheses
- **H1.** The ordering of the systems on the development requests holds on held-out requests.
- **H2.** The reader trained on English requests loses accuracy on Singlish and Sinhala requests.
- **H3.** Adding Sinhala and Singlish versions of training rows (labels unchanged) recovers reading accuracy in those
  languages without losing accuracy on English requests.

## Change
- Held-out test set of 120 requests (`eval/queries/test_requests.jsonl`), `run_eval.py --split test`.
- Local-context dataset (`data/local/`, `TOYREC_DATASET=local`) and 90 Lamaa-style requests (`--split lamaa`).
- Reader retrained with the M2 recipe on `data/training/extractor_distil_v4_si` (the M2 training rows plus
  810 Sinhala and Singlish rewrites; adapter `extractor_lora_distil_v4_si`; system
  `M_slm_si_final`).

## Results - held-out test set (120 requests, each system run once, one judged pool)
| System | NDCG@10 [95% CI] | Violations@10 | form_score5 | Interests F1 | Median latency (s) |
|---|---|---|---|---|---|
| Keyword baseline | 0.354 [0.302, 0.407] | 21.8% | 0.628 | 0.281 | 0.01 |
| Rules + template | 0.536 [0.485, 0.588] | 20.3% | 0.628 | 0.281 | 0.02 |
| Small-model pipeline (M2) | 0.656 [0.607, 0.704] | 8.7% | 0.795 | 0.631 | 1.56 |
| Qwen3.5-4B fine-tuned reader + M2 writer | 0.689 [0.643, 0.734] | 4.6% | 0.862 | 0.744 | 2.08 |
| Qwen3.5-4B prompted reader, retrieval only | 0.692 [0.648, 0.737] | 0.8% | 0.856 | 0.779 | 0.64 |
| Large-model version | 0.719 [0.678, 0.760] | 1.5% | 0.936 | 0.887 | 4.46 |

- Small-model pipeline vs rules + template: NDCG@10 +0.119 [+0.079, +0.160], p < 0.0001. On the development
  requests the same pair showed no significant difference (+0.009, p = 0.21): the rule reader had been fitted to them
  (its field accuracy is 0.900 there and 0.715 here).
- Large-model version vs small-model pipeline: NDCG@10 +0.063 [+0.024, +0.103], p = 0.03.
- Fine-tuned Qwen3.5-4B reader vs the M2 reader: `form_score5` +0.068 [+0.040, +0.097], p < 0.0001;
  with it the pipeline is not significantly below the large-model version in NDCG@10 (-0.030 [-0.062, +0.000], p = 0.43).
- H1 holds for the order of the four Milestone 2 systems; the distances change.

## Results - local context (90 requests in three languages, modelled catalogue of 598 products)
| System | NDCG@10 [95% CI] | Violations@10 | form_score5 | form_score5: English / Singlish / Sinhala | Own text shown | Unsupported, own text | Median latency (s) |
|:-----------------------|:---------------|------:|------:|:----------------|------:|:-----------|------:|
| Keyword baseline | 0.282 [0.217, 0.351] | 33.7% | 0.539 | 0.768 / 0.529 / 0.400 | - | - | 0.00 |
| Rules + template | 0.336 [0.272, 0.402] | 54.6% | 0.539 | 0.768 / 0.529 / 0.400 | - | - | 0.01 |
| Small-model pipeline as built | 0.447 [0.372, 0.522] | 36.8% | 0.574 | 0.805 / 0.530 / 0.480 | 18.1% | 18.5% (54/292) | 1.37 |
| Small-model pipeline, reader retrained with Sinhala and Singlish rows | 0.491 [0.417, 0.568] | 17.0% | 0.691 | 0.757 / 0.682 / 0.660 | 18.1% | 15.6% (46/294) | 1.42 |
| Qwen3.5-4B fine-tuned reader + small writer | 0.556 [0.480, 0.628] | 13.8% | 0.665 | 0.819 / 0.607 / 0.640 | 14.8% | 20.0% (47/235) | 1.89 |
| Qwen3.5-4B reader, prompted (retrieval only) | 0.586 [0.515, 0.654] | 24.0% | 0.771 | 0.869 / 0.684 / 0.822 | - | - | 0.55 |
| Large-model version | 0.805 [0.761, 0.846] | 1.1% | 0.935 | 0.924 / 0.920 / 0.963 | 68.1% | 1.9% (20/1,052) | 5.79 |

- The small-model pipeline as built on the English data reads the local-language requests poorly: its `form_score5` is 0.574 overall, 0.805 on the English requests but 0.530 on Singlish and 0.480 on Sinhala script, and it reads the child's age correctly in 51% of the requests. It still ranks better than rules + template (NDCG@10 0.447 against 0.336), because dense retrieval partly bridges the languages.
- Retraining the reader with the 810 Sinhala and Singlish rows raises `form_score5` to 0.691 (+0.117 [+0.073, +0.160], p < 0.0001), with age read correctly in 81% of the requests and constraint violations falling from 36.8% to 17.0% of the top-10 products. The gain in NDCG@10, from 0.447 to 0.491, is not significant (+0.044 [-0.034, +0.123], p = 0.16): the interests, which drive the query, remain the weak field (F1 0.424), since the reader must turn Sinhala words into English topics. On the English requests of this set the retrained reader scores 0.757 against 0.805 for the original.
- The newer 4B reader helps more. Fine-tuned (on English data only), it brings the pipeline to NDCG@10 0.556 (+0.109 [+0.029, +0.188], p = 0.005); prompted, it reaches 0.586 with the best interests among the local readers (F1 0.778), reading Sinhala script well (`form_score5` 0.822) but Singlish less well (0.684).
- The large-model version is far ahead in this setting: NDCG@10 0.805, +0.358 [+0.275, +0.440], p < 0.0001 over the small pipeline as built, a much wider gap than on the English requests, at a cloud cost of $13.46 per 1,000 requests and a median latency of 5.79 s against 1.37 s.
- The claim checks transfer less well than the reader. With reviews in Singlish, English and Sinhala as evidence, the small writer's own text is shown in 18.1% of the explanations, and 54 of its 292 claims are unsupported (18.5%); over everything shown the rate is 4.1%, about four times the rate on the English data. The verifier is an English entailment model, so evidence in Singlish or Sinhala no longer constrains what passes. The large model's own text is shown in 68.1% of the explanations with 20 of 1,052 claims unsupported.
- English accuracy is kept: on the development requests the retrained reader scores `form_score5`
  0.838 against 0.840
  (difference -0.002 [-0.030, +0.026]),
  on the held-out requests 0.796 against 0.795
  (+0.001 [-0.029, +0.032]).

## Failures and limits
- The local-context dataset is modelled (product attributes, added products and reviews are written by a language
  model), so these numbers are expectations under its assumptions, not measurements of the live store.
- H3 holds for reading but not for ranking: interests written in Sinhala or Singlish are still read poorly by the
  small readers, and the retrieval query depends on them.
- The claim checks were built for English evidence; with local-language reviews the verifier lets through more
  unsupported claims. A multilingual verifier, or translating the evidence first, is the open problem.
- All labels are LLM-annotated (double annotation with adjudication); no label is human-annotated.

## Decision
- Report the held-out numbers as the main comparison; keep the development numbers as the record of the rounds.
- For the local context: retrain the reader with local-language rows (cheap, no English loss), prefer the 4B reader
  where the hardware allows, and keep a cloud model for the requests the small readers cannot read, until a
  local-language verifier and more local data exist.
