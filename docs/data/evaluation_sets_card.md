# Data card - evaluation request sets and the local-context dataset

All numbers below come from files in `results/` and `eval/` (named per row). Splits follow one rule: **nothing used
to choose a model or a rule is used to report its final quality.**

## Roles of the splits
| Split | File | Size | Role | Used for selection? |
|---|---|---|---|---|
| Reader training | `data/training/extractor_distil_v3/train.jsonl` | 4,485 request-form pairs | fits the small reader (LoRA) | training |
| Reader validation | `data/training/extractor_distil_v3/valid.jsonl` | 498 pairs | model screening in round 6 (Stage B), early checks | yes |
| Development requests | `eval/queries/parent_requests.jsonl` | 90 | every improvement round (1-6); pre-registered round-6 adoption test | yes |
| **Held-out test requests** | `eval/queries/test_requests.jsonl` | 120 | final, unbiased comparison; each system run once | **no** |
| **Lamaa-style requests** | `eval/queries/lamaa_requests.jsonl` | 90 (40 Singlish, 30 Sinhala script, 20 English) | reading requests in the customers' languages; real-catalogue test | **no** |
| Local-context dataset | `data/local/processed/` | 598 products, 10,410 reviews | the same study in the Sri Lankan context (`TOYREC_DATASET=local`) | no |
| Reader training, local languages | `data/training/extractor_distil_v4_si/` | 4,485 + 810 Sinhala / Singlish rows (validation 498 + 88) | retrains the reader for the customers' languages | training |

## Held-out test requests (120)
- **Design.** A seeded grid (seed 42) of 120 scenarios stratified by sender, age band, budget phrasing, request shape,
  constraint and writing style, with a topic seed drawn from the catalogue's leaf categories
  (`../llm-internals/eval_set/build_test_requests.py`). No model output and no development result entered the design.
- **Writing.** Claude Opus 5.5 wrote one request per scenario. Automatic checks: 4-110 words; no content 4-gram shared
  with any reader-training row; no content 3-gram shared with a development request; no near-duplicate in the set
  (21 rewrites, `eval/queries/test_requests_write_log.json`).
- **Gold forms.** Two independent annotators on different models (Claude Opus 5.5 through the API; a Claude Fable 5.2
  agent with no access to the first annotator's labels), both from the written guidelines and the text only. A third,
  blinded adjudicator (forms shown unnamed, in random order) ruled on the 58 requests where they differed in a
  structured field or in the interests. Claude Sonnet 5.5 - the comparison system - took no part.
- **Agreement before adjudication** (`results/test_set/annotation_agreement.json`): age 99.2%, budget 99.2%, avoid
  93.3%, product type 85.8% (Cohen's kappa 0.78), all structured fields 80.0%, interests F1 0.87. Scored the way a
  reader is scored, one annotator reaches `form_score5` 0.93 against the other - a practical ceiling for readers.
- **Freeze.** `eval/queries/test_requests.sha256`, committed (`8a9e570`) before any system was run on the set.
- **Composition.** Age stated in 109 requests, budget in 66, product type in 43, at least one avoid constraint in 53;
  scenario difficulty 11 easy / 57 medium / 52 hard.

## Lamaa-style requests (90)
- **Why.** The development and held-out requests are in English with a few Sri Lankan words; the store's customers
  write mostly in Singlish and Sinhala. This set tests reading in those languages. Its content comes from a seeded
  grid over the store's catalogue categories (`../llm-internals/eval_set/build_lamaa_requests.py`).
- **Writing and labels.** Same protocol as the held-out test set; the writer saw a description of the register and a
  few anonymised real customer messages as style examples (read at run time, stored nowhere and not part of the set). Gold
  forms annotate the meaning, with interests as English topics. All structured fields agreed between the two
  annotators; 5 interest lists were adjudicated (`results/local/requests_annotation_agreement.json`).
- **Freeze.** `eval/queries/lamaa_requests.sha256`, committed (`619275e`) before any system was run on the set.

## Author's check of 100 test items
The author then checked 100 test items: 50 held-out test requests and 50 Lamaa-style requests, sampled with a fixed seed and stratified by difficulty and by language. With the gold labels visible, the author judged 98 of the 100 forms fully correct (98%, 95% CI [0.95, 1.00]): 48 of 50 held-out and 50 of 50 Lamaa-style forms. Both disagreements concern a labelling convention, not a misreading: whether the word "baby" alone fixes an age (the guidelines assign 0.75 years) and whether "nothing electronic" also excludes batteries (the guidelines map it to screens only). This is a verification, not a blind annotation, so it bounds the error rate of the labels from above loosely; the frozen request files were not changed. Per field, the author agreed on age in 99%, budget 100%, interests 100%, product type 100% and avoid 99% of the items (`results/test_set/author_check.json`; record: `eval/queries/author_check.csv` and the filled sheet `eval/queries/author_check_sheet.xlsx`; two corrections had been typed one row too low and were moved with the author's confirmation, as noted in the sheet).

## Local-context dataset (`data/local/`, a model study)
**Question it answers:** if the store had its own product, review and request data, as the Amazon research dataset
has, what could the same pipeline achieve in the Sri Lankan context? The dataset has the tables and columns of the
Amazon research dataset, so every script runs on it unchanged (`TOYREC_DATASET=local`). Builder:
`scripts/local_data/build_local_dataset.py`; numbers below from `data/local/processed/stats.json`.

- **What is real.** (a) The store's catalogue export: names, categories and prices in rupees of
  118 products. (b) The store's WhatsApp chats, used for one
  thing only: an aggregate language profile (`data/local/style_profile.json`) - the share of Latin-letter, Sinhala-script
  and mixed-script messages (87% / 7% /
  3%), message length (median 3 words) and the
  123 words and 18 word pairs that occur in at least five
  different conversations. No customer message is part of any dataset or experiment, and no message text is in the
  repository.
- **What is modelled** (written by Claude Opus 5.5 from seeded plans, seed 42):
  - *Product attributes* the export lacks: age range, Amazon-style subcategory and leaf category, features,
    description, batteries, number of pieces. They are plausible assumptions, not the store's specifications.
  - *480 further products* typical of Sri Lankan toy retail, planned over
    17 subcategories, five age bands and five price bands, so that every product type of the preference form is covered.
  - *10,410 customer reviews*, 15-20 per product (mean
    17.4), as in the Amazon subset; star ratings drawn to match that subset's shares
    (5 stars: 67.9%; 1 star: 6.1%); languages following the language profile:
    Singlish 54%, English 35%, Sinhala
    script 7%, mixed 3%. Each review is
    written for its product record (age of the child, build, battery, delivery, value) at a fixed rating and length.
- **Requests.** Test: the 90 Lamaa-style requests above. Reader training in the customers' languages:
  810 Sinhala and Singlish versions of training rows (labels unchanged; each rewrite
  fact-checked for age and budget and checked against every evaluation request; 445 of 450
  Sinhala and 365 of 450 Singlish rewrites kept), plus 88 validation rows
  (`scripts/training_data/translate_extractor_data.py`).
- **What the study can and cannot show.** It shows how the method behaves with local-language requests and reviews
  on a catalogue of this size and shape. Because the reviews and attributes are modelled, absolute quality numbers on
  it are an expectation under these assumptions, not a measurement of the live store.
