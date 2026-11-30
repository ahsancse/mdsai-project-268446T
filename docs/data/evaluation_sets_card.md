# Data card - evaluation request sets and the real customer-message corpus

All numbers below come from files in `results/` and `eval/` (named per row). Splits follow one rule: **nothing used
to choose a model or a rule is used to report its final quality.**

## Roles of the splits
| Split | File | Size | Role | Used for selection? |
|---|---|---|---|---|
| Reader training | `data/extractor_distil_v3/train.jsonl` | 4,485 request-form pairs | fits the small reader (LoRA) | training |
| Reader validation | `data/extractor_distil_v3/valid.jsonl` | 498 pairs | model screening in round 6 (Stage B), early checks | yes |
| Development requests | `eval/queries/parent_requests.jsonl` | 90 | every improvement round (1-6); pre-registered round-6 adoption test | yes |
| **Held-out test requests** | `eval/queries/test_requests.jsonl` | 120 | final, unbiased comparison; each system run once | **no** |
| **Lamaa-style requests** | `eval/queries/lamaa_requests.jsonl` | 90 (40 Singlish, 30 Sinhala script, 20 English) | reading requests in the customers' languages; real-catalogue test | **no** |
| Real customer messages | `data/lamaa/{train,valid,test}.jsonl` (private) | 898 / 82 / 229 labelled messages (871 / 82 / 227 usable for modelling); the split assigns 424 / 60 / 121 conversations, of which 281 / 34 / 75 contain a labelled message | intent classification on real chat traffic | validation only |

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
- **Why.** In the store's real chats, messages that state a child's age or ask what would suit are rare (see below)
  and are personal data, so the test set takes its *style* from the real messages and its *content* from a seeded
  grid over the store's catalogue categories (`../llm-internals/eval_set/build_lamaa_requests.py`).
- **Writing and labels.** Same protocol as the held-out test set; the writer saw a description of the register and a
  few anonymised real messages from the training split of the chat corpus (read at run time, stored nowhere). Gold
  forms annotate the meaning, with interests as English topics. All structured fields agreed between the two
  annotators; 5 interest lists were adjudicated (`results/lamaa/requests_annotation_agreement.json`).
- **Freeze.** `eval/queries/lamaa_requests.sha256`, committed (`619275e`) before any system was run on the set.

## Real customer messages (Lamaa World WhatsApp, 19 Sep - 21 Oct 2026)
- **Source.** 651 exported conversations between customers and the store; 605 contain messages. 7,193 messages, of
  which 1,918 from customers (`results/lamaa/corpus_stats.json`).
- **Privacy.** Processing is local (`src/toyrec/lamaa.py`): conversations get salted ids; phone numbers, dates and
  long digit runs are masked; messages carrying order details are replaced by a placeholder; messages an annotator
  flags as still showing personal data are masked and excluded from modelling. Raw and derived message text is
  gitignored (`data/lamaa/`); only code, guidelines and aggregate statistics are in the repository.
- **What customers write.** 527 of the 605 conversations open with the advertisement's default message. After
  removing those openers, media and masked order details, 1,209 content messages remain (982 distinct), with a
  median length of 3 words; 1,051 use Latin letters (Singlish or English), 87 are in Sinhala script, 38 mix scripts,
  4 are in Tamil script and 29 contain no letters (numbers, emoji).
- **Labels.** One primary intent out of 15, language, child age, budget and product mention
  ([`eval/lamaa/ANNOTATION_GUIDELINES.md`](../../eval/lamaa/ANNOTATION_GUIDELINES.md)). Training labels: one annotator
  (Claude Opus 5.5). Validation and test labels: two independent annotators, 28 intent disagreements adjudicated.
  Agreement on the 311 validation and test messages: intent 91.0% (kappa 0.90), language 97.4% (kappa 0.96)
  (`results/lamaa/annotation_agreement.json`).
- **Split.** By conversation, in order of the first message: the earliest 70% of conversations for training, the next
  10% for validation, the latest 20% for testing, so the test messages are later in time than all training messages
  and no conversation is shared. 195 of the 229 test messages (193 of the 227 usable ones) do not occur verbatim in training
  (`results/lamaa/split_stats.json`, `results/lamaa/intent_subsets.csv`).
- **Finding that shaped the study.** Of the 1,180 labelled messages usable for modelling, price (20%), availability
  (17%), delivery (11%) and product details (9%) dominate; only 7 ask what to buy for a child and 19 state a child's
  age (`results/lamaa/label_stats.json`). On this channel, in this period, the long preference request assumed in
  Milestone 1 is the exception.
