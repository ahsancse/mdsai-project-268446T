# Round 9 - quote repair on top of the fine-tuned writer

## Hypothesis
Round 8 left the fine-tuned writer 1.5 percentage points above one adoption limit on the held-out requests, and the
remaining unsupported claims were mostly loose paraphrases of a cited review. A deterministic guard that checks each
sentence against the evidence it cites, and replaces a sentence that drifts with the evidence itself, should bring the
writer under both limits without a second training run.

## Change
- `src/toyrec/explain/repair.py`: sentence-level repair, no model involved.
  - A sentence that cites a review must share at least 0.85 of its content words, in order, with the cited quote;
    otherwise it is replaced by the quote verbatim.
  - A sentence about product facts must be covered to at least 0.9 by the listed facts and a small fixed vocabulary;
    otherwise it is replaced by the template fact sentence.
  - Thresholds and vocabulary are in `configs/explain.yaml` (`repair`).
- Writer configuration `repaired_small_writer`: adapter `models/writer_lora_v1` (round 8, unchanged), then repair, then
  the same deterministic checks as before; the template remains the fallback.
- Pre-registration: gate set `rules_repair`, the round-8 limits unchanged (claims shown unsupported <= 2%, own-text
  answers with an unsupported claim <= 10%), confirmed on the held-out and local sets. Fixed at commit `3e9270f`, before
  the repaired answers were judged.

## Results
Judge: Claude Opus 5.5, the same grounding prompt as rounds 5 and 8. Numbers from `results/round_8/*/summary.json`.

| Request set | Writer and gate | Own words shown | Own answers with an unsupported claim | Claims shown unsupported | Answers changed by repair |
|---|---|---|---|---|---|
| Development (270) | fine-tuned, rule checks | 97.4% | 9.9% (26/263) | 1.6% | - |
| Development (270) | fine-tuned + quote repair | 97.4% | 4.6% (12/263) | 0.8% | 20.7% |
| Development (270) | base + quote repair | 90.7% | 6.5% (16/245) | 1.4% | 99.6% |
| Held-out (360) | fine-tuned, rule checks | 98.6% | 11.5% (41/355) | 1.9% | - |
| Held-out (360) | fine-tuned + quote repair | 98.9% | 4.8% (17/356) | 0.8% | 25.8% |
| Held-out (360) | base + quote repair | 94.7% | 5.3% (18/341) | 1.2% | 100.0% |
| Local-context (270) | fine-tuned, rule checks | 99.6% | 49.8% (134/269) | 10.0% | - |
| Local-context (270) | fine-tuned + quote repair | 100.0% | 1.1% (3/270) | 0.2% | 87.4% |
| Local-context (270) | base + quote repair | 98.9% | 6.0% (16/267) | 1.1% | 99.6% |

## Decision
- Development: both limits met.
- Held-out requests (Amazon): both limits met -> adopted.
- Local-context requests: both limits met -> adopted.
- The chat system's default writer is now the fine-tuned writer with quote repair, for both datasets
  (`configs/chat.yaml`, `writer: finetuned`).

## What to keep in mind
- The held-out requests were used a second time for the writer (round 8, then round 9). The rule and the guard were
  fixed before the second use, but this is no longer a single-use test for the writer.
- On the local-context set the repair changes most answers: a review sentence the writer rephrased from Singlish or
  Sinhala evidence is replaced by the original quote. The answer is faithful because it quotes; the writer's own
  phrasing of local-language reviews is not yet reliable.
- The base writer with the same repair also meets both limits, but only because the repair rewrites nearly every one
  of its answers. Fine-tuning is what lets most answers through in the model's own words.
- System-level effect of the adopted writer: `results/system_v2/` (system test of the chat).
