# Round 8 - Fine-tuning the explanation writer

**Date:** 2026-12-22 · **Results:** [`results/round_8/`](../../results/round_8/) · **Data:** `data/training/writer_distil_v1/`
(`report.json`) · **Adapter:** `models/writer_lora_v1/` · **Rule fixed in advance:** `configs/explain.yaml` (`round8`), commit `5eeed3c`

## Why this round
The base 1.5B writer is the weakest component: 24-36% of its raw claims are unsupported, most of its texts that pass
all three checks still contain an unsupported claim, and the NLI verifier cannot tell supported from unsupported
text. The working system therefore shows the evidence template. Hypothesis: instruction fine-tuning on faithful
teacher answers makes the small writer reliable enough to be shown behind the deterministic checks.

## Change
- **Training data** (`scripts/training_data/make_writer_data.py`): 3,283 training and 365 validation rows. Requests are
  the realistic rows of the reader's training data (never evaluation requests); toys and evidence come from the
  unchanged pipeline on the Amazon data (1,778 rows) and the local-context data (1,505 rows, 805 of them Singlish or
  Sinhala requests). The teacher (Claude Sonnet 5.5, offline) wrote each answer under strict style rules; a row was
  kept only if it passed the rule check and the constraint-claim rule (3,648 of 3,660; 43 after one rewrite). The NLI
  verifier accepted only 29% of the kept training answers and was recorded, not used as a filter. Teacher cost: $11.43.
- **Training** (`scripts/training/train_writer.py`): LoRA rank 16, alpha 32, learning rate 2e-4, 600 optimiser steps at
  an effective batch of 8, maximum sequence 768, on `mlx-community/Qwen2.5-1.5B-Instruct-4bit`; 22 minutes, peak wired
  memory 8.6 GB, no monitor stop; validation loss 1.79 -> about 0.30.
- **Evaluation** (`scripts/evaluation/writer_eval.py`): the fine-tuned writer re-writes the explanations of the selected
  system (same requests, toys and evidence); every draft is judged by the same cloud judge; two gate sets are scored.

## Results
| Set (explanations) | Writer | Raw claims unsupported | Own words shown (rule checks) | Own answers with an unsupported claim | Claims shown unsupported |
|---|---|---|---|---|---|
| Development (270) | base | 23.4% | 57.0% | 57.8% (89/154) | 9.9% |
| Development (270) | fine-tuned | 1.6% | 97.4% | 9.9% (26/263) | 1.6% |
| Held-out (360) | base | 36.0% | 47.2% | 84.1% (143/170) | 16.7% |
| Held-out (360) | fine-tuned | 2.0% | 98.6% | 11.5% (41/355) | 1.9% |
| Local-context (270) | base | 29.3% | 77.8% | 86.7% (182/210) | 23.3% |
| Local-context (270) | fine-tuned | 10.1% | 99.6% | 49.8% (134/269) | 10.0% |

With the NLI verifier added, the fine-tuned writer's own words are shown in 23.7% (development), 29.4% (held-out) and
11.9% (local) of explanations, with 10.9%, 11.3% and 9.4% of those answers containing an unsupported claim: the
verifier removes text without making what remains more reliable on the English sets.

## Decision (rule fixed before training)
- Development requests: the gate set "rule checks" meets both limits (1.6% <= 2%; 9.9% <= 10%) and has the higher
  coverage, so it is the chosen gate set.
- Held-out requests (Amazon): 1.9% <= 2% is met, 11.5% <= 10% is **not met** -> not adopted.
- Local-context requests: 10.0% and 49.8% -> not adopted.
- Outcome: the evidence template keeps writing every answer by default; the fine-tuned writer is an opt-in mode of the
  chat system (`WRITER=finetuned`).

## What this means
Fine-tuning on faithful, checked teacher answers cut unsupported claims by a factor of about 18 on held-out English
requests, at the cost of $11.43 and 22 minutes, and came within 1.5 percentage points of the adoption limit. The
remaining errors are concentrated where the evidence is in Singlish or Sinhala. Next: a second round aimed at the
remaining error types, more local-language rows, and a verifier that separates supported from unsupported text.

Follow-up: [round 9](round_9.md) adds a deterministic quote repair on top of this writer; with it the writer meets
both limits on the held-out and local sets and is adopted.
