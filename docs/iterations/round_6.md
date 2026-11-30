# Round 6 - Newer open-weight models on small-business hardware (RQ5): reader, writer and local judge

**Date:** 2026-11-30 · **Results:** [`round_6`](../../results/round_6/) (`stage_a/`, `stage_b/`, `stage_c/`,
`local_judge/`) · **Pre-registration:** decision rules frozen in `configs/local_models.yaml` (`decision:`) at commit
`9465d3a`, before any screening run · **Tables:** generated from the result files (no hand-typed numbers)

## Why this round
The Milestone 2 small pipeline (`M_slm_final`) trails the large-model version as a reader (field accuracy 0.903 vs
0.969, product type 0.678 vs 0.878, interests F1 0.589 vs 0.911; interests explain roughly 55-60% of the NDCG gap),
and its 1.5B writer shows its own text in only 7% of explanations (`results/summary.md`). Round 3d found that a
larger reader did not help, but that reader was trained before distillation, so a bigger or newer reader had never
been tried on the distilled data. Newer open models (Qwen3.5, Granite 4.2, LFM3, NuExtract 2.0) and faster Apple
silicon runtimes (llama.cpp with Metal 4, MLX) now exist. Research question 5 asks whether a newer model of at most
4B parameters, quantised and run locally, closes the gap as reader and writer, and whether a local model can stand in
for the paid Claude judge - at what latency, memory and energy cost.

## Hypotheses
- **H1 (reader, prompted).** A newer <= 4B model with the label guide and four generic worked examples reads
  development requests at least as well as the M2 reader (Qwen2.5-0.5B + LoRA).
- **H2 (reader, fine-tuned).** The same LoRA recipe and distilled data on a newer base beats the M2 reader.
- **H3 (writer).** A newer <= 4B writer has more of its own text shown (after every gate) than the M2 1.5B writer,
  without more unsupported claims.
- **H4 (judge).** A local 4B judge agrees with the Claude relevance judge well enough to screen systems
  (weighted kappa >= 0.70).

## Setup
**Machine (the hardware benchmark).** One machine of the class a small business owns or can rent as a small virtual machine: Apple M5 Pro (6 performance + 12 efficiency CPU cores, 20-core GPU, Metal 4), 24 GB unified
memory, macOS 26.7.1, on AC power. **Runtimes.** llama.cpp 1.1.0 (Homebrew build 12774, `llama-server`, GGUF files,
JSON-schema grammar for constrained decoding); MLX 0.32.5 with mlx-lm 0.32.2 (`mlx_lm.server`, official wheels; no
constrained decoding, so every MLX output is validated after generation). Every server binds to 127.0.0.1 with one
slot, temperature 0 and seed 42, and thinking switched off in the chat template.

**Models.** Every file is pinned to a repository revision and checked by sha256 before use
(`configs/local_model_pins.yaml`, written by `scripts/local/fetch_models.py`; GGUF and safetensors only, no remote
code). Gemma 4 was not used (gated licence not accepted). Qwen3.5-9B is a reference ceiling only and could never be
adopted.

<!-- R6:models -->
| Key | Model | Params (B) | Pinned files (repo@revision) | Licence | Roles |
|:--------|:---------------------------------|-----:|:---------------------------------|:---------|:--------------------|
| q25_0p5b | Qwen2.5-0.5B-Instruct (baseline reader base) | 0.5 | MLX: `mlx-community/Qwen2.5-0.5B-Instruct-4bit@a5339a4` | apache-2.0 | reader |
| q25_1p5b | Qwen2.5-1.5B-Instruct (baseline writer) | 1.5 | MLX: `mlx-community/Qwen2.5-1.5B-Instruct-4bit@8b40312` | apache-2.0 | writer |
| q35_0p8b | Qwen3.5-0.8B | 0.8 | GGUF: `unsloth/Qwen3.5-0.8B-GGUF@6ab4614`; MLX: `mlx-community/Qwen3.5-0.8B-MLX-4bit@5d894f8` | apache-2.0 | reader, writer |
| q35_2b | Qwen3.5-2B | 2.0 | GGUF: `unsloth/Qwen3.5-2B-GGUF@f6d5376`; MLX: `mlx-community/Qwen3.5-2B-MLX-4bit@93760be` | apache-2.0 | reader, writer |
| q35_4b | Qwen3.5-4B | 4.0 | GGUF: `ggml-org/Qwen3.5-4B-GGUF@8d43d97`; MLX: `mlx-community/Qwen3.5-4B-MLX-4bit@32f3e8e` | apache-2.0 | reader, writer, judge |
| gr42_3b | Granite-4.2-3B | 3.0 | GGUF: `ibm-granite/granite-4.2-3b-GGUF@c40945d`; MLX: `ibm-granite/granite-4.2-3b-q4-mlx@0c6f39b` | apache-2.0 | reader, writer |
| lfm3_1p7b | LFM3-1.7B | 1.7 | GGUF: `LiquidAI/LFM3-1.7B-GGUF@cd0c74c` | other | reader, writer |
| nux2_2b | NuExtract-2.0-2B | 2.0 | GGUF: `numind/NuExtract-2.0-2B-GGUF@d038fea` | mit | reader |
| q35_9b | Qwen3.5-9B (ceiling) | 9.0 | GGUF: `unsloth/Qwen3.5-9B-GGUF@3885219` | apache-2.0 | reader, writer, judge |
<!-- /R6:models -->

**Safety protocol.** Inference cannot damage the hardware (macOS throttles heat and power); the risks are freezes from
exhausted GPU-wired memory, heavy swapping, battery heat on long runs, and untrusted downloads. Before every model
start `scripts/local/preflight.py` requires AC power and >= 30% battery, Low Power Mode off, no thermal warning, the
GPU wired limit untouched (`iogpu.wired_limit_mb` = 0), swap <= 4 GB, normal memory pressure, available memory >= the
model's estimate (file + KV-cache allowance + 0.6 GB) plus 3 GB, the estimate within its budget (5 GB per small
server, 9 GB for the ceiling, 10 GB for all servers together), >= 50 GB free disk and a free port. A monitor samples
power, temperatures and memory every second (`macmon`, `vm_stat`, no `sudo`) and stops the run on battery power,
critical memory pressure, >= 16 GB wired memory, swap growth >= 2 GB, CPU/GPU >= 105 C for 60 s or battery >= 45 C.
Models run one at a time with a 120 s cool-down and start below 70 C. No `sudo`, no `--mlock`, no change to the
wired-memory limit. The memory check was corrected once after the pre-registration commit (`fcb2466`, approved by the
author): the first version added an 8 GB reserve on top of *available* memory, which already excludes what macOS and
open apps use, so it counted that memory twice; the decision rules were not changed.

**Data.** Stage A and B use development data only: the 498 validation rows of `data/training/extractor_distil_v3/valid.jsonl`
(teacher labels, strata distilled / paraphrased / template) for readers and 60 distilled development requests that
share no content 3-gram with an evaluation request for writers. The 90 evaluation requests are used once, in Stage C.

## Pre-registered decisions (frozen at `9465d3a`)
- **Reader eligibility (development rows):** JSON-valid >= 0.99, no infrastructure error, thinking leaks <= 0.01, p95
  latency <= 2 s, server <= 5 GB. **Choice:** the smallest eligible model (parameters, then file size) within 0.02
  `form_score5` (mean of age, budget, type, avoid and interests F1) of the best eligible model. LoRA for the two best
  MLX-loadable eligible readers <= 4B, with the M2 data and hyperparameters.
- **Reader adoption (90 requests):** paired `form_score5` gain over `M_slm_final` with a CI excluding 0 (Holm over
  the two confirmatory tests), NDCG@10 non-inferior (difference >= -0.01), stress test >= 11/13, p95 <= 2 s.
- **Writer choice (development requests):** p95 for three explanations <= 5 s and <= 5 GB; the smallest eligible
  writer within 0.02 of the best shown share. **Adoption:** shown unsupported claims <= 0.02 (Claude-judged) and shown
  share above 0.070 with a paired CI excluding 0 (Holm).
- **Pipeline:** replaces `M_slm_final` only if a component is adopted, end-to-end p95 <= 8 s, all servers <= 10 GB and
  no stress regression; otherwise M2 stays and the result is reported as negative or partial.
- **Local judge fit for screening:** weighted kappa >= 0.70 against Claude (lower CI bound >= 0.60) and against the
  audit consensus, Kendall tau = 1 on the four final systems, grounding agreement >= 0.85 with kappa >= 0.6.

## Stage A - feasibility, memory and determinism
Size ladder (`scripts/local/ladder.py`): each model is loaded, sent one short request, five reader requests (few-shot
prompt) and one prompt near the 2,048-token context cap; climbing a runtime stops at its first failure.

<!-- R6:ladder -->
| Runtime | Model | Quant | Device | File GB | Estimate GB | Outcome | Load s | Reader latency s (mean of 5) | tok/s | Valid forms | Peak wired GB | Max GPU C |
|:----|:---------------------------------|:-----|:----|----:|-----:|:-----|----:|---------------:|----:|-----:|------:|----:|
| GGUF | Qwen3.5-0.8B | q4_k_m | gpu | 0.50 | 1.6 | OK | 4.4 | 0.25 | 236.0 | 5/5 | 3.22 | 45.7 |
| GGUF | NuExtract-2.0-2B | q4_k_m | gpu | 0.92 | 2.0 | OK | 1.0 | 0.27 | 183.0 | 5/5 | 3.66 | 39.7 |
| GGUF | LFM3-1.7B | q4_k_m | gpu | 1.02 | 2.1 | OK | 1.0 | 0.33 | 167.2 | 5/5 | 3.57 | 44.2 |
| GGUF | Qwen3.5-2B | q4_k_m | gpu | 1.19 | 2.3 | OK | 1.0 | 0.31 | 148.7 | 5/5 | 3.74 | 42.9 |
| GGUF | Granite-4.2-3B | q4_k_m | gpu | 2.09 | 3.2 | OK | 1.0 | 0.53 | 100.9 | 5/5 | 4.72 | 50.7 |
| GGUF | Qwen3.5-4B | q4_k_m | gpu | 2.82 | 3.9 | OK | 1.0 | 0.68 | 71.6 | 5/5 | 5.43 | 53.3 |
| GGUF | Qwen3.5-9B (ceiling) | q4_k_m | gpu | 5.29 | 6.4 | BUDGET | - | - | - | - | - | - |
| GGUF | Qwen3.5-9B (ceiling) | q4_k_m | cpu | 5.29 | 6.4 | BUDGET | - | - | - | - | - | - |
| MLX | Qwen2.5-0.5B-Instruct (baseline reader base) | 4bit | gpu | 0.27 | 1.4 | OK | 14.1 | 0.11 | - | 1/5 | 2.76 | 38.4 |
| MLX | Qwen3.5-0.8B | 4bit | gpu | 0.61 | 1.7 | OK | 2.3 | 0.24 | - | 5/5 | 3.02 | 38.5 |
| MLX | Qwen2.5-1.5B-Instruct (baseline writer) | 4bit | gpu | 0.82 | 1.9 | OK | 2.1 | 0.20 | - | 5/5 | 3.43 | 40.4 |
| MLX | Qwen3.5-2B | 4bit | gpu | 1.63 | 2.7 | OK | 2.3 | 0.33 | - | 4/5 | 4.51 | 41.2 |
| MLX | Granite-4.2-3B | 4bit | gpu | 1.92 | 3.0 | OK | 2.1 | 0.45 | - | 5/5 | 5.34 | 46.5 |
| MLX | Qwen3.5-4B | 4bit | gpu | 2.85 | 4.0 | OK | 2.2 | 0.69 | - | 5/5 | 5.85 | 50.5 |
<!-- /R6:ladder -->

<!-- R6:stage_a_checks -->
| Check | Rows | Identical raw outputs | Same form | Errors |
|:---------------------------------|:---------------------------------|-----------:|-----:|----:|
| Parity: M2 reader via `mlx_lm.server` vs in-process | extractor_distil_v3/valid.jsonl lines 0-99 | 100/100 | 100.0% | 0 |
| Determinism: Qwen3.5-2B GGUF q4_k_m, two passes (JSON grammar) | extractor_distil_v3/valid.jsonl lines 0-49 | 50/50 | 100.0% | 0 |
| Determinism: Qwen3.5-2B MLX 4bit, two passes (free decoding) | extractor_distil_v3/valid.jsonl lines 0-49 | 50/50 | 100.0% | 0 |
<!-- /R6:stage_a_checks -->

## Stage B - screening on development data

### Readers
<!-- R6:reader_screen -->
| Reader | Condition | Rows | JSON-valid | Thinking leaks | form_score5 [95% CI] | Age | Budget | Type | Avoid | Interests F1 | p50 s | p95 s | Decision |
|:------------------------------|:-----------------------|----:|-----:|-------:|-------------------:|----:|----:|----:|----:|------:|----:|----:|:-----------|
| Qwen3.5-4B | LoRA (MLX) | 498 | 99.6% | 0.0% | 0.966 [0.959, 0.973] | 0.992 | 1.000 | 0.926 | 0.974 | 0.940 | 0.76 | 0.91 | chosen |
| M2 reader (Qwen2.5-0.5B + LoRA) | via mlx_lm.server | 498 | 98.0% | 0.0% | 0.953 [0.944, 0.962] | 0.986 | 0.996 | 0.904 | 0.958 | 0.922 | 0.24 | 0.28 | baseline |
| M2 reader (Qwen2.5-0.5B + LoRA) | in-process (as deployed) | 498 | 98.0% | 0.0% | 0.953 [0.943, 0.962] | 0.986 | 0.996 | 0.904 | 0.956 | 0.922 | 0.21 | 0.25 | baseline |
| Qwen3.5-4B | few-shot + JSON grammar | 498 | 100.0% | 0.0% | 0.904 [0.894, 0.913] | 0.990 | 1.000 | 0.735 | 0.944 | 0.849 | 0.62 | 0.73 | eligible |
| Qwen3.5-4B | few-shot, free | 498 | 99.4% | 0.0% | 0.902 [0.892, 0.912] | 0.988 | 1.000 | 0.731 | 0.946 | 0.845 | 0.62 | 0.72 | eligible |
| Granite-4.2-3B | few-shot, free | 498 | 97.0% | 0.0% | 0.868 [0.855, 0.880] | 0.972 | 0.996 | 0.627 | 0.902 | 0.843 | 0.49 | 0.64 | not eligible |
| Granite-4.2-3B | few-shot + JSON grammar | 498 | 99.8% | 0.0% | 0.867 [0.855, 0.879] | 0.974 | 0.996 | 0.618 | 0.896 | 0.851 | 0.49 | 0.64 | eligible |
| Qwen3.5-2B | few-shot, free | 498 | 94.0% | 0.0% | 0.841 [0.829, 0.853] | 0.954 | 0.998 | 0.629 | 0.853 | 0.773 | 0.29 | 0.33 | not eligible |
| Qwen3.5-2B | few-shot + JSON grammar | 498 | 100.0% | 0.0% | 0.841 [0.829, 0.853] | 0.954 | 1.000 | 0.622 | 0.847 | 0.782 | 0.29 | 0.33 | eligible |
| LFM3-1.7B | few-shot, free | 498 | 59.0% | 0.0% | 0.838 [0.825, 0.851] | 0.950 | 0.974 | 0.673 | 0.912 | 0.682 | 0.31 | 1.04 | not eligible |
| Qwen3.5-2B | few-shot + grammar, Q8_0 | 498 | 100.0% | 0.0% | 0.837 [0.824, 0.849] | 0.912 | 0.998 | 0.620 | 0.857 | 0.797 | 0.38 | 0.44 | eligible |
| NuExtract-2.0-2B | own template + grammar | 498 | 100.0% | 0.0% | 0.826 [0.812, 0.840] | 0.960 | 0.982 | 0.578 | 0.886 | 0.725 | 0.24 | 0.28 | eligible |
| LFM3-1.7B | few-shot + JSON grammar | 498 | 100.0% | 0.0% | 0.819 [0.805, 0.832] | 0.934 | 0.992 | 0.466 | 0.867 | 0.835 | 0.26 | 0.32 | eligible |
| Qwen3.5-0.8B | few-shot, free | 498 | 92.4% | 0.0% | 0.745 [0.730, 0.760] | 0.938 | 0.976 | 0.458 | 0.604 | 0.749 | 0.18 | 0.20 | not eligible |
| Qwen3.5-0.8B | few-shot + JSON grammar | 498 | 100.0% | 0.0% | 0.734 [0.719, 0.748] | 0.936 | 0.978 | 0.428 | 0.570 | 0.756 | 0.18 | 0.21 | eligible |
<!-- /R6:reader_screen -->

By stratum (`form_score5`):

<!-- R6:reader_strata -->
| Reader | Condition | distilled (n = 198) | paraphrased (n = 110) | template (n = 190) | all (n = 498) |
|:------------------------------|:-----------------------|----------:|-----------:|---------:|------:|
| Qwen3.5-4B | LoRA (MLX) | 0.918 | 0.998 | 0.999 | 0.966 |
| M2 reader (Qwen2.5-0.5B + LoRA) | via mlx_lm.server | 0.887 | 0.998 | 0.995 | 0.953 |
| M2 reader (Qwen2.5-0.5B + LoRA) | in-process (as deployed) | 0.886 | 0.998 | 0.995 | 0.953 |
| Qwen3.5-4B | few-shot + JSON grammar | 0.878 | 0.911 | 0.926 | 0.904 |
| Qwen3.5-4B | few-shot, free | 0.874 | 0.911 | 0.926 | 0.902 |
| Granite-4.2-3B | few-shot, free | 0.831 | 0.881 | 0.898 | 0.868 |
| Granite-4.2-3B | few-shot + JSON grammar | 0.832 | 0.878 | 0.897 | 0.867 |
| Qwen3.5-2B | few-shot, free | 0.831 | 0.841 | 0.853 | 0.841 |
| Qwen3.5-2B | few-shot + JSON grammar | 0.836 | 0.839 | 0.848 | 0.841 |
| LFM3-1.7B | few-shot, free | 0.762 | 0.882 | 0.892 | 0.838 |
| Qwen3.5-2B | few-shot + grammar, Q8_0 | 0.822 | 0.829 | 0.857 | 0.837 |
| NuExtract-2.0-2B | own template + grammar | 0.729 | 0.887 | 0.891 | 0.826 |
| LFM3-1.7B | few-shot + JSON grammar | 0.751 | 0.864 | 0.863 | 0.819 |
| Qwen3.5-0.8B | few-shot, free | 0.688 | 0.773 | 0.788 | 0.745 |
| Qwen3.5-0.8B | few-shot + JSON grammar | 0.684 | 0.758 | 0.771 | 0.734 |
<!-- /R6:reader_strata -->

Decision files: `results/round_6/stage_b/reader_decision.{csv,json}` (`scripts/evaluation/round6_decide.py reader`).

- **Choice (pre-registered rule): Qwen3.5-4B, few-shot + JSON grammar.** It is the best eligible candidate, and no
  smaller eligible model is within 0.02 `form_score5` of it, so the smallest-within-margin rule selects it. LoRA
  shortlist: Qwen3.5-4B and Granite-4.2-3B (the two best MLX-loadable eligible readers).
- **No prompted model beats the M2 reader on these rows** (H1 not supported on development data). The development rows
  come from the same teacher-labelled distribution as the M2 reader's training data, so this comparison favours it.
  The gap is in the template and paraphrased strata, which resemble that training data; on the distilled stratum, the
  most realistic requests, Qwen3.5-4B is close (0.878 vs 0.886). Product type remains the weakest field for every
  prompted model (0.43-0.73 vs 0.90).
- **The JSON grammar matters for validity, not accuracy.** Constrained runs were 99.8-100% valid; free decoding left
  0.6-41% of the outputs invalid (LFM3 ran on to the token limit on 40% of the rows), and those rows fall back to
  the rule reader, so overall `form_score5` differs by at most 0.02 between the two conditions of a model.
- **The M2 reader itself is below the JSON-valid threshold** (98.0%; its invalid rows fall back to rules). It is a
  baseline and is not subject to the eligibility rule, but a new reader would have to beat this validity.
- No thinking leaks in any run; NuExtract (an extraction specialist) is eligible but below the general Qwen3.5 models
  of similar size.

### LoRA on the new bases
The first Qwen3.5-4B training probe (20 iterations on the longest rows, batch 8 as in M2, no gradient checkpointing)
raised GPU-wired memory by 17.0 GB in 11.5 s and reached critical memory pressure; the monitor stopped it after 11 s,
before the full run (`results/round_6/training/probe_extractor_lora_r6_q35_4b_batch8_aborted.json`). Swap grew by
6.1 GB. A likely cause is Qwen3.5's large vocabulary (the logits of eight 512-token rows alone take several GB).
The training settings were changed to micro-batches of 1 with 8 accumulation steps and gradient checkpointing: the
same effective batch, learning rate, rank and number of optimizer steps. Writing that change exposed a bug: mlx-lm
counts micro-batches as iterations, so the training script now multiplies the iteration, evaluation, report and save
counts by the accumulation steps (otherwise the run would have made 125 instead of 1,000 optimizer steps). The two
remaining differences from M2 are numerical: per-sequence instead of per-token averaging across the micro-batches,
and random instead of length-sorted grouping of the rows.

The full Qwen3.5-4B run with these settings peaked at 5.8 GB, but the monitor stopped it after 49 minutes, at about
iteration 2,000 of 8,000, because the machine lost mains power (runs then stopped on battery power;
`results/round_6/training/train_extractor_lora_r6_q35_4b_on_battery_aborted.json`). At about 40 tokens per second a
full run takes about 2.8 hours, so, by the author's decision, training was resumed from the checkpoint saved after
1,600 iterations (200 optimizer steps; `train_extractor.py --resume-from`) for the remaining 6,400, and the Granite
LoRA - the second slot of the pre-registered shortlist - was not run, for time. mlx-lm restarts the optimizer state
(Adam moments) and the data order on resume, so this adapter is close to, but not the same as, an uninterrupted run
of the M2 recipe; `train_meta.json` records the resume.

The resumed run was stopped by the monitor as well, again because the machine went on battery power, after about
5,700 of its 6,400 iterations (`train_extractor_lora_r6_q35_4b_on_battery_aborted_2.json`). Its last saved checkpoint
stands for 6,400 of the planned 8,000 iterations (800 of 1,000 optimizer steps), and the validation loss had been flat
at 0.069 over the last three evaluations (iterations 4,000 to 5,600 of the resumed run). That checkpoint was accepted
as the adapter (`train_extractor.py --accept-checkpoint`, adapters on 32 of 32 layers) rather than resumed a second
time: after the first resume the validation loss rose from 0.081 to 0.118 before recovering about 2,400 iterations
later, so a second resume for the last 1,600 iterations would probably have ended inside that disturbed phase. The
fine-tuned Qwen3.5-4B reader is therefore "the M2 recipe, one optimizer restart, stopped at 80% of the planned steps";
`train_meta.json` records this as `early_stop`.

**Result on the development rows.** The fine-tuned Qwen3.5-4B reader reaches `form_score5` 0.966 [0.959, 0.973], above
the M2 reader (0.953 [0.943, 0.962]) and well above the same model prompted (0.904); on the distilled stratum 0.918
against 0.886. It is valid JSON on 99.6% of the rows without a grammar and its p95 latency is 0.91 s, so it is
eligible, and the pre-registered rule now chooses it (`reader_decision.json`): H2 holds on development data. Whether
the gain carries over to the evaluation requests is tested in Stage C and on the held-out test set.

### Quantisation
For Qwen3.5-2B the 8-bit file (Q8_0) was screened on the same 498 development rows as the 4-bit file (Q4_K_M): `form_score5` 0.837 against 0.841, a difference of +0.004 [-0.006, +0.014] for the 4-bit file (p = 0.49), so 4-bit is acceptable under the pre-registered rule; it is also faster (p95 0.33 s against 0.44 s). The two files give the same form on only 44% of the rows, so they differ row by row without differing in accuracy. The check was not run for the 3B and 4B models, whose 8-bit files do not fit the 5 GB server budget or the memory available. (`results/round_6/stage_b/quant_check.json`)

### Writers
<!-- R6:writer_screen -->
| Writer | Requests | Explanations | Shown share [95% CI] | Rule check | Constraint rule | NLI | Citations | Words | p50 s (3 expl.) | p95 s | Decision |
|:---------------------------------|----:|------:|----------------:|-----:|--------:|----:|----:|----:|--------:|----:|:-------|
| Qwen3.5-2B | 60 | 180 | 3.9% [1.7%, 6.7%] | 69.4% | 92.0% | 6.1% | 1.92 | 50.6 | 1.66 | 1.89 | chosen |
| M2 writer (Qwen2.5-1.5B, in-process) | 60 | 180 | 3.3% [1.1%, 6.1%] | 70.6% | 86.6% | 5.5% | 3.34 | 59.3 | 1.33 | 1.62 | baseline |
| LFM3-1.7B | 60 | 180 | 1.7% [0.0%, 3.9%] | 52.2% | 78.7% | 4.1% | 2.29 | 66.8 | 2.12 | 2.30 | eligible |
| Qwen3.5-0.8B | 60 | 180 | 1.7% [0.0%, 3.9%] | 77.2% | 96.4% | 2.2% | 1.94 | 44.7 | 0.92 | 1.04 | eligible |
<!-- /R6:writer_screen -->

Decision file: `results/round_6/stage_b/writer_decision.{csv,json}`. On the 60 development requests no local writer
gets much of its own text past the three checks: the M2 writer (Qwen2.5-1.5B) 3.3%,
Qwen3.5-2B 3.9%, LFM3-1.7B 1.7%, Qwen3.5-0.8B
1.7%. The rule check passes most texts (69% for
Qwen3.5-2B); the NLI verifier rejects almost all of what reaches it (6% passes). The
pre-registered rule chose Qwen3.5-2B (the smallest eligible writer within 0.02 of the best).
- **Qwen3.5-4B as a writer was not screened.** The monitor stopped its run after 37 of 60 requests because swap had
  grown by 2.0 GB (the rule then in force; `results/round_6/stage_b/failures.jsonl`). The partial rows are not in the
  table (10 of 111 explanations shown, p95 4.3 s for three explanations). Granite-4.2-3B, in the same memory class,
  was not run as a writer.
- The safety rules that had interrupted runs were relaxed by the author after this point (`7ba61c8`): a run may
  continue on battery for up to 15 minutes while the battery is at or above 60% (power drops of 10 s to 2 min had
  stopped three runs), swap growth stops a run only under memory pressure or above 5 GB, and the pre-flight swap limit
  is 6 GB instead of 4 GB. The limits on critical memory pressure, wired memory and heat are unchanged.

## Stage D - local judge
Can a local model stand in for the paid Claude judge? Qwen3.5-4B (GGUF Q4_K_M, thinking off) graded the 120 blind-audit
pairs with the Claude judge's prompt and schema (`scripts/evaluation/local_judge_study.py --parts D1,D3`; the re-grading
of all cached grades, D2, was left out for time). Local grades stay in `results/round_6/local_judge/`.

<!-- R6:judge -->
**Local judge Qwen3.5-4B: not fit for screening**

| Measure | Value [95% CI] | Rule | Result |
|:---------------------------------|-------------------:|:------|:-------|
| Audit pairs (120): weighted kappa vs annotator consensus | 0.623 [0.492, 0.726] | >= 0.7 | **fail** |
| Audit pairs (120): weighted kappa vs Claude | 0.585 [0.442, 0.701] | - |  |
| Explanations (300): agreement on 'any unsupported claim' | 0.685 [0.556, 0.811] | >= 0.85 | **fail** |
| Explanations (300): Cohen's kappa | 0.365 [0.105, 0.611] | >= 0.6 | **fail** |
| Order of the writers by unsupported rate (Kendall tau) | 0.552 | - |  |
| D1: items with a valid local grade | 98.3% | - |  |
| D1: seconds per item (local) | 0.81 | - |  |
| D3: items with a valid local grade | 18.0% | - |  |
| D3: seconds per item (local) | 1.06 | - |  |
<!-- /R6:judge -->

- **Not fit for screening.** Relevance (118 of the 120 audit pairs graded): weighted kappa 0.62 [0.49, 0.73] against
  the annotator consensus and 0.58 [0.44, 0.70] against the Claude judge, below the pre-registered 0.70; the Claude judge
  reaches 0.86 against the same consensus. Claim support (54 of 300 sampled explanations judged): agreement with the
  Claude judge on "any unsupported claim" 69% [0.56, 0.81] and kappa 0.37, against required 0.85 and 0.60
  (the Claude judge's test-retest agreement is 93%). A relevance pair takes 0.8 s at no cloud cost.
- **The study is incomplete.** The monitor stopped the judge server twice under memory pressure (swap +2 GB at pressure
  level 2; the judge needs an 8,192-token context): once after 98% of the audit pairs in the two runs
  together, and again after 18% of the explanation sample. The re-grading of all cached grades (D2) was
  left out. The decision does not depend on the missing parts: every check that was reached fails, and one failed
  check is enough under the rule.

## Stage C - final comparison on the 90 development requests
One run per system (`scripts/local/stage_c.sh q35_4b lora q35_2b fs_json`), fresh model calls, one judged pool with the
four final systems of Milestone 2.

<!-- R6:stage_c -->
| System | NDCG@10 [95% CI] | form score5 | Type | Interests F1 | Own text shown | Unsupp. shown | Unsupp. own text | p50 s | p95 s |
|:---------------------------------|-------------------:|-----:|----:|------:|-------:|------:|-------------:|----:|----:|
| Keyword baseline | 0.619 [0.562, 0.676] | 0.797 | 0.722 | 0.386 | - | - | - | 0.01 | 0.01 |
| Rules + template | 0.735 [0.688, 0.780] | 0.797 | 0.722 | 0.386 | - | - | - | 0.02 | 0.05 |
| Small-model pipeline (M2) | 0.745 [0.702, 0.786] | 0.840 | 0.678 | 0.589 | 7.0% | 1.0% | 12.4% (13/105) | 1.46 | 1.68 |
| Large-model version | 0.805 [0.769, 0.839] | 0.958 | 0.878 | 0.911 | 85.9% | 1.0% | 1.1% (14/1300) | 4.17 | 10.27 |
| Qwen3.5-4B reader (LoRA (MLX)), retrieval only | 0.764 [0.718, 0.808] | 0.864 | 0.800 | 0.566 | - | - | - | 0.71 | 0.87 |
| Qwen3.5-4B reader (few-shot + JSON grammar), retrieval only | 0.783 [0.746, 0.819] | 0.926 | 0.800 | 0.873 | - | - | - | 0.57 | 0.65 |
| M2 reader + Qwen3.5-2B writer | 0.745 [0.702, 0.786] | 0.840 | 0.678 | 0.589 | 5.9% | 0.8% | 14.5% (10/69) | 1.79 | 2.04 |
| Qwen3.5-4B (LoRA (MLX)) + M2 writer | 0.764 [0.718, 0.808] | 0.864 | 0.800 | 0.566 | 8.1% | 1.2% | 12.7% (15/118) | 1.93 | 2.21 |
<!-- /R6:stage_c -->

Pre-registered adoption checks (`scripts/evaluation/round6_decide.py final`; the two confirmatory tests are
Holm-corrected together):

<!-- R6:adoption -->
| Component | Check | Value | Rule | Result | Detail |
|:-------|:-------------------------|------:|:------------------|:-------|:---------------------------------|
| reader | form_score5 gain (Holm) | 0.0244 | CI excludes 0, gain | pass | Holm p 0.0127; CI at alpha 0.025: [0.0019, 0.0470] |
| reader | NDCG@10 non-inferior | 0.0194 | >= -0.01 | pass | 95% CI [-0.0014, 0.0408] |
| reader | stress expectations met | 11 | >= 11 | pass | of 13 |
| reader | reading p95 latency (s) | 0.848 | <= 2.0 | pass |  |
| writer | shown unsupported claims | 0.0082 | <= 0.02 | pass | own text: 10/69 claims |
| writer | shown share | 0.0593 | > 0.07 | **fail** |  |
| writer | shown-share gain (Holm) | -0.0111 | CI excludes 0, gain | **fail** | Holm p 0.8259; CI at alpha 0.050: [-0.0556, 0.0333] |
| pipeline | a component is adopted | True | reader or writer | pass |  |
| pipeline | end-to-end p95 latency (s) | 2.209 | <= 8.0 | pass |  |
| pipeline | all models (GB) | 5.99 | <= 10.0 | pass |  |
| pipeline | no stress regression | 11 | >= 11 (M_slm_final) | pass | of 13 |
<!-- /R6:adoption -->

## Decision
- **Reader: adopted.** The fine-tuned Qwen3.5-4B reader gains 0.024 `form_score5` over the M2 reader (Holm-adjusted
  p = 0.013), is non-inferior on NDCG@10 (+0.019), meets 11 of 13 stress expectations and reads a request in 0.85 s
  at p95.
- **Writer: not adopted.** Qwen3.5-2B shows its own text in 5.9% of the explanations against 7.0% for the M2 writer.
- **Pipeline: the new reader with the M2 writer (`M6_r`) replaces `M_slm_final` under the rules** (p95 2.2 s, 6.0 GB of
  models, no stress regression). Its gain over M2 in ranking is small and its CI includes zero; it stays 0.041
  NDCG@10 below the large-model version.
- **The combined system with both new models was run but not scored.** With the reader and writer servers loaded
  together the machine came under memory pressure and the monitor stopped the session (after the 90 requests, during
  the stress test), so it is excluded.

## Failures and surprises
- **The development screen chose the weaker of the two Qwen3.5-4B readers (exploratory).** On the 90 requests the
  same model *prompted* with the label guide, four worked examples and the JSON grammar reaches `form_score5` 0.926
  and NDCG@10 0.783 (+0.038 over M2, p = 0.001), against 0.864 and 0.764 for the fine-tuned version. The difference
  is the interests field (F1 0.873 against 0.566): fine-tuning copies the teacher's labelling of interests, which is
  also the M2 reader's weak field (0.589). The development rows carry the teacher's labels, so they rewarded exactly
  that. This comparison was not pre-registered and is reported as a finding, not as the decision.
- The monitor stopped runs eight times, each time as designed: one memory stop in the fine-tuning probe (batch 8), two
  stops of the Qwen3.5-4B training and one of the first Qwen3.5-0.8B writer run after losses of mains power, one
  stop of the Qwen3.5-4B writer on swap growth, one stop under memory pressure with two servers loaded, and two stops
  of the judge server under memory pressure. The records are under `results/round_6/training/` and in
  `results/round_6/stage_b/failures.jsonl` (which shows a monitor stop as the server disconnecting). The writer runs
  listed in the table are complete re-runs.
- The fine-tuned reader was trained with one optimizer restart and stopped at 80% of the planned steps (see above).

## Limits
- Stage B screens on teacher-labelled development rows; the exploratory comparison of the prompted and the fine-tuned
  Qwen3.5-4B shows what that can cost. The confirmation on the held-out test set is in
  [`round_7.md`](round_7.md).
- One machine and one memory state: with the author's other applications open, about 9 GB was available to models,
  which ruled out the 9B reference and two servers at once, and cut short the Qwen3.5-4B writer screen and the judge study.
- The fine-tuned reader had one optimizer restart and stopped at 80% of the planned steps; the Granite fine-tune of
  the pre-registered shortlist was not run, for time; the quantisation check was run for Qwen3.5-2B only (below).
- Energy was logged per run (`resources.jsonl`) but not analysed.

## Spend
Local runs cost no API money. The Claude judge graded the new pooled pairs and the explanations of Stage C; the
project's logged API spend over all rounds and data sets stood at $115.62 after this round
(`results/llm_costs.jsonl`).
