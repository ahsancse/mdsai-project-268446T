# Final submission - CS5998 Capstone, student 268446T

**Small language models for cost-effective toy recommendation on small-business hardware**: a working multi-turn chat
assistant for Lamaa World, an online toy store in Sri Lanka, built on fine-tuned small models that run on one machine,
with its evaluation.

| Deliverable | File |
|---|---|
| Final report (reproducibility checklist: Appendix A) | [`268446T-final-report.pdf`](268446T-final-report.pdf) (source `.md`, editable `.docx`) |
| Presentation (7 slides) | [`268446T-final-presentation.pptx`](268446T-final-presentation.pptx) |
| Demo video (live system, internals, slides) | [`268446T-final-demo-video.mp4`](268446T-final-demo-video.mp4) with narration script and subtitles |
| Working system: natural chat on locally hosted fine-tuned models | [`chat-system/`](chat-system/) - `server.py` (API with streaming), `static/index.html` (chat page), `run_chat.sh` (start) |
| Screenshots of the recorded session | [`demo/screenshots/`](demo/screenshots/) |
| Source code of the pipeline, training and evaluation | the rest of this repository: `src/toyrec/`, `scripts/`, `configs/`, `tests/` |
| Fine-tuned models (versioned, Git LFS) | [`../models/`](../models/README.md) |
| Results behind every number | `../results/` (system test of this chat: `results/system_v2/`; writer rounds: `results/round_8/`) |

## Run the system
```bash
git lfs pull                                          # fine-tuned adapters in models/
uv venv --python 3.11 && uv pip install -r requirements-lock.txt && uv pip install -e .
final2/chat-system/run_chat.sh                        # selected models; open http://127.0.0.1:8000
SYSTEM=M_rules_final final2/chat-system/run_chat.sh   # the same chat with no language model
python scripts/evaluation/system_eval.py --out system_v2   # system test through the API
pytest -q                                             # 691 tests
```
The launch script checks the machine (power, memory, swap) before any model starts; the selected configuration needs
about 9 GB of free memory.

## What is our own work
1. Two engineered datasets with tested parsers and leak checks (report Section 3, notebooks 01-04).
2. Readers distilled from a large model and fine-tuned with LoRA on one 24 GB machine (Sections 6 and 8.2).
3. A frozen held-out test set that reversed a development-set conclusion (Sections 3.6 and 7.6).
4. Decision rules fixed before the results for every model choice, with negative results kept (Sections 8.4, 8.6).
5. A risk-coverage analysis showing that an NLI verifier protects only by abstaining (Section 7.4).
6. A fine-tuned writer and quote repair, a deterministic sentence-level guard: unsupported claims shown on held-out
   requests 36.0% -> 0.8% with the model's own words in 99% of answers (Sections 8.6 and 8.7).
7. A multi-turn chat assistant in three languages with conversation memory, follow-up answers from catalogue facts,
   an age question before recommending, and streaming replies, tested through its API (Sections 4.5 and 9).
8. A hardware safety protocol for running and fine-tuning models on small-business hardware (Section 4.4).

## Where the grading criteria are addressed
| Criterion | Report | Repository |
|---|---|---|
| Problem execution and technical depth | Sections 1, 4, 8 | `src/toyrec/`, `scripts/training/`, `scripts/local/`, `models/` |
| End-to-end pipeline / system completeness | Sections 4.5, 9 | `final2/chat-system/`, `src/toyrec/chat.py`, `results/system_v2/` |
| Data preparation and engineering quality | Section 3 | `scripts/data/`, `scripts/local_data/`, `scripts/training_data/`, notebooks 01-04 |
| Baseline, improvements and comparative analysis | Sections 6, 7, 8 | `docs/iterations/` (rounds 1-8), notebook 05, `results/` |
| Evaluation, analysis and interpretation | Sections 5, 7, 8, 9 | `scripts/evaluation/`, `eval/`, `results/` |
| Reflection on limitations, trade-offs and professional judgement | Section 10 | `docs/failure_modes.md` |
| Reproducibility and technical transparency | Appendices A and B | `reproduce.sh`, `configs/`, `requirements-lock.txt`, `models/README.md` |
| Report quality and communication | whole report | `architecture/` (eight diagrams) |

The earlier version of the submission (template explanations, before the writer rounds) is in [`../final/`](../final/).
