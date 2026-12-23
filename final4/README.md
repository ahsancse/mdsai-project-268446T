# Final submission - CS5998 Capstone, student 268446T

**Evaluation of small language models for cost-effective toy recommendation on small-business hardware**: a founder's
study for Lamaa World, a toy retailer in Sri Lanka. Starting from one channel, WhatsApp, it engineers the data, builds a
working chat assistant on fine-tuned small models and tests whether an intelligent messaging system is worth building
for every sales channel, online and in the showrooms.

| Deliverable | File |
|---|---|
| Final report (28 pages; 15 figures, 18 tables; reproducibility checklist in Appendix A) | [`268446T-final-report.pdf`](268446T-final-report.pdf) |
| Final report, editable (Word, 29 pages) and source | [`268446T-final-report.docx`](268446T-final-report.docx), [`268446T-final-report.md`](268446T-final-report.md) |
| Presentation (15 slides; the demo video is embedded on slide 2) | [`268446T-final-presentation.pptx`](268446T-final-presentation.pptx) (slides only: `.pdf`) |
| Demo video of the running system (97 s, captions, no narration) | [`268446T-final-demo-video.mp4`](268446T-final-demo-video.mp4) |
| Working system | [`../final2/chat-system/`](../final2/chat-system/) |
| Fine-tuned models (Git LFS) | [`../models/`](../models/README.md) |

## Where the assessment criteria are addressed
| Criterion | Report | Slides | Repository |
|---|---|---|---|
| Problem execution and technical depth | Sections 1, 3, 5 | 3, 4 | `src/toyrec/`, `scripts/training/`, `models/` |
| End-to-end pipeline and system completeness | Sections 3, 5.5 | 2, 5, 6 | `final2/chat-system/`, `src/toyrec/chat.py`, `results/system_v3/` |
| Data preparation and engineering quality | Section 2 | 7, 8 | `scripts/lamaa/`, `scripts/local_data/`, `scripts/data/`, `scripts/training_data/`, notebooks 01-04 |
| Baseline, improvements and comparative analysis | Sections 4.3, 5, 6 | 9, 10 | `docs/iterations/` (rounds 1-10), `results/` |
| Evaluation, analysis and interpretation | Sections 4, 5, 6 | 11, 12 | `scripts/evaluation/`, `eval/`, `results/` |
| Limitations, trade-offs and professional judgement | Sections 7, 8 | 13, 15 | `docs/failure_modes.md` |
| Reproducibility and technical transparency | Appendices A, B | 14 | `reproduce.sh`, `configs/`, `requirements-lock.txt`, `models/README.md` |

## Run the system
```bash
git lfs pull
uv venv --python 3.11 && uv pip install -r requirements-lock.txt && uv pip install -e .
final2/chat-system/run_chat.sh                            # http://127.0.0.1:8000 (local dataset, adopted models)
python scripts/evaluation/system_eval.py --out system_v3  # system test through the API
pytest -q
```

Earlier, longer versions of the submission are in [`../final3/`](../final3/), [`../final2/`](../final2/) and [`../final/`](../final/).
