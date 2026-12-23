# Final submission, version 2 - CS5998 Capstone, student 268446T

**Evaluation of small language models for cost-effective toy recommendation on small-business hardware**, presented
as what it is: an experimental study by the founder of Lamaa World, a toy retailer in Sri Lanka. Before investing in
the consolidation of customer data from many sales channels (calls, voice messages, messaging applications and two
showrooms), the study tests on a public research dataset and on a modelled local-context dataset whether a small-model
chat assistant can guide customers in English, Singlish and Sinhala.

| Deliverable | File |
|---|---|
| Final report (PDF, 57 pages; 22 figures, 30 tables) | [`268446T-final-report.pdf`](268446T-final-report.pdf) |
| Final report, editable (Word) and source (Markdown) | [`268446T-final-report.docx`](268446T-final-report.docx), [`268446T-final-report.md`](268446T-final-report.md) |
| Presentation (17 slides, PowerPoint and PDF) | [`268446T-final-presentation.pptx`](268446T-final-presentation.pptx), [`268446T-final-presentation.pdf`](268446T-final-presentation.pdf) |
| Demo video (4 min 53 s): the founder's problem, the live system, how it was built, the comparison and the outcome | [`268446T-final-demo-video.mp4`](268446T-final-demo-video.mp4) with narration script and subtitles |
| Working system: natural chat on locally hosted fine-tuned models | [`../final2/chat-system/`](../final2/chat-system/) |
| Fine-tuned models (versioned, Git LFS) | [`../models/`](../models/README.md) |
| Diagrams (twelve, PNG and SVG) | [`../architecture/`](../architecture/) |
| Result figures | [`../results/figures/`](../results/figures/) (`scripts/reports/make_figures.py`) |

## How the report is organised
| Part | Sections | Content |
|---|---|---|
| The business problem and the study | Executive summary, 1 | scattered channels, why a study comes first, the decision question, the end-to-end process |
| Data | 3 | sources, engineering funnel, exploratory analysis, training data, evaluation sets |
| System | 4 | pipeline, training and fine-tuning, hardware safety, the working chat, the target assistant |
| Method | 5, 6 | systems compared, measures, judging, statistics, the nine improvement rounds |
| Results | 7, 8, 9 | English data, local models and Sri Lankan context, writer rounds, system test |
| Comparative analysis | 10 | every approach and every technique side by side, with its outcome |
| Outcome for the business | 11 | answer to the decision question, staged plan, requirements for the data consolidation, trade-offs, limitations |
| Ethics, conclusion, reproducibility | 12, 13, Appendices | AI use, future work, checklist, how to run |

## Run the system
```bash
git lfs pull                                          # fine-tuned adapters in models/
uv venv --python 3.11 && uv pip install -r requirements-lock.txt && uv pip install -e .
final2/chat-system/run_chat.sh                        # selected models; open http://127.0.0.1:8000
python scripts/evaluation/system_eval.py --out system_v2   # system test through the API
python scripts/reports/make_figures.py                # result figures from results/
pytest -q
```

## Where the grading criteria are addressed
| Criterion | Report | Repository |
|---|---|---|
| Problem execution and technical depth | Sections 1, 4, 8 | `src/toyrec/`, `scripts/training/`, `scripts/local/`, `models/` |
| End-to-end pipeline / system completeness | Sections 1.5, 4.5, 9 | `final2/chat-system/`, `src/toyrec/chat.py`, `results/system_v2/` |
| Data preparation and engineering quality | Section 3 | `scripts/data/`, `scripts/local_data/`, `scripts/training_data/`, notebooks 01-04 |
| Baseline, improvements and comparative analysis | Sections 6 to 10 | `docs/iterations/` (rounds 1-9), `results/` |
| Evaluation, analysis and interpretation | Sections 5, 7 to 10 | `scripts/evaluation/`, `eval/`, `results/` |
| Reflection on limitations, trade-offs and professional judgement | Section 11 | `docs/failure_modes.md` |
| Reproducibility and technical transparency | Appendices A and B | `reproduce.sh`, `configs/`, `requirements-lock.txt`, `models/README.md` |
| Report quality and communication | whole report | `architecture/`, `results/figures/` |

The earlier versions of the submission are in [`../final2/`](../final2/) and [`../final/`](../final/).
