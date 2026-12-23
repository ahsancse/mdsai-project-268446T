# Final submission - CS5998 Capstone, student 268446T

**Evaluation of small language models for cost-effective toy recommendation on small-business hardware infrastructure.**
A data science problem from the founder's own business, Lamaa World, a toy retailer in Sri Lanka. The vision is one
intelligent assistant behind every sales channel, online and in the showrooms, connected through an n8n workflow hub.
This project builds and proves that assistant on one channel, WhatsApp messages: it engineers the data, fine-tunes small
language models on the benchmark hardware, compares them with keyword search, rules and a large cloud model, and
deploys the result as a working chat.

| Deliverable | File |
|---|---|
| Final report (PDF; 14 figures, 16 tables; cover, table of contents, list of figures, references and Appendix A) | [`268446T-final-report.pdf`](268446T-final-report.pdf) |
| Final report, editable (Word) and source | [`268446T-final-report.docx`](268446T-final-report.docx), [`268446T-final-report.md`](268446T-final-report.md) |
| Presentation (17 slides; the demo video is embedded on slide 4; speaker notes on every slide) | [`268446T-final-presentation.pptx`](268446T-final-presentation.pptx) |
| Speaker notes as text | [`268446T-final-presentation-notes.md`](268446T-final-presentation-notes.md) |
| Demo video of the running system (97 s, captions, no narration) | [`268446T-final-demo-video.mp4`](268446T-final-demo-video.mp4) |
| Working system | [`../final2/chat-system/`](../final2/chat-system/) (the folder keeps the name of the version in which it was first built) |
| Fine-tuned models (Git LFS) | [`../models/`](../models/README.md) |

## Where the assessment criteria are addressed
| Criterion | Report | Slides | Repository |
|---|---|---|---|
| Problem execution and technical depth | Sections 1, 4, 6.1, 7, 8 | 2, 3, 8, 9 | `src/toyrec/`, `scripts/training/`, `models/` |
| End-to-end pipeline and system completeness | Sections 4, 8.2 | 4, 8, 10 | `final2/chat-system/`, `src/toyrec/chat.py`, `results/system_v3/` |
| Data preparation and engineering quality | Section 3 | 5, 6, 7 | `scripts/lamaa/`, `scripts/local_data/`, `scripts/data/`, `scripts/training_data/`, notebooks 01-04 |
| Baseline, improvements and comparative analysis | Sections 6, 7, 8, 9.2 | 11, 12, 14, 15 | `docs/iterations/` (rounds 1-10), `results/` |
| Evaluation, analysis and interpretation | Sections 5, 7, 8, 9.1 | 11, 12, 13, 14 | `scripts/evaluation/`, `eval/`, `results/` |
| Limitations, trade-offs and professional judgement | Sections 9.3 to 9.5 | 15, 16 | `docs/failure_modes.md` |
| Reproducibility and technical transparency | Appendix A; Sections 3, 4.4, 5 | 16 | `reproduce.sh`, `configs/`, `requirements-lock.txt`, `models/README.md` |

## Run the system
```bash
git lfs pull
uv venv --python 3.11 && uv pip install -r requirements-lock.txt && uv pip install -e .
final2/chat-system/run_chat.sh                            # http://127.0.0.1:8000 (local dataset, adopted models)
DATASET=amazon final2/chat-system/run_chat.sh             # English configuration
python scripts/evaluation/system_eval.py --out system_v3  # system test through the API
pytest -q
```

Earlier versions of the submission are in [`../final4/`](../final4/), [`../final3/`](../final3/), [`../final2/`](../final2/)
and [`../final/`](../final/) and are kept as a record.
