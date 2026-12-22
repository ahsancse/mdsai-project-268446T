# Final submission - CS5998 Capstone, student 268446T

**Small language models for cost-effective toy recommendation on small-business hardware**: a working chat assistant
for Lamaa World, an online toy store in Sri Lanka, with its evaluation.

| Deliverable | File |
|---|---|
| Final report (reproducibility checklist: Appendix A) | [`268446T-final-report.pdf`](268446T-final-report.pdf) (source `.md`, editable `.docx`) |
| Working system: web chat on locally hosted small models | [`chat-system/`](chat-system/) - `server.py` (API), `static/index.html` (chat page), `run_chat.sh` (start) |
| Demo video (3 min 49 s) and screenshots of the running system | [`demo/268446T-final-demo-video.mp4`](demo/268446T-final-demo-video.mp4), [`demo/screenshots/`](demo/screenshots/) |
| Source code of the pipeline, training and evaluation | the rest of this repository: `src/toyrec/`, `scripts/`, `configs/`, `tests/` |
| Results behind every number | `results/` (system test: `results/system/`) |

## Run the system
```bash
uv venv --python 3.11 && uv pip install -r requirements-lock.txt && uv pip install -e .
final/chat-system/run_chat.sh                        # selected reader, evidence template; open http://127.0.0.1:8000
WRITER=finetuned DATASET=amazon final/chat-system/run_chat.sh   # fine-tuned writer (round 8) behind the rule checks
WRITER=model DATASET=amazon final/chat-system/run_chat.sh   # demonstration: base writer behind the three checks
SYSTEM=M_rules_final final/chat-system/run_chat.sh   # no language model: runs without trained adapters
python scripts/evaluation/system_eval.py             # system test through the API
```
The fine-tuned adapters are in `models/` (weights through Git LFS: `git lfs pull`; versions in `models/README.md`). The
selected configuration needs about 8 GB of free memory; the launch script checks the
machine before any model starts.

## Where the grading criteria are addressed
| Criterion | Report | Repository |
|---|---|---|
| Problem execution and technical depth | Sections 1, 4, 8 | `src/toyrec/`, `scripts/training/`, `scripts/local/` |
| End-to-end pipeline / system completeness | Sections 4.6, 9 | `final/chat-system/`, `src/toyrec/chat.py`, `results/system/` |
| Data preparation and engineering quality | Section 3 | `scripts/data/`, `scripts/local_data/`, notebooks 01-04 |
| Baseline, improvements and comparative analysis | Sections 6, 7, 8 | `docs/iterations/`, notebook 05 |
| Evaluation, analysis and interpretation | Sections 5, 7, 8, 9 | `scripts/evaluation/`, `results/` |
| Reflection on limitations, trade-offs and professional judgement | Section 10 | `docs/failure_modes.md` |
| Reproducibility and technical transparency | Appendices A and B | `reproduce.sh`, `configs/`, `requirements-lock.txt` |
| Report quality and communication | whole report | `architecture/` |
