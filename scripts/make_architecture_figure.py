#!/usr/bin/env python
"""Draw docs/figures/architecture.png - the Milestone 2 system architecture (style reused from the M1 figure)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BLUE, ORANGE, GREEN, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#1f9d6b", "#e6e5e1", "#0b0b0b", "#52514e"
OUT = Path(__file__).resolve().parents[1] / "docs/figures/architecture.png"

fig, ax = plt.subplots(figsize=(14, 6.4), dpi=170)
ax.set_xlim(0, 14)
ax.set_ylim(0, 6.4)
ax.axis("off")


def box(x, y, w, h, title, body="", color=GRAY):
    tc = INK if color == GRAY else "white"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=color,
                                ec="#b9b8b2" if color == GRAY else color, lw=1.0))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=tc)
    if body:
        ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=7.5,
                color=INK2 if color == GRAY else "white", linespacing=1.3)


def arrow(x1, y1, x2, y2, color=INK2, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.1, color=color, ls=ls))


for i, (c, label) in enumerate([(BLUE, "Own pipeline code (local, no API cost)"), (GREEN, "Small language model (local, MLX)"),
                                (ORANGE, "Cloud LLM (comparison, judge, offline label teacher)"), (GRAY, "Data / artefacts")]):
    x = 0.2 + i * 3.5
    ax.add_patch(FancyBboxPatch((x, 6.0), 0.28, 0.2, boxstyle="round,pad=0.01", fc=c, ec="#b9b8b2" if c == GRAY else c))
    ax.text(x + 0.38, 6.1, label, va="center", fontsize=8, color=INK)

# request path
y, h = 3.55, 1.65
box(0.2, y, 2.0, h, "Parent request", "\"my son is 5, loves cars,\nunder Rs 5,000, nothing\nwith small parts\"")
box(2.6, y, 2.5, h, "1 Understand", "Qwen2.5-0.5B + LoRA\n-> preference form (JSON)\nage, budget, interests,\ntype, avoid", GREEN)
box(5.5, y, 2.5, h, "2 Find", "BM25 + bge-small dense,\nrank fusion; filters: age,\nbudget, avoid (negation-\naware); relax-on-empty", BLUE)
box(8.4, y, 2.4, h, "3 Select evidence", "product facts + review\nsentences chosen by\nrules (no model)", BLUE)
box(11.2, y, 2.6, h, "4 Respond", "Qwen2.5-1.5B (base) writes\nfrom evidence only, [R1];\nrule + constraint + local\nNLI checks, else template", GREEN)
for x1, x2 in [(2.2, 2.6), (5.1, 5.5), (8.0, 8.4), (10.8, 11.2)]:
    arrow(x1, y + h / 2, x2, y + h / 2)
ax.text(7.0, 0.08, "Fallbacks: invalid JSON -> rule extractor  |  no results -> relax filters  |  unsupported claim -> template",
        fontsize=7.6, color=BLUE, ha="center")

# data layer (each box sits under the step it feeds)
box(0.2, 0.45, 3.0, 1.2, "Extractor training data", "4,485 request -> form pairs:\ntemplates + LLM-distilled\n(guide v3); leakage-checked")
box(3.5, 0.45, 2.3, 1.2, "Indexes", "BM25 (bm25s)\ndense (384-d, cosine)")
box(6.1, 0.45, 3.0, 1.2, "Research dataset", "Amazon Reviews'23 Toys & Games\n33,952 products\n648,752 reviews")
box(9.4, 0.45, 4.4, 1.2, "Evaluation harness", "90 AI-drafted, AI-reviewed requests; pooled judging\nNDCG / Recall / violations; claim support;\ntokens, latency, cost; bootstrap CIs", BLUE)
arrow(2.6, 1.65, 3.6, 3.55, color="#9a9994", ls="--")
arrow(5.2, 1.65, 6.2, 3.55, color="#9a9994", ls="--")
arrow(7.3, 1.65, 8.7, 3.55, color="#9a9994", ls="--")

# comparison system and judge
box(8.4, 2.0, 5.4, 1.15, "Comparison and judge (Claude API)",
    "Sonnet 5.5: same form + explanation from the same evidence\nOpus 5.5: relevance grades 0/1/2, unsupported claims", ORANGE)
arrow(11.6, 2.0, 11.6, 1.65, color=ORANGE)

ax.text(7.0, 5.55, "Understand first, then search, then respond only from evidence - no cloud call in the deployed loop",
        fontsize=10, fontweight="bold", color=INK, ha="center")
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout(pad=0.3)
fig.savefig(OUT, bbox_inches="tight")
print("wrote", OUT)
