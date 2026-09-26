"""Draw the system architecture diagram (PNG) used in the report and supporting docs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

BLUE, ORANGE, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#e6e5e1", "#0b0b0b", "#52514e"
OUT = Path(__file__).parent / "supporting/figures/architecture.png"

fig, ax = plt.subplots(figsize=(13, 5.2), dpi=170); ax.set_xlim(0, 13); ax.set_ylim(0, 5.2); ax.axis("off")

def box(x, y, w, h, title, body="", color=GRAY, tc=INK, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=color, ec="#b9b8b2" if color == GRAY else color, lw=lw))
    ax.text(x + w/2, y + h - 0.28, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=tc)
    if body: ax.text(x + w/2, y + h - 0.62, body, ha="center", va="top", fontsize=7.6, color=INK2 if tc == INK else "white", linespacing=1.25)

def arrow(x1, y1, x2, y2, color=INK2, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11, lw=1.1, color=color))

# legend
ax.add_patch(FancyBboxPatch((0.15, 4.75), 0.28, 0.22, boxstyle="round,pad=0.01", fc=BLUE, ec=BLUE)); ax.text(0.5, 4.86, "My pipeline code (local, free)", va="center", fontsize=8, color=INK)
ax.add_patch(FancyBboxPatch((3.1, 4.75), 0.28, 0.22, boxstyle="round,pad=0.01", fc=ORANGE, ec=ORANGE)); ax.text(3.45, 4.86, "External LLM call (Anthropic API, measured cost)", va="center", fontsize=8, color=INK)
ax.add_patch(FancyBboxPatch((7.3, 4.75), 0.28, 0.22, boxstyle="round,pad=0.01", fc=GRAY, ec="#b9b8b2")); ax.text(7.65, 4.86, "Data / artefacts", va="center", fontsize=8, color=INK)

# data layer (bottom)
box(0.2, 0.25, 3.0, 1.15, "Research dataset (built)", "31,913 children's products\n609,590 reviews, 260,023 users\nParquet, DuckDB")
box(3.5, 0.25, 2.6, 1.15, "BM25 index", "over doc_text = title +\nfeatures + description", color=BLUE, tc="white")
box(6.4, 0.25, 2.6, 1.15, "Dense index", "bge-small-en-v1.5\n384-d, cosine", color=BLUE, tc="white")
box(9.3, 0.25, 3.5, 1.15, "Evaluation harness", "E1-E5 query sets, metrics,\nbootstrap CIs, cost & latency logs", color=BLUE, tc="white")
arrow(3.2, 0.82, 3.5, 0.82); arrow(6.1, 0.82, 6.4, 0.82)

# online pipeline (top row)
y = 2.75; h = 1.5
box(0.2, y, 1.7, h, "Parent query", "\"educational toy for\nmy 4-year-old who\nloves dinosaurs,\nunder $30\"")
box(2.15, y, 2.0, h, "1 Preference\nextraction", "\nLLM -> JSON\n{age, budget,\ninterests, type,\nconstraints}", color=ORANGE, tc="white")
box(4.4, y, 2.1, h, "2-3 Filter +\nhybrid retrieval", "\nage band, budget\nBM25 + dense\nRRF fusion -> top-50", color=BLUE, tc="white")
box(6.75, y, 1.9, h, "4-5 Rank +\nevidence select", "\ntop-5 products\n5 review snippets\neach", color=BLUE, tc="white")
box(8.9, y, 1.9, h, "6 Grounded\nexplanation", "\nLLM, evidence only,\ncites [E1]..[E5]", color=ORANGE, tc="white")
box(11.05, y, 1.75, h, "7 Support\ncheck", "\nclaim -> evidence?\nregenerate once\nelse template", color=BLUE, tc="white")
for x1, x2 in [(1.9, 2.15), (4.15, 4.4), (6.5, 6.75), (8.65, 8.9), (10.8, 11.05)]:
    arrow(x1, y + h/2, x2, y + h/2)
# fallback path
ax.annotate("", xy=(4.4, y + 0.15), xytext=(3.15, y - 0.35), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=ORANGE, linestyle="--"))
ax.text(2.2, y - 0.5, "fallback: timeout / invalid JSON -> rule-based extraction + BM25 + template explanation", fontsize=7.4, color=ORANGE, ha="left")
# indexes feed retrieval
arrow(4.8, 1.4, 5.2, y, color="#b9b8b2"); arrow(7.7, 1.4, 5.7, y, color="#b9b8b2")
arrow(1.7, 1.4, 7.7, y, color="#b9b8b2")  # reviews -> evidence
ax.text(12.0, 0.9, "", fontsize=7)
# output
ax.text(11.9, y + h + 0.25, "Output: 5 products + explanation + evidence (Streamlit)", fontsize=8, color=INK, ha="center", fontweight="bold")
ax.text(6.5, 0.05, "Baselines for comparison: B0 = BM25 only, B1 = dense only (no LLM).  M1 = steps 1-4.  M2 = full system.", fontsize=8, color=INK2, ha="center")
fig.tight_layout(pad=0.3); fig.savefig(OUT, bbox_inches="tight"); print("wrote", OUT)
