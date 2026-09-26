"""Draw the five explanatory figures used in the proposal (plain, friendly style)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
from pathlib import Path

OUT = Path(__file__).parent / "supporting/figures"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948"
GRAY, INK, INK2, LIGHT = "#e6e5e1", "#0b0b0b", "#52514e", "#f4f4f2"
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 200})
S = 1.5

def rbox(ax, x, y, w, h, fc=GRAY, ec=None, lw=1.0, r=0.15):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}", fc=fc, ec=ec or fc, lw=lw))

def bubble(ax, x, y, w, h, text, fc, tc=INK, fs=8.5, tail="left"):
    rbox(ax, x, y, w, h, fc=fc, r=0.25)
    tx, ty = (x + 0.35, y) if tail == "left" else (x + w - 0.35, y)
    ax.add_patch(Polygon([[tx - 0.15, ty + 0.02], [tx + 0.25, ty + 0.02], [tx - 0.05, ty - 0.3]], closed=True, fc=fc, ec=fc))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=tc, wrap=True, linespacing=1.3)

def arrow(ax, x1, y1, x2, y2, color=INK2, lw=1.4, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13, lw=lw, color=color))

def person(ax, x, y, color, label, s=1.0):
    ax.add_patch(plt.Circle((x, y + 0.62*s), 0.22*s, fc=color, ec=color))
    rbox(ax, x - 0.32*s, y, 0.64*s, 0.5*s, fc=color, r=0.2)
    ax.text(x, y - 0.22*s, label, ha="center", va="top", fontsize=7.5, color=INK2)

# ---------------------------------------------------------------- Figure A: the problem
fig, ax = plt.subplots(figsize=(6.9*S, 2.75*S)); ax.set_xlim(0, 13.8); ax.set_ylim(0, 5.5); ax.axis("off")
for i, (title, x) in enumerate([("A parent on WhatsApp", 0.15), ("What the store understands", 4.75), ("What a chatbot may say", 9.35)]):
    rbox(ax, x, 0.15, 4.3, 5.2, fc=LIGHT, ec="#d9d8d3")
    ax.text(x + 2.15, 5.05, title, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
# panel 1
person(ax, 0.95, 1.1, BLUE, "parent")
bubble(ax, 1.6, 2.0, 2.7, 2.5, "\"My son is 5 and loves\ncars. Something he can\nlearn from, under\nRs 5,000. Nothing with\nsmall parts please.\"", "white", fs=8)
# panel 2 : filter boxes
x0 = 5.05
for j, (lab, val) in enumerate([("Category", "Toys  ▾"), ("Price", "Rs 0 ──●─── 50,000"), ("Age", "—")]):
    yy = 3.85 - j * 0.95
    ax.text(x0, yy + 0.25, lab, fontsize=7.5, color=INK2, va="center")
    rbox(ax, x0 + 1.2, yy, 2.5, 0.5, fc="white", ec="#b9b8b2", r=0.08)
    ax.text(x0 + 2.45, yy + 0.25, val, fontsize=7.5, color=INK, ha="center", va="center")
ax.text(x0 + 2.15, 1.05, "lost:  age 5 · cars · learning · no small parts", fontsize=7.4, color=RED, ha="center", va="center", fontweight="bold")
ax.text(x0 + 2.15, 0.55, "the parent has to do the translating", fontsize=7.4, color=INK2, ha="center", va="center", style="italic")
# panel 3 : chatbot
bubble(ax, 9.6, 2.45, 3.85, 2.15, "\"This RC racing car is perfect\nfor 5-year-olds and has\nno small parts!\"", "white", fs=8)
rbox(ax, 9.7, 0.75, 0.8, 0.8, fc=ORANGE, r=0.15); ax.text(10.1, 1.15, "AI", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
ax.text(10.75, 1.4, "but the box says 8+ and\nit ships with small parts", fontsize=7.4, color=RED, ha="left", va="center", fontweight="bold", linespacing=1.2)
ax.text(10.75, 0.65, "sounds right - nothing checked it", fontsize=7.2, color=INK2, ha="left", va="center", style="italic")
fig.savefig(OUT / "problem.png", bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# ---------------------------------------------------------------- Figure B: the reduced-scope pipeline
fig, ax = plt.subplots(figsize=(6.9*S, 2.75*S)); ax.set_xlim(0, 13.8); ax.set_ylim(0, 5.5); ax.axis("off")
steps = [("1  Understand", BLUE, "Turn the request into\na small preference form:\nage 5 · budget Rs 5,000\ninterest: cars, learning\navoid: small parts",
          "one small language model,\nfine-tuned with LoRA"),
         ("2  Find", AQUA, "Search the catalogue with\nkeywords and meaning.\nFilter and rank with the\npreference form and a\ntransparent score.",
          "BM25 + sentence embeddings\n+ simple hybrid score"),
         ("3  Select evidence", YELLOW, "For each toy, pick the\nproduct facts and the most\nrelevant review quotes.",
          "rules in code,\nno model"),
         ("4  Respond", ORANGE, "Write a short recommendation\nusing only the selected\nevidence. Unsupported\nattributes are not allowed.",
          "same small model (no extra\ntraining); template fallback")]
w, gap, x = 3.05, 0.45, 0.2
ax.text(6.9, 5.25, "Understand first, then search, then respond only from evidence  -  one small model, conventional retrieval, no cloud call in the loop",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)
for i, (t, c, body, how) in enumerate(steps):
    rbox(ax, x, 1.55, w, 3.35, fc=c, r=0.2)
    ax.text(x + w/2, 4.55, t, ha="center", va="center", fontsize=10, fontweight="bold", color="white")
    ax.text(x + w/2, 3.05, body, ha="center", va="center", fontsize=7.2, color="white", linespacing=1.3)
    rbox(ax, x, 0.45, w, 0.95, fc="#e3f4ec", ec="#1baf7a", r=0.12)
    ax.text(x + 0.12, 1.25, "how it is done", ha="left", va="center", fontsize=6.0, color="#0f7a52", fontweight="bold")
    ax.text(x + w/2, 0.8, how, ha="center", va="center", fontsize=6.9, color=INK, linespacing=1.2)
    if i < 3: arrow(ax, x + w + 0.04, 3.2, x + w + gap - 0.04, 3.2, color=INK2, lw=1.6)
    x += w + gap
ax.text(6.9, 0.12, "Compared against:  keyword baseline (filters + BM25, no language model)   and   LLM baseline (a large cloud model interprets the request and recommends from the same evidence).",
        ha="center", va="center", fontsize=7.0, color=INK2)
fig.savefig(OUT / "idea.png", bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# ---------------------------------------------------------------- Figure C: data funnel + tiles
fig, ax = plt.subplots(figsize=(6.9*S, 2.15*S)); ax.set_xlim(0, 13.8); ax.set_ylim(0, 4.3); ax.axis("off")
levels = [("16.3 million reviews", "everything Amazon has for Toys & Games", 4.8), ("3.9 million", "active buyers and products only (official 5-core)", 3.8),
          ("1.8 million", "real reviews, real toy products, age label present", 2.9), ("609,590 reviews", "children's toys with enough evidence each", 2.2)]
cx = 2.6; y = 3.7
for i, (big, small, ww) in enumerate(levels):
    shade = ["#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab"][i]
    rbox(ax, cx - ww/2, y - 0.8, ww, 0.72, fc=shade, r=0.1)
    ax.text(cx, y - 0.44, big, ha="center", va="center", fontsize=8.2, color="white" if i > 0 else INK, fontweight="bold")
    ax.text(5.15, y - 0.44, small, ha="left", va="center", fontsize=6.9, color=INK2)
    y -= 0.92
ax.text(4.0, 4.1, "From all of Amazon Toys & Games to my research dataset", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)
tiles = [("31,913", "toys in the\ncatalogue"), ("260,023", "buyers with\nhistories"), ("15-20", "helpful\nreviews / toy"), ("100%", "toys with\nage label")]
tx = 9.3
for big, small in tiles:
    rbox(ax, tx, 1.3, 1.02, 2.5, fc=LIGHT, ec="#d9d8d3", r=0.12)
    ax.text(tx + 0.51, 3.15, big, ha="center", va="center", fontsize=9.2, fontweight="bold", color=BLUE)
    ax.text(tx + 0.51, 2.1, small, ha="center", va="center", fontsize=6.3, color=INK2, linespacing=1.3)
    tx += 1.1
ax.text(11.45, 4.1, "What I ended up with", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)
ax.text(11.45, 0.7, "Already built, scripted and documented (Sept 2026)", ha="center", va="center", fontsize=7.2, color=AQUA, fontweight="bold")
fig.savefig(OUT / "data_funnel.png", bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# ---------------------------------------------------------------- Figure D: scorecard
fig, ax = plt.subplots(figsize=(6.9*S, 1.75*S)); ax.set_xlim(0, 13.8); ax.set_ylim(0, 3.5); ax.axis("off")
cards = [("Relevance", BLUE, "Did we find the right toys?", "300 auto-built and 60\nhand-written parent questions;\nPrecision, Recall, NDCG"),
         ("Understanding", AQUA, "Was the request read correctly?", "100 requests with known\nanswers; age, budget and\ninterests checked one by one"),
         ("Trust", ORANGE, "Is every claim backed up?", "100 explanations split into\nclaims; share supported,\nwith vs without grounding"),
         ("Efficiency", YELLOW, "Lean on tokens, cost and cloud?", "tokens and seconds per answer;\ncost per 1,000 answers; share of\nrequests routed to the LLM")]
x = 0.2; w = 3.25
for t, c, q, how in cards:
    rbox(ax, x, 0.2, w, 3.1, fc=LIGHT, ec="#d9d8d3", r=0.15); rbox(ax, x, 2.55, w, 0.75, fc=c, r=0.15)
    ax.text(x + w/2, 2.92, t, ha="center", va="center", fontsize=9.5, fontweight="bold", color="white")
    ax.text(x + w/2, 2.05, q, ha="center", va="center", fontsize=7.4, color=INK, fontweight="bold")
    ax.text(x + w/2, 1.05, how, ha="center", va="center", fontsize=6.7, color=INK2, linespacing=1.35)
    x += w + 0.15
fig.savefig(OUT / "scorecard.png", bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# ---------------------------------------------------------------- Figure E: timeline
fig, ax = plt.subplots(figsize=(6.9*S, 1.85*S)); ax.set_xlim(0, 13.8); ax.set_ylim(-0.4, 3.45); ax.axis("off")
x0, wk = 1.6, 0.98
for w_ in range(1, 13):
    ax.add_patch(Rectangle((x0 + (w_-1)*wk, 2.35), wk - 0.06, 0.42, fc="#d0dff2" if w_ not in (4, 8, 12) else BLUE, ec="none"))
    ax.text(x0 + (w_-1)*wk + wk/2 - 0.03, 2.56, f"W{w_}", ha="center", va="center", fontsize=6.8, color="white" if w_ in (4, 8, 12) else INK2, fontweight="bold" if w_ in (4, 8, 12) else "normal")
bars = [("Data & proposal", 1, 4, BLUE), ("Baselines + test queries", 5, 6, AQUA), ("Fine-tune SLM, hybrid retrieval", 6, 8, AQUA),
        ("Grounded response", 9, 9, ORANGE), ("Experiments & human check", 10, 10, YELLOW), ("Analysis, report", 11, 12, INK2), ("Transfer test (if no delay)", 11, 11, "#4a3aa7")]
y = 1.85
for lab, a, b, c in bars:
    ax.add_patch(Rectangle((x0 + (a-1)*wk, y), (b-a+1)*wk - 0.06, 0.3, fc=c, ec="none"))
    if (b - a + 1) >= 3:
        ax.text(x0 + (a-1)*wk + 0.08, y + 0.15, lab, ha="left", va="center", fontsize=6.6, color="white", fontweight="bold")
    else:
        ax.text(x0 + b*wk + 0.05, y + 0.15, lab, ha="left", va="center", fontsize=6.6, color=c if c != YELLOW else "#8a5d00", fontweight="bold")
    y -= 0.36
for w_, lab in [(4, "Proposal\n(this document)"), (8, "Checkpoint:\nworking demo"), (12, "Final report\n+ code")]:
    ax.text(x0 + (w_-1)*wk + wk/2 - 0.03, 3.15, lab, ha="center", va="center", fontsize=6.6, color=BLUE, fontweight="bold", linespacing=1.1)
ax.text(0.15, 2.56, "Week", ha="left", va="center", fontsize=7, color=INK2)
fig.savefig(OUT / "timeline.png", bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# ---------------------------------------------------------------- Figure F: Lamaa World coverage + path
import json
cnt_path = Path(__file__).resolve().parents[1] / "Dataset/data/processed/lamaa_category_counts.json"
counts = json.load(open(cnt_path))["counts"] if cnt_path.exists() else {}
order = ["Toys & Playtime", "Kids Learning Products", "RC & Hobby", "Model Cars", "Train Sets", "Ride-On Toys"]
vals = [counts.get(k, 0) for k in order]
fig, ax = plt.subplots(figsize=(6.9*S, 2.2*S)); ax.set_xlim(0, 13.8); ax.set_ylim(-0.35, 4.1); ax.axis("off")
ax.text(0.15, 3.85, "Lamaa World's categories vs. the research catalogue", fontsize=8.6, fontweight="bold", color=INK, va="center")
mx = max(vals) if vals else 1; y = 3.25
for k, v in zip(order, vals):
    ax.text(2.55, y, k, ha="right", va="center", fontsize=7.6, color=INK)
    ax.add_patch(Rectangle((2.7, y - 0.2), 4.0 * v / mx, 0.4, fc=BLUE, ec="none"))
    ax.text(2.8 + 4.0 * v / mx, y, f"{v:,}", ha="left", va="center", fontsize=7.4, color=INK2)
    y -= 0.55
other = counts.get("Other toy types (not yet sold by Lamaa World)", 0); total = sum(counts.values()) or 1
ax.text(0.15, -0.12, f"{sum(vals):,} of {total:,} toys ({sum(vals)/total:.0%}) are in categories Lamaa World sells today;\nthe other {other:,} are toy types the store could add later.", fontsize=7.0, color=INK2, va="center", linespacing=1.3)
# path
px = 8.4; steps = [("1  Prove it on public data", "16.3M Amazon toy reviews, 31,913 children's toys,\nmeasured against keyword and LLM baselines", BLUE),
                   ("2  Package the method", "one product form (title, price, age, description,\nreviews); the same code runs on any catalogue", AQUA),
                   ("3  Transfer test on Lamaa World", "public catalogue export (title, category, price, age)\ninto the same form; no live integration, no customer data", "#4a3aa7")]
yy = 3.15
for t, body, c in steps:
    rbox(ax, px, yy - 0.98, 5.25, 0.98, fc=c, r=0.15)
    ax.text(px + 0.15, yy - 0.22, t, ha="left", va="center", fontsize=8.2, fontweight="bold", color="white")
    ax.text(px + 0.15, yy - 0.64, body, ha="left", va="center", fontsize=6.4, color="white", linespacing=1.25)
    if t.startswith("1") or t.startswith("2"): arrow(ax, px + 2.6, yy - 1.0, px + 2.6, yy - 1.15, color=INK2)
    yy -= 1.15
ax.text(px + 2.6, 3.85, "From research to the store", fontsize=8.6, fontweight="bold", color=INK, ha="center", va="center")
fig.savefig(OUT / "lamaa_path.png", bbox_inches="tight", pad_inches=0.05); plt.close(fig)
print("figures written to", OUT)
