#!/usr/bin/env python
"""Result figures for the report and demo video (static PNG, light mode) -> results/figures/.

    python scripts/reports/make_figures.py --final round_final --expl round_5

Colour = entity (validated categorical slots 1-3 + neutral gray for the baseline context, `dataviz` validator:
all-pairs CVD dE >= 12.6). Orange/aqua are < 3:1 on white, so every mark carries a direct value label.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from toyrec.config import RESULTS  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"B0_bm25": GRAY, "M_rules_final": AQUA, "M_slm_final": BLUE, "L_llm_final": ORANGE,
         "M_rules": AQUA, "M_slm": BLUE, "L_llm": ORANGE}
LABEL = {"B0_bm25": "Keyword baseline", "M_rules_final": "Rules + template", "M_slm_final": "Small-model pipeline",
         "L_llm_final": "Large-model version"}
OUT = RESULTS / "figures"


def style(ax, title, xlabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)


def hbar(ax, names, vals, lo=None, hi=None, fmt="{:.3f}", colors=None):
    y = range(len(names))[::-1]
    ax.barh(list(y), vals, height=0.42, color=colors, edgecolor="white", linewidth=2)
    if lo is not None:
        ax.errorbar(vals, list(y), xerr=[[v - a for v, a in zip(vals, lo, strict=True)],
                                          [b - v for v, b in zip(vals, hi, strict=True)]],
                    fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    xmax = max(hi if hi is not None else vals)
    for yi, v in zip(y, vals, strict=True):
        ax.text(v + xmax * 0.02 if hi is None else xmax * 1.04, yi, fmt.format(v), va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y), names)
    ax.set_xlim(0, xmax * 1.22)


def fig_slm_iterations():
    rounds = [("round_3", "3a\ntemplates"), ("round_3b", "3b\n+phrasing"), ("round_3c", "3c\n+label fixes"),
              ("round_3d", "3d\n1.5B model"), ("round_3e", "3e\n+distilled")]
    rows = []
    for r, lab in rounds:
        d = pd.read_csv(RESULTS / r / "per_query.csv")
        for sysname in ("M_slm", "M_rules", "L_llm"):
            g = d[d.system == sysname]
            rows.append({"round": lab, "system": sysname, "product type": g.form_product_type.mean(),
                         "all 4 fields exact": g.form_exact_hard_fields.mean()})
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=170, sharey=True)
    for ax, metric in zip(axes, ["product type", "all 4 fields exact"], strict=True):
        slm = df[df.system == "M_slm"]
        x = range(len(slm))
        ax.plot(list(x), slm[metric], color=BLUE, linewidth=2, marker="o", markersize=7, label="Small model (0.5B, LoRA)")
        refs = [df[df.system == sname][metric].iloc[-1] for sname in ("M_rules", "L_llm")]
        for xi, v in zip(x, slm[metric], strict=True):
            below = any(0 <= r - v < 0.07 for r in refs)            # a reference line just above: label below
            ax.text(xi, v - 0.055 if below else v + 0.025, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
        for sysname, col, lab in (("M_rules", AQUA, "Rules"), ("L_llm", ORANGE, "Large model")):
            v = df[(df.system == sysname)][metric].iloc[-1]
            ax.axhline(v, color=col, linewidth=1.6, linestyle="--", xmax=(len(slm) - 0.4) / (len(slm) + 0.9))
            ax.text(len(slm) - 0.25, v, f"{lab}\n{v:.2f}", fontsize=8.5, color=INK, ha="left", va="center")
        ax.set_xlim(-0.4, len(slm) + 0.5)
        ax.set_xticks(list(x), slm["round"], fontsize=8.5)
        ax.set_ylim(0.3, 1.0)
        style(ax, f"Small model - {metric} accuracy")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Round 3: what fixed the small model was realistic (distilled) training data, not size",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, -0.02, "Same 80 draft requests in all sub-rounds, scored as recorded in round 3 (before the eval review and "
             "code-review fixes). Dashed lines: rules and large model in round 3e.",
             fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "slm_iterations.png", bbox_inches="tight")


def fig_final(final: str):
    s = pd.read_csv(RESULTS / final / "summary.csv").set_index("system")
    order = [k for k in LABEL if k in s.index]
    names = [LABEL[k] for k in order]
    cols = [COLOR[k] for k in order]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), dpi=170)
    hbar(axes[0], names, [s.loc[k, "ndcg@10"] for k in order], [s.loc[k, "ndcg@10_lo"] for k in order],
         [s.loc[k, "ndcg@10_hi"] for k in order], colors=cols)
    style(axes[0], "Recommendation quality: NDCG@10 (95% CI)")
    hbar(axes[1], names, [s.loc[k, "violation@10"] * 100 for k in order],
         [s.loc[k, "violation@10_lo"] * 100 for k in order], [s.loc[k, "violation@10_hi"] * 100 for k in order],
         fmt="{:.1f}%", colors=cols)
    axes[1].set_yticks([])
    style(axes[1], "Top-10 items breaking a stated constraint (%)")
    fig.tight_layout()
    fig.savefig(OUT / "final_quality.png", bbox_inches="tight")


def fig_cost(final: str):
    s = pd.read_csv(RESULTS / final / "summary.csv").set_index("system")
    pq = pd.read_csv(RESULTS / final / "per_query.csv")
    order = [k for k in LABEL if k in s.index]
    names = [LABEL[k] for k in order]
    cols = [COLOR[k] for k in order]
    usd = [(pq[pq.system == k][["llm_usd"] + (["expl_usd"] if "expl_usd" in pq else [])].fillna(0).sum(axis=1).mean()) * 1000
           for k in order]
    lat = [s.loc[k, "latency_p50_s"] for k in order]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), dpi=170)
    hbar(axes[0], names, usd, fmt="${:.2f}", colors=cols)
    style(axes[0], "Cloud API cost per 1,000 requests (USD)")
    hbar(axes[1], names, lat, fmt="{:.2f} s", colors=cols)
    axes[1].set_yticks([])
    style(axes[1], "Median latency per request, incl. 3 explanations (s)")
    fig.tight_layout()
    fig.savefig(OUT / "cost_latency.png", bbox_inches="tight")


def fig_grounding(expl: str, final: str):
    ex = pd.read_csv(RESULTS / expl / "explanations_summary.csv")
    fin = RESULTS / final / "explanations_summary.csv"
    fx = pd.read_csv(fin) if fin.exists() else pd.DataFrame(columns=ex.columns)
    rows = [(ex, "M_rules_final", "Template (no model)", AQUA), (ex, "M_slm_w05_v1", "Small 0.5B, instructions (M1 spec)", BLUE),
            (ex, "M_slm_w05_v2", "Small 0.5B + worked example", BLUE), (ex, "M_slm_w15_v2", "Small 1.5B + worked example", BLUE),
            (ex, "L_llm_final", "Large model (Sonnet 5.5)", ORANGE),
            (fx, "M_slm_final", "FINAL small pipeline (1.5B + constraint rule + NLI)", BLUE),
            (fx, "L_llm_final", "FINAL large model (+ constraint rule)", ORANGE)]
    marks = [("no_evidence", "o", "white", +0.22, "No evidence given (ablation)"),
             ("raw_model", "o", None, 0.0, "Evidence given, raw model text"),
             ("shown", "s", None, -0.22, "Shown to the parent (after the checks)")]
    rows = [r for r in rows if r[1] in set(r[0].system)]
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=170)
    n = len(rows)
    for i, (df, sysname, _lab, col) in enumerate(rows):
        y = n - 1 - i - (0.6 if i >= 5 else 0)            # a gap before the final pipelines
        for variant, m, face, dy, _ in marks:
            r = df[(df.system == sysname) & (df.variant == variant)]
            if r.empty:
                continue
            v = float(r["claim_weighted_unsupported"].iloc[0]) * 100
            ax.scatter(v, y + dy, s=70, marker=m, facecolors=col if face is None else face, edgecolors=col, linewidths=2, zorder=3)
            ax.text(v + 0.8, y + dy, f"{v:.1f}%", va="center", fontsize=8, color=INK)
    ys = [n - 1 - i - (0.6 if i >= 5 else 0) for i in range(n)]
    ax.set_yticks(ys, [r[2] for r in rows])
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
    for _v, m, face, _dy, lab in marks:
        ax.scatter([], [], s=60, marker=m, facecolors="white" if face == "white" else INK2, edgecolors=INK2, label=lab)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=3)
    style(ax, "Claims the evidence does not support (claim-weighted share, %) - round 5 writers and the final pipelines")
    ax.set_xlim(-1, 50)
    fig.tight_layout()
    fig.savefig(OUT / "grounding.png", bbox_inches="tight")


R6_NAMES = {"baseline": "M2 reader (0.5B, fine-tuned)", "q35_0p8b": "Qwen3.5-0.8B", "q35_2b": "Qwen3.5-2B",
            "q35_4b": "Qwen3.5-4B", "gr42_3b": "Granite-4.2-3B", "lfm3_1p7b": "LFM3-1.7B", "nux2_2b": "NuExtract-2B"}
R6_LABEL_LEFT = {"nux2_2b"}


def fig_round6_readers(stage_b: str = "round_6/stage_b"):
    """Round 6: reading quality against latency on the development rows - each model's best eligible run. Colour is
    the kind of reader (M2 reader, prompted newer model, fine-tuned newer model); every point is labelled."""
    d = RESULTS / stage_b
    if not (d / "reader_decision.csv").exists():
        return
    r = pd.read_csv(d / "reader_decision.csv")
    r = r[~((r["key"] == "q25_0p5b") & (r["condition"] == "srv"))]
    r["kind"] = ["M2 reader" if k == "baseline" else "fine-tuned (LoRA)" if c == "lora" else "prompted (few-shot)"
                 for k, c in zip(r["key"], r["condition"], strict=True)]
    r = (r.sort_values(["eligible", "form_score5"], ascending=False).groupby(["key", "kind"], sort=False).head(1))
    kinds = {"M2 reader": BLUE, "prompted (few-shot)": GRAY, "fine-tuned (LoRA)": ORANGE}
    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=200)
    handles = []
    for kind, col in kinds.items():
        g = r[r["kind"] == kind]
        if g.empty:
            continue
        ax.errorbar(g["latency_p95_s"], g["form_score5"],
                    yerr=[g["form_score5"] - g["form_score5_lo"], g["form_score5_hi"] - g["form_score5"]],
                    fmt="o", ms=7, color=col, ecolor=INK2, elinewidth=1, capsize=2, mec="white", mew=1.5)
        handles.append(Line2D([], [], marker="o", ms=7, color=col, mec="white", mew=1.5, linestyle="none", label=kind))
        for _, x in g.iterrows():
            name = R6_NAMES.get(x["key"], x["key"]) + (" + LoRA" if x["condition"] == "lora" else "")
            left = x["key"] in R6_LABEL_LEFT          # two models sit close together: one label goes to the left
            ax.annotate(f"{name}  {x['form_score5']:.3f}", (x["latency_p95_s"], x["form_score5"]),
                        xytext=(-8 if left else 8, -3), textcoords="offset points", fontsize=8, color=INK,
                        ha="right" if left else "left")
    style(ax, "Reading quality and latency of local readers (498 development rows)",
          "95th-percentile latency per request (s)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_ylabel("form_score5 (mean of five fields)", color=INK2, fontsize=9)
    ax.set_xlim(0, max(1.0, r["latency_p95_s"].max() * 1.45))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.savefig(OUT / "round6_readers.png", bbox_inches="tight")
    plt.close(fig)


def fig_risk_coverage():
    """Selective explanation: unsupported-claim rate of the model's own shown text against the share of explanations
    shown as model text, as the verifier's threshold is swept (results/analysis/risk_coverage.csv). Colour = writer
    (the small pipeline's writer is blue, the large model orange, as elsewhere); markers = the two gates in use."""
    p = RESULTS / "analysis" / "risk_coverage.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    summ = pd.read_csv(RESULTS / "analysis" / "risk_coverage_summary.csv").set_index("system")
    col = {"M_slm_w05_v2": AQUA, "M_slm_w15_v2": BLUE, "L_llm_final": ORANGE}
    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=200)
    for system, g in d.groupby("system", sort=False):
        g = g.dropna(subset=["risk_own_text"]).sort_values("coverage")
        g = g[g["claims"] >= 40]                         # fewer than 40 judged claims: the rate is noise
        ax.plot(g["coverage"] * 100, g["risk_own_text"] * 100, color=col[system], linewidth=2, label=g["writer"].iloc[0])
        r = summ.loc[system]
        for cov, risk, mark, name, off in ((r["coverage_g1"], r["risk_g1"], "o", "rules only", (-150, 9)),
                                           (r["coverage_g2"], r["risk_g2"], "s", "rules + verifier", (10, -14))):
            ax.plot(cov * 100, risk * 100, mark, ms=8, color=col[system], mec="white", mew=2)
            if system == "M_slm_w15_v2":
                ax.annotate(f"{name}: {risk * 100:.1f}% at {cov * 100:.0f}% shown", (cov * 100, risk * 100),
                            xytext=off, textcoords="offset points", fontsize=8, color=INK)
    style(ax, "Unsupported claims in the model's own text vs the share of it shown",
          "Explanations shown as the model's own text (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_ylabel("Unsupported claims in own text (%)", color=INK2, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, None)
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], marker="o", ms=7, color=INK2, mec="white", mew=1.5, linestyle="none"),
                Line2D([], [], marker="s", ms=7, color=INK2, mec="white", mew=1.5, linestyle="none")]
    ax.legend(handles, labels + ["rule checks only (G1)", "rules + NLI verifier (G2)"], frameon=False, fontsize=8,
              loc="center", bbox_to_anchor=(0.62, 0.2), labelcolor=INK)
    fig.savefig(OUT / "risk_coverage.png", bbox_inches="tight")
    plt.close(fig)


INTENT_NAMES = {"price": "Price", "availability": "Availability / other items", "ack": "Acknowledgement, thanks",
                "delivery": "Delivery", "product_info": "Product details", "media": "Photos / videos", "order": "Ordering",
                "other": "Unclear / other", "store_info": "Shop location, visiting", "promotion": "Competition, discount",
                "opener": "Greeting only", "payment": "Payment", "after_sale": "After-sale", "order_details": "Order details",
                "recommendation": "What should I buy for my child?"}


def fig_lamaa_intents():
    """What customers write: share of the labelled real messages by intent (results/lamaa/label_stats.json). One
    series, so one colour; the recommendation bar - the request type this project set out to serve - is highlighted."""
    import json
    p = RESULTS / "lamaa" / "label_stats.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    counts: dict[str, int] = {}
    for part in d.values():
        for k, v in part["intent"].items():
            counts[k] = counts.get(k, 0) + v
    total = sum(counts.values())
    items = sorted(counts.items(), key=lambda kv: -kv[1])
    names = [INTENT_NAMES.get(k, k) for k, _ in items]
    vals = [v / total * 100 for _, v in items]
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=200)
    y = list(range(len(names)))[::-1]
    ax.barh(y, vals, height=0.6, color=[ORANGE if k == "recommendation" else BLUE for k, _ in items], edgecolor="white", linewidth=2)
    for yi, v, (_, n) in zip(y, vals, items, strict=True):
        ax.text(v + 0.3, yi, f"{v:.1f}%  ({n})", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, names)
    style(ax, f"What customers ask on WhatsApp ({total:,} labelled messages, opening ad text excluded)", "Share of messages (%)")
    ax.set_xlim(0, max(vals) * 1.25)
    fig.savefig(OUT / "lamaa_intents.png", bbox_inches="tight")
    plt.close(fig)


def fig_lamaa_models():
    """Intent accuracy on the real test messages, every system scored once (results/lamaa/intent_*.csv). Colour is the
    kind of system: no language model (gray), small local model (blue), cloud model (orange)."""
    files = [RESULTS / "lamaa" / "intent_baselines.csv", RESULTS / "lamaa" / "intent_llms.csv"]
    if not files[0].exists():
        return
    d = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True).sort_values("accuracy")
    d = d[~d["system"].str.contains("with context")]
    kind = ["cloud" if "Claude" in s_ else "none" if any(w in s_ for w in ("Majority", "Keyword", "TF-IDF")) else "local"
            for s_ in d["system"]]
    col = {"none": GRAY, "local": BLUE, "cloud": ORANGE}
    fig, ax = plt.subplots(figsize=(7.4, 0.5 * len(d) + 1.4), dpi=200)
    y = list(range(len(d)))
    ax.barh(y, d["accuracy"] * 100, height=0.55, color=[col[k] for k in kind], edgecolor="white", linewidth=2)
    ax.errorbar(d["accuracy"] * 100, y, xerr=[(d["accuracy"] - d["accuracy_lo"]) * 100, (d["accuracy_hi"] - d["accuracy"]) * 100],
                fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    for yi, (a, hi) in zip(y, zip(d["accuracy"], d["accuracy_hi"], strict=True), strict=True):
        ax.text(hi * 100 + 1.5, yi, f"{a * 100:.1f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [s_.replace(", guidelines prompt", " (prompted)") for s_ in d["system"]])
    style(ax, f"Intent of real customer messages: accuracy on {int(d['n'].iloc[0])} test messages (95% CI)", "Accuracy (%)")
    ax.set_xlim(0, 108)
    handles = [Line2D([], [], marker="s", ms=8, color=c, linestyle="none", label=lab) for lab, c in
               (("no language model", GRAY), ("small local model", BLUE), ("cloud model", ORANGE)) if lab.split()[0] in
               {"no": "none", "small": "local", "cloud": "cloud"} and {"no": "none", "small": "local", "cloud": "cloud"}[lab.split()[0]] in kind]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.savefig(OUT / "lamaa_intent_models.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="round_final")
    ap.add_argument("--expl", default="round_5")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_round6_readers()
    fig_risk_coverage()
    fig_lamaa_intents()
    fig_lamaa_models()
    fig_slm_iterations()
    if (RESULTS / args.final / "summary.csv").exists():
        fig_final(args.final)
        fig_cost(args.final)
    if (RESULTS / args.expl / "explanations_summary.csv").exists():
        fig_grounding(args.expl, args.final)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
