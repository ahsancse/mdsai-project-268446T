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


R6_NAMES = {"baseline": "0.5B reader (fine-tuned)", "q35_0p8b": "Qwen3.5-0.8B", "q35_2b": "Qwen3.5-2B",
            "q35_4b": "Qwen3.5-4B", "gr42_3b": "Granite-4.2-3B", "lfm3_1p7b": "LFM3-1.7B", "nux2_2b": "NuExtract-2B"}
R6_LABEL_LEFT = {"nux2_2b"}


def fig_round6_readers(stage_b: str = "round_6/stage_b"):
    """Round 6: reading quality against latency on the development rows - each model's best eligible run. Colour is
    the kind of reader (first fine-tuned reader, prompted newer model, fine-tuned newer model); every point is labelled."""
    d = RESULTS / stage_b
    if not (d / "reader_decision.csv").exists():
        return
    r = pd.read_csv(d / "reader_decision.csv")
    r = r[~((r["key"] == "q25_0p5b") & (r["condition"] == "srv"))]
    r["kind"] = ["first fine-tuned reader" if k == "baseline" else "fine-tuned (LoRA)" if c == "lora" else "prompted (few-shot)"
                 for k, c in zip(r["key"], r["condition"], strict=True)]
    r = (r.sort_values(["eligible", "form_score5"], ascending=False).groupby(["key", "kind"], sort=False).head(1))
    kinds = {"first fine-tuned reader": BLUE, "prompted (few-shot)": GRAY, "fine-tuned (LoRA)": ORANGE}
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
    style(ax, "Reading quality and latency of candidate readers (498 validation rows)",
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

NAVY = "#1f3a5f"
SETS = (("Development requests (90)", "round_6/stage_c"), ("Held-out test requests (120)", "round_test/final"),
        ("Local-context requests (90)", "round_local/final"))
SET_SYSTEMS = {"B0_bm25": ("Keyword baseline", GRAY), "M_rules_final": ("Rules + template", AQUA),
               "M_slm_final": ("Small-model pipeline (0.5B reader)", BLUE),
               "M6_r": ("Small-model pipeline (4B reader)", NAVY), "L_llm_final": ("Large-model reference", ORANGE)}


def fig_three_sets():
    """Milestone 2 headline: NDCG@10 (95% CI) of the baseline, the improved systems and the large-model reference on
    the three request sets. One panel per set; each system keeps its colour in every panel."""
    have = [(t, r) for t, r in SETS if (RESULTS / r / "summary.csv").exists()]
    if not have:
        return
    fig, axes = plt.subplots(1, len(have), figsize=(4.6 * len(have), 3.3), dpi=200)
    for i, (ax, (title, rnd)) in enumerate(zip(axes, have, strict=True)):
        s = pd.read_csv(RESULTS / rnd / "summary.csv").set_index("system")
        order = [k for k in SET_SYSTEMS if k in s.index]
        hbar(ax, [SET_SYSTEMS[k][0] for k in order], [s.loc[k, "ndcg@10"] for k in order],
             [s.loc[k, "ndcg@10_lo"] for k in order], [s.loc[k, "ndcg@10_hi"] for k in order],
             colors=[SET_SYSTEMS[k][1] for k in order])
        ax.set_xlim(0, 1.05)
        if i:
            ax.set_yticks([])
        style(ax, title, "NDCG@10 (95% CI)")
    fig.tight_layout()
    fig.savefig(OUT / "three_sets_ndcg.png", bbox_inches="tight")
    plt.close(fig)


def fig_local_languages(rnd: str = "round_local/final"):
    """Local-context requests: reading score (form_score5) by request language, one panel per language."""
    path = RESULTS / rnd / "per_query.csv"
    if not path.exists():
        return
    pq = pd.read_csv(path)
    systems = {"M_rules_final": ("Rule reader", AQUA), "M_slm_final": ("Small reader, English training", BLUE),
               "M_slm_si_final": ("Small reader, + Sinhala / Singlish rows", NAVY),
               "M6_r": ("4B reader, fine-tuned (selected)", "#6b4fbb"),
               "M6_q35_4b_fs_json_ret": ("4B reader, prompted", GRAY), "L_llm_final": ("Large-model reader", ORANGE)}
    langs = (("english", "English"), ("singlish", "Singlish"), ("sinhala", "Sinhala script"))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7), dpi=200)
    for i, (ax, (key, title)) in enumerate(zip(axes, langs, strict=True)):
        g = pq[pq["difficulty"] == key].groupby("system")["form_score5"].mean()
        order = [k for k in systems if k in g.index]
        hbar(ax, [systems[k][0] for k in order], [g[k] for k in order], colors=[systems[k][1] for k in order])
        ax.set_xlim(0, 1.12)
        if i:
            ax.set_yticks([])
        style(ax, f"{title} ({int((pq[pq.system == order[0]]['difficulty'] == key).sum())} requests)",
              "Reading score (mean of five form fields)")
    fig.tight_layout()
    fig.savefig(OUT / "local_reading_by_language.png", bbox_inches="tight")
    plt.close(fig)


def fig_cost_sets(rnd: str = "round_test/final"):
    """Held-out requests: cloud fee per 1,000 requests and median latency of the five systems."""
    if not (RESULTS / rnd / "summary.csv").exists():
        return
    s = pd.read_csv(RESULTS / rnd / "summary.csv").set_index("system")
    pq = pd.read_csv(RESULTS / rnd / "per_query.csv")
    order = [k for k in SET_SYSTEMS if k in s.index]
    names, cols = [SET_SYSTEMS[k][0] for k in order], [SET_SYSTEMS[k][1] for k in order]
    usd = [pq[pq.system == k][["llm_usd", "expl_usd"]].fillna(0).sum(axis=1).mean() * 1000 for k in order]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.3), dpi=200)
    hbar(axes[0], names, usd, fmt="${:.2f}", colors=cols)
    style(axes[0], "Cloud API fee per 1,000 requests (USD)")
    hbar(axes[1], names, [s.loc[k, "latency_p50_s"] for k in order], fmt="{:.2f} s", colors=cols)
    axes[1].set_yticks([])
    style(axes[1], "Median time per request, incl. 3 explanations (s)")
    fig.tight_layout()
    fig.savefig(OUT / "cost_latency_heldout.png", bbox_inches="tight")
    plt.close(fig)


def fig_writer_rounds():
    """Rounds 8-9, held-out requests: what the parent is shown under each writer configuration (rule checks as the gate).
    Left: unsupported claims among all claims shown; right: share of the model's own answers with an unsupported claim.
    The dashed lines are the limits fixed in advance."""
    import json
    path = RESULTS / "round_8" / "test" / "summary.json"
    if not path.exists():
        return
    r = json.loads(path.read_text())["results"]
    lim = json.loads((RESULTS / "round_8" / "decision.json").read_text())["rule"]
    rows = [("Base writer", r["base"]["rules"], GRAY), ("Fine-tuned writer (round 8)", r["finetuned"]["rules"], BLUE),
            ("Fine-tuned writer + quote repair (round 9)", r["finetuned"]["rules_repair"], NAVY)]
    names, cols = [n for n, _, _ in rows], [c for _, _, c in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 2.9), dpi=200)
    hbar(axes[0], names, [x["shown_unsupported"] * 100 for _, x, _ in rows], fmt="{:.1f}%", colors=cols)
    axes[0].axvline(lim["shown_unsupported_max"] * 100, color=ORANGE, linestyle="--", linewidth=1.2)
    style(axes[0], f"Claims shown without support (limit {lim['shown_unsupported_max'] * 100:.0f}%)")
    hbar(axes[1], names, [100 * x["own_texts_with_unsupported"] / x["own_texts"] for _, x, _ in rows], fmt="{:.1f}%", colors=cols)
    axes[1].axvline(lim["own_text_any_unsupported_max"] * 100, color=ORANGE, linestyle="--", linewidth=1.2)
    axes[1].set_yticks([])
    style(axes[1], f"Own answers with an unsupported claim (limit {lim['own_text_any_unsupported_max'] * 100:.0f}%)")
    fig.tight_layout()
    fig.savefig(OUT / "writer_rounds.png", bbox_inches="tight")
    plt.close(fig)


def fig_scorecard(rnd: str = "round_test/final"):
    """Held-out requests: the approaches side by side on ranking, reading, constraint violations, cloud fee, time and,
    for the three writers, the claims shown without support (base and adopted writer from round 8/9, same rule checks)."""
    import json
    if not (RESULTS / rnd / "summary.csv").exists():
        return
    s = pd.read_csv(RESULTS / rnd / "summary.csv").set_index("system")
    pq = pd.read_csv(RESULTS / rnd / "per_query.csv")
    order = [k for k in SET_SYSTEMS if k in s.index]
    names, cols = [SET_SYSTEMS[k][0] for k in order], [SET_SYSTEMS[k][1] for k in order]
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 6.2), dpi=200)
    hbar(axes[0, 0], names, [s.loc[k, "ndcg@10"] for k in order], [s.loc[k, "ndcg@10_lo"] for k in order],
         [s.loc[k, "ndcg@10_hi"] for k in order], colors=cols)
    style(axes[0, 0], "Ranking quality, NDCG@10 (higher is better)")
    hbar(axes[0, 1], names, [s.loc[k, "form_score5"] for k in order], colors=cols)
    style(axes[0, 1], "Reading score of the request (higher is better)")
    hbar(axes[0, 2], names, [s.loc[k, "violation@10"] * 100 for k in order], fmt="{:.1f}%", colors=cols)
    style(axes[0, 2], "Top-10 toys that break a constraint (lower is better)")
    usd = [pq[pq.system == k][["llm_usd", "expl_usd"]].fillna(0).sum(axis=1).mean() * 1000 for k in order]
    hbar(axes[1, 0], names, usd, fmt="${:.2f}", colors=cols)
    style(axes[1, 0], "Cloud fee per 1,000 requests (lower is better)")
    secs = {k: s.loc[k, "latency_p50_s"] for k in order}
    served = RESULTS / "system_v2" / "M6_r_amazon_ftwriter" / "summary.json"
    if "M6_r" in secs and served.exists():        # the selected system as served with the adopted writer (system test)
        d = json.loads(served.read_text())
        secs["M6_r"] = d[next(k for k in d if k.startswith("requests_"))]["latency_s"]["total_s"]["p50"]
    hbar(axes[1, 1], names, [secs[k] for k in order], fmt="{:.2f} s", colors=cols)
    style(axes[1, 1], "Median time per request (lower is better)")
    for ax in (axes[0, 1], axes[0, 2], axes[1, 1]):
        ax.set_yticks([])
    r8 = RESULTS / "round_8" / "test" / "summary.json"
    ex = RESULTS / rnd / "explanations_summary.csv"
    if r8.exists() and ex.exists():
        r = json.loads(r8.read_text())["results"]
        e = pd.read_csv(ex)
        ref = e[(e.system == "L_llm_final") & (e.variant == "shown")].claim_weighted_unsupported.iloc[0]
        hbar(axes[1, 2], ["Base small writer", "Fine-tuned writer + quote repair", "Large-model writer"],
             [r["base"]["rules"]["shown_unsupported"] * 100, r["finetuned"]["rules_repair"]["shown_unsupported"] * 100, ref * 100],
             fmt="{:.1f}%", colors=[GRAY, NAVY, ORANGE])
        style(axes[1, 2], "Claims shown without support (lower is better)")
    else:
        axes[1, 2].axis("off")
    fig.tight_layout(w_pad=2.5, h_pad=2.0)
    fig.savefig(OUT / "approach_scorecard.png", bbox_inches="tight")
    plt.close(fig)


def fig_data_funnel():
    """Engineering funnel of the Amazon research dataset (data/amazon/processed/stats.json): reviews and products."""
    import json

    from toyrec.config import ROOT
    path = ROOT / "data" / "amazon" / "processed" / "stats.json"
    if not path.exists():
        return
    st = json.loads(path.read_text())["stages"]

    def get(prefix, key="rows"):
        return next(x[key] for x in st if x["stage"].startswith(prefix))
    rev = [("Streamed 5-core reviews", get("streamed reviews")), ("De-duplicated", get("exact 5-core")),
           ("Clean text, 2015 or later", get("review text")), ("On quality products", get("reviews on quality")),
           ("Evidence depth: 15 to 20 per product", get("products with >=15", "capped_reviews")),
           ("Final sample", get("stratified product sample", "reviews"))]
    prod = [("Products in the 5-core set", get("exact 5-core", "items")), ("Title, text, 10 or more ratings", get("products: title")),
            ("Children's scope, age known", get("products: children")), ("15 or more reviews", get("products with >=15")),
            ("Final sample", get("stratified product sample"))]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 3.4), dpi=200)
    for ax, rows, title, col in ((axes[0], rev, "Reviews kept at each step", BLUE), (axes[1], prod, "Products kept at each step", NAVY)):
        hbar(ax, [n for n, _ in rows], [v for _, v in rows], fmt="{:,.0f}", colors=[col] * (len(rows) - 1) + [AQUA])
        style(ax, title)
        ax.set_xticks([])
        ax.grid(False)
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "data_funnel.png", bbox_inches="tight")
    plt.close(fig)


def fig_cost_volume():
    """Monthly cloud fee against request volume: the large-model reference at its measured fee per request on the
    held-out and local-context sets, and the small-model pipeline (no cloud fee)."""
    fees = {}
    for label, rnd in (("held-out requests", "round_test/final"), ("local-language requests", "round_local/final")):
        f = RESULTS / rnd / "per_query.csv"
        if f.exists():
            pq = pd.read_csv(f)
            fees[label] = pq[pq.system == "L_llm_final"][["llm_usd", "expl_usd"]].fillna(0).sum(axis=1).mean()
    if not fees:
        return
    vols = [0, 3000, 10000, 25000, 50000]
    fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=200)
    top = max(fees.values())
    for (label, fee), ls in zip(fees.items(), ("-", "--"), strict=False):
        ax.plot(vols, [fee * v for v in vols], color=ORANGE, linewidth=2, linestyle=ls, marker="o", markersize=5)
        ax.text(vols[-1] * 1.02, fee * vols[-1], f"Large-model service\n({label}): ${fee * vols[-1]:,.0f}", fontsize=8.5,
                color=INK, va="bottom" if fee == top else "top")
    ax.plot(vols, [0] * len(vols), color=NAVY, linewidth=2, marker="o", markersize=5)
    ax.text(vols[-1] * 1.01, 0, "Small-model pipeline: $0", fontsize=8.5, color=INK, va="center")
    style(ax, "Cloud fees per month against the number of requests (USD, list prices)", "Requests per month")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_xticks(vols[1:], [f"{v:,}" for v in vols[1:]])
    ax.set_xlim(0, vols[-1] * 1.42)
    ax.set_ylim(-20, None)
    fig.tight_layout()
    fig.savefig(OUT / "cost_volume.png", bbox_inches="tight")
    plt.close(fig)


def fig_reading_fields(rnd: str = "round_test/final"):
    """Held-out requests: accuracy per form field for the four readers (dot plot, one row per field)."""
    if not (RESULTS / rnd / "summary.csv").exists():
        return
    s = pd.read_csv(RESULTS / rnd / "summary.csv").set_index("system")
    readers = [("M_rules_final", "Rule reader", GRAY, "s"), ("M_slm_final", "Fine-tuned 0.5B reader", BLUE, "o"),
               ("M6_r", "Fine-tuned 4B reader", NAVY, "D"), ("L_llm_final", "Large model", ORANGE, "^")]
    fields = [("form_age", "Child's age"), ("form_budget", "Budget"), ("form_product_type", "Kind of toy"),
              ("form_avoid", "Things to avoid"), ("form_interests_f1", "Interests (F1)")]
    fig, ax = plt.subplots(figsize=(9.6, 3.5), dpi=200)
    for i, (col, _) in enumerate(fields[::-1]):
        vals = [s.loc[k, col] for k, *_ in readers if k in s.index]
        ax.plot([min(vals), max(vals)], [i, i], color=GRID, linewidth=3, zorder=1)
        for k, _, c, m in readers:
            if k in s.index:
                ax.scatter(s.loc[k, col], i, s=70, color=c, marker=m, zorder=3, edgecolor="white", linewidth=1.2)
        ax.text(max(vals) + 0.025, i, f"{min(vals):.2f} to {max(vals):.2f}", fontsize=8.5, color=INK2, va="center")
    ax.set_yticks(range(len(fields)), [n for _, n in fields[::-1]])
    ax.set_xlim(0.2, 1.12)
    style(ax, "Reading accuracy by field on the held-out requests", "Accuracy (interests: F1)")
    ax.legend(handles=[Line2D([], [], marker=m, color="none", markerfacecolor=c, markeredgecolor="white", markersize=9, label=n)
                       for _, n, c, m in readers], frameon=False, fontsize=8.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.24), ncol=4)
    fig.tight_layout()
    fig.savefig(OUT / "reading_fields_heldout.png", bbox_inches="tight")
    plt.close(fig)


def fig_latency_breakdown():
    """System test of the chat (results/system_v2): median seconds per stage of one answer, served through the API."""
    import json
    rows = []
    for key, name in (("M6_r_ftwriter", "Local-language requests"), ("M6_r_amazon_ftwriter", "Held-out requests")):
        f = RESULTS / "system_v2" / key / "summary.json"
        if f.exists():
            d = json.loads(f.read_text())
            lat = d[next(k for k in d if k.startswith("requests_"))]["latency_s"]
            rows.append((name, lat["extract_s"]["p50"], lat["retrieve_s"]["p50"], lat["explain_s"]["p50"], lat["total_s"]["p95"],
                         lat["total_s"]["p50"]))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9.6, 2.3), dpi=200)
    parts = (("Read the request", BLUE, 1), ("Search and filter", AQUA, 2), ("Write, repair and check three reasons", NAVY, 3))
    for i, r in enumerate(rows[::-1]):
        left = 0.0
        for _, col, j in parts:
            ax.barh(i, r[j], left=left, height=0.46, color=col, edgecolor="white", linewidth=2)
            if r[j] > 0.2:
                ax.text(left + r[j] / 2, i, f"{r[j]:.2f} s", ha="center", va="center", fontsize=8.5, color="white")
            left += r[j]
        ax.text(left + 0.05, i, f"median {r[5]:.2f} s; 95th percentile {r[4]:.2f} s", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xlim(0, 4.6)
    style(ax, "Where the time of one answer goes (median seconds per stage, served system)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n) for n, c, _ in parts], frameon=False, fontsize=8.5,
              loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "latency_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def fig_round10(rnd: str = "round_10/confirm"):
    """Round 10, fresh local test set: NDCG@10 by request language for the previous local reader, the reader trained
    for the local context, the 4B reader and the large cloud model."""
    path = RESULTS / rnd / "per_query.csv"
    if not path.exists():
        return
    pq = pd.read_csv(path)
    systems = {"M_slm_si_final": ("0.5B reader, translated rows", AQUA), "M6_r": ("4B reader", GRAY),
               "M10_v5b": ("0.5B reader trained for the local context", NAVY), "L_llm_final": ("Large cloud model", ORANGE)}
    groups = (("all", "All requests"), ("singlish", "Singlish"), ("mixed", "Mixed script"), ("sinhala", "Sinhala script"), ("english", "English"))
    fig, axes = plt.subplots(1, len(groups), figsize=(14.6, 3.0), dpi=200)
    for i, (ax, (key, title)) in enumerate(zip(axes, groups, strict=True)):
        d = pq if key == "all" else pq[pq["difficulty"] == key]
        g = d.groupby("system")["ndcg@10"].mean()
        order = [k for k in systems if k in g.index]
        hbar(ax, [systems[k][0] for k in order], [g[k] for k in order], colors=[systems[k][1] for k in order])
        ax.set_xlim(0, 1.18)
        if i:
            ax.set_yticks([])
        style(ax, f"{title} ({d['qid'].nunique()})")
    fig.suptitle("Ranking quality (NDCG@10) on the fresh local test set, by language of the request", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "round10_local_confirmation.png", bbox_inches="tight")
    plt.close(fig)


def fig_whatsapp_corpus():
    """The WhatsApp chat exports after parsing and cleaning (data/local/corpus_stats.json: counts only, no text):
    messages kept at each step, and the script of the customer messages with content."""
    import json

    from toyrec.config import ROOT
    path = ROOT / "data" / "local" / "corpus_stats.json"
    if not path.exists():
        return
    c = json.loads(path.read_text())
    steps = [("All messages in the exports", c["messages"]), ("Written by customers", c["customer_messages"]),
             ("Customer text messages", c["customer_text_messages"]), ("With content (no ad opener, no media)", c["content_messages"]),
             ("Distinct messages", c["distinct_content_messages"])]
    sc = c["script_of_content_messages"]
    total = sum(sc.values())
    scripts = [("Latin letters (Singlish or English)", sc["latin"]), ("Sinhala script", sc["sinhala"]), ("Mixed scripts", sc["mixed"]),
               ("No letters (numbers, symbols)", sc["none"]), ("Tamil script", sc["tamil"])]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 3.0), dpi=200)
    hbar(axes[0], [n for n, _ in steps], [v for _, v in steps], fmt="{:,.0f}", colors=[BLUE] * (len(steps) - 1) + [AQUA])
    style(axes[0], f"WhatsApp exports: {c['conversations']} conversations, {c['first_day']} to {c['last_day']}")
    hbar(axes[1], [n for n, _ in scripts], [100 * v / total for _, v in scripts], fmt="{:.1f}%", colors=[NAVY] * len(scripts))
    style(axes[1], f"Script of the {total:,} customer messages with content")
    for ax in axes:
        ax.set_xticks([])
        ax.grid(False)
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "whatsapp_corpus.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="round_final")
    ap.add_argument("--expl", default="round_5")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_round6_readers()
    fig_risk_coverage()
    fig_slm_iterations()
    fig_three_sets()
    fig_writer_rounds()
    fig_local_languages()
    fig_cost_sets()
    fig_scorecard()
    fig_data_funnel()
    fig_cost_volume()
    fig_reading_fields()
    fig_latency_breakdown()
    fig_round10()
    fig_whatsapp_corpus()
    if (RESULTS / args.final / "summary.csv").exists():
        fig_final(args.final)
        fig_cost(args.final)
    if (RESULTS / args.expl / "explanations_summary.csv").exists():
        fig_grounding(args.expl, args.final)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
