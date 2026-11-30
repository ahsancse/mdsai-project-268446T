#!/usr/bin/env python
"""Step 05 - EDA figures + data card for the processed research dataset.
Reads data/amazon/processed/*.parquet, writes docs/data/figures/*.png and docs/data/data_card.md."""
import json
from pathlib import Path
import duckdb, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PROC, FIG = ROOT / "data/amazon/processed", ROOT / "docs/data/figures"; FIG.mkdir(parents=True, exist_ok=True)
BLUE, INK, INK2, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e6e5e1"   # single sequential hue; text wears ink, not series color
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})

def bar(ax, labels, values, title, xlabel="", horizontal=False, label_top=3):
    idx = range(len(labels))
    if horizontal:
        ax.barh(idx, values, color=BLUE, height=0.6); ax.set_yticks(idx, labels); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        for i in sorted(range(len(values)), key=lambda i: -values[i])[:label_top]:
            ax.text(values[i], i, f" {values[i]:,.0f}", va="center", color=INK2, fontsize=8)
    else:
        ax.bar(idx, values, color=BLUE, width=0.6); ax.set_xticks(idx, labels); ax.grid(axis="x", visible=False)
        for i in sorted(range(len(values)), key=lambda i: -values[i])[:label_top]:
            ax.text(i, values[i], f"{values[i]:,.0f}", ha="center", va="bottom", color=INK2, fontsize=8)
    ax.set_title(title); ax.set_xlabel(xlabel)

def main():
    con = duckdb.connect()
    r = pd.read_parquet(PROC / "reviews.parquet", columns=["user_id", "parent_asin", "rating", "text_chars", "date", "verified_purchase", "helpful_vote", "split"])
    p = pd.read_parquet(PROC / "products.parquet")
    stats = json.load(open(PROC / "stats.json"))
    figs = {}

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5)); axes = axes.ravel()
    rc = r.rating.value_counts().sort_index(); bar(axes[0], [f"{int(k)}★" for k in rc.index], rc.values, "Rating distribution (reviews)")
    rpp = r.groupby("parent_asin").size()
    rc2 = rpp.value_counts().sort_index(); bar(axes[1], rc2.index.astype(str), rc2.values, "Reviews per product (cap 20)", "reviews")
    axes[2].hist(r.text_chars.clip(upper=2000), bins=50, color=BLUE, edgecolor="white", linewidth=0.5); axes[2].set_title("Review length (chars, clipped at 2000)"); axes[2].grid(axis="x", visible=False)
    yc = pd.to_datetime(r.date).dt.year.value_counts().sort_index(); bar(axes[3], yc.index.astype(str), yc.values, "Reviews per year")
    rpu = r.groupby("user_id").size().clip(upper=30)
    axes[4].hist(rpu, bins=range(1, 32), color=BLUE, edgecolor="white", linewidth=0.5); axes[4].set_title("Interactions per user (clipped at 30)"); axes[4].grid(axis="x", visible=False)
    pr = p.price.dropna().clip(upper=150)
    axes[5].hist(pr, bins=50, color=BLUE, edgecolor="white", linewidth=0.5); axes[5].set_title(f"Product price, USD (n={len(pr):,}, clipped 150)"); axes[5].grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "overview.png"); plt.close(fig); figs["overview"] = "Rating, reviews/product, review length, year, interactions/user, price"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sc = p.subcategory.fillna("(none)").value_counts().head(15); bar(axes[0], sc.index, sc.values, "Products by subcategory (top 15)", horizontal=True)
    ages = p.age_min_years.dropna(); ab = pd.cut(ages, [-0.1, 0.99, 2.99, 4.99, 7.99, 11.99, 21], labels=["<1", "1-2", "3-4", "5-7", "8-11", "12+"]).value_counts().sort_index()
    bar(axes[1], ab.index.astype(str), ab.values, f"Products by min. recommended age (n={len(ages):,})", "age band (years)")
    fig.tight_layout(); fig.savefig(FIG / "catalogue.png"); plt.close(fig); figs["catalogue"] = "Subcategory mix and recommended-age bands"

    f = stats["final"]; st = stats["stages"]
    md = ["# Data card - Toys & Games research dataset", "",
          "Source: Amazon Reviews'23 (McAuley Lab), category Toys_and_Games, built from the official **5-core** benchmark subset plus raw product metadata, restricted to children's products (recommended min age <= 12). See `configs/data.yaml` for every threshold and `data/amazon/processed/stats.json` for full numbers.", "",
          "## Final dataset", "", "| Table | Rows | Key columns |", "|---|---|---|",
          f"| `reviews.parquet` | {f['reviews']:,} | review_id, user_id, parent_asin, rating, title, text, timestamp, helpful_vote, verified_purchase, user_n_interactions, in_history_eval, split |",
          f"| `products.parquet` | {f['products']:,} | parent_asin, title, subcategory, brand, price, average_rating, rating_number, age_min/max_years, features_text, description_text, doc_text |",
          f"| `interactions.parquet` | {f['reviews']:,} | user_id, parent_asin, rating, timestamp, split (leave-last-out) |", "",
          f"- Users: **{f['users']:,}**   Products: **{f['products']:,}**   Reviews: **{f['reviews']:,}**", 
          f"- Users with >=3 interactions (leave-last-out evaluation cohort): **{f['users_in_history_eval']:,}** covering {f['reviews_of_history_users']:,} reviews",
          f"- Split: " + ", ".join(f"{k} {v:,}" for k, v in f["split"].items()) + " (test/valid = last / second-last interaction of each eval-cohort user; all other rows train)",
          f"- Date range: {f['date_range'][0][:10]} to {f['date_range'][1][:10]}",
          f"- Verified-purchase rate: {f['verified_purchase_rate']*100:.1f}%",
          f"- Products with price: {f['products_with_price']:,} ({f['products_with_price']/f['products']*100:.0f}%); with recommended age: {f['products_with_age']:,} ({f['products_with_age']/f['products']*100:.0f}%)",
          f"- Reviews per product: median {f['reviews_per_product']['50%']:.0f}, min {f['reviews_per_product']['min']:.0f}, max {f['reviews_per_product']['max']:.0f}",
          f"- Reviews per user: median {f['reviews_per_user']['50%']:.0f}, mean {f['reviews_per_user']['mean']:.1f}, max {f['reviews_per_user']['max']:.0f}",
          f"- Review length (chars): median {f['text_chars']['50%']:.0f}, mean {f['text_chars']['mean']:.0f}", "",
          "## Rating distribution", "", "| Rating | Reviews | Share |", "|---|---|---|"]
    tot = sum(f["rating_distribution"].values())
    md += [f"| {k} | {v:,} | {v/tot*100:.1f}% |" for k, v in f["rating_distribution"].items()]
    md += ["", "## Filtering funnel", "", "| Stage | Rows | Notes |", "|---|---|---|"]
    md += [f"| {s['stage']} | {s['rows']:,} | " + ", ".join(f"{k}={v:,}" if isinstance(v, int) else f"{k}={v}" for k, v in s.items() if k not in ("stage", "rows")) + " |" for s in st]
    md += ["", "## Figures", ""] + [f"### {k}\n\n{v}\n\n![{k}](figures/{k}.png)\n" for k, v in figs.items()]
    md += ["## Known limitations", "",
           "- Ratings are heavily skewed to 5 stars (as in the source data); negative evidence is scarcer.",
           "- `price` is missing for a share of products; treat price filters as soft constraints.",
           "- `age_min_years` is parsed from free-text manufacturer fields; values above 21 years were discarded as data-entry errors.",
           "- Scope is children's products: manufacturer recommended minimum age must be known and <= 12 years, so adult/teen games, collectibles and products without an age label are excluded.",
           "- Reviews per product are capped (most helpful, then most recent), so the interaction matrix under-represents blockbuster products' true volume.",
           "- Most users have few interactions in the subset; only the >=3-interaction cohort supports leave-last-out evaluation.",
           "- Reviews are English-dominant but not language-filtered.", ""]
    (ROOT / "docs/data/data_card.md").write_text("\n".join(md)); print("\n".join(md[:25])); print(f"\nwrote docs/data/data_card.md and {len(figs)} figures")

if __name__ == "__main__":
    main()
