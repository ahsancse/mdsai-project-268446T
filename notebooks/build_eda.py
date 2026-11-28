#!/usr/bin/env python
"""Builds notebooks/01_eda.ipynb (exploratory data analysis of the Toys & Games research subset).

Usage (from the repo root):
    .venv/bin/python notebooks/build_eda.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

The interpretive markdown quotes numbers from the processed data as of 2026-11-28
(after the age-range parsing fix). If the data is rebuilt, re-check those numbers.
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE / "01_eda.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ---------------------------------------------------------------- intro / setup
md(r"""
# 01 - Exploratory data analysis: Toys & Games research subset

**Project:** evidence-grounded toy recommendations for parents, with Lamaa World (a Sri Lankan kids' toy store,
https://lamaaworld.lk) as the business context.
**Data:** Amazon Reviews'23 (McAuley Lab), Toys_and_Games, reduced to a children's research subset by
`scripts/data/01-06` (see `data/README.md` and `docs/data/data_card.md`).

This notebook looks at what the recommender will actually work with: which products are in the catalogue,
how good the age and price fields are, what the reviews look like as evidence, and how much of the catalogue
overlaps with what Lamaa World sells. It ends with concrete implications for the recommender design.

Notes:
- Prices are shown in Sri Lankan rupees at a fixed **1 USD = 300 LKR** (Amazon list prices, not Lamaa World prices).
- The age-range parser was fixed on 2026-11-28 (`"4 - 8 years"` used to become min 8, no max). Section 2.2
  checks the fix on the processed data.
- Key figures are also written to `docs/data/figures/eda_*.png`.
""")

code(r"""
import json
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA = ROOT / "data" / "processed"
FIG_DIR = ROOT / "docs" / "data" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

USD_TO_LKR = 300
COLOR = "#257de0"        # one colour for every single-series chart
MUTED = "#9c9c9c"        # secondary / "other" bars

plt.rcParams.update({
    "figure.figsize": (9, 4.5),
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})
pd.set_option("display.width", 140)
pd.set_option("display.max_colwidth", 60)


def save(fig, name):
    # Save a figure as docs/data/figures/eda_<name>.png
    path = FIG_DIR / f"eda_{name}.png"
    fig.savefig(path)
    return path.relative_to(ROOT)


def thousands(ax, axis="x"):
    fmt = mticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)
""")

code(r"""
PRODUCT_COLS = ["parent_asin", "title", "subcategory", "leaf_category", "brand", "price",
                "average_rating", "rating_number", "age_recommendation_raw", "age_min_years",
                "age_max_years", "batteries_required", "doc_chars", "n_reviews_subset"]
REVIEW_COLS = ["parent_asin", "user_id", "rating", "text_chars", "date",
               "helpful_vote", "verified_purchase", "split"]   # no review text: keeps memory and runtime low

products = pd.read_parquet(DATA / "products.parquet", columns=PRODUCT_COLS)
reviews = pd.read_parquet(DATA / "reviews.parquet", columns=REVIEW_COLS)
stats = json.loads((DATA / "stats.json").read_text())
lamaa = pd.read_csv(DATA / "products_lamaa_map.csv", usecols=["parent_asin", "lamaa_category"])

print(f"products: {len(products):,} rows x {products.shape[1]} cols")
print(f"reviews:  {len(reviews):,} rows x {reviews.shape[1]} cols")
print(f"users:    {reviews.user_id.nunique():,}")
products.sample(3, random_state=SEED)[["title", "subcategory", "price", "age_recommendation_raw", "average_rating"]]
""")

# ---------------------------------------------------------------- 1. funnel
md(r"""
## 1. Data funnel

`stats.json` records every filtering stage. Stages count different things (reviews, products, users), so the
funnel is split into a review funnel and a product funnel rather than mixed on one axis.
""")

code(r"""
def unit_of(stage):
    if stage.startswith("products"):
        return "products"
    if stage.startswith("users"):
        return "users"
    return "reviews"

funnel = pd.DataFrame(stats["stages"])
funnel.insert(1, "unit", funnel["stage"].map(unit_of))
funnel.loc[funnel["stage"].str.startswith("stratified"), "unit"] = "products"
funnel["rows"] = funnel["rows"].astype(int)
funnel[["stage", "unit", "rows"]].style.format({"rows": "{:,}"}).hide(axis="index")
""")

code(r"""
s = {x["stage"]: x for x in stats["stages"]}
review_funnel = pd.Series({
    "Streamed (user & item in 5-core)": s["streamed reviews (user & item in 5-core)"]["rows"],
    "Exact 5-core pairs, deduped": s["exact 5-core pairs, deduped"]["rows"],
    "Text 30-5000 chars, year >= 2015": s["review text 30-5000 chars & year>=2015"]["rows"],
    "On quality children's products": s["reviews on quality products"]["rows"],
    "Capped at 20 per product (>= 15)": s["products with >=15 reviews (cap 20)"]["capped_reviews"],
    "Final subset": s["reviews after product selection + cap"]["rows"],
})

fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(review_funnel.index[::-1], review_funnel.values[::-1], color=COLOR, height=0.6)
for y, v in enumerate(review_funnel.values[::-1]):
    ax.text(v, y, f" {v:,}", va="center", fontsize=9)
ax.set_title("Review funnel: 3.9M 5-core reviews -> 649K in the research subset")
ax.set_xlabel("Reviews")
ax.set_xlim(0, review_funnel.max() * 1.2)
thousands(ax)
ax.grid(axis="y", visible=False)
save(fig, "funnel_reviews")
plt.show()
""")

code(r"""
product_funnel = pd.Series({
    "5-core items": s["exact 5-core pairs, deduped"]["items"],
    "Title + text, Toys & Games, >= 10 ratings": s["products: title+text, Toys & Games, rating_number>=10"]["rows"],
    "Children's scope (min age <= 12y)": s["products: children's scope (min age known & <= 12y)"]["rows"],
    ">= 15 qualifying reviews": s["products with >=15 reviews (cap 20)"]["rows"],
    "Final (sampled to 650K-review budget)": s["stratified product sample to budget 650,000"]["rows"],
})

fig, ax = plt.subplots(figsize=(9, 3.6))
ax.barh(product_funnel.index[::-1], product_funnel.values[::-1], color=COLOR, height=0.6)
for y, v in enumerate(product_funnel.values[::-1]):
    ax.text(v, y, f" {v:,}", va="center", fontsize=9)
ax.set_title("Product funnel: 162K 5-core items -> 34K children's products")
ax.set_xlabel("Products")
ax.set_xlim(0, product_funnel.max() * 1.2)
thousands(ax)
ax.grid(axis="y", visible=False)
save(fig, "funnel_products")
plt.show()
""")

md(r"""
**Reading the funnel.**
- Of 3,906,002 streamed 5-core reviews, 648,752 (16.6%) end up in the subset. The biggest single cut is the
  product side: only 34,621 of the 101,685 children's products have at least 15 qualifying reviews.
- The children's-scope rule (manufacturer minimum age known and <= 12 years) removes 32,227 products
  (133,912 -> 101,685), i.e. adult/teen games, collectibles and unlabeled items.
- The final stratified sample keeps 98.3% of eligible products (33,952 of 34,621), so the catalogue is
  essentially the full qualifying children's catalogue, not a random slice.
- 74,127 users have >= 3 interactions; they form the leave-last-out evaluation cohort.
""")

# ---------------------------------------------------------------- 2. products
md(r"""
## 2. Products

### 2.1 Subcategory distribution
`subcategory` is the second level of Amazon's category path (the first level is always "Toys & Games").
""")

code(r"""
sub_counts = products["subcategory"].value_counts()
top20 = sub_counts.head(20)
print(f"{sub_counts.size} subcategories; top 20 cover {top20.sum() / len(products):.1%} of products")

fig, ax = plt.subplots(figsize=(9, 6.5))
ax.barh(top20.index[::-1], top20.values[::-1], color=COLOR, height=0.65)
for y, v in enumerate(top20.values[::-1]):
    ax.text(v, y, f" {v:,} ({v / len(products):.1%})", va="center", fontsize=8.5)
ax.set_title("Top 20 subcategories by number of products")
ax.set_xlabel("Products")
ax.set_xlim(0, top20.max() * 1.25)
thousands(ax)
ax.grid(axis="y", visible=False)
save(fig, "subcategories_top20")
plt.show()
""")

md(r"""
**Preschool dominates.** 11,574 products (34.1%) are Preschool, three times the next subcategory
(Toy Figures & Playsets, 3,360 / 9.9%). The top three (Preschool, Toy Figures & Playsets, Games & Accessories)
hold 51.7% of the catalogue, and there is a long tail: 47 subcategories in total, with STEM Toys (498) and
Kids' Electronics (360) small. A recommender that ranks purely by text similarity or popularity will tend to
surface Preschool items unless the query clearly points elsewhere.
""")

md(r"""
### 2.2 Recommended age

First, a check of the 2026-11-28 parsing fix: ranges written with the unit only after the second number
(`"4 - 8 years"`) must parse to min 4 / max 8, not min 8 / no max. We test the parser itself
(`parse_age` in `scripts/data/02_build_products.py`) and the stored values in `products.parquet`.
""")

code(r"""
spec = importlib.util.spec_from_file_location("build_products", ROOT / "scripts/data/02_build_products.py")
build_products = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_products)

examples = ["4 - 8 years", "8 - 14 years", "36 months - 12 years", "8 years and up", "18 months - 3 years"]
print("parse_age on examples:")
for raw in examples:
    print(f"  {raw!r:26} -> {build_products.parse_age(raw)}")
assert build_products.parse_age("4 - 8 years") == (4.0, 8.0)

# Stored data: every product whose raw label is a bare "<a> - <b> years" range
pattern = r"^\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*years?\s*$"
bare = products["age_recommendation_raw"].str.extract(pattern).astype(float)
mask = bare.notna().all(axis=1)
lo, hi = bare.loc[mask].min(axis=1), bare.loc[mask].max(axis=1)   # reversed labels ("8 - 4 years") are swapped by design
ok = (products.loc[mask, "age_min_years"] == lo) & (products.loc[mask, "age_max_years"] == hi)
reversed_ = (bare.loc[mask, 0] > bare.loc[mask, 1]).sum()
print(f"\nProducts with a bare 'a - b years' label: {mask.sum():,} ({reversed_} written in reverse order, e.g. '8 - 4 years')")
print(f"Stored as min = smaller bound, max = larger bound: {ok.mean():.1%}")
assert ok.all()
products.loc[products["age_recommendation_raw"] == "4 - 8 years",
             ["age_recommendation_raw", "age_min_years", "age_max_years"]].value_counts().to_frame("products")
""")

md(r"""
The fix holds: `"4 - 8 years"` parses to (4.0, 8.0) in the parser and all 321 stored products with that label
have min 4 / max 8. All 5,882 products with a bare `"a - b years"` label are stored with the smaller bound as
the minimum and the larger as the maximum (44 labels are written in reverse, e.g. `"8 - 4 years"`, and are
swapped by the parser).
""")

code(r"""
age_min = products["age_min_years"]
bins = np.arange(0, 13.5, 0.5)
fig, ax = plt.subplots()
ax.hist(age_min, bins=bins, color=COLOR, edgecolor="white", linewidth=1)
ax.set_title("Manufacturer minimum recommended age")
ax.set_xlabel("Minimum age (years; months converted to years, 0.5-year bins)")
ax.set_ylabel("Products")
ax.set_xticks(range(0, 13))
thousands(ax, "y")
save(fig, "age_min")
plt.show()

print(f"min age = 3 years: {(age_min == 3).mean():.1%}   min age < 3: {(age_min < 3).mean():.1%}   "
      f"min age >= 8: {(age_min >= 8).mean():.1%}   median: {age_min.median():.0f}")
""")

code(r"""
no_max = products["age_max_years"].isna()
width = (products["age_max_years"] - products["age_min_years"]).dropna()
print(f"No maximum age ('X and up' labels): {no_max.sum():,} products ({no_max.mean():.1%})")
print(f"Range width where a max exists (n={len(width):,}): median {width.median():.0f} y, "
      f"IQR {width.quantile(.25):.0f}-{width.quantile(.75):.0f} y, max {width.max():.0f} y")

fig, ax = plt.subplots()
ax.hist(width, bins=np.arange(-0.5, 21.5, 1), color=COLOR, edgecolor="white", linewidth=1)
ax.set_title(f"Age range width (max - min), {len(width):,} products with a maximum age")
ax.set_xlabel("Range width (years)")
ax.set_ylabel("Products")
ax.set_xticks(range(0, 21, 2))
thousands(ax, "y")
save(fig, "age_range_width")
plt.show()
""")

md(r"""
**Age data.** Every product has a minimum age (required by construction), but it is concentrated: 39.7% of
products (13,487) say exactly 3 years, which is largely the "3 years and up" / "36 months - ..." safety label
rather than a real developmental target. 18.7% are under 3 (baby/toddler), and the median is 3 years.
Half the catalogue (17,290 products, 50.9%) has **no maximum age** ("X years and up"). Where a maximum exists,
ranges are wide: median 5 years, interquartile range 3-8 years, up to 20 years. So the age field is good for
excluding clearly unsuitable products (too young a child for the minimum) but weak for saying a toy is
*targeted* at a specific age.
""")

md(r"""
### 2.3 Price (LKR)
""")

code(r"""
price_lkr = products["price"] * USD_TO_LKR
missing = products["price"].isna()
p = price_lkr.dropna()
print(f"Missing price: {missing.sum():,} of {len(products):,} products ({missing.mean():.1%})")
print(f"Price (LKR, n={len(p):,}): median {p.median():,.0f}, IQR {p.quantile(.25):,.0f}-{p.quantile(.75):,.0f}, "
      f"10th-90th pct {p.quantile(.1):,.0f}-{p.quantile(.9):,.0f}, max {p.max():,.0f}")
for cap in [5_000, 10_000, 20_000]:
    print(f"  <= LKR {cap:>6,}: {(p <= cap).mean():.1%} of priced products")

fig, ax = plt.subplots()
ax.hist(p, bins=np.logspace(np.log10(p.min() * 0.9), np.log10(p.max() * 1.1), 45), color=COLOR, edgecolor="white", linewidth=0.8)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.axvline(p.median(), color="#191919", linestyle="--", linewidth=1)
ax.text(p.median(), ax.get_ylim()[1] * 0.95, f"  median LKR {p.median():,.0f}", fontsize=9, va="top")
ax.set_title(f"Price in LKR (1 USD = {USD_TO_LKR} LKR), {len(p):,} priced products; {missing.mean():.0%} have no price")
ax.set_xlabel("Price (LKR, log scale)")
ax.set_ylabel("Products")
save(fig, "price_lkr")
plt.show()
""")

md(r"""
**Price.** 9,144 products (26.9%) have no price, so any budget filter has to decide what to do with
unknowns. Among priced products the median is LKR 6,597 (USD 21.99), the middle half lies between LKR 4,497
and 10,551, and 72.4% cost LKR 10,000 or less; only 31.4% are at or under LKR 5,000. The distribution is
roughly log-normal with a long right tail (maximum LKR 689,700), so budgets should be compared on a
log/ratio basis and outliers should not drive ranking. These are Amazon US prices; Lamaa World's local prices
(import duties, shipping) will differ.
""")

md(r"""
### 2.4 Ratings and rating counts (Amazon product-level)
""")

code(r"""
fig, ax = plt.subplots()
ax.hist(products["average_rating"], bins=np.arange(2.25, 5.15, 0.1), color=COLOR, edgecolor="white", linewidth=0.8)
ax.set_title("Average Amazon star rating per product")
ax.set_xlabel("Average rating (stars)")
ax.set_ylabel("Products")
thousands(ax, "y")
save(fig, "avg_rating")
plt.show()

ar = products["average_rating"]
print(f"median {ar.median():.1f}; >= 4.5: {(ar >= 4.5).mean():.1%}; < 4.0: {(ar < 4.0).mean():.1%}; min {ar.min():.1f}")
""")

code(r"""
rn = products["rating_number"]
fig, ax = plt.subplots()
ax.hist(rn, bins=np.logspace(1, np.log10(rn.max() * 1.1), 45), color=COLOR, edgecolor="white", linewidth=0.8)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_title("Number of Amazon ratings per product")
ax.set_xlabel("Ratings (log scale)")
ax.set_ylabel("Products")
save(fig, "rating_number")
plt.show()

print(f"median {rn.median():,.0f}; 90th pct {rn.quantile(.9):,.0f}; 99th pct {rn.quantile(.99):,.0f}; max {rn.max():,}")
""")

md(r"""
**Ratings.** Product averages are compressed near the top: median 4.6 stars, 68.9% of products are at 4.5 or
above and only 4.3% are below 4.0. Average rating therefore separates products very little. Rating counts
span four orders of magnitude (min 10 by construction, median 703, 99th percentile ~15,100, max 124,977),
which makes `rating_number` a usable popularity prior but one that should be log-scaled and capped so a few
blockbusters do not dominate.
""")

md(r"""
### 2.5 Retrieval text length (`doc_text` = title + features + description)
""")

code(r"""
dc = products["doc_chars"]
fig, ax = plt.subplots()
ax.hist(dc.clip(upper=5000), bins=np.arange(0, 5100, 100), color=COLOR, edgecolor="white", linewidth=0.6)
ax.set_title("Length of product doc_text (values above 5,000 shown at 5,000)")
ax.set_xlabel("Characters")
ax.set_ylabel("Products")
thousands(ax)
save(fig, "doc_chars")
plt.show()

print(f"median {dc.median():,.0f} chars; 5th-95th pct {dc.quantile(.05):,.0f}-{dc.quantile(.95):,.0f}; "
      f"< 200 chars: {(dc < 200).mean():.1%}; max {dc.max():,}")
print(f"batteries_required missing: {products['batteries_required'].isna().mean():.1%}")
""")

md(r"""
**Product text.** The median `doc_text` is 1,307 characters (roughly 200-250 words), with 90% of products between
406 and ~2,700 characters and under 1% shorter than 200. That is enough text for BM25 and sentence
embeddings, but long documents will exceed short embedding windows (e.g. 256 tokens), so chunking or
truncation needs a decision. A side finding: `batteries_required` is missing for 99.8% of products, so it
cannot be used as a structured filter.
""")

# ---------------------------------------------------------------- 3. reviews
md(r"""
## 3. Reviews

### 3.1 Rating distribution
""")

code(r"""
rc = reviews["rating"].value_counts().sort_index()
share = rc / rc.sum()
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.bar(rc.index.astype(int).astype(str), rc.values, color=COLOR, width=0.6)
for x, (v, sh) in enumerate(zip(rc.values, share.values)):
    ax.text(x, v, f"{sh:.1%}", ha="center", va="bottom", fontsize=9)
ax.set_title(f"Review star ratings: {share.loc[5.0]:.0%} are 5 stars")
ax.set_xlabel("Star rating")
ax.set_ylabel("Reviews")
thousands(ax, "y")
ax.grid(axis="x", visible=False)
save(fig, "review_ratings")
plt.show()

print(f"5-star {share.loc[5.0]:.1%}; 4-5 star {share.loc[[4.0, 5.0]].sum():.1%}; 1-2 star {share.loc[[1.0, 2.0]].sum():.1%}")
""")

md(r"""
**Strong 5-star skew.** 67.4% of reviews are 5 stars and 81.5% are 4-5 stars; only 10.6% are 1-2 stars
(41,568 one-star, 27,206 two-star). With up to 20 reviews per product, a typical product has about two
negative reviews to draw on, so negative evidence ("broke after a week", "too small") is scarce and ratings
alone say little about fit.
""")

md(r"""
### 3.2 Review length
""")

code(r"""
tc = reviews["text_chars"]
fig, ax = plt.subplots()
ax.hist(tc.clip(upper=2000), bins=np.arange(0, 2050, 50), color=COLOR, edgecolor="white", linewidth=0.6)
ax.set_title("Review length (values above 2,000 shown at 2,000)")
ax.set_xlabel("Characters")
ax.set_ylabel("Reviews")
thousands(ax)
thousands(ax, "y")
save(fig, "review_length")
plt.show()

print(f"median {tc.median():,.0f} chars, mean {tc.mean():,.0f}, 90th pct {tc.quantile(.9):,.0f}, "
      f"> 1,000 chars: {(tc > 1000).mean():.1%}")
""")

md(r"""
**Review length.** Reviews are short: median 173 characters (about 30 words), mean 285, 90th percentile 629
(the 30-5,000 character limits are filter thresholds). Most reviews therefore carry one or two claims, which
suits sentence-level evidence selection; a handful of long reviews can be split.
""")

md(r"""
### 3.3 Reviews per product
""")

code(r"""
rpp = reviews.groupby("parent_asin").size()
counts = rpp.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(counts.index.astype(str), counts.values, color=COLOR, width=0.6)
ax.set_title("Reviews per product in the subset (min 15, capped at 20)")
ax.set_xlabel("Reviews per product")
ax.set_ylabel("Products")
thousands(ax, "y")
ax.grid(axis="x", visible=False)
save(fig, "reviews_per_product")
plt.show()

print(f"products at the cap of 20: {(rpp == 20).mean():.1%}; mean {rpp.mean():.1f}")
""")

md(r"""
**Evidence depth is uniform by design.** 71.7% of products have exactly 20 reviews (the cap) and every product
has at least 15 (mean 19.1). Each candidate product therefore has a comparable pool of evidence for grounded
explanations; the cap also means review counts in this subset say nothing about popularity
(use `rating_number` for that).
""")

md(r"""
### 3.4 Verified purchases, helpful votes and users
""")

code(r"""
ver = reviews["verified_purchase"].mean()
helpful0 = (reviews["helpful_vote"] == 0).mean()
upu = reviews.groupby("user_id").size()
summary = pd.Series({
    "Verified-purchase rate": f"{ver:.1%}",
    "Reviews with 0 helpful votes": f"{helpful0:.1%}",
    "Users": f"{len(upu):,}",
    "Users with exactly 1 review": f"{(upu == 1).mean():.1%}",
    "Reviews per user (median / mean / max)": f"{upu.median():.0f} / {upu.mean():.1f} / {upu.max():,}",
})
summary.to_frame("value")
""")

md(r"""
**Verified purchases and users.** 79.7% of reviews are verified purchases, which supports treating them as
genuine usage evidence (the other 20% are not necessarily fake, but carry less weight). 56.3% of reviews
have no helpful votes, so "most helpful" ordering is only informative for the top few reviews of each product.
45.7% of the 269,413 users wrote one review in the subset (median 2), so collaborative filtering has little
per-user signal; the recommender is query/content driven.
""")

md(r"""
### 3.5 Reviews per year
""")

code(r"""
per_year = reviews["date"].dt.year.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(per_year.index.astype(str), per_year.values, color=COLOR, width=0.6)
ax.set_title(f"Reviews per year ({reviews['date'].min():%Y-%m-%d} to {reviews['date'].max():%Y-%m-%d}; 2023 is partial)")
ax.set_xlabel("Year")
ax.set_ylabel("Reviews")
thousands(ax, "y")
ax.grid(axis="x", visible=False)
save(fig, "reviews_per_year")
plt.show()
per_year.to_frame("reviews").T
""")

md(r"""
**Time.** Volume grows from 40,721 reviews in 2015 to a peak of 110,719 in 2022; 2023 (63,699) only runs to
11 September. The evidence is mostly recent (2019 onwards is 64.5% of reviews), so product descriptions and
reviews largely refer to current product versions, but some products may since have been discontinued.
""")

md(r"""
### 3.6 Train / valid / test split
""")

code(r"""
split_counts = reviews["split"].value_counts().reindex(["train", "valid", "test"])
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar(split_counts.index, split_counts.values, color=COLOR, width=0.55)
for x, v in enumerate(split_counts.values):
    ax.text(x, v, f"{v:,}\n({v / len(reviews):.1%})", ha="center", va="bottom", fontsize=9)
ax.set_title("Leave-last-out split (reviews)")
ax.set_ylabel("Reviews")
ax.set_ylim(0, split_counts.max() * 1.18)
thousands(ax, "y")
ax.grid(axis="x", visible=False)
save(fig, "split")
plt.show()
""")

md(r"""
**Split.** 500,498 reviews (77.1%) are train and 74,127 each (11.4%) are valid and test: one valid and one test
interaction for each of the 74,127 users with >= 3 interactions (their second-last and last review by date).
Users with fewer than 3 interactions are train only.
""")

# ---------------------------------------------------------------- 4. lamaa
md(r"""
## 4. Lamaa World category coverage

Step 06 maps each product to one of the categories Lamaa World sells today, or to
"Other toy types (not yet sold by Lamaa World)".
""")

code(r"""
OTHER = "Other toy types (not yet sold by Lamaa World)"
lm = products[["parent_asin"]].merge(lamaa, on="parent_asin", how="left")
assert lm["lamaa_category"].notna().all(), "every product should have a Lamaa mapping"
lc = lm["lamaa_category"].value_counts()
matched = (lm["lamaa_category"] != OTHER)
print(f"Matched to a Lamaa World category: {matched.sum():,} of {len(lm):,} ({matched.mean():.1%})")

order = lc.drop(OTHER).sort_values()
order = pd.concat([pd.Series({"Other (not yet sold)": lc[OTHER]}), order])
colors = [MUTED] + [COLOR] * (len(order) - 1)
fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(order.index, order.values, color=colors, height=0.6)
for y, v in enumerate(order.values):
    ax.text(v, y, f" {v:,} ({v / len(lm):.1%})", va="center", fontsize=9)
ax.set_title(f"Products per Lamaa World category ({matched.mean():.0%} match a category the store sells)")
ax.set_xlabel("Products")
ax.set_xlim(0, order.max() * 1.25)
thousands(ax)
ax.grid(axis="y", visible=False)
save(fig, "lamaa_categories")
plt.show()
""")

code(r"""
# Which Amazon subcategories feed the matched Lamaa categories, and how prices compare
lm2 = lm.merge(products[["parent_asin", "subcategory", "price"]], on="parent_asin")
lm2["matched"] = lm2["lamaa_category"] != OTHER
by_match = lm2.groupby("matched").agg(products=("parent_asin", "size"),
                                      price_missing=("price", lambda x: x.isna().mean()),
                                      median_price_lkr=("price", lambda x: x.median() * USD_TO_LKR))
by_match.index = by_match.index.map({True: "matched", False: "not yet sold"})
display(by_match.style.format({"products": "{:,}", "price_missing": "{:.1%}", "median_price_lkr": "{:,.0f}"}))
pd.crosstab(lm2["subcategory"], lm2["lamaa_category"]).loc[top20.index[:10]]
""")

md(r"""
**Coverage.** 14,025 of 33,952 products (41.3%) fall in a category Lamaa World sells today; 19,927 (58.7%) are
other toy types. Within the matched part, coverage is very uneven: Toys & Playtime (7,198, 21.2%) and Kids
Learning Products (4,438, 13.1%) make up 83% of matched products, while RC & Hobby (1,435), Model Cars (429),
Train Sets (273) and Ride-On Toys (252) are thin. For store-relevant recommendations the system can either
filter to matched products (a ~14K-product catalogue) or keep the full catalogue and flag items the store does
not stock yet.
""")

# ---------------------------------------------------------------- 5. implications
md(r"""
## 5. Implications for the recommender

- **Budget filter must treat unknown price as "pass".** 26.9% of products (9,144) have no price. A hard filter
  would silently drop a quarter of the catalogue, so unknown-price items should pass the budget filter and the
  explanation should say the price is unknown. Compare budgets in LKR on a log/ratio scale (median LKR 6,597,
  long tail to LKR 689,700), and remember these are Amazon US prices converted at 300 LKR/USD.
- **Ratings are a weak signal; negative evidence is scarce.** 67.4% of reviews are 5 stars and only 10.6% are
  1-2 stars; product averages have a median of 4.6 with 68.9% at >= 4.5. Use ratings at most as a tie-breaker,
  and when a parent asks about drawbacks, retrieve the few low-star reviews explicitly instead of relying on
  helpfulness ranking.
- **Preschool dominates the catalogue.** 34.1% of products are Preschool (3.4x the next subcategory). Retrieval
  and evaluation should check that recommendations are not Preschool by default, e.g. diversify by subcategory
  or report results per subcategory.
- **Age is good for exclusion, weak for targeting.** Every product has a minimum age and the "4 - 8 years"
  parsing bug is fixed, but 39.7% sit at exactly 3 years, 50.9% have no maximum age, and existing ranges are
  wide (median 5 years). Use `age_min_years <= child age` as a hard rule, treat a missing maximum as
  "no upper limit", and let text/reviews ("my 9-year-old loved it") decide whether a toy actually suits an
  older child.
- **Evidence pools are uniform and short.** Every product has 15-20 reviews (71.7% exactly 20), median 173
  characters each; 79.7% are verified purchases. This supports a fixed top-k evidence rule per candidate and
  claim-level hallucination checks against `doc_text` plus selected reviews.
- **Popularity comes from `rating_number`, not review counts.** Review counts are capped by design; use log
  `rating_number` (median 703, max 124,977) if a popularity prior is needed.
- **Little collaborative signal.** 45.7% of users have a single review in the subset, so the system should be
  query and content driven; the 74,127-user leave-last-out cohort is for offline evaluation.
- **Store relevance.** Only 41.3% of products map to a category Lamaa World sells today, concentrated in Toys &
  Playtime and Kids Learning Products. Decide per use case whether to restrict to these or to flag "not stocked yet".
- **Unusable structured fields.** `batteries_required` is missing for 99.8% of products; battery questions must be
  answered from text.
""")

code(r"""
print("Figures written:")
for f in sorted(FIG_DIR.glob("eda_*.png")):
    print("  ", f.relative_to(ROOT))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
