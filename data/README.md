# Data

| Folder | Contents |
|---|---|
| `amazon/` | Amazon Reviews'23 Toys & Games research dataset: `raw/` (downloads), `interim/`, `processed/` (products, reviews, interactions, `stats.json`, samples), `indexes/`. Large files are rebuilt by `scripts/data/run_all.sh`. Notebooks 01 and 02. |
| `local/` | Lamaa World local-context dataset: `processed/` (products, reviews, `stats.json`), `style_profile.json` (language profile), `corpus_stats.json`. Built by `scripts/lamaa/` and `scripts/local_data/`. Notebooks 03 and 04. |
| `training/` | request -> preference-form pairs for fine-tuning the reader (all versions; table at the end of this file) |

The pipeline reads `data/amazon/` by default and `data/local/` with `TOYREC_DATASET=local`. The rest of this file
documents the Amazon research dataset.

## Toys & Games research dataset (Amazon Reviews'23)

Data-preparation pipeline for the capstone project **"Small Models, Big Trust: Evidence-Grounded Toy
Recommendations with Small Language Models"**. It turns the 16.3M-review Toys_and_Games
category of Amazon Reviews'23 (McAuley Lab) into a ~649K-review, 34.0K-product research dataset
without ever storing the 7.3 GB review dump on disk.

## What you get (`data/amazon/processed/`)

| File | Rows | Purpose in the project |
|---|---|---|
| `products.parquet` | 33,952 | Retrieval corpus (BM25 / embeddings): `doc_text` = title + features + description; structured fields for preference matching: `subcategory`, `brand`, `price`, `age_min_years`, `age_max_years`, `number_of_pieces`, `batteries_required`, `material`, `average_rating`, `rating_number` |
| `reviews.parquet` | 648,752 | Evidence for grounded explanations (15-20 most-helpful reviews per product, 30-5000 chars, 2015-2023) plus user interactions |
| `interactions.parquet` | 648,752 | Recommender-style view: `user_id`, `parent_asin`, `rating`, `timestamp`, `split` |
| `samples/*.csv` | 1,000 each | Open in Excel/Numbers to eyeball the data |
| `stats.json` | - | Every stage count of the filtering funnel + summary statistics |

`docs/data/data_card.md` is the human-readable data card (funnel, distributions, limitations, figures).

Key numbers: 269,413 users; 74,127 users with >= 3 interactions form the **leave-last-out evaluation
cohort** (`in_history_eval = true`; their last interaction is `split = test`, second-last `valid`).
Verified-purchase rate 79.7%. 73% of products have a price; 100% have a manufacturer recommended age
(by construction). Ratings are 67% five-star, as in the source.

## Correction (2026-11-28): age-range parsing
The first version of `parse_age` (step 02) ignored the lower bound of ranges written as `"4 - 8 years"` (unit only after
the second number), so 3,659 products (11.5%) got the upper bound as their minimum age and no maximum age. The parser
now treats both numbers as one range (unit tests in `tests/test_age_parsing.py`). Rebuilding grew the subset from
31,913 products / 609,590 reviews to 33,952 / 648,752, because ranges such as `"8 - 14 years"` now pass the
min-age <= 12 rule.

## Link to Lamaa World
The project's business context is the student's own Sri Lankan kids' toy store, Lamaa World (https://lamaaworld.lk). The children's-scope rule (recommended age <= 12) mirrors the store's customer base, and step 06 maps every research product to one of the store's categories: 14,025 of 33,952 products (41%) fall in categories the store sells today.

## Why this subset (design decisions)

1. **Start from the official 5-core benchmark subset**, not the raw dump. The McAuley Lab publishes
   `benchmark/5core/rating_only/Toys_and_Games.csv` (3.86M interactions, every user and item has >= 5).
   This is the standard, citable filtering used in the recommender literature. It contains no text, so
   review text is streamed from the raw file and only 5-core rows are kept (3.9M -> 424 MB on disk).
2. **Children's scope.** The project is about children's e-commerce, so a product must have a
   manufacturer recommended minimum age of <= 12 years (parsed from the `details` field). This removes
   adult/teen games, collectibles and unlabeled items and guarantees an age band for every product,
   which the preference-extraction step needs.
3. **Product quality.** Title + description/features present, `main_category = Toys & Games`
   (drops items mis-filed under Home/Fashion), >= 10 Amazon ratings.
4. **Review quality.** 30-5000 characters, year >= 2015, one review per (user, item) (latest).
5. **Evidence depth over raw volume.** Products need >= 15 qualifying reviews; the 20 most helpful
   (then most recent) are kept. This gives uniform evidence per product. Since the age-parsing fix the qualifying
   catalogue is 34,621 products with 661,541 capped reviews - above the 650,000-review budget in `configs/data.yaml` - so
   step 04's seeded, subcategory-stratified product sample is applied (keep fraction 0.983): 669 products and 12,789
   reviews are dropped, leaving 33,952 products and 648,752 reviews. (Before the fix the selection stayed under the budget
   and no sampling happened; see `stats.json`, stage "stratified product sample to budget 650,000".)
6. **No k-core filtering after selection.** An earlier attempt (random product sample + k-core)
   collapsed 498K reviews to 151K because sampling products destroys user histories. Instead, users
   with >= 3 interactions are *labelled* for leave-last-out evaluation and nothing is dropped.

The 500K target from the proposal became ~649K: the 650,000-review budget (`subset.target_reviews`) now binds and caps the
dataset; lower `max_reviews_per_product` or `target_reviews` in `configs/data.yaml` to shrink it.

## Reproduce

```bash
scripts/data/run_all.sh        # ~20 min on a MacBook: 1.2 GB downloaded + 7.3 GB streamed
```

or step by step (repo-level Python 3.11 venv: `uv venv --python 3.11 && uv pip install -r requirements.txt`):

| Step | Script | Input -> output | Time |
|---|---|---|---|
| 01 | `scripts/data/01_download.py` | 5-core CSV (224 MB) + metadata Parquet shards (970 MB) -> `data/amazon/raw/` | 3-5 min |
| 02 | `scripts/data/02_build_products.py` | metadata -> `data/amazon/interim/products_5core.parquet` (162K items, parsed details) | 5 s |
| 03 | `scripts/data/03_stream_reviews.py` | streams 7.3 GB JSONL from Hugging Face, keeps 5-core rows -> `data/amazon/interim/reviews_5core/*.parquet` | ~12 min at 10 MB/s, resumable |
| 04 | `scripts/data/04_build_research_subset.py` | interim -> `data/amazon/processed/` | 9 s |
| 05 | `scripts/data/05_eda_report.py` | processed -> `docs/data/data_card.md`, `docs/data/figures/*.png` | 10 s |
| 06 | `scripts/data/06_map_lamaa_categories.py` | labels each product with a Lamaa World store category (lamaaworld.lk) -> `products_lamaa_map.csv`, `lamaa_category_counts.json` | 2 s |

Random seed: 42 (`configs/data.yaml`). Hardware used: MacBook Pro, Apple M5 Pro, 24 GB RAM, macOS 26 (data steps 01/03 on macOS 26.4.1, rebuild and evaluation on macOS 26.7.1, Darwin 25.6.0);
peak RSS of the stream step is < 2 GB. Checksums of raw inputs: `data/amazon/raw/CHECKSUMS.sha256`.

Sources (McAuley Lab mirror on Hugging Face, `McAuley-Lab/Amazon-Reviews-2023`):
`benchmark/5core/rating_only/Toys_and_Games.csv`, `raw_meta_Toys_and_Games/full-0000{0..4}-of-00005.parquet`,
`raw/review_categories/Toys_and_Games.jsonl`. Official page: https://amazon-reviews-2023.github.io/

## Citation

Hou, Y., Li, J., He, Z., Yan, A., Chen, X., McAuley, J. (2024). *Bridging Language and Items for
Retrieval and Recommendation.* arXiv:2403.03952.

## Loading examples

```python
import pandas as pd
products = pd.read_parquet("data/amazon/processed/products.parquet")
reviews  = pd.read_parquet("data/amazon/processed/reviews.parquet")
evidence = reviews[reviews.parent_asin == "B07D1LQW2M"].sort_values("helpful_vote", ascending=False)
test     = reviews[reviews.split == "test"]            # one held-out item per eval-cohort user
```

```python
import duckdb
duckdb.sql("select subcategory, count(*) from 'data/amazon/processed/products.parquet' group by 1 order by 2 desc")
```

## How the rest of the project uses this data
The retrieval indexes, the evidence selection and the claim checks described in the original plan are implemented in
`src/toyrec/`, the evaluation requests are in `eval/queries/`, and both are evaluated in `docs/iterations/`;
`data/amazon/indexes/` (gitignored) is rebuilt on first use.

## Training data for the small request reader (`data/training/extractor*`)
Each folder holds `train.jsonl` / `valid.jsonl` (chat-format request -> preference-form pairs). Older versions are kept
because each round's results were produced with them (see `results/<round>/run_meta.json`).

| Folder | Built by | Contents | Used in |
|---|---|---|---|
| `extractor/` | `scripts/training_data/make_extractor_data.py --style v1` | template requests only | round 3a |
| `extractor_v2/` | `make_extractor_data.py --style v2` + `paraphrase_extractor_data.py` | catalogue-noun phrasing, 40% paraphrased | round 3b |
| `extractor_v3/` | `make_extractor_data.py --style v3` + paraphrasing | + Preschool type split, requested toy as an interest | rounds 3c-3d |
| `extractor_distil/` | `distill_extractor_data.py` | v3 templates + 1,997 LLM-written, LLM-labelled requests | round 3e (first run) |
| `extractor_distil_clean/` | phrase-level leakage filter | 14 rows reusing evaluation phrases removed | round 3e (retrained) |
| `extractor_distil_v2/` | `relabel_distilled.py` | distilled rows relabelled with label guide v2 | rounds 4b-5 |
| `extractor_distil_v3/` | `relabel_distilled.py` | distilled rows relabelled with label guide v3 (generic examples) | **final** |
