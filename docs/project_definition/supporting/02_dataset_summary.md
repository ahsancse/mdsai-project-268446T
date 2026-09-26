# 02 - Dataset summary

## Source
**Amazon Reviews'23** (McAuley Lab, UC San Diego), category *Toys_and_Games*.
Public, free for research. Citation: Hou et al. (2024), *Bridging Language and Items for Retrieval and
Recommendation*, arXiv:2403.03952. Homepage: https://amazon-reviews-2023.github.io/ .
Mirror used: Hugging Face `McAuley-Lab/Amazon-Reviews-2023`.

Full category size: 16.3M reviews, 8.1M users, 890.7K products (7.3 GB of review text).

## What was downloaded (status: DONE, 26 Sep 2026)
| Input | Size | Why |
|---|---|---|
| Official 5-core interaction file (users and items with >= 5 interactions) | 224 MB | Standard, citable filtering used in recommender research |
| Product metadata (Parquet) | 970 MB | Titles, descriptions, features, price, categories, details |
| Raw review stream | streamed, not stored | Only 5-core rows kept (3.9M reviews, 424 MB) |

## Filtering funnel (every step is logged in `Dataset/data/processed/stats.json`)
| Step | Rows left | Rule |
|---|---|---|
| Streamed reviews for 5-core users and items | 3,906,002 | |
| Exact 5-core pairs, one review per user-item | 3,861,886 | keep latest |
| Review quality | 2,829,886 | 30-5000 characters, year >= 2015 |
| Product quality | 133,912 products | title + text present, main category Toys & Games, >= 10 Amazon ratings |
| Children's scope | 93,384 products | manufacturer recommended minimum age known and <= 12 years |
| Evidence depth | 31,913 products | >= 15 qualifying reviews; keep the 20 most helpful |
| **Final** | **609,590 reviews** | |

## Final research dataset (`Dataset/data/processed/`)
| Table | Rows | Key fields |
|---|---|---|
| products.parquet | 31,913 | title, subcategory, brand, price, average_rating, rating_number, age_min_years, age_max_years, number_of_pieces, batteries_required, material, features_text, description_text, doc_text |
| reviews.parquet | 609,590 | user_id, parent_asin, rating, title, text, timestamp, helpful_vote, verified_purchase, split |
| interactions.parquet | 609,590 | user_id, parent_asin, rating, timestamp, split |

Key facts: 260,023 users; 67,992 users with >= 3 interactions form the leave-last-out evaluation
cohort (last interaction = test, second-last = valid). Verified-purchase rate 79%. 73% of products
have a price; 100% have a recommended age. Ratings are 67% five-star. Median review 175 characters.
Date range 2015-01 to 2023-09.

## Why this dataset is sufficient
- Real customer language for evidence and for building realistic queries.
- Structured fields the preference-extraction step can be checked against (age band, price, type).
- 31.9K products is large enough that retrieval is non-trivial, small enough that a MacBook can embed
  the whole catalogue in minutes.
- The leave-last-out cohort allows recommender-style evaluation in addition to query-based evaluation.

## Link to Lamaa World's categories
`scripts/06_map_lamaa_categories.py` labels each product with a store category: Toys & Playtime 6,760; Kids Learning Products 4,322; RC & Hobby 1,288; Model Cars 420; Train Sets 275; Ride-On Toys 255 - 13,320 products (42%) in categories the store sells today; 18,593 other toy types. Files: `products_lamaa_map.csv`, `lamaa_category_counts.json`.

## Known limitations (carried into the risk register)
- Rating skew to 5 stars: negative evidence is scarce.
- Price missing for 27% of products: budget filters are soft.
- Recommended age is parsed from free-text manufacturer fields.
- English-dominant, not language-filtered.
- US marketplace; product availability and prices differ from Sri Lanka.

Figures: `figures/overview.png` (rating, reviews/product, length, year, users, price) and
`figures/catalogue.png` (subcategories, age bands).
