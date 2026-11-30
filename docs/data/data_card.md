# Data card - Toys & Games research dataset

Source: Amazon Reviews'23 (McAuley Lab), category Toys_and_Games, built from the official **5-core** benchmark subset plus raw product metadata, restricted to children's products (recommended min age <= 12). See `configs/data.yaml` for every threshold and `data/amazon/processed/stats.json` for full numbers.

## Final dataset

| Table | Rows | Key columns |
|---|---|---|
| `reviews.parquet` | 648,752 | review_id, user_id, parent_asin, rating, title, text, timestamp, helpful_vote, verified_purchase, user_n_interactions, in_history_eval, split |
| `products.parquet` | 33,952 | parent_asin, title, subcategory, brand, price, average_rating, rating_number, age_min/max_years, features_text, description_text, doc_text |
| `interactions.parquet` | 648,752 | user_id, parent_asin, rating, timestamp, split (leave-last-out) |

- Users: **269,413**   Products: **33,952**   Reviews: **648,752**
- Users with >=3 interactions (leave-last-out evaluation cohort): **74,127** covering 381,382 reviews
- Split: train 500,498, valid 74,127, test 74,127 (test/valid = last / second-last interaction of each eval-cohort user; all other rows train)
- Date range: 2015-01-01 to 2023-09-11
- Verified-purchase rate: 79.7%
- Products with price: 24,808 (73%); with recommended age: 33,952 (100%)
- Reviews per product: median 20, min 15, max 20
- Reviews per user: median 2, mean 2.4, max 747
- Review length (chars): median 173, mean 285

## Rating distribution

| Rating | Reviews | Share |
|---|---|---|
| 1.0 | 41,568 | 6.4% |
| 2.0 | 27,206 | 4.2% |
| 3.0 | 51,176 | 7.9% |
| 4.0 | 91,433 | 14.1% |
| 5.0 | 437,369 | 67.4% |

## Filtering funnel

| Stage | Rows | Notes |
|---|---|---|
| streamed reviews (user & item in 5-core) | 3,906,002 |  |
| exact 5-core pairs, deduped | 3,861,886 | users=432,264, items=162,035 |
| review text 30-5000 chars & year>=2015 | 2,829,886 |  |
| products: title+text, Toys & Games, rating_number>=10 | 133,912 |  |
| products: children's scope (min age known & <= 12y) | 101,685 |  |
| reviews on quality products | 1,974,665 |  |
| products with >=15 reviews (cap 20) | 34,621 | capped_reviews=661,541 |
| stratified product sample to budget 650,000 | 33,952 | reviews=648,752, keep_frac=0.983 |
| reviews after product selection + cap | 648,752 |  |
| users with >=3 interactions (leave-last-out eval) | 74,127 | their_reviews=381,382, min_reviews_per_item=15 |

## Figures

### overview

Rating, reviews/product, review length, year, interactions/user, price

![overview](figures/overview.png)

### catalogue

Subcategory mix and recommended-age bands

![catalogue](figures/catalogue.png)

## Known limitations

- Ratings are heavily skewed to 5 stars (as in the source data); negative evidence is scarcer.
- `price` is missing for a share of products; treat price filters as soft constraints.
- `age_min_years` is parsed from free-text manufacturer fields; values above 21 years were discarded as data-entry errors.
- Scope is children's products: manufacturer recommended minimum age must be known and <= 12 years, so adult/teen games, collectibles and products without an age label are excluded.
- Reviews per product are capped (most helpful, then most recent), so the interaction matrix under-represents blockbuster products' true volume.
- Most users have few interactions in the subset; only the >=3-interaction cohort supports leave-last-out evaluation.
- Reviews are English-dominant but not language-filtered.
