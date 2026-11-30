#!/usr/bin/env python
"""Step 04 - Build the ~500K-review research dataset from the 5-core review stream + products.

Stages (all thresholds in configs/data.yaml, every stage logged for the report):
  1. exact 5-core membership (join on user_id+parent_asin), one review per pair (latest)
  2. review quality: text length window, recency window
  3. product quality: title + text, main_category Toys & Games, min Amazon rating count
  3b. children's scope: manufacturer recommended minimum age known and <= 12 years
  4. product selection: >= min reviews/product; cap reviews/product by helpful_vote then recency;
     only if still over budget, a seeded stratified product sample by subcategory
  5. history labelling (NOT a filter): users with >= 3 interactions get a leave-last-out split
     (last -> test, second last -> valid, rest -> train); other rows are train/evidence
Outputs -> data/amazon/processed/{products,reviews,interactions}.parquet, samples/*.csv, stats.json
"""
import json, time
from pathlib import Path
import duckdb, numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "configs/data.yaml"))
OUT = ROOT / "data/amazon/processed"; (OUT / "samples").mkdir(parents=True, exist_ok=True)
R, P, S = CFG["reviews"], CFG["products"], CFG["subset"]
SEED = CFG["seed"]
stats = {"config": CFG, "stages": []}
def log(stage, df_or_n, **extra):
    n = len(df_or_n) if hasattr(df_or_n, "__len__") else int(df_or_n)
    row = {"stage": stage, "rows": n, **extra}; stats["stages"].append(row)
    print(f"{stage:<48} {n:>12,} " + " ".join(f"{k}={v:,}" if isinstance(v, int) else f"{k}={v}" for k, v in extra.items()), flush=True)

def main():
    t0 = time.time(); con = duckdb.connect(); con.execute(f"select setseed({(SEED % 1000)/1000})")
    con.execute(f"create view raw as select * from read_parquet('{ROOT / 'data/amazon/interim/reviews_5core/*.parquet'}')")
    con.execute(f"create view core as select user_id, parent_asin from read_csv_auto('{ROOT / 'data/amazon/raw/5core_rating_only_Toys_and_Games.csv'}')")
    con.execute(f"create view prod as select * from read_parquet('{ROOT / 'data/amazon/interim/products_5core.parquet'}')")
    log("streamed reviews (user & item in 5-core)", con.sql("select count(*) from raw").fetchone()[0])

    # 1. exact 5-core pairs, one review per (user,item) keeping the latest
    con.execute("""create table r1 as
        select * exclude(rn) from (
          select r.*, row_number() over (partition by r.user_id, r.parent_asin order by r.timestamp desc) rn
          from raw r semi join core c on r.user_id=c.user_id and r.parent_asin=c.parent_asin) where rn=1""")
    log("exact 5-core pairs, deduped", con.sql("select count(*) from r1").fetchone()[0],
        users=con.sql("select count(distinct user_id) from r1").fetchone()[0], items=con.sql("select count(distinct parent_asin) from r1").fetchone()[0])

    # 2. review quality
    con.execute(f"""create table r2 as select *, length(text) as text_chars from r1
        where length(trim(text)) between {R['min_text_chars']} and {R['max_text_chars']}
          and year(to_timestamp(timestamp/1000)) >= {R['min_year']}""")
    log(f"review text {R['min_text_chars']}-{R['max_text_chars']} chars & year>={R['min_year']}", con.sql("select count(*) from r2").fetchone()[0])

    # 3. product quality
    cats = ",".join(f"'{c}'" for c in P["main_category_keep"])
    con.execute(f"""create table p3a as select * from prod
        where has_title and has_text and main_category in ({cats}) and rating_number >= {P['min_rating_number']}""")
    log("products: title+text, Toys & Games, rating_number>=%d" % P["min_rating_number"], con.sql("select count(*) from p3a").fetchone()[0])
    age_cond = f"age_min_years is not null and age_min_years <= {P['max_age_min_years']}" if P.get("require_age_recommendation") else "1=1"
    con.execute(f"create table p3 as select * from p3a where {age_cond}")
    log(f"products: children's scope (min age known & <= {P['max_age_min_years']}y)", con.sql("select count(*) from p3").fetchone()[0])
    con.execute("create table r3 as select r.* from r2 r semi join p3 using(parent_asin)")
    log("reviews on quality products", con.sql("select count(*) from r3").fetchone()[0])

    # 4. product selection
    con.execute(f"""create table pc as select parent_asin, count(*) n_rev from r3 group by 1 having count(*) >= {S['min_reviews_per_product']}""")
    cap = S["max_reviews_per_product"]
    con.execute(f"create table pc2 as select parent_asin, least(n_rev, {cap}) n_keep from pc")
    n_prod, n_rev = con.sql("select count(*), sum(n_keep) from pc2").fetchone()
    log(f"products with >={S['min_reviews_per_product']} reviews (cap {cap})", n_prod, capped_reviews=int(n_rev))
    budget = int(S["target_reviews"] * S.get("target_oversample", 1.0))
    if n_rev > budget:
        frac = budget / n_rev
        # stratified sample of products by subcategory, deterministic via seed
        pcs = con.sql("select pc2.*, coalesce(p.subcategory,'(none)') sub from pc2 join p3 p using(parent_asin)").df()
        rng = np.random.default_rng(SEED)
        pcs["u"] = rng.random(len(pcs))
        pcs = pcs.sort_values(["sub", "u"])
        pcs["cum"] = pcs.groupby("sub")["n_keep"].cumsum(); pcs["tot"] = pcs.groupby("sub")["n_keep"].transform("sum")
        sel = pcs[pcs["cum"] <= pcs["tot"] * frac + 1e-9][["parent_asin", "n_keep"]]
        con.register("sel_df", sel); con.execute("create table sel as select * from sel_df")
        log(f"stratified product sample to budget {budget:,}", len(sel), reviews=int(sel.n_keep.sum()), keep_frac=round(frac, 3))
    else:
        con.execute("create table sel as select * from pc2")
    con.execute(f"""create table r4 as select * exclude(rn) from (
        select r.*, row_number() over (partition by r.parent_asin order by r.helpful_vote desc, r.timestamp desc) rn
        from r3 r semi join sel using(parent_asin)) where rn <= {cap}""")
    log("reviews after product selection + cap", con.sql("select count(*) from r4").fetchone()[0])

    # 5. history labelling + leave-last-out split (users with >= min interactions); nothing is dropped here
    ku = S["history_split"]["min_user_interactions"]
    con.execute(f"""create table r6 as
        select * exclude(rk, n_u), n_u as user_n_interactions, (n_u >= {ku}) as in_history_eval,
               case when n_u >= {ku} and rk=1 then 'test' when n_u >= {ku} and rk=2 then 'valid' else 'train' end as split
        from (select *, row_number() over (partition by user_id order by timestamp desc, parent_asin) rk,
                        count(*) over (partition by user_id) n_u from r4)""")
    log(f"users with >={ku} interactions (leave-last-out eval)", con.sql("select count(distinct user_id) from r6 where in_history_eval").fetchone()[0],
        their_reviews=con.sql("select count(*) from r6 where in_history_eval").fetchone()[0],
        min_reviews_per_item=con.sql("select min(c) from (select count(*) c from r6 group by parent_asin)").fetchone()[0])

    reviews = con.sql("""select md5(user_id || '|' || parent_asin) as review_id, user_id, parent_asin, asin, rating, title, text, text_chars,
            timestamp, to_timestamp(timestamp/1000)::date as date, helpful_vote, verified_purchase, n_images,
            user_n_interactions, in_history_eval, split
            from r6 order by parent_asin, timestamp""").df()
    products = con.sql("""select p.* exclude(details, has_title, has_text), s.n_reviews as n_reviews_subset, s.avg_rating_subset, s.first_review, s.last_review
            from p3 p join (select parent_asin, count(*) n_reviews, round(avg(rating),3) avg_rating_subset,
                           min(to_timestamp(timestamp/1000))::date first_review, max(to_timestamp(timestamp/1000))::date last_review from r6 group by 1) s using(parent_asin)
            order by p.parent_asin""").df()
    interactions = reviews[["user_id", "parent_asin", "rating", "timestamp", "user_n_interactions", "in_history_eval", "split"]]

    reviews.to_parquet(OUT / "reviews.parquet", index=False, compression="zstd")
    products.to_parquet(OUT / "products.parquet", index=False, compression="zstd")
    interactions.to_parquet(OUT / "interactions.parquet", index=False, compression="zstd")
    reviews.sample(1000, random_state=SEED).to_csv(OUT / "samples/reviews_sample_1k.csv", index=False)
    products.drop(columns=["category_path"]).sample(1000, random_state=SEED).to_csv(OUT / "samples/products_sample_1k.csv", index=False)

    stats["final"] = {
        "reviews": len(reviews), "products": len(products), "users": int(reviews.user_id.nunique()),
        "users_in_history_eval": int(reviews.loc[reviews.in_history_eval, "user_id"].nunique()),
        "reviews_of_history_users": int(reviews.in_history_eval.sum()),
        "split": reviews.split.value_counts().to_dict(),
        "reviews_per_product": {k: float(v) for k, v in reviews.groupby("parent_asin").size().describe().round(1).items()},
        "reviews_per_user": {k: float(v) for k, v in reviews.groupby("user_id").size().describe().round(1).items()},
        "text_chars": {k: float(v) for k, v in reviews.text_chars.describe().round(0).items()},
        "verified_purchase_rate": round(float(reviews.verified_purchase.mean()), 4),
        "rating_distribution": {str(k): int(v) for k, v in reviews.rating.value_counts().sort_index().items()},
        "products_with_price": int(products.price.notna().sum()), "products_with_age": int(products.age_min_years.notna().sum()),
        "date_range": [str(reviews.date.min()), str(reviews.date.max())],
        "seconds": round(time.time() - t0, 1),
    }
    json.dump(stats, open(OUT / "stats.json", "w"), indent=2, default=str)
    print(json.dumps(stats["final"], indent=2)); print(f"done in {time.time()-t0:.0f}s -> {OUT}")

if __name__ == "__main__":
    main()
