#!/usr/bin/env python
"""Step 02 - Build the product table for the 5-core items from raw metadata.
Flattens description/features into text, parses the `details` JSON (recommended age,
brand, pieces, batteries), casts price, drops images/videos. Output:
data/amazon/interim/products_5core.parquet (one row per parent_asin)."""
import json, re, time
from pathlib import Path
import duckdb, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "configs/data.yaml"))
OUT = ROOT / "data/amazon/interim/products_5core.parquet"

AGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(month|year)s?", re.I)
# "4 - 8 years": the unit follows only the second number, so the first number inherits it.
RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(month|year)?s?\s*-\s*(\d+(?:\.\d+)?)\s*(month|year)s?", re.I)
def _years(v, unit):
    return float(v) / (12 if unit.lower().startswith("month") else 1)
def parse_age(s):
    """'36 months - 12 years' -> (3.0, 12.0); '4 - 8 years' -> (4.0, 8.0); '8 years and up' -> (8.0, None)"""
    if not isinstance(s, str) or not s: return None, None
    m = RANGE_RE.search(s)
    if m:
        lo_v, lo_u, hi_v, hi_u = m.groups()
        lo, hi = _years(lo_v, lo_u or hi_u), _years(hi_v, hi_u)
        if lo > hi: lo, hi = hi, lo
    else:
        vals = [_years(v, u) for v, u in AGE_RE.findall(s)]
        if not vals: return None, None
        lo = min(vals); hi = max(vals) if len(vals) > 1 else None
    if lo > 21 or (hi is not None and hi > 21):   # '204 years and up' style data-entry junk
        return None, None
    return lo, hi

def main():
    t0 = time.time(); con = duckdb.connect()
    df = con.sql("""
        with core as (select distinct parent_asin from read_csv_auto($csv))
        select m.parent_asin, m.main_category, m.title, m.average_rating, m.rating_number,
               try_cast(m.price as double) as price, m.store,
               m.categories, m.features, m.description, m.details,
               len(m.images.large) as n_images, len(m.videos.url) as n_videos
        from read_parquet($meta) m join core using (parent_asin)
    """, params={"csv": str(ROOT / "data/amazon/raw/5core_rating_only_Toys_and_Games.csv"),
                 "meta": str(ROOT / "data/amazon/raw/meta/*.parquet")}).df()
    print(f"5-core items with metadata: {len(df):,} ({time.time()-t0:.0f}s)")

    df["features_text"] = df["features"].apply(lambda x: " ".join(x) if x is not None and len(x) else "")
    df["description_text"] = df["description"].apply(lambda x: " ".join(x) if x is not None and len(x) else "")
    df["category_path"] = df["categories"].apply(lambda x: list(x) if x is not None else [])
    df["subcategory"] = df["category_path"].apply(lambda p: p[1] if len(p) > 1 else None)
    df["leaf_category"] = df["category_path"].apply(lambda p: p[-1] if p else None)

    def det(s):
        try: return json.loads(s) if s else {}
        except Exception: return {}
    d = df["details"].apply(det)
    df["brand"] = d.apply(lambda x: x.get("Brand") or x.get("Manufacturer")).fillna(df["store"])
    age_raw = d.apply(lambda x: x.get("Manufacturer recommended age"))
    df["age_recommendation_raw"] = age_raw
    ages = age_raw.apply(parse_age)
    df["age_min_years"] = ages.apply(lambda a: a[0]); df["age_max_years"] = ages.apply(lambda a: a[1])
    df["number_of_pieces"] = pd.to_numeric(d.apply(lambda x: (x.get("Number of Pieces") or x.get("Number of pieces") or "").split()[0] if (x.get("Number of Pieces") or x.get("Number of pieces")) else None), errors="coerce")
    df["batteries_required"] = d.apply(lambda x: x.get("Batteries required") or x.get("Batteries Required?"))
    df["material"] = d.apply(lambda x: x.get("Material") or x.get("Material Type"))
    df["item_weight"] = d.apply(lambda x: x.get("Item Weight"))
    df["product_dimensions"] = d.apply(lambda x: x.get("Product Dimensions") or x.get("Item Dimensions LxWxH"))
    df["is_discontinued"] = d.apply(lambda x: str(x.get("Is Discontinued By Manufacturer", "")).lower() == "yes")

    df["has_title"] = df["title"].fillna("").str.len() > 0
    df["has_text"] = (df["features_text"].str.len() + df["description_text"].str.len()) > 0
    df["doc_text"] = (df["title"].fillna("") + ". " + df["features_text"] + " " + df["description_text"]).str.strip()
    df["doc_chars"] = df["doc_text"].str.len()

    keep = ["parent_asin", "title", "main_category", "subcategory", "leaf_category", "category_path", "brand",
            "price", "average_rating", "rating_number", "age_recommendation_raw", "age_min_years", "age_max_years",
            "number_of_pieces", "batteries_required", "material", "item_weight", "product_dimensions", "is_discontinued",
            "features_text", "description_text", "doc_text", "doc_chars", "n_images", "n_videos", "has_title", "has_text", "details"]
    df[keep].to_parquet(OUT, index=False, compression="zstd")

    n = len(df)
    rep = {
        "items": n, "has_title": int(df.has_title.sum()), "has_text": int(df.has_text.sum()),
        "has_price": int(df.price.notna().sum()), "has_age": int(df.age_min_years.notna().sum()),
        "has_brand": int(df.brand.notna().sum()), "has_subcategory": int(df.subcategory.notna().sum()),
        "main_is_toys": int((df.main_category == "Toys & Games").sum()),
        "median_doc_chars": float(df.doc_chars.median()),
    }
    print(json.dumps(rep, indent=2))
    print("\nTop subcategories:\n", df.subcategory.value_counts().head(15).to_string())
    print("\nAge (min years) distribution:\n", df.age_min_years.dropna().describe().round(1).to_string())
    print(f"\nwrote {OUT} ({OUT.stat().st_size/1e6:.0f} MB) in {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
