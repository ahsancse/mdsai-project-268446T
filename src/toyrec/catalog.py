"""Product and review tables (built by scripts/data/)."""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from .config import DATA, load

PRODUCT_COLS = ["parent_asin", "title", "subcategory", "leaf_category", "brand", "price", "average_rating",
                "rating_number", "age_min_years", "age_max_years", "batteries_required", "number_of_pieces",
                "doc_text", "features_text", "description_text"]


@cache
def products() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "products.parquet", columns=PRODUCT_COLS).reset_index(drop=True)
    span = load("retrieval")["filters"]["default_age_span_years"]
    df["age_hi"] = df["age_max_years"].fillna(df["age_min_years"] + span)
    df["search_text"] = (df["title"].fillna("") + ". " + df["subcategory"].fillna("") + ". "
                         + df["leaf_category"].fillna("") + ". " + df["doc_text"].fillna("")).str.lower()
    return df


@cache
def reviews() -> pd.DataFrame:
    cols = ["parent_asin", "rating", "title", "text", "helpful_vote", "verified_purchase"]
    return pd.read_parquet(DATA / "reviews.parquet", columns=cols)


@cache
def reviews_by_product() -> dict[str, pd.DataFrame]:
    return {k: g for k, g in reviews().groupby("parent_asin", sort=False)}


def usd_to_lkr(usd: float | None) -> float | None:
    if usd is None or (isinstance(usd, float) and np.isnan(usd)):
        return None
    return usd * load("retrieval")["currency"]["lkr_per_usd"]


def lkr_to_usd(lkr: float | None) -> float | None:
    return None if lkr is None else lkr / load("retrieval")["currency"]["lkr_per_usd"]
