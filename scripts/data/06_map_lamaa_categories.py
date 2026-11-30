#!/usr/bin/env python
"""Step 06 - Link the research catalogue to Lamaa World's store categories (lamaaworld.lk).
Adds a `lamaa_category` label to each product using category paths and title keywords, writes
data/amazon/processed/products_lamaa_map.csv and lamaa_category_counts.json (used in the proposal figure)."""
import json
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[2]; P = ROOT / "data/amazon/processed/products.parquet"
RULES = {  # order matters: first match wins
    "RC & Hobby": "lower(title) similar to '.*(remote control|rc |r/c|radio control|drone|quadcopter|helicopter|robot).*' or list_contains(category_path,'Remote & App Controlled Vehicles & Parts') or list_contains(category_path,'Robots')",
    "Ride-On Toys": "lower(title) similar to '.*(ride[- ]on|balance bike|tricycle|scooter|electric car for kids|kids jeep).*' or list_contains(category_path,'Ride-On Toys') or list_contains(category_path,'Tricycles, Scooters & Wagons')",
    "Model Cars": "lower(title) similar to '.*(die[- ]?cast|1:24|1:32|1:18|1:64|model car|hot wheels|matchbox).*' or list_contains(category_path,'Die-Cast Vehicles')",
    "Train Sets": "lower(title) similar to '.*(train set|train track|railway|locomotive).*' or list_contains(category_path,'Trains & Accessories') or list_contains(category_path,'Train Sets')",
    "Kids Learning Products": "list_contains(category_path,'Learning & Education') or list_contains(category_path,'STEM Toys') or lower(title) similar to '.*(learning|educational|stem|montessori|alphabet|flash card|counting|math|science kit).*'",
    "Toys & Playtime": "list_contains(category_path,'Dolls & Accessories') or list_contains(category_path,'Dress Up & Pretend Play') or list_contains(category_path,'Stuffed Animals & Plush Toys') or lower(title) similar to '.*(doll|kitchen set|doctor kit|play set|playset|plush).*'",
}
case = "case " + " ".join(f"when ({v}) then '{k}'" for k, v in RULES.items()) + " else 'Other toy types (not yet sold by Lamaa World)' end"
con = duckdb.connect()
con.execute(f"create table m as select parent_asin, title, subcategory, price, age_min_years, {case} as lamaa_category from read_parquet('{P}')")
counts = {r[0]: r[1] for r in con.sql("select lamaa_category, count(*) from m group by 1 order by 2 desc").fetchall()}
con.sql("copy m to '" + str(ROOT / "data/amazon/processed/products_lamaa_map.csv") + "' (header, delimiter ',')")
total = sum(counts.values()); matched = total - counts.get("Other toy types (not yet sold by Lamaa World)", 0)
out = {"counts": counts, "total_products": total, "matched_products": matched, "matched_share": round(matched / total, 3),
       "lamaa_world_categories_source": "https://lamaaworld.lk/ (Kids Learning Products, MODEL CARS, RC & Hobby, Ride-On Toys, Tolo cars, Toys & playtime, Train set)"}
json.dump(out, open(ROOT / "data/amazon/processed/lamaa_category_counts.json", "w"), indent=2)
print(json.dumps(out, indent=2))
