#!/usr/bin/env python
"""Build the Sri Lankan local-context dataset (data/local/): a model of what the research dataset would look like if
the store had its own product, review and request data. Same tables and columns as the Amazon research dataset
(data/amazon/processed/), so the whole pipeline runs on it with TOYREC_DATASET=local.

    python scripts/local_data/build_local_dataset.py profile      # language profile of real customer messages
    python scripts/local_data/build_local_dataset.py catalogue    # enrich the real catalogue, add local-market products
    python scripts/local_data/build_local_dataset.py reviews [--shard i/n]
    python scripts/local_data/build_local_dataset.py build        # parquet tables + statistics

What is real and what is modelled
- Real, used as a basis only: (a) the store's catalogue export (product names, categories, prices in rupees; outside
  the repository) and (b) the store's WhatsApp chats, from which ONLY aggregate language statistics are taken - the
  share of Sinhala script / Singlish / English, message length, and words and word pairs that occur in many different
  conversations. No customer message is copied into the dataset, shown to a model or evaluated.
- Modelled (written by Claude Opus 5.5 from seeded plans; every call through toyrec.llm.parse): the attributes the
  catalogue export lacks (age range, features, description, batteries, pieces, Amazon-style categories), further
  products typical of Sri Lankan toy retail, and customer reviews in the customers' languages. The modelled
  attributes of real products are plausible assumptions, not the store's specifications.
Distributions follow the Amazon research subset where it matters for the method: 15-20 reviews per product and the
same star-rating shares; the language mix of the reviews follows the language profile. Seed 42.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from toyrec import llm
from toyrec.config import RESULTS, ROOT, load

SEED = 42
MODEL = "claude-opus-5-5"
OUT = ROOT / "data" / "local"
INTERIM = OUT / "interim"
PROFILE = OUT / "style_profile.json"
N_SYNTHETIC = 480
# Amazon-style subcategories (configs/taxonomy.yaml maps them to the preference form's product types)
SUBCATS = ["Preschool", "Toy Figures & Playsets", "Games & Accessories", "Dolls & Accessories", "Sports & Outdoor Play",
           "Building Toys", "Arts & Crafts", "Baby & Toddler Toys", "Learning & Education", "Puzzles",
           "Dress Up & Pretend Play", "Stuffed Animals & Plush Toys", "Remote & App Controlled Vehicles & Parts",
           "STEM Toys", "Kids' Electronics", "Vehicles", "Tricycles, Scooters & Wagons", "Novelty & Gag Toys"]
Subcat = Literal[tuple(SUBCATS)]          # type: ignore[valid-type]
# plan for the added products: (subcategory, how many) - broad cover of what Sri Lankan toy shops sell
PLAN = {"Preschool": 50, "Toy Figures & Playsets": 30, "Games & Accessories": 36, "Dolls & Accessories": 36,
        "Sports & Outdoor Play": 36, "Building Toys": 36, "Arts & Crafts": 34, "Baby & Toddler Toys": 36,
        "Learning & Education": 34, "Puzzles": 28, "Dress Up & Pretend Play": 28, "Stuffed Animals & Plush Toys": 28,
        "Remote & App Controlled Vehicles & Parts": 16, "STEM Toys": 22, "Kids' Electronics": 12, "Vehicles": 10,
        "Tricycles, Scooters & Wagons": 8}
AGE_BANDS = [("0-1", .10), ("1-3", .22), ("3-5", .28), ("5-8", .24), ("8-12", .16)]
PRICE_BANDS = [("under Rs 1,500", .22), ("Rs 1,500-4,000", .34), ("Rs 4,000-10,000", .27), ("Rs 10,000-30,000", .13),
               ("over Rs 30,000", .04)]
RATING_SHARE = {1: .064, 2: .042, 3: .079, 4: .141, 5: .674}      # Amazon research subset (data/amazon/processed/reviews.parquet)


class Product(BaseModel):
    id: str
    title: str
    brand: str
    subcategory: Subcat
    leaf_category: str
    price_lkr: float
    age_min_years: float
    age_max_years: float | None
    batteries_required: Literal["Yes", "No"] | None
    number_of_pieces: int | None
    features: list[str]
    description: str


class Products(BaseModel):
    items: list[Product]


class Review(BaseModel):
    n: int
    title: str
    text: str


class Reviews(BaseModel):
    items: list[Review]


# ----------------------------------------------------------------------------------------------- language profile
def profile() -> None:
    """Aggregate language statistics of the customers' own messages (local chat export, already anonymised by
    scripts/lamaa/01_parse_chats.py). Only counts leave this function: words and word pairs are kept when they occur
    in at least 5 different conversations, which removes names, addresses and anything personal."""
    msgs = [json.loads(line) for line in (ROOT / "data" / "lamaa" / "messages.jsonl").open()]
    cust = [m for m in msgs if m["who"] == "customer" and m["kind"] == "text" and not m["ad_default"] and not m["pii"]]
    tok = re.compile(r"[a-z]+|[඀-෿]+")
    words, pairs, lens = Counter(), Counter(), []
    for conv in {m["conv"] for m in cust}:
        w_seen, p_seen = set(), set()
        for m in (x for x in cust if x["conv"] == conv):
            t = [w for w in tok.findall(re.sub(r"<[^>]*>", " ", m["text"].lower())) if w not in ("omitted", "image")]
            lens.append(len(m["text"].split()))
            w_seen |= set(t)
            p_seen |= {" ".join(t[i:i + 2]) for i in range(len(t) - 1)}
        words.update(w_seen)
        pairs.update(p_seen)
    script = Counter(m["script"] for m in cust)
    n = len(cust)
    lens.sort()
    out = {"source": "aggregate statistics of the store's customer messages; no message text",
           "conversations": len({m["conv"] for m in cust}), "messages": n,
           "script_share": {k: round(v / n, 4) for k, v in script.most_common()},
           "words_per_message": {"p25": lens[n // 4], "median": lens[n // 2], "p75": lens[3 * n // 4], "p95": lens[int(n * .95)]},
           "frequent_words": [w for w, c in words.most_common(400) if c >= 5 and len(w) > 1],
           "frequent_word_pairs": [w for w, c in pairs.most_common(300) if c >= 5]}
    OUT.mkdir(parents=True, exist_ok=True)
    PROFILE.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("frequent")}, indent=1))
    print(len(out["frequent_words"]), "frequent words;", len(out["frequent_word_pairs"]), "frequent word pairs")


def style_text() -> str:
    p = json.loads(PROFILE.read_text())
    latin = [w for w in p["frequent_words"] if w.isascii()][:120]
    sinh = [w for w in p["frequent_words"] if not w.isascii()][:40]
    return ("How this store's customers write (statistics of real messages):\n"
            f"- Words used often, Latin letters (Singlish and English mixed): {', '.join(latin)}\n"
            f"- Words used often, Sinhala script: {', '.join(sinh)}\n"
            f"- Common word pairs: {', '.join(p['frequent_word_pairs'][:60])}\n"
            "- Singlish = Sinhala in Latin letters with loose, inconsistent spelling, mixed with English product words; "
            "little punctuation; numbers as digits; short sentences.")


# ----------------------------------------------------------------------------------------------- catalogue
ENRICH_SYSTEM = """You complete product records for the catalogue of a Sri Lankan toy store. For each product you get \
its real title, the store's category and its price in rupees. Add the attributes a full product page would have, \
choosing values that are plausible for exactly this kind of product and consistent with its title and price:
- brand: the brand in the title, else "Generic".
- subcategory: the closest one from the allowed list; leaf_category: a short specific category (2-4 words).
- age_min_years / age_max_years: the recommended age range in years (0.5 = 6 months); max null if "and up".
- batteries_required: "Yes" (incl. rechargeable or battery-operated), "No", or null if it cannot be told.
- number_of_pieces: only for sets with a countable number of pieces stated or obvious, else null.
- features: 3-5 short factual bullet sentences a seller would list (size, material, what is in the box, functions, \
  safety notes such as small parts). Do not contradict the title. Do not invent awards or certifications.
- description: 2-4 plain sentences.
Keep the title exactly as given. Return one record per id."""
SYNTH_SYSTEM = """You write product records for a model catalogue of a Sri Lankan online toy store: the kinds of toys \
sold in toy shops and online stores in Sri Lanka (mostly imported, some local), with realistic prices in Sri Lankan \
rupees. For each slot (subcategory, age band, price band) invent ONE distinct, realistic product and give a full record:
- title: an English listing title of 4-14 words, in the style of local online listings (key specs in the title).
- brand: a plausible brand or "Generic"; do not use the names of real premium brands for cheap items.
- leaf_category: a short specific category (2-4 words).
- price_lkr inside the price band; age_min_years inside the age band; age_max_years or null.
- batteries_required, number_of_pieces, features (3-5 short factual bullets incl. size or contents and any safety \
  note such as small parts), description (2-4 plain sentences).
Products in one batch must differ clearly from each other and from these existing titles:
{existing}
Return one record per slot id."""


def read_jsonl(p) -> list[dict]:
    return [json.loads(line) for line in p.open()] if p.exists() else []


def catalogue(shard: int = 0, shards: int = 1) -> None:
    """Shards (--shard i/n) take every n-th batch, so several can run at once; each re-reads the file before a batch
    (to know the titles written so far) and appends whole lines."""
    INTERIM.mkdir(parents=True, exist_ok=True)
    path = INTERIM / "products.jsonl"
    done = {r["id"]: r for r in read_jsonl(path)}
    real = pd.read_excel(ROOT / load("lamaa")["raw"]["catalogue"])
    real = real.drop_duplicates("Name").reset_index(drop=True)
    todo = [{"id": f"LK{i + 1:06d}", "title": str(r["Name"]).strip(), "store_category": str(r["Product Category"]),
             "price_lkr": float(r["Sales Price"]), "in_stock": bool(r["Quantity On Hand"] > 0)} for i, r in real.iterrows()]
    stock = {t["id"]: t["in_stock"] for t in todo}
    for i in range(0, len(todo), 12):
        if (i // 12) % shards != shard:
            continue
        done = {r["id"]: r for r in read_jsonl(path)}
        batch = [t for t in todo[i:i + 12] if t["id"] not in done]
        if not batch:
            continue
        out, _ = llm.parse(MODEL, ENRICH_SYSTEM, "Allowed subcategories: " + "; ".join(SUBCATS) + "\n\nProducts:\n"
                           + json.dumps([{k: v for k, v in b.items() if k != "in_stock"} for b in batch], indent=1, ensure_ascii=False),
                           Products, purpose="local_catalogue", effort="low", max_tokens=8000)
        got = {x.id: x for x in out.items}
        with path.open("a") as f:
            for b in batch:
                if b["id"] in got:
                    rec = got[b["id"]].model_dump() | {"title": b["title"], "price_lkr": b["price_lkr"], "source": "store catalogue, attributes modelled",
                                                       "in_stock": stock[b["id"]]}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"shard {shard}: enriched {min(i + 12, len(todo))}/{len(todo)}", flush=True)
    # added products: a seeded plan of slots
    rng = random.Random(SEED)
    slots = []
    for sub, k in PLAN.items():
        ages = rng.choices([a for a, _ in AGE_BANDS], [w for _, w in AGE_BANDS], k=k)
        prices = rng.choices([p for p, _ in PRICE_BANDS], [w for _, w in PRICE_BANDS], k=k)
        slots += [{"subcategory": sub, "age_band_years": a, "price_band": p} for a, p in zip(ages, prices, strict=True)]
    rng.shuffle(slots)
    for j, s in enumerate(slots[:N_SYNTHETIC]):
        s["id"] = f"LK{len(todo) + j + 1:06d}"
    slots = slots[:N_SYNTHETIC]
    for i in range(0, len(slots), 10):
        if (i // 10) % shards != shard:
            continue
        done = {r["id"]: r for r in read_jsonl(path)}
        batch = [s for s in slots[i:i + 10] if s["id"] not in done]
        if not batch:
            continue
        same = {s["subcategory"] for s in batch}
        existing = [r["title"] for r in done.values() if r["subcategory"] in same][-60:]
        try:
            out, _ = llm.parse(MODEL, SYNTH_SYSTEM.format(existing="\n".join(f"- {t}" for t in existing) or "- (none yet)"),
                               "Slots:\n" + json.dumps(batch, indent=1), Products, purpose="local_catalogue", effort="low",
                               max_tokens=8000)
        except llm.LLMFailure as e:
            print(f"batch {i // 10}: {e} (re-run to retry)")
            continue
        got = {x.id: x for x in out.items}
        with path.open("a") as f:
            for b in batch:
                if b["id"] in got:
                    rec = got[b["id"]].model_dump() | {"subcategory": b["subcategory"], "source": "modelled local-market product",
                                                       "in_stock": rng.random() < 0.87}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"shard {shard}: added {min(i + 10, len(slots))}/{len(slots)}", flush=True)
    print(f"shard {shard} done:", len(read_jsonl(path)), "products ->", path)


# ----------------------------------------------------------------------------------------------- reviews
REVIEW_SYSTEM = """You write customer reviews for a product page of a Sri Lankan online toy store, as different real \
buyers (parents, grandparents, relatives) would write them after receiving the toy. You get the product record and a \
list of review slots; each slot fixes the star rating, the language and the length. Write one review per slot.

{style}

Rules:
- Language per slot: "singlish" (Sinhala in Latin letters mixed with English product words), "sinhala" (Sinhala \
  script; product words may stay in English), "english" (simple Sri Lankan English), "mixed" (Sinhala script and \
  Latin-letter words in one review).
- Content must fit this exact product and the rating: who it was bought for and the child's age, what the child did \
  with it, build quality, size, battery or charging, whether it matches the listing, delivery and packaging, value \
  for the price. Use the product's facts correctly (do not contradict the record); buyers may add their own \
  experience (battery lasted about an hour, a wheel came loose). Low ratings describe a concrete problem.
- Different buyers: vary what they talk about, their wording and spelling; some reviews are only a few words.
- title: 1-5 words in the review's language. No emojis in more than one review per product. No names of people."""


def plan_reviews(pid: str, rng: random.Random, lang_share: dict[str, float]) -> list[dict]:
    """Slots of one product: 15-20 reviews; ratings drawn around a product-level quality so averages differ between
    products while the overall star shares follow the Amazon research subset."""
    n = rng.randint(15, 20)
    tilt = rng.choice([-1, 0, 0, 0, 0, 1, 1])                 # most products good, some mixed
    w = {r: s * (2.2 if (tilt < 0 and r <= 3) else 0.45 if (tilt > 0 and r <= 3) else 1.0) for r, s in RATING_SHARE.items()}
    ratings = rng.choices(list(w), list(w.values()), k=n)
    langs = rng.choices(list(lang_share), list(lang_share.values()), k=n)
    lengths = rng.choices(["3-8 words", "10-25 words", "30-60 words"], [.35, .45, .20], k=n)
    return [{"n": i + 1, "stars": r, "language": lg, "length": ln} for i, (r, lg, ln) in enumerate(zip(ratings, langs, lengths, strict=True))]


def language_share() -> dict[str, float]:
    """Review languages follow the scripts customers actually use: Latin-letter messages are split between Singlish and
    English 60:40 (the store's chats are mostly Singlish), Sinhala script and mixed script keep their shares."""
    s = json.loads(PROFILE.read_text())["script_share"]
    latin, sinh, mixed = s.get("latin", 0), s.get("sinhala", 0), s.get("mixed", 0)
    tot = latin + sinh + mixed
    return {"singlish": round(latin * .6 / tot, 4), "english": round(latin * .4 / tot, 4), "sinhala": round(sinh / tot, 4),
            "mixed": round(mixed / tot, 4)}


def reviews(shard: int, shards: int) -> None:
    prods = read_jsonl(INTERIM / "products.jsonl")
    path = INTERIM / "reviews.jsonl"
    done = {r["parent_asin"] for r in read_jsonl(path)}
    share = language_share()
    system = REVIEW_SYSTEM.format(style=style_text())
    for k, p in enumerate(prods):
        if k % shards != shard or p["id"] in done:
            continue
        rng = random.Random(f"{SEED}:{p['id']}")
        slots = plan_reviews(p["id"], rng, share)
        rec = {x: p[x] for x in ("title", "brand", "subcategory", "leaf_category", "price_lkr", "age_min_years", "age_max_years",
                                 "batteries_required", "number_of_pieces", "features", "description")}
        try:
            out, _ = llm.parse(MODEL, system, "Product:\n" + json.dumps(rec, ensure_ascii=False) + "\n\nReview slots:\n"
                               + json.dumps(slots), Reviews, purpose="local_reviews", effort="low", max_tokens=6000)
        except llm.LLMFailure as e:
            print(f"{p['id']}: {e} (re-run to retry)")
            continue
        got = {x.n: x for x in out.items}
        rows = []
        for s in slots:
            if s["n"] in got and got[s["n"]].text.strip():
                rid = hashlib.md5(f"{p['id']}:{s['n']}".encode()).hexdigest()
                day = pd.Timestamp("2025-01-01") + pd.Timedelta(days=rng.randint(0, 690))
                rows.append({"review_id": rid, "user_id": "U" + hashlib.md5(f"u:{rid}".encode()).hexdigest()[:14].upper(),
                             "parent_asin": p["id"], "asin": p["id"], "rating": float(s["stars"]),
                             "title": got[s["n"]].title.strip(), "text": " ".join(got[s["n"]].text.split()),
                             "language": s["language"], "date": str(day.date()),
                             "helpful_vote": rng.choices([0, 1, 2, 3, 5, 8, 14], [.56, .2, .1, .06, .04, .03, .01])[0],
                             "verified_purchase": rng.random() < 0.8})
        if len(rows) < 12:
            print(f"{p['id']}: only {len(rows)} reviews returned - skipped (re-run to retry)")
            continue
        with path.open("a") as f:                         # one write per product: whole products only
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        if k % 40 == shard:
            print(f"shard {shard}: product {k + 1}/{len(prods)}", flush=True)


# ----------------------------------------------------------------------------------------------- tables
def build() -> None:
    prods, revs = read_jsonl(INTERIM / "products.jsonl"), pd.DataFrame(read_jsonl(INTERIM / "reviews.jsonl"))
    have = set(revs["parent_asin"])
    rate = load("retrieval")["currency"]["lkr_per_usd"]
    rng = random.Random(SEED)
    rows = []
    for p in prods:
        if p["id"] not in have:
            continue
        r = revs[revs["parent_asin"] == p["id"]]
        feats, desc = " ".join(p["features"]), p["description"]
        rows.append({"parent_asin": p["id"], "title": p["title"], "subcategory": p["subcategory"], "leaf_category": p["leaf_category"],
                     "brand": p["brand"],
                     "price": round(p["price_lkr"] / rate, 4),            # the pipeline converts back with the same rate
                     "average_rating": round(float(r["rating"].mean()), 1), "rating_number": len(r) + rng.randint(0, 180),
                     "age_min_years": float(p["age_min_years"]), "age_max_years": p["age_max_years"],
                     "batteries_required": p["batteries_required"], "number_of_pieces": p["number_of_pieces"],
                     "doc_text": f"{p['title']}. {feats} {desc}", "features_text": feats, "description_text": desc,
                     "price_lkr": p["price_lkr"], "in_stock": p["in_stock"], "source": p["source"]})
    pdf = pd.DataFrame(rows)
    pdf["age_max_years"] = pdf["age_max_years"].astype(float)
    pdf["number_of_pieces"] = pdf["number_of_pieces"].astype(float)
    revs = revs[revs["parent_asin"].isin(set(pdf["parent_asin"]))].copy()
    revs["rating"] = revs["rating"].astype("float32")
    revs["text_chars"] = revs["text"].str.len()
    revs["date"] = pd.to_datetime(revs["date"])
    revs["timestamp"] = (revs["date"].astype("int64") // 1_000_000).astype("int64")
    revs["helpful_vote"] = revs["helpful_vote"].astype("int32")
    (OUT / "processed").mkdir(parents=True, exist_ok=True)
    pdf.to_parquet(OUT / "processed" / "products.parquet", index=False)
    revs.to_parquet(OUT / "processed" / "reviews.parquet", index=False)
    stats = {"products": len(pdf), "by_source": pdf["source"].value_counts().to_dict(),
             "subcategories": pdf["subcategory"].value_counts().to_dict(),
             "price_lkr": {k: float(v) for k, v in pdf["price_lkr"].describe().round(0).items()},
             "age_min_years": {k: float(v) for k, v in pdf["age_min_years"].describe().round(2).items()},
             "in_stock": int(pdf["in_stock"].sum()), "reviews": len(revs),
             "reviews_per_product": {k: float(v) for k, v in revs.groupby("parent_asin").size().describe().round(1).items()},
             "rating_share": {str(int(k)): round(float(v), 4) for k, v in revs["rating"].value_counts(normalize=True).sort_index().items()},
             "review_language_share": {k: round(float(v), 4) for k, v in revs["language"].value_counts(normalize=True).items()},
             "review_chars": {k: float(v) for k, v in revs["text_chars"].describe().round(0).items()},
             "generator": MODEL, "seed": SEED}
    (OUT / "processed" / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    (RESULTS / "local").mkdir(parents=True, exist_ok=True)
    (RESULTS / "local" / "dataset_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["profile", "catalogue", "reviews", "build"])
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    if args.step == "profile":
        profile()
    elif args.step == "catalogue":
        catalogue(*map(int, args.shard.split("/")))
    elif args.step == "reviews":
        reviews(*map(int, args.shard.split("/")))
    else:
        build()


if __name__ == "__main__":
    main()
