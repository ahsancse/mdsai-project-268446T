#!/usr/bin/env python
"""Lamaa World study, step 7: recommendations from the store's real catalogue for the Lamaa-style requests.

    python scripts/lamaa/07_catalogue_test.py --judge                 # exhaustive relevance grades (Claude judge)
    python scripts/lamaa/07_catalogue_test.py --score --forms "M2 reader=round_lamaa/parts/m2:M_slm_ret" ...
The catalogue export (configs/lamaa.yaml raw.catalogue: name, category, price in rupees, quantity on hand) stays
outside the repository; products are referred to by row number (p000...). Every request is judged against every
product with the project's relevance rubric (toyrec.eval.judge.SYSTEM), so the grades are complete - no pooling.
Grades go to results/lamaa/catalogue_judgments.jsonl (request id, product row, grade; no product text).

Systems scored on the same grades (top 5; the catalogue has no age labels, so there is no age filter):
  keyword search   BM25 over product name + category with the customer's message as typed (the store search today)
  form-driven      query = the message plus the interests and product-type words of a reader's form (as in the
                   pipeline); BM25 + dense retrieval fused by reciprocal rank; products over the stated budget or
                   out of stock are removed
The reader forms come from run_eval.py --split lamaa (per_query.csv pred_form); 'gold form' is the upper bound for
the reading step. Writes results/lamaa/catalogue_test.csv (NDCG@5, recall@5, share of top-5 over budget or out of
stock, 95% bootstrap CIs) and catalogue_paired.csv (paired tests against the keyword search and the M2 reader).
"""
from __future__ import annotations

import argparse
import ast
import json

import bm25s
import numpy as np
import pandas as pd
import Stemmer

from toyrec import llm
from toyrec.config import RESULTS, ROOT, load, requests_path
from toyrec.eval import metrics
from toyrec.eval.judge import SYSTEM, Grades
from toyrec.eval.stats import bootstrap_ci, paired_test
from toyrec.retrieval.hybrid import rrf

CFG = load("lamaa")
RES = RESULTS / "lamaa"
JUDGMENTS = RES / "catalogue_judgments.jsonl"
K = 5


def catalogue() -> pd.DataFrame:
    df = pd.read_excel(ROOT / CFG["raw"]["catalogue"])
    out = pd.DataFrame({"pid": [f"p{i:03d}" for i in range(len(df))], "name": df["Name"].astype(str).str.strip(),
                        "category": df["Product Category"].fillna("").astype(str), "price": df["Sales Price"].astype(float),
                        "in_stock": df["Quantity On Hand"].fillna(0).astype(float) > 0})
    out["doc"] = out["name"] + " | " + out["category"]
    return out


def requests() -> list[dict]:
    return [json.loads(line) for line in requests_path("lamaa").open()]


def card(r) -> str:
    return (f"[{r.pid}] {r.name} | category: {r.category} | age: not labelled | price: Rs {r.price:,.0f} | "
            f"{'in stock' if r.in_stock else 'OUT OF STOCK'}")


def judge(batch: int = 41) -> None:
    cat, reqs = catalogue(), requests()
    done = {(r["qid"], r["pid"]) for r in map(json.loads, JUDGMENTS.open())} if JUDGMENTS.exists() else set()
    model = load("llm")["judge_model"]
    RES.mkdir(parents=True, exist_ok=True)
    for n, req in enumerate(reqs, 1):
        todo = cat[[(req["id"], p) not in done for p in cat["pid"]]]
        for i in range(0, len(todo), batch):
            chunk = todo.iloc[i:i + batch]
            user = (f"Parent request: \"{req['text']}\"\n\nCandidates:\n" + "\n".join(card(r) for r in chunk.itertuples())
                    + "\n\nReturn a grade for every candidate id.")
            try:
                out, _ = llm.parse(model, SYSTEM, user, Grades, purpose="judge_relevance_lamaa",
                                   effort=load("llm")["effort"]["judge"], max_tokens=4000)
            except llm.LLMFailure as e:
                print(f"{req['id']}: {e} (re-run to retry)")
                continue
            got = {g.id.strip("[]"): g.grade for g in out.grades}
            with JUDGMENTS.open("a") as f:
                for pid in chunk["pid"]:
                    if pid in got:
                        f.write(json.dumps({"qid": req["id"], "pid": pid, "grade": got[pid]}) + "\n")
        if n % 10 == 0:
            print(f"judged {n}/{len(reqs)} requests", flush=True)


class Index:
    def __init__(self, cat: pd.DataFrame):
        self.cat = cat
        self.stem = Stemmer.Stemmer("english")
        self.bm25 = bm25s.BM25(k1=load("retrieval")["bm25"]["k1"], b=load("retrieval")["bm25"]["b"])
        self.bm25.index(bm25s.tokenize(list(cat["doc"]), stopwords="en", stemmer=self.stem, show_progress=False), show_progress=False)
        from sentence_transformers import SentenceTransformer
        self.enc = SentenceTransformer(load("retrieval")["dense"]["model"], device="cpu")
        self.emb = self.enc.encode(list(cat["doc"]), normalize_embeddings=True)

    def keyword(self, query: str) -> np.ndarray:
        toks = bm25s.tokenize([query], stopwords="en", stemmer=self.stem, show_progress=False, return_ids=False)[0]
        scores = self.bm25.get_scores(toks) if toks else np.zeros(len(self.cat))
        return np.argsort(-scores, kind="stable")

    def hybrid(self, query: str) -> np.ndarray:
        kw = self.keyword(query)
        qv = self.enc.encode([load("retrieval")["dense"]["query_prefix"] + query], normalize_embeddings=True)[0]
        dense = np.argsort(-(self.emb @ qv), kind="stable")
        order, _ = rrf(kw, dense)
        return order


def form_query(text: str, form: dict) -> str:
    """As toyrec.pipeline.build_query: the message plus the form's interests and the words of its product type."""
    words = list(form.get("interests") or [])
    if form.get("product_type"):
        words += load("taxonomy")["product_types"][form["product_type"]]
    return (text + " " + " ".join(words)).strip()


def rank(ix: Index, text: str, form: dict | None) -> list[str]:
    cat = ix.cat
    if form is None:                                    # store search today: the message as typed, no filters
        order = ix.keyword(text)
        return list(cat["pid"].iloc[order][:K])
    order = ix.hybrid(form_query(text, form))
    ok = cat["in_stock"].to_numpy().copy()
    if form.get("budget_max_lkr") is not None:
        ok &= cat["price"].to_numpy() <= float(form["budget_max_lkr"])
    return [cat["pid"].iloc[i] for i in order if ok[i]][:K]


def score(forms: list[str]) -> None:
    cat, reqs = catalogue(), requests()
    ix = Index(cat)
    grades: dict[str, dict[str, int]] = {}
    for r in map(json.loads, JUDGMENTS.open()):
        grades.setdefault(r["qid"], {})[r["pid"]] = r["grade"]
    price, stock = dict(zip(cat["pid"], cat["price"], strict=True)), dict(zip(cat["pid"], cat["in_stock"], strict=True))
    systems: dict[str, dict[str, dict | None]] = {"Keyword search on the message": {r["id"]: None for r in reqs},
                                                  "Form-driven, gold form": {r["id"]: r["gold"] for r in reqs}}
    for spec in forms:
        name, src = spec.split("=", 1)
        path, system = src.split(":")
        pq = pd.read_csv(RESULTS / path / "per_query.csv")
        pq = pq[pq["system"] == system]
        systems[f"Form-driven, {name}"] = {r.qid: ast.literal_eval(r.pred_form) for r in pq.itertuples()}
    per, rows = [], []
    for name, fmap in systems.items():
        for req in reqs:
            g = grades.get(req["id"], {})
            top = rank(ix, req["text"], fmap.get(req["id"]) if fmap.get(req["id"]) is not None or name.startswith("Keyword") else {})
            b = req["gold"]["budget_max_lkr"]
            per.append({"system": name, "qid": req["id"], "language": req["difficulty"], "n": len(top),
                        "ndcg@5": metrics.ndcg_at_k(top, g, K), "recall@5": metrics.recall_at_k(top, g, K),
                        "p@5": float(np.mean([g.get(p, 0) >= 1 for p in top])) if top else 0.0,
                        "over_budget@5": float(np.mean([price[p] > b for p in top])) if top and b is not None else np.nan,
                        "out_of_stock@5": float(np.mean([not stock[p] for p in top])) if top else 0.0})
    per = pd.DataFrame(per)
    per.to_csv(RES / "catalogue_per_query.csv", index=False)
    for name, gdf in per.groupby("system", sort=False):
        row = {"system": name, "n": len(gdf)}
        for m in ("ndcg@5", "recall@5", "p@5", "over_budget@5", "out_of_stock@5"):
            v = gdf[m].dropna()
            mean, lo, hi = bootstrap_ci(v)
            row[m], row[m + "_lo"], row[m + "_hi"] = round(mean, 4), round(lo, 4), round(hi, 4)
        for lang in ("singlish", "sinhala", "english"):
            row[f"ndcg@5_{lang}"] = round(float(gdf[gdf["language"] == lang]["ndcg@5"].mean()), 4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(RES / "catalogue_test.csv", index=False)
    tests = []
    names = list(systems)
    for ref in [n for n in ("Keyword search on the message", "Form-driven, M2 reader") if n in names]:
        a = per[per["system"] == ref].set_index("qid")["ndcg@5"]
        for name in names:
            if name != ref:
                b2 = per[per["system"] == name].set_index("qid")["ndcg@5"].reindex(a.index)
                tests.append({"ref": ref, "system": name, "metric": "ndcg@5", **paired_test(a, b2)})
    pd.DataFrame(tests).round(4).to_csv(RES / "catalogue_paired.csv", index=False)
    rel = pd.Series({q: sum(v >= 1 for v in g.values()) for q, g in grades.items()})
    (RES / "catalogue_stats.json").write_text(json.dumps({
        "products": len(cat), "in_stock": int(cat["in_stock"].sum()), "categories": int(cat["category"].nunique()),
        "price_median_lkr": float(cat["price"].median()), "requests": len(reqs), "judged_pairs": int(sum(len(g) for g in grades.values())),
        "relevant_per_request_median": float(rel.median()), "requests_with_no_relevant_product": int((rel == 0).sum()),
        "grade_share": {str(k): round(float(v), 4) for k, v in pd.Series([x for g in grades.values() for x in g.values()]).value_counts(normalize=True).sort_index().items()}}, indent=1) + "\n")
    print(pd.DataFrame(rows)[["system", "ndcg@5", "ndcg@5_lo", "ndcg@5_hi", "recall@5", "over_budget@5", "out_of_stock@5",
                              "ndcg@5_singlish", "ndcg@5_sinhala", "ndcg@5_english"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--judge", action="store_true")
    g.add_argument("--score", action="store_true")
    ap.add_argument("--forms", nargs="*", default=[], help='reader forms as "Name=round/path:SYSTEM"')
    args = ap.parse_args()
    judge() if args.judge else score(args.forms)


if __name__ == "__main__":
    main()
