#!/usr/bin/env python
"""Lamaa World study, step 5: baselines for intent classification of real customer messages (no language model).

    python scripts/lamaa/05_intent_baselines.py
Majority class; keyword rules (toyrec.lamaa_eval.RULES); logistic regression on character and word n-grams (TF-IDF),
with and without the previous message as context. The regularisation strength C is chosen on the validation split,
then the model is refitted on train and scored once on the test split. Writes results/lamaa/intent_baselines.csv
(test scores with CIs clustered by conversation), intent_subsets.csv (by language; strings seen / not seen in
training) and results/lamaa/preds/<system>.csv (message id, gold, prediction - no text).
"""
from __future__ import annotations

from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from toyrec.config import RESULTS, load
from toyrec.lamaa_eval import keyword_intent, load_split, macro_f1, score, with_context

RES = RESULTS / "lamaa"
SEED = load("lamaa")["seed"]


def tfidf_lr(c: float):
    feats = make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True, min_df=1),
                       TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                       token_pattern=r"(?u)\b\w+\b|<[A-Z_]+>"))
    return make_pipeline(feats, LogisticRegression(C=c, max_iter=3000, class_weight="balanced", random_state=SEED))


def subsets(rows: list[dict], train_texts: set[str]) -> dict[str, list[int]]:
    out = {"all": list(range(len(rows)))}
    for lang in ("singlish", "english", "sinhala", "mixed"):
        out[f"language={lang}"] = [i for i, r in enumerate(rows) if r["language"] == lang]
    out["string seen in training"] = [i for i, r in enumerate(rows) if r["text"].lower() in train_texts]
    out["string not seen in training"] = [i for i, r in enumerate(rows) if r["text"].lower() not in train_texts]
    return out


def main():
    train, valid, test = load_split("train"), load_split("valid"), load_split("test")
    labels = sorted({r["intent"] for r in train + valid + test})
    gold = [r["intent"] for r in test]
    preds: dict[str, list[str]] = {}
    preds["Majority class"] = [Counter(r["intent"] for r in train).most_common(1)[0][0]] * len(test)
    preds["Keyword rules"] = [keyword_intent(r["text"]) for r in test]
    chosen = {}
    for name, turns in (("TF-IDF n-grams + logistic regression", 0), ("TF-IDF n-grams + logistic regression, with context", 1)):
        def x(rows, turns=turns):
            return [with_context(r, turns) if turns else r["text"] for r in rows]
        best = max((macro_f1([r["intent"] for r in valid], list(tfidf_lr(c).fit(x(train), [r["intent"] for r in train]).predict(x(valid))),
                             labels), c) for c in (0.3, 1, 3, 10, 30))
        chosen[name] = {"C": best[1], "valid_macro_f1": round(best[0], 4)}
        model = tfidf_lr(best[1]).fit(x(train), [r["intent"] for r in train])       # train only: valid stays for selection
        preds[name] = list(model.predict(x(test)))
    rows, sub_rows = [], []
    train_texts = {r["text"].lower() for r in train}
    (RES / "preds").mkdir(parents=True, exist_ok=True)
    for name, p in preds.items():
        rows.append({"system": name, **score(test, p), **chosen.get(name, {})})
        for sub, idx in subsets(test, train_texts).items():
            if len(idx) >= 10:
                g, q = [gold[i] for i in idx], [p[i] for i in idx]
                sub_rows.append({"system": name, "subset": sub, "n": len(idx),
                                 "accuracy": sum(a == b for a, b in zip(g, q, strict=True)) / len(idx),
                                 "macro_f1": macro_f1(g, q, sorted(set(g)))})
        slug = name.lower().replace(" ", "_").replace(",", "").replace("+", "plus").replace("-", "")
        pd.DataFrame({"id": [r["id"] for r in test], "gold": gold, "pred": p}).to_csv(RES / "preds" / f"{slug}.csv", index=False)
    pd.DataFrame(rows).round(4).to_csv(RES / "intent_baselines.csv", index=False)
    pd.DataFrame(sub_rows).round(4).to_csv(RES / "intent_subsets.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"train {len(train)}, valid {len(valid)}, test {len(test)} usable messages; {len(labels)} intents")


if __name__ == "__main__":
    main()
