#!/usr/bin/env python
"""System test of the running chat assistant through its HTTP API (final/chat-system).

    final/chat-system/run_chat.sh &                                   # start the system first
    python scripts/evaluation/system_eval.py [--url http://127.0.0.1:8000] [--split lamaa]

Parts (each writes a file under results/system/<system>/):
  requests       every request of an evaluation split, one conversation each: reading score, NDCG@10 and constraint
                 violations on the cached judgments, latency by stage, tokens, share of explanations in the model's
                 own words; parity of the served ranking with the offline evaluation run of the same system
  conversations  scripted multi-turn conversations (eval/system/conversations.json): is the form right after each turn
  robustness     the 13 stress cases of scripts/evaluation/stress_test.py through the API, plus malformed HTTP bodies
  concurrency    a burst of simultaneous requests: all answered, in turn
  sustained      (on request) requests one after another for --sustained-s seconds: throughput, latency, no errors
summary.json holds the headline numbers of all parts; nothing here calls a cloud model.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx2 as httpx
import numpy as np
import pandas as pd

from toyrec.catalog import products, usd_to_lkr
from toyrec.config import EVAL, RESULTS, ROOT, requests_path
from toyrec.eval import judge, metrics
from toyrec.eval.stats import bootstrap_ci
from toyrec.extract.schema import PreferenceForm

OFFLINE = {"lamaa": "round_local/final", "lamaa2": "round_10/confirm", "test": "round_test/final", "dev": "round_6/stage_c"}
K = 10


def post(client: httpx.Client, url: str, message: str, sid: str | None = None) -> tuple[int, dict, float]:
    t0 = time.perf_counter()
    r = client.post(url + "/api/chat", json={"session_id": sid, "message": message})
    return r.status_code, r.json(), time.perf_counter() - t0


def pctl(x, q) -> float:
    return round(float(np.percentile(np.asarray(x, dtype=float), q)), 3)


def ci(x) -> list[float]:
    m, lo, hi = bootstrap_ci(np.asarray(x, dtype=float))
    return [round(float(m), 4), round(float(lo), 4), round(float(hi), 4)]


def part_requests(client, url, split: str, system: str, out: Path) -> dict:
    reqs = [json.loads(line) for line in requests_path(split).open()]
    qrels = judge.load_judgments(reqs)
    rows = []
    for q in reqs:
        code, r, wall = post(client, url, q["text"])
        row = {"qid": q["id"], "group": q.get("difficulty"), "http": code, "type": r.get("type"), "wall_s": round(wall, 3),
               "message_kind": "age" if str(r.get("message", "")).startswith("How old is the child") else None}
        if "read" in r:                                      # the reader's form, also when no recommendation followed
            row.update({f"form_{k}": v for k, v in metrics.form_scores(r["read"], q["gold"]).items()})
        if r.get("type") == "recommendation":
            ranked, rel = r["ranked"], qrels.get(q["id"], {})
            row.update({"ranked": json.dumps(ranked), "read": json.dumps(r["read"]), **{k: v for k, v in r["timings"].items()},
                        "ndcg@10": metrics.ndcg_at_k(ranked, rel, K), "unjudged@10": float(np.mean([a not in rel for a in ranked[:K]])) if ranked else 0.0,
                        "local_tokens": sum(v for k, v in r["tokens"].items() if k != "cloud"), "cloud_tokens": r["tokens"]["cloud"],
                        "own_text": sum(bool(p["own_text"]) for p in r["products"]), "explanations": len(r["products"]),
                        "relaxed": r["relaxed"], "reader_fallback": r["reader_fallback"]})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"requests_{split}.csv", index=False)
    ok = df[df["type"] == "recommendation"]
    s = {"split": split, "n": len(df), "http_200": int((df["http"] == 200).sum()), "recommendations": len(ok),
         "asked_for_age": int((df["message_kind"] == "age").sum()), "asked_other": int(((df["type"] != "recommendation") & (df["message_kind"] != "age")).sum()),
         "gold_form_has_no_age": int(sum(q["gold"]["child_age_years"] is None for q in reqs)),
         "ndcg@10_recommended_only": ci(ok["ndcg@10"]),
         "form_score5": ci(df["form_score5"].dropna()), "form_scored": int(df["form_score5"].notna().sum()), "ndcg@10": ci(ok["ndcg@10"].tolist() + [0.0] * (len(df) - len(ok))),
         "unjudged@10": round(float(ok["unjudged@10"].mean()), 4),
         "latency_s": {c: {"p50": pctl(ok[c], 50), "p95": pctl(ok[c], 95), "max": pctl(ok[c], 100)}
                       for c in ("extract_s", "retrieve_s", "explain_s", "total_s", "wall_s")},
         "local_tokens_mean": round(float(ok["local_tokens"].mean()), 1), "cloud_tokens_total": int(ok["cloud_tokens"].sum()),
         "own_text_share": round(float(ok["own_text"].sum() / max(ok["explanations"].sum(), 1)), 4),
         "reader_fallbacks": int(ok["reader_fallback"].sum()), "relaxed": int(ok["relaxed"].sum())}
    if "group" in ok and ok["group"].notna().any():
        s["form_score5_by_group"] = {g: round(float(v), 4) for g, v in df.groupby("group")["form_score5"].mean().items()}
    off = RESULTS / OFFLINE.get(split, "") / "runs.json"
    if off.exists() and system in json.loads(off.read_text()):          # parity with the offline evaluation run
        runs = json.loads(off.read_text())[system]
        pq = pd.read_csv(off.parent / "per_query.csv")
        pq = pq[pq.system == system].set_index("qid")
        same_rank = [json.loads(r.ranked) == runs.get(r.qid) for r in ok.itertuples()]
        same_top3 = [json.loads(r.ranked)[:3] == (runs.get(r.qid) or [])[:3] for r in ok.itertuples()]
        same_form = [json.loads(r.read) == ast.literal_eval(pq.loc[r.qid, "pred_form"]) for r in ok.itertuples() if r.qid in pq.index]
        s["parity_with_offline_run"] = {"offline": str(off.parent.relative_to(ROOT)), "identical_form": round(float(np.mean(same_form)), 4),
                                        "identical_top10": round(float(np.mean(same_rank)), 4), "identical_top3": round(float(np.mean(same_top3)), 4),
                                        "offline_ndcg@10": round(float(pq["ndcg@10"].mean()), 4), "offline_form_score5": round(float(pq["form_score5"].mean()), 4)}
    return s


def holds(form: dict, expect: dict) -> bool:
    for k, v in expect.items():
        got = form.get(k)
        if k == "avoid":
            if sorted(got or []) != sorted(v):
                return False
        elif isinstance(v, (int, float)):
            if got is None or abs(float(got) - float(v)) > 1e-6:
                return False
        elif got != v:
            return False
    return True


def answer_value(want: str, shown_ids: list[str], page_ids: list[str]) -> str | None:
    """The string a follow-up answer must contain: a literal, or the catalogue value of toy number N as shown
    ({price:N}, {age:N}, {rating:N}, {title:N}; {cheapest_price} = the lowest listed price of the toys last shown)."""
    from toyrec.explain import evidence
    m = re.fullmatch(r"\{(price|age|rating|title):(\d+)\}", want)
    if m:
        n = int(m.group(2))
        if n > len(shown_ids):
            return None
        f = evidence.facts(shown_ids[n - 1])
        v = f[m.group(1)]
        return None if v is None else (v.replace(" years", "") if m.group(1) == "age" else v[:40] if m.group(1) == "title" else v)
    if want == "{cheapest_price}":
        priced = [f["price"] for f in map(evidence.facts, page_ids) if f["price"]]
        return min(priced, key=lambda v: float(re.sub(r"[^\d.]", "", v))) if priced else None
    return want


def part_conversations(client, url, out: Path) -> dict:
    spec = json.loads((EVAL / "system" / "conversations.json").read_text())["conversations"]
    cat = products().set_index("parent_asin")
    rows = []
    for c in spec:
        sid, shown_ids, page_ids = None, [], []
        for i, t in enumerate(c["turns"], 1):
            code, r, wall = post(client, url, t["text"], sid)
            sid = r.get("session_id", sid)
            exp = t.get("expect")
            if "answer_contains" in t:                        # follow-up answered by the dialogue manager (natural chat)
                want = [answer_value(w, shown_ids, page_ids) for w in t["answer_contains"]]
                body = " ".join([str(r.get("message", ""))] + [str(p.get(k, "")) for p in r.get("products", []) for k in ("title", "price", "age", "rating")])
                good = r.get("type") in ("answer", "recommendation") and all(w is not None and w in body for w in want)
            elif exp is None:
                good = r.get("type") == "prompt"
            elif t.get("asks"):                               # the assistant must ask (e.g. for the age) and keep the form
                good = r.get("type") == "prompt" and holds(r.get("form") or {}, exp)
            else:
                good = r.get("type") == "recommendation" and holds(r["form"], exp)
            if r.get("type") == "recommendation" and r.get("ranked"):
                shown_ids = list(r["ranked"])                 # numbering of the toys the parent has seen
                page_ids = [p["id"] for p in r.get("products", [])]
            fits = None                                       # do the toys returned respect the expected age and budget?
            if exp and r.get("type") == "recommendation" and not r.get("relaxed"):
                rows_p = cat.loc[[a for a in r["ranked"] if a in cat.index]]
                age, budget = exp.get("child_age_years"), exp.get("budget_max_lkr")
                ok_age = True if age is None else bool(((rows_p["age_min_years"] <= age) & (age <= rows_p["age_hi"])).all())
                price = rows_p["price"].map(usd_to_lkr)
                ok_budget = True if budget is None else bool((price.isna() | (price <= budget + 1e-6)).all())
                fits = ok_age and ok_budget
            rows.append({"conversation": c["id"], "language": c["language"], "turn": i, "http": code, "type": r.get("type"),
                         "expected": json.dumps(exp), "form": json.dumps(r.get("form")), "carried": json.dumps(r.get("carried")),
                         "correct": bool(good), "results_fit": fits, "is_answer": "answer_contains" in t, "wall_s": round(wall, 3)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "conversations.csv", index=False)
    follow = df[df["turn"] > 1]
    whole = df.groupby("conversation")["correct"].all()
    answers = df[df["is_answer"]]
    fit = df["results_fit"].dropna()
    return {"answer_turns": len(answers), "answers_correct": int(answers["correct"].sum()), "result_lists_checked": len(fit), "result_lists_within_age_and_budget": int(fit.astype(bool).sum()),
            "conversations": len(spec), "turns": len(df), "turns_correct": int(df["correct"].sum()),
            "follow_up_turns": len(follow), "follow_up_correct": int(follow["correct"].sum()),
            "conversations_all_turns_correct": int(whole.sum()),
            "turns_correct_by_language": {k: f"{int(v.sum())}/{len(v)}" for k, v in df.groupby("language")["correct"]}}


def part_robustness(client, url, out: Path) -> dict:
    spec = importlib.util.spec_from_file_location("stress_test", ROOT / "scripts" / "evaluation" / "stress_test.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    rows = []
    for case, text, expect, check in st.CASES:
        code, r, wall = post(client, url, text)
        if r.get("type") == "recommendation":
            met = bool(check(PreferenceForm(**r["form"]), SimpleNamespace(ranked=r["ranked"])))
        elif "read" in r:                                    # no recommendation: the check sees the reading and no results
            met = bool(check(PreferenceForm(**r["read"]), SimpleNamespace(ranked=[])))
        else:                                                # answered by the chat layer before the reader (empty text)
            met = bool(check(PreferenceForm(), SimpleNamespace(ranked=[])))
        rows.append({"case": case, "expect": expect, "http": code, "type": r.get("type"), "expected": met, "wall_s": round(wall, 3)})
    bad = []                                                  # malformed HTTP bodies must give a client error, not a crash
    for name, kw in (("not_json", {"content": b"{oops"}), ("wrong_type", {"json": {"message": 5}}), ("no_body", {})):
        r = client.post(url + "/api/chat", headers={"Content-Type": "application/json"}, **kw)
        bad.append({"case": name, "http": r.status_code, "handled": 400 <= r.status_code < 500})
    code, r, _ = post(client, url, "x" * 5000)
    bad.append({"case": "5000_characters", "http": code, "handled": code == 200})
    alive = client.get(url + "/api/health").json().get("status") == "ok"
    pd.DataFrame(rows).to_csv(out / "robustness.csv", index=False)
    pd.DataFrame(bad).to_csv(out / "robustness_http.csv", index=False)
    return {"stress_cases": len(rows), "answered_http_200": sum(r["http"] == 200 for r in rows),
            "expectations_met": sum(r["expected"] for r in rows), "malformed_handled": f"{sum(b['handled'] for b in bad)}/{len(bad)}",
            "healthy_after": bool(alive)}


def part_concurrency(url, n: int, out: Path) -> dict:
    base = ["A toy for a 5 year old who likes animals, under Rs 4,000", "8 year puthata puzzle ekak oni",     # written for this test
            "Something for a 2 year old, no small parts", "අවුරුදු 6 දුවට පාට කරන සෙට් එකක් ඕන",
            "board game for a 9 year old, max 5000", "babata 1 year soft toy ekak thiyenawada"]
    texts = [base[i % len(base)] for i in range(n)]
    res = [None] * n

    def one(i):
        with httpx.Client(timeout=120) as c:
            res[i] = post(c, url, texts[i])
    t0 = time.perf_counter()
    threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    total = time.perf_counter() - t0
    df = pd.DataFrame([{"http": c, "wall_s": round(w, 3), "queued_s": r.get("queued_s"), "service_s": (r.get("timings") or {}).get("total_s")}
                       for c, r, w in res])
    df.to_csv(out / "concurrency.csv", index=False)
    return {"simultaneous_requests": n, "answered": int((df["http"] == 200).sum()), "burst_s": round(total, 2),
            "wall_s_max": float(df["wall_s"].max()), "requests_per_minute": round(60 * n / total, 1)}


def part_sustained(client, url, split: str, seconds: int, out: Path) -> dict:
    """Requests of the split, one after another, for a fixed time: throughput and latency under continuous load."""
    texts = [json.loads(line)["text"] for line in requests_path(split).open()]
    rows, t0, i = [], time.perf_counter(), 0
    while time.perf_counter() - t0 < seconds:
        code, r, wall = post(client, url, texts[i % len(texts)])
        rows.append({"t_s": round(time.perf_counter() - t0, 2), "http": code, "wall_s": round(wall, 3)})
        i += 1
    df = pd.DataFrame(rows)
    df.to_csv(out / "sustained.csv", index=False)
    half = df[df["t_s"] > df["t_s"].max() / 2]
    return {"seconds": seconds, "requests": len(df), "http_200": int((df["http"] == 200).sum()),
            "requests_per_minute": round(60 * len(df) / df["t_s"].max(), 1), "wall_s_p50": pctl(df["wall_s"], 50),
            "wall_s_p95": pctl(df["wall_s"], 95), "wall_s_p95_second_half": pctl(half["wall_s"], 95)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--split", default="lamaa", choices=["lamaa", "lamaa2", "test", "dev"])
    ap.add_argument("--burst", type=int, default=6)
    ap.add_argument("--parts", default="requests,conversations,robustness,concurrency")
    ap.add_argument("--out", default="system", help="results/<out>/<system>/ (system_v2 for the final2 chat)")
    ap.add_argument("--sustained-s", type=int, default=300, help="length of the sustained-load part (--parts sustained)")
    args = ap.parse_args()
    with httpx.Client(timeout=180) as client:
        health = client.get(args.url + "/api/health").json()
        if health.get("status") != "ok":
            raise SystemExit(f"the system is not healthy: {health}")
        system = health["system"]
        out = RESULTS / args.out / "_".join([system] + ([health["dataset"]] if health["dataset"] != "local" else [])
                                            + ({"model": ["writer"], "finetuned": ["ftwriter"]}.get(health.get("writer_mode"), [])))
        out.mkdir(parents=True, exist_ok=True)
        path = out / "summary.json"
        summary = json.loads(path.read_text()) if path.exists() else {}
        summary.update({"system": system, "health": health})
        parts = args.parts.split(",")
        try:                                                 # the model server behind each part (resources.jsonl has its record)
            from toyrec.local_llm import server_info
            run_id = server_info("reader").get("run_id")
        except Exception:                                    # systems without a model server
            run_id = None
        summary.pop("server_run_id", None)
        summary.setdefault("server_runs", {}).update({part: run_id for part in parts})
        if "requests" in parts:
            summary[f"requests_{args.split}"] = part_requests(client, args.url, args.split, system, out)
        if "conversations" in parts:
            summary["conversations"] = part_conversations(client, args.url, out)
        if "robustness" in parts:
            summary["robustness"] = part_robustness(client, args.url, out)
        if "sustained" in parts:
            summary["sustained"] = part_sustained(client, args.url, args.split, args.sustained_s, out)
        if "concurrency" in parts:
            summary["concurrency"] = part_concurrency(args.url, args.burst, out)
    path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "health"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
