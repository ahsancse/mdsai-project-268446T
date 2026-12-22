#!/usr/bin/env python
"""Round 8: the fine-tuned writer against the base writer and the template, on exactly the evidence of an earlier run.

    python scripts/evaluation/writer_eval.py --set dev           # development requests (the decision is made here)
    python scripts/evaluation/writer_eval.py --set test          # held-out test requests, run once
    TOYREC_DATASET=local python scripts/evaluation/writer_eval.py --set lamaa
    python scripts/evaluation/writer_eval.py --decide            # apply the rule of configs/explain.yaml (round8)

For every explanation of the reference system (request, toy, facts, review quotes as stored in the run's
explanations.jsonl) the fine-tuned writer writes a new answer; the base writer's stored draft is the comparison. Each
draft gets the deterministic checks (rule check, constraint-claim rule), the NLI verifier's verdict and the claim
judgment of the cloud judge (cached in eval/qrels/, as for every other explanation). Two gate sets are scored:
"rules" (deterministic checks only) and "rules_nli" (+ verifier). Per gate set: share of explanations in the model's
own words, share of those with an unsupported claim, unsupported claims within own text, and the pooled share of
unsupported claims in everything shown (the template is shown when a draft fails). Writes results/round_8/<set>/.
"""
from __future__ import annotations

import argparse
import ast
import json
import time

import numpy as np
import pandas as pd

from toyrec.config import RESULTS, load, requests_path, use_split
from toyrec.eval import grounding
from toyrec.eval.stats import bootstrap_ci_clustered
from toyrec.explain import template, writer
from toyrec.explain.repair import repair
from toyrec.extract.schema import PreferenceForm

GATES = ("rules", "rules_nli", "rules_repair")
OUT = RESULTS / "round_8"


def items(rnd: str, system: str) -> list[dict]:
    reqs = {json.loads(line)["id"]: json.loads(line)["text"] for line in requests_path().open()}
    pq = pd.read_csv(RESULTS / rnd / "per_query.csv")
    forms = {r.qid: ast.literal_eval(r.pred_form) for r in pq[pq.system == system].itertuples()}
    out = []
    for line in (RESULTS / rnd / "explanations.jsonl").open():
        r = json.loads(line)
        if r["system"] != system:
            continue
        expl = r["explanations"]
        expl = ast.literal_eval(expl) if isinstance(expl, str) else expl
        for asin, e in expl.items():
            out.append({"qid": r["qid"], "asin": asin, "request": reqs[r["qid"]], "form": forms[r["qid"]], "facts": e["facts"],
                        "quotes": e["evidence"], "base_draft": e.get("model_text") or ""})
    return out


def gate_flags(text: str, it: dict) -> tuple[bool, bool, list[str]]:
    """(passes the deterministic checks, passes the verifier too, reasons)."""
    if not text:
        return False, False, ["no text"]
    form = PreferenceForm(**it["form"])
    p = writer.check(text, it["facts"], it["quotes"], it["request"], form) or writer.constraint_problems(text, it["facts"], it["quotes"])
    if p:
        return False, False, p
    thr = load("explain")["claim_check"]["nli"]["min_entail"]
    weak = [s for s, pr in writer.nli_sentences(text, it["facts"], it["quotes"]) if pr < thr]
    return True, not weak, ([f"not entailed: {weak[0][:60]}"] if weak else [])


def judged(texts: list[str], its: list[dict]) -> list[dict]:
    claims = grounding.judge([{"text": t, "facts": it["facts"], "evidence": it["quotes"]} for t, it in zip(texts, its, strict=True)])
    return [grounding.rates(c) for c in claims]


def evaluate(set_name: str, from_drafts: bool = False) -> None:
    cfg = load("explain")
    r8, wopts = cfg["round8"], dict(cfg["finetuned_small_writer"])
    use_split(set_name)
    its = items(r8["eval_sets"][set_name], r8["reference_system"])
    out = OUT / set_name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    drafts, lat, tok = [], [], []
    if from_drafts:                                       # round 9: the stored drafts of the round-8 run (no model run)
        old = pd.read_csv(out / "writer_eval.csv")
        old = old[old.writer == "finetuned"].reset_index(drop=True)
        assert list(old["qid"]) == [it["qid"] for it in its] and list(old["asin"]) == [it["asin"] for it in its]
        drafts, lat, tok = [str(d) for d in old["draft"]], list(old["latency_s"]), list(old["tokens"])
    for it in ([] if from_drafts else its):               # the fine-tuned writer, in process (MLX), one draft at a time
        t1 = time.perf_counter()
        text, usage = writer._write_slm(it["request"], writer.evidence_block(it["facts"], it["quotes"]), writer.INSTRUCTIONS, wopts)
        drafts.append(text)
        lat.append(time.perf_counter() - t1)
        tok.append(usage["slm_tokens_in"] + usage["slm_tokens_out"])
    print(f"{set_name}: {len(its)} drafts in {time.perf_counter() - t0:.0f} s")
    tmpl = [template.render(it["facts"], it["quotes"]) for it in its]
    j_tmpl = judged(tmpl, its)
    rows = []
    for name, texts in (("base", [it["base_draft"] for it in its]), ("finetuned", drafts)):
        j = judged([t or "(no text)" for t in texts], its)
        fixed = [repair(t, it["facts"], it["quotes"]) if t else ("", ["no text"]) for t, it in zip(texts, its, strict=True)]
        jr = judged([t or "(no text)" for t, _ in fixed], its)                 # round 9: the repaired text, judged as shown
        for k, (it, text) in enumerate(zip(its, texts, strict=True)):
            rules_ok, nli_ok, why = gate_flags(text, it)
            rows.append({"writer": name, "qid": it["qid"], "asin": it["asin"], "draft": text, "rules_ok": rules_ok, "nli_ok": nli_ok,
                         "problems": "; ".join(why), "n_claims": j[k]["n_claims"], "n_unsupported": j[k]["n_unsupported"],
                         "repaired": fixed[k][0], "repair_notes": "; ".join(fixed[k][1]), "repair_changed": bool(fixed[k][1]),
                         "repaired_rules_ok": gate_flags(fixed[k][0], it)[0], "repaired_claims": jr[k]["n_claims"],
                         "repaired_unsupported": jr[k]["n_unsupported"],
                         "tmpl_claims": j_tmpl[k]["n_claims"], "tmpl_unsupported": j_tmpl[k]["n_unsupported"],
                         "latency_s": round(lat[k], 3) if name == "finetuned" else None, "tokens": tok[k] if name == "finetuned" else None})
    df = pd.DataFrame(rows)
    df.to_csv(out / "writer_eval.csv", index=False)
    summary = {"set": set_name, "reference": {"round": r8["eval_sets"][set_name], "system": r8["reference_system"]},
               "explanations": len(its), "writer": wopts, "finetuned_latency_s_per_draft": {"p50": float(np.median(lat)), "p95": float(np.percentile(lat, 95))},
               "results": summarise(df)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["results"], indent=1))


def summarise(df: pd.DataFrame) -> dict:
    res = {}
    for name, g in df.groupby("writer"):
        g = g.reset_index(drop=True)
        res[name] = {"raw": {"claims_unsupported": round(g["n_unsupported"].sum() / max(g["n_claims"].sum(), 1), 4),
                             "drafts_with_unsupported": round(float((g["n_unsupported"] > 0).mean()), 4)}}
        for gate in GATES:
            if gate == "rules_repair":                     # the repaired text is what would be shown
                g = g.assign(rules_ok=g["repaired_rules_ok"], n_claims=g["repaired_claims"], n_unsupported=g["repaired_unsupported"])
            own = g["rules_ok"] & (g["nli_ok"] if gate == "rules_nli" else True)
            shown_u = np.where(own, g["n_unsupported"], g["tmpl_unsupported"])
            shown_c = np.where(own, g["n_claims"], g["tmpl_claims"])
            m, lo, hi = bootstrap_ci_clustered(own.astype(float).to_numpy(), g["qid"].to_numpy())
            o = g[own]
            res[name][gate] = {
                "own_text_share": [round(float(m), 4), round(float(lo), 4), round(float(hi), 4)], "own_texts": int(own.sum()),
                "own_texts_with_unsupported": int((o["n_unsupported"] > 0).sum()),
                "own_text_any_unsupported": round(float((o["n_unsupported"] > 0).mean()), 4) if len(o) else None,
                "own_text_claims_unsupported": round(float(o["n_unsupported"].sum() / max(o["n_claims"].sum(), 1)), 4) if len(o) else None,
                "shown_unsupported": round(float(shown_u.sum() / max(shown_c.sum(), 1)), 4)}
            if gate == "rules_repair":
                res[name][gate]["answers_changed_by_repair"] = round(float(g["repair_changed"].mean()), 4)
    return res


def decide() -> None:
    r8 = load("explain")["round8"]
    rule = r8["rule"]
    sums = {s: json.loads((OUT / s / "summary.json").read_text())["results"]["finetuned"] for s in r8["eval_sets"]
            if (OUT / s / "summary.json").exists()}

    def meets(r: dict) -> bool:
        return (r["shown_unsupported"] <= rule["shown_unsupported_max"] and r["own_text_any_unsupported"] is not None
                and r["own_text_any_unsupported"] <= rule["own_text_any_unsupported_max"])
    r8_gates = ("rules", "rules_nli")                      # round 8 chose among these two; round 9 adds rules_repair
    ok = [g for g in r8_gates if meets(sums["dev"][g])]
    chosen = max(ok, key=lambda g: sums["dev"][g]["own_text_share"][0]) if ok else None
    out = {"rule": rule, "development": {g: {**sums["dev"][g], "meets_rule": meets(sums["dev"][g])} for g in GATES if g in sums["dev"]},
           "chosen_gate_set": chosen, "adopted": {}}
    for s, dataset in (("test", "amazon"), ("lamaa", "local")):
        if s in sums and chosen:
            out["adopted"][dataset] = {"set": s, **sums[s][chosen], "meets_rule": meets(sums[s][chosen])}
        else:
            out["adopted"][dataset] = {"set": s, "meets_rule": False, "note": "no gate set met the rule on the development requests" if not chosen else "not run"}
    g9 = load("explain")["round9"]["gate_set"]             # round 9: the same limits for the repaired text
    if g9 in sums["dev"]:
        out["round9"] = {"gate_set": g9, "development": {**sums["dev"][g9], "meets_rule": meets(sums["dev"][g9])}}
        for s, dataset in (("test", "amazon"), ("lamaa", "local")):
            if s in sums and g9 in sums[s]:
                out["round9"][dataset] = {"set": s, **sums[s][g9], "meets_rule": meets(sums[s][g9])}
    (OUT / "decision.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "test", "lamaa"])
    ap.add_argument("--decide", action="store_true")
    ap.add_argument("--from-drafts", action="store_true", help="reuse the stored drafts of results/round_8/<set>/ (no model run)")
    args = ap.parse_args()
    if args.decide:
        decide()
    elif args.set:
        evaluate(args.set, args.from_drafts)
    else:
        ap.error("--set or --decide")


if __name__ == "__main__":
    main()
