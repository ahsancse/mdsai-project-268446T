#!/usr/bin/env python
"""Lamaa World study, step 6: language models on the intent task (test split scored once per system).

    python scripts/lamaa/06_intent_llms.py --make-ft-data                 # data/lamaa/intent_ft/{train,valid}.jsonl
    python scripts/lamaa/06_intent_llms.py --cloud                        # Claude Sonnet 5.5 with the guidelines
    python scripts/local/serve.py --serve reader:q35_4b:gguf:q4_k_m -- \
        python scripts/lamaa/06_intent_llms.py --local q35_4b             # a served local model, guidelines prompt
    python scripts/local/serve.py --serve reader:q25_0p5b:mlx:4bit:lamaa_intent_lora -- \
        python scripts/lamaa/06_intent_llms.py --local q25_0p5b --finetuned    # the fine-tuned small model
Prompted systems read the annotation guidelines' intent table and rules (no training messages); the fine-tuned small
model sees one line of instruction and was trained on the training split only (scripts/training/train_extractor.py
--data data/lamaa/intent_ft --adapter models/lamaa_intent_lora). Every system gets the message with the same
context_turns earlier messages. llama.cpp answers are constrained to the list of intents; MLX answers are validated
and an invalid answer counts as 'other'. Writes results/lamaa/preds/<system>.csv (id, gold, prediction, latency) and
adds the system's row to results/lamaa/intent_llms.csv.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from toyrec.config import EVAL, RESULTS, ROOT, load
from toyrec.lamaa_eval import load_split, score

CFG = load("lamaa")
OUT, RES = ROOT / CFG["out_dir"], RESULTS / "lamaa"
INTENTS = list(CFG["intents"])
FT_SYSTEM = "Classify the customer's message to the toy store. Answer with the intent only."


def guide() -> str:
    """The intent part of the annotation guidelines (table, rules, glossary) - not the slot or language sections."""
    g = (EVAL / "lamaa" / "ANNOTATION_GUIDELINES.md").read_text()
    head, rest = g.split("## Language", 1)
    return head + "## Singlish glossary" + rest.split("## Singlish glossary", 1)[1]


def show(row: dict) -> str:
    ctx = "\n".join(f"{c['who']}: {c['text']}" for c in row["context"]) or "(start of the conversation)"
    return f"Earlier messages:\n{ctx}\n\nCustomer message: {row['text']}"


def make_ft_data() -> None:
    d = OUT / "intent_ft"
    d.mkdir(exist_ok=True)
    for split in ("train", "valid"):
        with (d / f"{split}.jsonl").open("w") as f:
            for r in load_split(split):
                f.write(json.dumps({"messages": [{"role": "system", "content": FT_SYSTEM},
                                                 {"role": "user", "content": show(r)},
                                                 {"role": "assistant", "content": r["intent"]}]}, ensure_ascii=False) + "\n")
        print(split, sum(1 for _ in (d / f"{split}.jsonl").open()))


def save(name: str, test: list[dict], pred: list[str], latency: list[float], extra: dict) -> None:
    (RES / "preds").mkdir(parents=True, exist_ok=True)
    slug = name.lower().replace(" ", "_").replace(",", "").replace("+", "plus").replace(".", "p").replace("(", "").replace(")", "")
    pd.DataFrame({"id": [r["id"] for r in test], "gold": [r["intent"] for r in test], "pred": pred,
                  "latency_s": latency}).to_csv(RES / "preds" / f"{slug}.csv", index=False)
    row = {"system": name, **score(test, pred), "latency_p50_s": float(pd.Series(latency).median()),
           "latency_p95_s": float(pd.Series(latency).quantile(.95)), **extra}
    p = RES / "intent_llms.csv"
    df = pd.read_csv(p) if p.exists() else pd.DataFrame()
    df = pd.concat([df[df["system"] != name] if len(df) else df, pd.DataFrame([row])], ignore_index=True)
    df.round(4).to_csv(p, index=False)
    print(pd.DataFrame([row]).round(3).to_string(index=False))


def cloud() -> None:
    from toyrec import llm
    Intent = Literal[tuple(INTENTS)]        # type: ignore[valid-type]

    class One(BaseModel):
        intent: Intent

    system = ("You label customer messages sent to a Sri Lankan toy store on WhatsApp (Sinhala, Singlish, English). "
              "Give the primary intent of the customer message, using the earlier messages only as context.\n\n" + guide())
    model = load("llm")["comparison_model"]
    test, pred, lat, usd, tin, tout = load_split("test"), [], [], 0.0, 0, 0
    for i, r in enumerate(test, 1):
        try:
            out, u = llm.parse(model, system, show(r), One, purpose="lamaa_intent_cloud", effort="low", max_tokens=200)
            pred.append(out.intent)
        except llm.LLMFailure as e:
            u = e.usage
            pred.append("other")
        lat.append(u.get("latency_s", 0.0))
        usd, tin, tout = usd + u.get("usd", 0.0), tin + u.get("tokens_in", 0), tout + u.get("tokens_out", 0)
        if i % 50 == 0:
            print(f"{i}/{len(test)}", flush=True)
    save("Claude Sonnet 5.5, guidelines prompt", test, pred, lat,
         {"usd_per_1000": round(usd / len(test) * 1000, 3), "tokens_in": tin / len(test), "tokens_out": tout / len(test)})


def local(key: str, finetuned: bool, label: str | None) -> None:
    from toyrec import local_llm
    schema = {"type": "object", "properties": {"intent": {"type": "string", "enum": INTENTS}}, "required": ["intent"],
              "additionalProperties": False}
    system = FT_SYSTEM if finetuned else (
        "You label customer messages sent to a Sri Lankan toy store on WhatsApp (Sinhala, Singlish, English). Give the "
        "primary intent of the customer message, using the earlier messages only as context. Answer with JSON: "
        '{"intent": "<one of the intents>"}.\n\n' + guide())
    test, pred, lat, invalid, tin, tout, errors = load_split("test"), [], [], 0, 0, 0, 0
    local_llm.warm("reader")
    for i, r in enumerate(test, 1):
        t0 = time.perf_counter()
        try:
            raw, u = local_llm.chat([{"role": "system", "content": system}, {"role": "user", "content": show(r)}],
                                    role="reader", max_tokens=24, schema=None if finetuned else schema)
        except local_llm.LocalFailure as e:                  # counted as an invalid output, never silently dropped
            if "monitor abort" in str(e) or "no local" in str(e):
                raise
            raw, u, errors = "", {"tokens_in": 0, "tokens_out": 0}, errors + 1
        lat.append(time.perf_counter() - t0)
        tin, tout = tin + u["tokens_in"], tout + u["tokens_out"]
        ans = raw.strip()
        if not finetuned:
            try:
                ans = json.loads(local_llm._json_part(raw)).get("intent", "")
            except (ValueError, AttributeError):
                ans = ""
        ans = ans.strip().strip('".').lower()
        if ans not in INTENTS:
            invalid, ans = invalid + 1, "other"
        pred.append(ans)
        if i % 50 == 0:
            print(f"{i}/{len(test)}", flush=True)
    name = label or (f"{key} fine-tuned (LoRA)" if finetuned else f"{key}, guidelines prompt")
    save(name, test, pred, lat, {"invalid_outputs": invalid, "request_errors": errors, "tokens_in": tin / len(test), "tokens_out": tout / len(test),
                                 "usd_per_1000": 0.0})


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--make-ft-data", action="store_true")
    g.add_argument("--cloud", action="store_true")
    g.add_argument("--local", default=None, metavar="KEY")
    ap.add_argument("--finetuned", action="store_true")
    ap.add_argument("--label", default=None, help="system name in the result files")
    args = ap.parse_args()
    if args.make_ft_data:
        make_ft_data()
    elif args.cloud:
        cloud()
    else:
        local(args.local, args.finetuned, args.label)


if __name__ == "__main__":
    main()
