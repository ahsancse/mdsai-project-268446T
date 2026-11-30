#!/usr/bin/env python
"""Lamaa World study, step 1: WhatsApp exports -> anonymised messages (local only) and corpus statistics.

    python scripts/lamaa/01_parse_chats.py
Reads one zip per conversation from configs/lamaa.yaml raw.chats_dir (outside the repository). Writes
data/lamaa/messages.jsonl (gitignored): one row per message with a salted conversation id, turn index, timestamp,
sender role, kind, script and the anonymised text - phone numbers and long digit runs masked, order details (name,
address, phone) replaced by a placeholder; the raw text is never written. The messages are used for one thing only:
the aggregate language profile of scripts/local_data/build_local_dataset.py (word frequencies, script shares, message
length) that guides the writing style of the modelled local dataset. Aggregate counts go to data/local/corpus_stats.json.
"""
from __future__ import annotations

import json
import secrets
from collections import Counter

from toyrec.config import ROOT, load
from toyrec.lamaa import anonymise, conv_id, parse_chat, read_export, script


def main():
    cfg = load("lamaa")
    out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    salt_file = out / ".salt"
    if not salt_file.exists():
        salt_file.write_text(secrets.token_hex(16))
    salt = salt_file.read_text().strip()
    convs = []
    for z in sorted((ROOT / cfg["raw"]["chats_dir"]).glob("*.zip")):
        msgs = anonymise(parse_chat(read_export(z), cfg["staff_name"]))
        if msgs:
            convs.append((conv_id(z.stem, salt), msgs))
    convs.sort(key=lambda c: (c[1][0]["ts"], c[0]))               # chronological: the split uses this order
    rows = []
    for cid, msgs in convs:
        for i, m in enumerate(msgs):
            rows.append({"conv": cid, "turn": i, "ts": m["ts"], "who": m["who"], "kind": m["kind"], "pii": m["pii"],
                         "ad_default": m["ad_default"], "script": script(m["clean"]), "text": m["clean"]})
    with (out / "messages.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cust = [r for r in rows if r["who"] == "customer"]
    text = [r for r in cust if r["kind"] == "text"]
    content = [r for r in text if not r["ad_default"] and not r["pii"]]
    per_conv = Counter(r["conv"] for r in cust)
    stats = {"conversations": len(convs), "first_day": convs[0][1][0]["ts"][:10], "last_day": convs[-1][1][0]["ts"][:10],
             "messages": len(rows), "staff_messages": len(rows) - len(cust), "customer_messages": len(cust),
             "customer_text_messages": len(text), "customer_media_messages": sum(r["kind"] == "media" for r in cust),
             "ad_default_openers": sum(r["ad_default"] for r in text),
             "conversations_opened_by_ad_default": len({r["conv"] for r in text if r["ad_default"]}),
             "order_detail_messages_masked": sum(r["pii"] for r in text),
             "content_messages": len(content), "distinct_content_messages": len({r["text"].lower() for r in content}),
             "script_of_content_messages": dict(Counter(r["script"] for r in content).most_common()),
             "customer_messages_per_conversation": {"median": sorted(per_conv.values())[len(per_conv) // 2],
                                                    "max": max(per_conv.values())},
             "content_message_words": {"median": sorted(len(r["text"].split()) for r in content)[len(content) // 2]}}
    (ROOT / "data" / "local").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "local" / "corpus_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))
    print(f"wrote {out / 'messages.jsonl'} ({len(rows)} messages) - local only")


if __name__ == "__main__":
    main()
