#!/usr/bin/env python
"""How often do the store's WhatsApp customer messages state what a recommender needs?

    python scripts/lamaa/02_request_coverage.py        # reads data/lamaa/messages.jsonl (private, gitignored)

Counts, by pattern, the customer text messages that state a child's age, a budget, both, or ask a price, and the
conversations in which an age and a budget both appear. Only the counts are written (results/lamaa/request_coverage.json);
no message text leaves the working file. The patterns are deliberately simple and are listed in the output.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

from toyrec.config import RESULTS, ROOT

AGE = (r"(\d+\s*(years?|yrs?|y/o|awurudu|aurudu|avurudu|awrudu|month|months|masa|මාස|අවුරුදු))"
       r"|((awurudu|aurudu|avurudu|අවුරුදු|age|wayasa|වයස)\s*\d+)")
BUDGET = r"(rs\.?\s*\d{3,}|\d{3,}\s*(/=|/-|ta adu|ට අඩු)|budget|under\s*\d{3,}|\d+\s*k\b|රු\.?\s*\d{3,})"
PRICE_QUESTION = r"(price|kiyada|keeyada|ganana|mila|කීයද|ගාන|how much)"


def main():
    rows = [json.loads(line) for line in (ROOT / "data" / "lamaa" / "messages.jsonl").open()]
    msgs = [r for r in rows if r["who"] == "customer" and r["kind"] == "text" and not r.get("ad_default")]
    age, budget, ask = (re.compile(p, re.I) for p in (AGE, BUDGET, PRICE_QUESTION))
    conv: dict = defaultdict(lambda: [False, False])
    for r in msgs:
        conv[r["conv"]][0] |= bool(age.search(r["text"]))
        conv[r["conv"]][1] |= bool(budget.search(r["text"]))
    out = {"source": "pattern counts over the store's customer text messages; no message text",
           "customer_text_messages": len(msgs),
           "state_a_child_age": sum(bool(age.search(r["text"])) for r in msgs),
           "state_a_budget": sum(bool(budget.search(r["text"])) for r in msgs),
           "state_age_and_budget_in_one_message": sum(bool(age.search(r["text"])) and bool(budget.search(r["text"])) for r in msgs),
           "ask_a_price": sum(bool(ask.search(r["text"])) for r in msgs),
           "conversations": len(conv), "conversations_with_an_age": sum(v[0] for v in conv.values()),
           "conversations_with_age_and_budget": sum(v[0] and v[1] for v in conv.values()),
           "patterns": {"age": AGE, "budget": BUDGET, "price_question": PRICE_QUESTION}}
    path = RESULTS / "lamaa" / "request_coverage.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "patterns"}, indent=1))


if __name__ == "__main__":
    main()
