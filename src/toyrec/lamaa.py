"""Lamaa World study: parse WhatsApp chat exports into messages and remove personal data.

Customer chats are personal data. Everything here runs locally: phone numbers and other long digit runs are masked,
messages that carry order details (name, address, phone) are replaced by a placeholder before anything is annotated
or stored for modelling, and conversations are identified by a salted hash instead of the phone number in the file
name. The salt lives in the gitignored data folder, so the ids cannot be linked back from the repository.
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from datetime import datetime
from pathlib import Path

LINE = re.compile(r"^\[(\d{1,2}/\d{1,2}/\d{2}), (\d{1,2}:\d{2}:\d{2})\s?([AP]M)\] ([^:]+?): (.*)$")
SYSTEM = re.compile(r"^\[\d{1,2}/\d{1,2}/\d{2}, [\d:]+\s?[AP]M\] - ")           # WhatsApp notices (no sender)
MEDIA = re.compile(r"^<(image|video|audio|voice message|sticker|GIF|document|contact card|album message|unknown message|"
                   r"order message)[^>]*>$|^<attached:", re.I)
DELETED = re.compile(r"this message was deleted|you deleted this message", re.I)
AD_DEFAULT = ("can i get more info on this", "වැඩිදුර තොරතුරු", "மேலும் தகவல்கள்")   # Meta ad click-to-chat openers
PHONE = re.compile(r"(?<!\d)(?:\+?94[\s-]?)?\d(?:[\s-]?\d){8,11}(?!\d)")
DIGITS = re.compile(r"\d{6,}")
DATE = re.compile(r"(?<!\d)(?:(?:19|20)\d{2}[./-]\d{1,2}[./-]\d{1,2}|\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d{2})(?!\d)")   # e.g. a date of birth
ADDRESS = re.compile(r"\b(road|rd|mawatha|mw|lane|street|st|place|no[.:]|junction|handiya|pedesa|para|watta|"
                     r"gedara|colombo|kandy|galle|matara|kurunegala|gampaha|kalutara|jaffna|negombo|district)\b", re.I)
ORDER_PROMPT = re.compile(r"to order send your|name\s*/?\s*address|address.*phone", re.I | re.S)
SINHALA, TAMIL, LATIN = re.compile(r"[඀-෿]"), re.compile(r"[஀-௿]"), re.compile(r"[A-Za-z]")
PII_TOKEN, PHONE_TOKEN, NUM_TOKEN, DATE_TOKEN = "<ORDER_DETAILS>", "<PHONE>", "<NUMBER>", "<DATE>"


def conv_id(name: str, salt: str) -> str:
    return "c" + hashlib.sha256((salt + name).encode()).hexdigest()[:10]


def parse_chat(text: str, staff_name: str = "You") -> list[dict]:
    """Messages of one export: {ts, who ('staff' | 'customer'), text, kind ('text' | 'media' | 'deleted')}.
    Continuation lines are joined to their message; WhatsApp notices are dropped."""
    msgs: list[dict] = []
    for ln in text.replace("‎", "").replace(" ", " ").replace("\r", "").split("\n"):
        if SYSTEM.match(ln):
            continue
        m = LINE.match(ln)
        if m:
            ts = datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%m/%d/%y %I:%M:%S %p")
            body = m.group(5).strip()
            kind = "media" if MEDIA.search(body) else "deleted" if DELETED.search(body) else "text"
            msgs.append({"ts": ts.isoformat(), "who": "staff" if m.group(4).strip() == staff_name else "customer",
                         "text": body, "kind": kind})
        elif msgs and ln.strip():
            msgs[-1]["text"] += "\n" + ln.strip()
    return msgs


def read_export(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as z:
        member = next(i for i in z.infolist() if i.filename.endswith("chat.txt") and "__MACOSX" not in i.filename)
        return z.read(member).decode("utf-8", "replace")


def is_ad_default(text: str) -> bool:
    return any(d in text.lower() for d in AD_DEFAULT)


def script(text: str) -> str:
    """Script of a message: 'sinhala', 'tamil', 'latin', 'mixed' or 'none' (digits, emoji, placeholders)."""
    t = re.sub(r"<[A-Z_]+>", "", text)
    found = [n for n, rx in (("sinhala", SINHALA), ("tamil", TAMIL), ("latin", LATIN)) if rx.search(t)]
    return "none" if not found else found[0] if len(found) == 1 else "mixed"


def looks_like_order_details(text: str, after_prompt: bool) -> bool:
    """Name / address / phone messages. Conservative on purpose: a false positive only hides a message's text."""
    lines = [x for x in text.split("\n") if x.strip()]
    has_phone, has_addr = bool(PHONE.search(text)), bool(ADDRESS.search(text))
    if has_phone and (len(lines) >= 2 or has_addr or after_prompt):
        return True
    if has_addr and (len(lines) >= 2 or text.count(",") >= 1 or after_prompt):
        return True
    if after_prompt and len(lines) >= 2:
        return True
    # a block of short lines with no question (name / town / school, as in order or competition entries)
    return len(lines) >= 3 and "?" not in text and all(len(x.split()) <= 5 for x in lines)


def scrub(text: str) -> str:
    """Mask dates (dates of birth), phone numbers and other long digit runs (order, account, identity numbers)."""
    return DIGITS.sub(NUM_TOKEN, PHONE.sub(PHONE_TOKEN, DATE.sub(DATE_TOKEN, text)))


def anonymise(msgs: list[dict], prompt_window: int = 6) -> list[dict]:
    """Add 'clean' (text safe to store and annotate), 'pii' and 'ad_default' to every message of a conversation."""
    out, since_prompt = [], 99
    for m in msgs:
        m = dict(m)
        if m["who"] == "staff":
            since_prompt = 0 if ORDER_PROMPT.search(m["text"]) else since_prompt + 1
            m.update(clean=scrub(m["text"]) if m["kind"] == "text" else f"<{m['kind'].upper()}>", pii=False, ad_default=False)
        else:
            since_prompt += 1
            pii = m["kind"] == "text" and looks_like_order_details(m["text"], since_prompt <= prompt_window)
            m.update(clean=(PII_TOKEN if pii else scrub(m["text"])) if m["kind"] == "text" else f"<{m['kind'].upper()}>",
                     pii=pii, ad_default=m["kind"] == "text" and is_ad_default(m["text"]))
        del m["text"]                                     # the raw text is never kept
        out.append(m)
    return out
