"""Chat layer on top of the recommendation pipeline: one conversation, several turns.

The pipeline answers one request at a time. A chat needs three more things, all rule-based and model-free:
  - routing: a greeting or a thank-you is answered directly, an empty message is refused;
  - memory: a follow-up such as "under 3000" or "something quieter" refines the previous request - fields the parent
    does not restate are carried over (see merge);
  - a reply object for the user interface: the form as read, the ranked toys with their facts, the explanation shown,
    its evidence, which check a rejected draft failed, the timings and the token counts.
The reader, retrieval, filters, evidence selection, writer and checks are the evaluated pipeline, unchanged
(toyrec.pipeline); with one turn per conversation the ranking is the one the offline evaluation scored.

respond(..., natural=True) adds a rule-based dialogue manager (final2/chat-system): follow-up questions about a toy
that was shown (price, age, rating, stock, batteries, "tell me more", "why", cheapest / best rated), "more options",
"compare 1 and 2" and "start over", a lead-in sentence built from the form, and the assistant's fixed sentences in
English, Singlish and Sinhala (configs/chat.yaml, phrases). Every fact in such an answer is read from the catalogue
row or the review quotes; no model writes it. The session then also remembers the ranked product ids (ids only).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from functools import cache

from .catalog import products
from .config import load
from .extract import rules
from .extract.schema import PreferenceForm
from .pipeline import Result, System, extract, recommend

MAX_CHARS = load("chat")["max_chars"]
GREETING = re.compile(r"^\s*(hi+|hello+|hey+|hai|ayubowan|good (morning|afternoon|evening)|kohomada|හායි|හලෝ|ආයුබෝවන්)[\s!.,?]*$", re.I)
THANKS = re.compile(r"^\s*(thanks?( you)?|thank u|thx|ty|ok(ay)?( thanks?)?|sthuthi|isthuthi|ස්තූතියි|ස්තුතියි)[\s!.,?]*$", re.I)
WELCOME = ("Hello! Tell me who the toy is for - the child's age, what they like, and your budget if you have one. "
           "You can write in English, Singlish or Sinhala.")
GOODBYE = "You're welcome! Message again any time you need a toy idea."
EMPTY = "Please type a short message, for example: a toy for a 5 year old who loves cars, under Rs 5,000."
NEED_MORE = ("I could not read an age, an interest or a kind of toy from that. Could you tell me the child's age and "
             "what they like?")
STORE_TOPIC = re.compile(r"\b(deliver\w*|courier|shipping|order\w*|track\w*|payment|pay|cod|cash on delivery|warranty|"
                         r"returns?|refund\w*|exchange|address|location|branch|opening hours|open|close[sd]?|"
                         r"installments?|fees?)\b|ඩිලිවරි|ඇණවුම|ගෙවීම|ගෙදරටම", re.I)   # "charge" alone is not a store word: "can it be charged?" asks about the toy
STORE_MAX_WORDS = 8                   # store questions are short; a long message with such a word is read as a request
STORE = ("That is a question for the store team (orders, delivery, payment, stock). Please contact Lamaa World directly. "
         "I can help you choose a toy: tell me the child's age and what they like.")
ASK_AGE = "How old is the child? I only suggest toys that suit the child's age."
UNCLEAR_FOLLOW_UP = ("I could not read a change to your request in that. Tell me what to change - the age, the budget, "
                     "the kind of toy or something to avoid. For orders, delivery or stock, please contact the store.")
NOTHING = ("I could not find a toy that fits all of that in the catalogue. Try a higher budget or a different kind "
           "of toy.")


@dataclass
class Session:
    """What is remembered of one conversation: the last form, the number of turns and (natural mode) the ids of the
    ranked products with how many of them were shown, and the language of the conversation. No message text is kept."""
    form: PreferenceForm | None = None
    turns: int = 0
    updated: float = field(default_factory=time.time)
    ranked: list[str] = field(default_factory=list)      # product ids of the last ranking, best first
    shown: int = 0                                        # how many of them the parent has seen (numbered 1..shown)
    page: list[str] = field(default_factory=list)         # ids of the toys in the latest answer
    lang: str = "english"


def serving_system(system: System, dataset: str, writer: str | None = None) -> System:
    """The system as served on a dataset: configs/chat.yaml decides per dataset whether the small writer may show its
    own (checked) text or the evidence template carries every explanation. Reader, retrieval and filters are unchanged."""
    mode = writer or load("chat")["writer"].get(dataset, "model")
    if mode not in ("model", "template", "finetuned"):
        raise ValueError(f"unknown chat writer mode {mode!r}")
    if system.explainer == "none":
        return system
    if mode == "template":
        return replace(system, explainer="template", writer_opts={})
    if mode == "finetuned" and system.explainer != "slm":      # a model-free system keeps its template
        return system
    if mode == "finetuned":          # rounds 8-9: the fine-tuned writer with quote repair behind the rule checks
        return replace(system, explainer="slm", writer_opts=dict(load("explain")["repaired_small_writer"]))
    return system


def is_store_question(text: str) -> bool:
    return (len(text.split()) <= STORE_MAX_WORDS and bool(STORE_TOPIC.search(text)) and is_empty(rules.extract(text)))


def is_empty(form: PreferenceForm) -> bool:
    return (form.child_age_years is None and form.budget_max_lkr is None and not form.interests
            and form.product_type is None and not form.avoid)


def merge(prev: PreferenceForm | None, new: PreferenceForm) -> tuple[PreferenceForm, list[str]]:
    """Carry the previous turn into a follow-up. A field stated in the new message wins; a field it leaves open is
    taken from the previous form. Interests and product type move together (a new topic replaces the old one, and a
    message with no topic keeps it); avoid constraints accumulate, because a parent who said "no small parts" still
    means it two messages later. Returns the merged form and the names of the fields that were carried over."""
    if prev is None:
        return new, []
    upd, carried = {}, []
    for name in ("child_age_years", "budget_max_lkr"):
        if getattr(new, name) is None and getattr(prev, name) is not None:
            upd[name] = getattr(prev, name)
            carried.append(name)
    if not new.interests and new.product_type is None and (prev.interests or prev.product_type):
        upd["interests"], upd["product_type"] = list(prev.interests), prev.product_type
        carried += ["interests", "product_type"]
    extra = sorted(set(prev.avoid) - set(new.avoid))
    if extra:
        upd["avoid"] = sorted(set(prev.avoid) | set(new.avoid))
        carried.append("avoid")
    return (new.model_copy(update=upd) if upd else new), carried


def _product(asin: str, expl: dict | None, rank: int) -> dict:
    row = products().set_index("parent_asin").loc[asin]
    out = {"rank": rank, "id": asin, "title": str(row.title), "category": str(row.subcategory)}
    if expl:
        f = expl["facts"]
        src = expl.get("source", "")
        out.update(age=f["age"], price=f["price"], rating=f["rating"], text=expl["text"],
                   own_text=src == "slm" or src == "llm", source=src, problems=list(expl.get("problems", [])),
                   draft=expl.get("model_text"), evidence=[{"id": q["id"], "text": q["text"], "rating": q.get("rating")}
                                                           for q in expl.get("evidence", [])])
    else:
        from .explain import evidence
        f = evidence.facts(asin)
        out.update(age=f["age"], price=f["price"], rating=f["rating"])
    if "in_stock" in row.index:
        out["in_stock"] = bool(row.in_stock)
    return out


def _reply(kind: str, message: str, session: Session, **extra) -> dict:
    return {"type": kind, "message": message, "turn": session.turns, **extra}


def respond(text: str, session: Session, system: System, more: int | None = None, natural: bool = False,
            on_status=None) -> dict:
    """Answer one chat message. Changes the session (form, turn count) and returns the reply for the interface.
    natural=True: the dialogue manager of final2/chat-system (see the module docstring); on_status(name) is then
    called with "reading", "searching" and "writing" as the work proceeds (for a typing indicator)."""
    if natural:
        return respond_natural(text, session, system, more, on_status or (lambda _name: None))
    more = load("chat")["more_results"] if more is None else more
    session.turns += 1
    session.updated = time.time()
    text = " ".join((text or "").split())[:MAX_CHARS]
    if not text:
        return _reply("prompt", EMPTY, session)
    if GREETING.match(text):
        return _reply("prompt", WELCOME, session)
    if THANKS.match(text):
        return _reply("prompt", GOODBYE, session)

    # a question about delivery, orders or payment with nothing a rule reader could search on is not a toy request:
    # it is answered without the model reader, which can invent a toy type for such messages (system test, c13/c14)
    if is_store_question(text):
        return _reply("prompt", STORE, session)

    t0 = time.perf_counter()
    read, info = extract(text, system.extractor, use_cache=False, opts=system.extractor_opts, store=False)
    extract_s = info.get("latency_s", time.perf_counter() - t0)
    if is_empty(read):               # nothing to search on in this message: ask, also in the middle of a conversation
        return _reply("prompt", NEED_MORE if session.form is None else UNCLEAR_FOLLOW_UP, session, read=read.model_dump(),
                      timings={"extract_s": round(extract_s, 3)})
    form, carried = merge(session.form, read)
    if form.child_age_years is None and load("chat")["ask_age"]:
        # the age filter is the main safety rule and only works when an age was read: ask before recommending,
        # and keep what was understood so that the parent's next message completes the request
        session.form = form
        return _reply("prompt", ASK_AGE, session, read=read.model_dump(), form=form.model_dump(), carried=carried,
                      timings={"extract_s": round(extract_s, 3)})

    # the merged form is handed to the unchanged pipeline as the reading ("gold" = use the form given)
    res: Result = recommend(text, replace(system, extractor="gold", extractor_opts={}), gold=form.model_dump())
    session.form = form
    top_n = load("explain")["top_n"]
    items = [_product(a, res.explanations.get(a), i + 1) for i, a in enumerate(res.ranked[:top_n])]
    others = [_product(a, None, i + 1 + top_n) for i, a in enumerate(res.ranked[top_n:top_n + more])]
    timings = {"extract_s": round(extract_s, 3), "retrieve_s": round(res.timings.get("retrieve_s", 0.0), 3),
               "explain_s": round(res.timings.get("explain_s", 0.0), 3)}
    timings["total_s"] = round(sum(timings.values()), 3)
    tokens = {"reader_in": info.get("slm_tokens_in") or info.get("tokens_in") or 0,
              "reader_out": info.get("slm_tokens_out") or info.get("tokens_out") or 0,
              "writer_in": sum(e.get("slm_tokens_in", 0) or 0 for e in res.explanations.values()),
              "writer_out": sum(e.get("slm_tokens_out", 0) or 0 for e in res.explanations.values()),
              "cloud": int((info.get("tokens_in") or 0) + (info.get("tokens_out") or 0)) if system.extractor == "llm" else 0}
    return _reply("recommendation" if items else "prompt",
                  "Here are three toys that fit what you asked for." if items else NOTHING, session,
                  form=form.model_dump(), read=read.model_dump(), carried=carried, products=items, more=others,
                  ranked=list(res.ranked), relaxed=bool(res.relaxed), reader_fallback=bool(info.get("fallback")), guarded=info.get("guarded", []),
                  timings=timings, tokens=tokens)


# ------------------------------------------------------------------------------------------------ natural chat
SINHALA_CHARS = re.compile(r"[\u0D80-\u0DFF]")
_WORD = re.compile(r"[a-z]+")
RESET = re.compile(r"\b(start over|start again|new search|new chat|reset|clear( all)?|aluthen patan|aluth ekak balamu)\b|අලුතින්", re.I)
MORE = re.compile(r"^(please )?(show|give|send)?\s*(me )?(some |any |a few )?(more|other|others|another|different)"
                  r"(\s+(options?|ones?|toys?|choices?|suggestions?|ideas?|like (this|these|that)))?(\s+please)?[\s.!?]*$"
                  r"|\b(anything|something) else\b|\bany others?\b|\bwhat else\b"
                  r"|\bthawa (ewa|ekak|toys?|monawada)\b|^thawa[\s.!?]*$|\bwena (ewa|ekak|toys?)\b|තව|වෙන ඒවා|වෙනත්", re.I)
COMPARE = re.compile(r"\b(compare|comparison|difference between|versus|vs\.?)\b|සසඳ|සංසන්ද", re.I)
SUPERLATIVE = {
    "cheapest": re.compile(r"\b(cheapest|lowest price|least expensive|most affordable|aduma (mila|ganana|eka))\b|අඩුම", re.I),
    "priciest": re.compile(r"\b(most expensive|priciest|highest price|wadima (mila|ganana))\b|වැඩිම මිල", re.I),
    "best_rated": re.compile(r"\b(best rated|highest rated|top rated|best rating|highest rating|best reviews?|most popular|hondama)\b|හොඳම", re.I),
    "youngest": re.compile(r"\b(youngest|for (the )?(smallest|little(st)?) (kids?|child(ren)?|ones?)|podima)\b|පොඩිම", re.I),
}
ATTRIBUTE = {                                   # the first that matches decides what is asked
    "why": re.compile(r"\b(why|reason|what (do|did) (parents|people|reviewers|others|customers) (say|think)|reviews?( say)?|evidence|aei)\b|ඇයි|අදහස්", re.I),
    "price": re.compile(r"\b(prices?|cost|costs|how much|kiyada|keeyada|ganana|mila)\b|මිල|කීයද|ගණන", re.I),
    "stock": re.compile(r"\b(in stock|stock|available|availability|thiyenawada|tiyenawada|thiyanawada)\b|තියෙනවද|තොග", re.I),
    "batteries": re.compile(r"\b(batter(y|ies)|recharg\w*|charging|charge (karanna|karanne|wenawada))\b|බැටරි|චාජ්|charge කරන්න", re.I),
    "age": re.compile(r"\b(what ages?|age range|which ages?|suitable for|ok for|okay for|good for|recommended age|wayasa)\b|වයස", re.I),
    "rating": re.compile(r"\b(rating|ratings|rated|stars?|score)\b|ඇගයීම", re.I),
    "about": re.compile(r"\b(tell me (more )?about|more (about|on|info|details)|details?|describe|about (the|number|#)|what is|wisthara)\b|විස්තර", re.I),
}
# an age or a budget stated in Sinhala or Singlish forms that the rule reader does not read: such a message is a
# request for the reader, even if it also contains a word like "thiyenawada" (is there ...?)
LOCAL_FACT = re.compile(r"අවුරුදු\s*\d+|\d+\s*(යි|ක්)?\s*අවුරුදු|මාස\s*\d+|\d+\s*මාස|රු\.?\s*\d{3,}|\d{3,}\s*ට\b|"
                        r"\b(awurudu|aurudu|avurudu|awrudu|masa|age)\s*\d+|\b\d+\s*(awurudu|aurudu|avurudu|awrudu)\b", re.I)
_ORDINALS = [("first", "1st", "palaweni", "palamu", "පළමු"), ("second", "2nd", "deweni", "දෙවෙනි", "දෙවන"),
             ("third", "3rd", "thunweni", "තුන්වෙනි", "තුන්වන"), ("fourth", "4th", "hatharaweni", "හතරවෙනි", "හතරවන"),
             ("fifth", "5th", "pasweni", "පස්වෙනි"), ("sixth", "6th", "hayaweni", "හයවෙනි"),
             ("seventh", "7th"), ("eighth", "8th"), ("ninth", "9th")]
_REF_STOP = {"this", "that", "these", "those", "with", "about", "what", "which", "does", "have", "much", "more", "tell",
             "toys", "toy", "kids", "from", "your", "need", "needs", "there", "price", "cost", "number", "show", "one",
             "ones", "they", "them", "many", "stock", "rated", "rating", "ratings", "suitable", "good", "okay", "best",
             "year", "years", "old", "ages", "age", "please", "like", "want", "compare", "reviews", "review", "parents"}


def language(text: str, default: str = "english") -> str:
    """Language of a parent's message for the assistant's fixed sentences: Sinhala script -> sinhala; Latin letters
    with Singlish words (configs/chat.yaml singlish_markers, also as '5000ta', 'puthata' endings) -> singlish; a
    message with no letters keeps the conversation's language; anything else is treated as English."""
    if SINHALA_CHARS.search(text):
        return "sinhala"
    words = _WORD.findall(text.lower())
    if not words:
        return default
    markers = set(load("chat")["singlish_markers"])
    if any(w in markers for w in words) or re.search(r"\d(ta|k ta|i|yi)\b", text.lower()):
        return "singlish"
    return "english" if len(words) >= 2 or default == "english" else default


def phrase(key: str, lang: str = "english", **kw) -> str:
    """A fixed sentence of the assistant in the conversation's language (English when the language lacks the key).
    A list of variants is indexed by kw['pick'] (a seeded choice, so wording varies between turns but is repeatable)."""
    ph = load("chat")["phrases"]
    v = ph.get(lang, {}).get(key)
    if v is None:
        v = ph["english"][key]
    if isinstance(v, list):
        v = v[kw.pop("pick", 0) % len(v)]
    kw.pop("pick", None)
    return v.format(**kw) if kw else v


def _age_phrase(age: float, lang: str) -> str:
    if age < 2 and abs(age * 12 - round(age * 12)) < 1e-6 and age * 12 != 12:
        return phrase("age_months", lang, n=f"{age * 12:g}")
    return phrase("age_years", lang, n=f"{age:g}")


def lead_in(form: PreferenceForm, n: int, lang: str, carried: list[str], relaxed: bool, pick: int) -> str:
    """The sentence above the recommendations, built from the form the parent's request was read into (no model)."""
    likes = ", ".join(form.interests[:2]) or (form.product_type or "").replace("_", " ")
    age = form.child_age_years
    kw = {"age": _age_phrase(age, "english") if age is not None else "", "age_n": f"{age:g}" if age is not None else "", "likes": likes}
    who = (phrase("who_age_likes", lang, **kw) if age is not None and likes else phrase("who_age", lang, **kw) if age is not None
           else phrase("who_likes", lang, **kw) if likes else "")
    budget = phrase("budget", lang, budget=f"{form.budget_max_lkr:,.0f}") if form.budget_max_lkr is not None else ""
    n = load("chat")["phrases"].get(lang, {}).get("numbers", {}).get(n, n)
    if who:
        text = phrase("lead", lang, pick=pick, who=who, who_lower=who[0].lower() + who[1:], budget=budget, n=n)
    else:
        text = phrase("lead_plain", lang, pick=pick, n=n)
    kept = [c for c in carried if c != "product_type" or "interests" not in carried]
    if kept:
        names = load("chat")["phrases"].get(lang, {}).get("field_names") or load("chat")["phrases"]["english"]["field_names"]
        text += phrase("kept", lang, fields=" and ".join(names[c] for c in kept[:2]))
    if relaxed:
        text += phrase("relaxed", lang)
    return " ".join(text.split())


def pseudo_request(form: PreferenceForm) -> str:
    """A request line rebuilt from the form, for evidence selection on a later turn (the message text is not kept)."""
    parts = ["toy"]
    if form.child_age_years is not None:
        parts.append(f"for a {form.child_age_years:g} year old")
    if form.interests or form.product_type:
        parts.append("who likes " + ", ".join(form.interests or [form.product_type.replace("_", " ")]))
    if form.budget_max_lkr is not None:
        parts.append(f"under Rs {form.budget_max_lkr:,.0f}")
    return " ".join(parts)


def refs(text: str, session: Session) -> tuple[list[int], bool]:
    """Numbers of the shown toys a message refers to (1-based, in order of mention) and whether a reference was made
    that points outside what was shown. '#2', 'number 2', 'the second one', 'deweni eka', a bare digit, 'the last
    one', or words that occur in the title of exactly one toy of the latest answer."""
    t = text.lower()
    found: list[tuple[int, int]] = []
    for m in re.finditer(r"(?:#|\b(?:number|no\.?|option|toy|item|anka|අංක)\s*)(\d{1,2})\b|(?<![\d,.])\b(\d)\b(?![\d,.]|\s*(?:k\b|year|yr|month|awurudu|aurudu))", t):
        found.append((m.start(), int(m.group(1) or m.group(2))))
    for n, words in enumerate(_ORDINALS, 1):
        for w in words:
            for m in re.finditer(rf"(?<![a-z]){re.escape(w)}(?![a-z])", t):
                found.append((m.start(), n))
    if re.search(r"\b(last|final|anthima)\b|අන්තිම", t) and session.shown:
        found.append((len(t), session.shown))
    nums = [n for _, n in sorted(found)]
    nums = list(dict.fromkeys(nums))
    bad = any(n < 1 or n > session.shown for n in nums)
    nums = [n for n in nums if 1 <= n <= session.shown]
    if not nums and not bad and session.page:                # a word from one title: "how much is the jeep?"
        titles = products().set_index("parent_asin").loc[session.page, "title"].str.lower()
        words = {w for w in _WORD.findall(t) if len(w) >= 4 and w not in _REF_STOP}
        hits = [i for i, title in enumerate(titles) if any(re.search(rf"\b{re.escape(w)}", title) for w in words)]
        if len(hits) == 1:
            nums = [session.shown - len(session.page) + hits[0] + 1]
    return nums, bad


@cache
def _stock() -> dict[str, bool]:
    """Stock flags of the dataset, where it has them (the local-context catalogue); the pipeline does not filter on them."""
    import pandas as pd

    from .config import DATA
    try:
        df = pd.read_parquet(DATA / "products.parquet", columns=["parent_asin", "in_stock"])
    except Exception:  # noqa: BLE001 - the Amazon research dataset has no stock column
        return {}
    return dict(zip(df["parent_asin"], df["in_stock"].astype(bool), strict=True))


def _facts(asin: str) -> dict:
    from .explain import evidence
    f = dict(evidence.facts(asin))
    f["rank"] = None
    return f


def _short(title: str, n: int = 60) -> str:
    return title if len(title) <= n else title[: n - 1].rsplit(" ", 1)[0] + " …"


def _price_value(f: dict) -> float | None:
    m = re.search(r"[\d,]+(?:\.\d+)?", f.get("price") or "")
    return float(m.group().replace(",", "")) if m else None


def _answer(session: Session, lang: str, intent: str, message: str, facts_used: list[dict], products_out: list[dict] | None = None,
            **extra) -> dict:
    return _reply("answer", message, session, intent=intent, lang=lang, facts_used=facts_used, products=products_out or [],
                  suggestions=suggestions("answer", session), **extra)


def suggestions(kind: str, session: Session, form: PreferenceForm | None = None, items: list[dict] | None = None) -> list[dict]:
    """Quick replies under an answer: label shown on the chip and the message it sends (English, deterministic)."""
    out = []
    if kind == "recommendation" and items:
        first = items[0]["rank"]
        out.append({"label": f"Tell me more about #{first}", "message": f"tell me more about number {first}"})
        if len(items) > 1:
            out.append({"label": "Which is cheapest?", "message": "which is the cheapest?"})
            out.append({"label": f"Compare #{first} and #{items[1]['rank']}", "message": f"compare {first} and {items[1]['rank']}"})
        prices = [v for v in (_price_value(it) for it in items) if v]
        if prices and form is not None:
            cap = int((min(prices) - 1) // 500 * 500)
            if cap > 0 and (form.budget_max_lkr is None or cap < form.budget_max_lkr):
                out.append({"label": f"Under Rs {cap:,}", "message": f"under Rs {cap}"})
        if session.shown < len(session.ranked):
            out.append({"label": "More options", "message": "more options"})
    elif kind == "answer":
        if len(session.page) > 1:
            out.append({"label": "Which is cheapest?", "message": "which is the cheapest?"})
        if session.shown < len(session.ranked):
            out.append({"label": "More options", "message": "more options"})
    if session.form is not None or session.ranked:
        out.append({"label": "Start over", "message": "start over"})
    return out


def follow_up(text: str, session: Session, system: System, lang: str, on_status) -> dict | None:
    """Answer a message about toys that were already shown, from the catalogue and the review quotes only.
    Returns None when the message is not such a question (it then goes to the reader as a new or refined request)."""
    if RESET.search(text):
        session.form, session.ranked, session.shown, session.page = None, [], 0, []
        return _reply("prompt", phrase("reset", lang), session, intent="reset", lang=lang, suggestions=[])
    read = rules.extract(text)
    if read.child_age_years is not None or read.budget_max_lkr is not None or read.avoid or LOCAL_FACT.search(text):
        return None                                       # states an age, a budget or a constraint: a request
    if is_store_question(text) and not refs(text, session)[0]:
        return None                                       # delivery, orders, payment: the store's answer, not a toy fact
    is_more, is_compare = bool(MORE.search(text)), bool(COMPARE.search(text))
    sup = next((k for k, rx in SUPERLATIVE.items() if rx.search(text)), None)
    attr = next((k for k, rx in ATTRIBUTE.items() if rx.search(text)), None)
    if not (is_more or is_compare or sup or attr):
        return None
    if not session.ranked:
        if is_store_question(text) or not (is_more or is_compare or sup):
            return None                                   # nothing shown yet: a store question or a new request
        return _reply("prompt", phrase("no_products", lang), session, intent="no_products", lang=lang, suggestions=[])
    if is_more and not (is_compare or sup or attr):
        return more_options(session, system, lang, on_status)
    nums, bad = refs(text, session)
    if bad and not nums:
        return _reply("prompt", phrase("bad_ref", lang, shown=session.shown), session, intent="bad_reference", lang=lang,
                      suggestions=suggestions("answer", session))
    shown_ids = session.ranked[:session.shown]
    page_ranks = list(range(session.shown - len(session.page) + 1, session.shown + 1))
    if is_compare:
        if len(nums) < 2:
            nums = page_ranks[:2] if len(page_ranks) >= 2 and not nums else nums
        if len(nums) < 2:
            return _reply("prompt", phrase("which_one", lang), session, intent="clarify", lang=lang, suggestions=suggestions("answer", session))
        a, b = nums[:2]
        lines, used, cards = [phrase("compare", lang, a=a, b=b)], [], []
        for n in (a, b):
            f = _facts(shown_ids[n - 1])
            lines.append(phrase("compare_line", lang, rank=n, title=_short(f["title"]), age=f["age"].replace(" years", ""), rating=f["rating"],
                                price_or_unknown=f["price"] or phrase("price_phrase_unknown", lang)))
            used += [{"id": f["asin"], "field": k, "value": f[k]} for k in ("price", "age", "rating")]
            cards.append(_product(shown_ids[n - 1], None, n))
        return _answer(session, lang, "compare", "\n".join(lines), used, cards)
    if sup:
        cand = [(n, _facts(shown_ids[n - 1])) for n in page_ranks]
        if sup in ("cheapest", "priciest"):
            priced = [(n, f) for n, f in cand if _price_value(f) is not None]
            if not priced:
                return _answer(session, lang, sup, phrase("no_prices", lang), [])
            n, f = (min if sup == "cheapest" else max)(priced, key=lambda x: _price_value(x[1]))
            msg, used = phrase(sup, lang, rank=n, title=_short(f["title"]), price=f["price"]), [{"id": f["asin"], "field": "price", "value": f["price"]}]
        elif sup == "best_rated":
            n, f = max(cand, key=lambda x: float(re.match(r"[\d.]+", x[1]["rating"]).group()))
            msg, used = phrase(sup, lang, rank=n, title=_short(f["title"]), rating=f["rating"]), [{"id": f["asin"], "field": "rating", "value": f["rating"]}]
        else:
            n, f = min(cand, key=lambda x: float(re.match(r"[\d.]+", x[1]["age"]).group()))
            msg, used = phrase(sup, lang, rank=n, title=_short(f["title"]), age=f["age"].replace(" years", "")), [{"id": f["asin"], "field": "age", "value": f["age"]}]
        return _answer(session, lang, sup, msg, used, [_product(f["asin"], None, n)])
    if not nums:
        if attr in ("price", "age", "rating") and len(page_ranks) > 1:      # no toy named: answer for the latest answer's toys
            head = phrase({"price": "all_prices", "age": "all_ages", "rating": "all_ratings"}[attr], lang)
            lines, used = [head], []
            for n in page_ranks:
                f = _facts(shown_ids[n - 1])
                val = f[attr] or phrase("price_phrase_unknown", lang)
                lines.append(phrase("list_line", lang, rank=n, title=_short(f["title"], 48), value=val))
                used.append({"id": f["asin"], "field": attr, "value": f[attr]})
            return _answer(session, lang, f"{attr}_all", "\n".join(lines), used)
        if len(page_ranks) == 1:
            nums = page_ranks
        else:
            return _reply("prompt", phrase("which_one", lang), session, intent="clarify", lang=lang, suggestions=suggestions("answer", session))
    n = nums[0]
    asin = shown_ids[n - 1]
    f = _facts(asin)
    title = _short(f["title"])
    card = [_product(asin, None, n)]
    if attr == "price":
        msg = phrase("price", lang, title=title, price=f["price"]) if f["price"] else phrase("price_unknown", lang, title=title)
        used = [{"id": asin, "field": "price", "value": f["price"]}]
    elif attr == "age":
        msg, used = phrase("age", lang, title=title, age=f["age"].replace(" years", "")), [{"id": asin, "field": "age", "value": f["age"]}]
    elif attr == "rating":
        msg, used = phrase("rating", lang, title=title, rating=f["rating"]), [{"id": asin, "field": "rating", "value": f["rating"]}]
    elif attr == "stock":
        st = _stock().get(asin)
        msg = phrase("stock_unknown" if st is None else "stock_yes" if st else "stock_no", lang, title=title)
        used = [{"id": asin, "field": "in_stock", "value": st}]
    elif attr == "batteries":
        b = f.get("batteries")
        msg = phrase("batteries_yes", lang, title=title, batteries=str(b).lower()) if b else phrase("batteries_unknown", lang, title=title)
        used = [{"id": asin, "field": "batteries", "value": b}]
    elif attr == "why":
        from .explain import evidence
        qs = evidence.quotes(asin, pseudo_request(session.form) if session.form else "", session.form or PreferenceForm())
        msg = phrase("why", lang, title=title) if qs else phrase("why_none", lang, title=title)
        msg += "".join(f'\n"{q["text"]}" [{q["id"]}]' for q in qs)
        used = [{"id": asin, "field": "review", "value": q["text"]} for q in qs]
        card[0]["evidence"] = [{"id": q["id"], "text": q["text"], "rating": q.get("rating")} for q in qs]
        return _answer(session, lang, "why", msg, used, card, quotes=card[0]["evidence"])
    else:
        msg = phrase("about", lang, title=title, category=f["category"], age=f["age"].replace(" years", ""), rating=f["rating"],
                     price_phrase=phrase("price_phrase", lang, price=f["price"]) if f["price"] else phrase("price_phrase_unknown", lang))
        used = [{"id": asin, "field": k, "value": f[k]} for k in ("category", "age", "price", "rating")]
    return _answer(session, lang, attr, msg, used, card)


def more_options(session: Session, system: System, lang: str, on_status) -> dict:
    """The next toys of the stored ranking, explained by the same path as the first three."""
    top_n = load("explain")["top_n"]
    ids = session.ranked[session.shown:session.shown + top_n]
    if not ids:
        return _reply("prompt", phrase("no_more", lang), session, intent="more", lang=lang, suggestions=suggestions("answer", session))
    from .explain import generate
    form = session.form or PreferenceForm()
    t0 = time.perf_counter()
    expl = {}
    if system.explainer != "none":
        on_status("writing")
        expl = generate.explain(pseudo_request(form), form, ids, system.explainer, top_n=len(ids), opts=system.writer_opts)
    start = session.shown
    items = [_product(a, expl.get(a), start + i + 1) for i, a in enumerate(ids)]
    session.shown, session.page = start + len(ids), list(ids)
    timings = {"extract_s": 0.0, "retrieve_s": 0.0, "explain_s": round(time.perf_counter() - t0, 3)}
    timings["total_s"] = timings["explain_s"]
    tokens = {"reader_in": 0, "reader_out": 0, "writer_in": sum(e.get("slm_tokens_in", 0) or 0 for e in expl.values()),
              "writer_out": sum(e.get("slm_tokens_out", 0) or 0 for e in expl.values()), "cloud": 0}
    return _reply("recommendation", phrase("more", lang, n=len(items)), session, intent="more", lang=lang, form=form.model_dump(),
                  read=form.model_dump(), carried=[], products=items, more=[], ranked=list(session.ranked), relaxed=False,
                  reader_fallback=False, guarded=[], timings=timings, tokens=tokens, facts_used=[],
                  suggestions=suggestions("recommendation", session, form, items))


def respond_natural(text: str, session: Session, system: System, more: int | None, on_status) -> dict:
    """respond() with the dialogue manager: the same reader, retrieval, filters, evidence and explanation path, with
    follow-up answers from the catalogue, a lead-in built from the form and sentences in the parent's language."""
    more = load("chat")["more_results"] if more is None else more
    session.turns += 1
    session.updated = time.time()
    text = " ".join((text or "").split())[:MAX_CHARS]
    lang = session.lang = language(text, session.lang) if text else session.lang

    def prompt(key: str, intent: str, **extra) -> dict:
        return _reply("prompt", phrase(key, lang), session, intent=intent, lang=lang,
                      suggestions=suggestions("prompt", session), **extra)
    if not text:
        return prompt("empty", "empty")
    if GREETING.match(text):
        return prompt("welcome", "greeting")
    if THANKS.match(text):
        return prompt("goodbye", "thanks")
    answer = follow_up(text, session, system, lang, on_status)
    if answer is not None:
        return answer
    if is_store_question(text):
        return prompt("store", "store")

    on_status("reading")
    t0 = time.perf_counter()
    read, info = extract(text, system.extractor, use_cache=False, opts=system.extractor_opts, store=False)
    extract_s = info.get("latency_s", time.perf_counter() - t0)
    timing = {"extract_s": round(extract_s, 3)}
    if is_empty(read):
        return prompt("need_more" if session.form is None else "unclear_follow_up", "unclear", read=read.model_dump(), timings=timing)
    form, carried = merge(session.form, read)
    if form.child_age_years is None and load("chat")["ask_age"]:
        session.form = form
        return prompt("ask_age", "ask_age", read=read.model_dump(), form=form.model_dump(), carried=carried, timings=timing)

    # the same two steps recommend() runs in one call, split so that the status can be reported between them:
    # retrieval and filters with the merged form as the reading, then the explanation path on the ranked toys
    on_status("searching")
    res: Result = recommend(text, replace(system, extractor="gold", extractor_opts={}, explainer="none"), gold=form.model_dump())
    top_n = load("explain")["top_n"]
    expl, explain_s = {}, 0.0
    if system.explainer != "none" and res.ranked:
        on_status("writing")
        from .explain import generate
        t1 = time.perf_counter()
        if load("chat").get("local_reasons", {}).get(lang) == "local_template":
            # a Singlish or Sinhala customer: listed facts and the original quote, fixed words in the customer's language
            from .explain import template
            expl = generate.explain(text, form, res.ranked, "template")
            words = load("chat")["phrases"][lang]
            for e in expl.values():
                e.update(text=template.render_local(e["facts"], e["evidence"], words), source="template_local")
        else:
            expl = generate.explain(text, form, res.ranked, system.explainer, opts=system.writer_opts)
        explain_s = time.perf_counter() - t1
    session.form = form
    session.ranked, session.shown, session.page = list(res.ranked), min(top_n, len(res.ranked)), list(res.ranked[:top_n])
    items = [_product(a, expl.get(a), i + 1) for i, a in enumerate(res.ranked[:top_n])]
    others = [_product(a, None, i + 1 + top_n) for i, a in enumerate(res.ranked[top_n:top_n + more])]
    timings = {**timing, "retrieve_s": round(res.timings.get("retrieve_s", 0.0), 3), "explain_s": round(explain_s, 3)}
    timings["total_s"] = round(sum(timings.values()), 3)
    tokens = {"reader_in": info.get("slm_tokens_in") or info.get("tokens_in") or 0,
              "reader_out": info.get("slm_tokens_out") or info.get("tokens_out") or 0,
              "writer_in": sum(e.get("slm_tokens_in", 0) or 0 for e in expl.values()),
              "writer_out": sum(e.get("slm_tokens_out", 0) or 0 for e in expl.values()),
              "cloud": int((info.get("tokens_in") or 0) + (info.get("tokens_out") or 0)) if system.extractor == "llm" else 0}
    if not items:
        return prompt("nothing", "nothing", form=form.model_dump(), read=read.model_dump(), carried=carried, timings=timings)
    pick = session.turns + len(form.interests) + int(form.child_age_years or 0)
    message = lead_in(form, len(items), lang, carried, bool(res.relaxed), pick)
    return _reply("recommendation", message, session, intent="recommend", lang=lang, form=form.model_dump(), read=read.model_dump(),
                  carried=carried, products=items, more=others, ranked=list(res.ranked), relaxed=bool(res.relaxed),
                  reader_fallback=bool(info.get("fallback")), guarded=info.get("guarded", []), timings=timings, tokens=tokens,
                  facts_used=[], suggestions=suggestions("recommendation", session, form, items))
