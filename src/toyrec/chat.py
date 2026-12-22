"""Chat layer on top of the recommendation pipeline: one conversation, several turns.

The pipeline answers one request at a time. A chat needs three more things, all rule-based and model-free:
  - routing: a greeting or a thank-you is answered directly, an empty message is refused;
  - memory: a follow-up such as "under 3000" or "something quieter" refines the previous request - fields the parent
    does not restate are carried over (see merge);
  - a reply object for the user interface: the form as read, the ranked toys with their facts, the explanation shown,
    its evidence, which check a rejected draft failed, the timings and the token counts.
The reader, retrieval, filters, evidence selection, writer and checks are the evaluated pipeline, unchanged
(toyrec.pipeline); with one turn per conversation the ranking is the one the offline evaluation scored.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace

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
                         r"charges?)\b|ඩිලිවරි|ඇණවුම|ගෙවීම", re.I)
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
    """What is remembered of one conversation: the last form and the number of turns. No message text is kept."""
    form: PreferenceForm | None = None
    turns: int = 0
    updated: float = field(default_factory=time.time)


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
    if mode == "finetuned":          # round 8: the fine-tuned writer behind the gate set chosen by the round-8 rule
        return replace(system, explainer="slm", writer_opts=dict(load("explain")["finetuned_small_writer"]))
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


def respond(text: str, session: Session, system: System, more: int | None = None) -> dict:
    """Answer one chat message. Changes the session (form, turn count) and returns the reply for the interface."""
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
