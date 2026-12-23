"""Lamaa World chat assistant, version 2 (natural chat): web interface and API in front of the evaluated pipeline.

    final2/chat-system/run_chat.sh                # pre-flight, model server, then this app on http://127.0.0.1:8000

Endpoints
    GET  /                 the chat page (static/index.html)
    GET  /api/health       which system and models are serving, on which dataset
    POST /api/chat         {"session_id": "...", "message": "..."} -> the reply (toyrec.chat.respond, natural=True)
    POST /api/chat/stream  the same as Server-Sent Events: "status" events (reading, searching, writing) while the
                           answer is produced, then one "reply" event with the full reply
    POST /api/reset        {"session_id": "..."} -> forget the conversation

Version 2 adds the rule-based dialogue manager of toyrec.chat (follow-up questions about a toy answered from the
catalogue, more options, comparisons, start over, sentences in English, Singlish and Sinhala) and status events for
a typing indicator. The reader, retrieval, filters, evidence and explanation path are the same code as in final/.

The app binds to 127.0.0.1. Requests are answered one at a time, as the local models have one slot each. A
conversation is remembered as its last preference form only; no message text is stored or logged
(logs/chat/requests.jsonl holds timings, token counts and outcome flags).
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from toyrec import chat
from toyrec.catalog import products, reviews
from toyrec.config import DATASET, ROOT, load
from toyrec.pipeline import is_local, warm_up
from toyrec.systems import SYSTEMS

HERE = Path(__file__).resolve().parent
ALLOWED = ("M6_r", "M10_final", "M10b_final", "M_slm_si_final", "M_slm_final", "M_rules_final")     # local systems only: no cloud call at request time
NAME = os.environ.get("TOYREC_CHAT_SYSTEM", "M6_r")
if NAME not in ALLOWED:
    raise SystemExit(f"TOYREC_CHAT_SYSTEM must be one of {ALLOWED}")
WRITER = os.environ.get("TOYREC_CHAT_WRITER") or None            # model | template; default: configs/chat.yaml per dataset
SYSTEM = chat.serving_system(SYSTEMS[NAME], DATASET, WRITER)
SESSION_TTL_S, MAX_SESSIONS = load("chat")["session"]["ttl_s"], load("chat")["session"]["max_sessions"]
LOG = ROOT / "logs" / "chat" / "requests.jsonl"
sessions: dict[str, chat.Session] = {}
lock = threading.Lock()


def describe() -> dict:
    """The models behind this system, read from the configuration (nothing typed here)."""
    ex, explain = load("extractor"), load("explain")
    if SYSTEM.extractor == "rules":
        reader = "rule reader (no model)"
    elif is_local(SYSTEM.extractor_opts):
        o = SYSTEM.extractor_opts
        cand = load("local_models")["candidates"][o["local_model"]]
        reader = f"{cand.get('label', o['local_model'])} ({o['format']} {o['quant']}" + (f", LoRA {o['adapter']})" if o.get("adapter") else ")")
    else:
        reader = f"{ex['mlx_model']} + LoRA {ex['adapter']}"
    w = {**explain["writer"], **SYSTEM.writer_opts}
    writer = ("evidence template (no model)" if SYSTEM.explainer == "template"
              else w["slm_model"] + (f" + LoRA {w['adapter']}" if w.get("adapter") else ""))
    return {"system": NAME, "dataset": DATASET, "reader": reader, "writer": writer,
            "verifier": (explain["claim_check"]["nli"]["model"] if SYSTEM.explainer == "slm"
                         and (SYSTEM.writer_opts.get("nli_mode") or explain["claim_check"]["nli"]["mode"]) != "off" else None),
            "explanations": ("evidence template" if SYSTEM.explainer != "slm" else "fine-tuned writer behind the rule checks, template fallback"
                             if SYSTEM.writer_opts.get("adapter") else "small writer behind three checks, template fallback"),
            "products": int(len(products())), "reviews": int(len(reviews())), "cloud_calls": 0,
            "writer_mode": ("finetuned" if SYSTEM.writer_opts.get("adapter") else "model") if SYSTEM.explainer == "slm" else "template"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    t0 = time.perf_counter()
    warm_up(SYSTEM)                                   # indexes, reader (or its server), writer and verifier
    chat.respond("A toy for a 5 year old.", chat.Session(), SYSTEM, natural=True)     # generic warm request, not an evaluation text
    app.state.ready_s = round(time.perf_counter() - t0, 1)
    app.state.info = describe()
    yield


app = FastAPI(title="Lamaa World chat assistant (v2)", lifespan=lifespan)
STATUS = {"reading": "reading your message", "searching": "searching the catalogue", "writing": "writing the answer"}


class ChatIn(BaseModel):
    session_id: str | None = None
    message: str = ""


class ResetIn(BaseModel):
    session_id: str


def session_for(sid: str | None) -> tuple[str, chat.Session]:
    now = time.time()
    for k in [k for k, s in sessions.items() if now - s.updated > SESSION_TTL_S]:
        del sessions[k]
    if len(sessions) >= MAX_SESSIONS:
        del sessions[min(sessions, key=lambda k: sessions[k].updated)]
    sid = sid if sid and len(sid) <= 64 else uuid.uuid4().hex
    return sid, sessions.setdefault(sid, chat.Session())


def log(row: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(row) + "\n")


@app.get("/api/health")
def health():
    from toyrec.local_llm import abort_reason
    stop = abort_reason() if is_local(SYSTEM.extractor_opts) else None
    return {"status": "stopped" if stop else "ok", "reason": stop, "ready_s": app.state.ready_s, **app.state.info}


ERROR = "The assistant is not available right now. Please try again in a moment or contact the store."


def answer(body: ChatIn, on_status=None) -> tuple[int, dict]:
    """One turn under the lock (each local model has one slot). Returns (HTTP status, reply); never raises."""
    t0 = time.perf_counter()
    sid = body.session_id
    try:
        with lock:
            sid, session = session_for(body.session_id)
            queued_s = time.perf_counter() - t0
            reply = chat.respond(body.message, session, SYSTEM, natural=True, on_status=on_status)
    except Exception as e:                            # a model or server failure must not take the page down
        log({"ts": time.time(), "system": NAME, "ok": False, "error": type(e).__name__})
        return 503, {"type": "error", "session_id": sid, "message": ERROR}
    wall = time.perf_counter() - t0
    reply.update(session_id=sid, wall_s=round(wall, 3), queued_s=round(queued_s, 3), system=NAME)
    log({"ts": time.time(), "system": NAME, "ok": True, "type": reply["type"], "intent": reply.get("intent"), "lang": reply.get("lang"),
         "wall_s": reply["wall_s"], "timings": reply.get("timings"), "tokens": reply.get("tokens"), "relaxed": reply.get("relaxed"),
         "reader_fallback": reply.get("reader_fallback"), "carried": reply.get("carried"),
         "own_text": [p.get("own_text") for p in reply.get("products", [])], "n_chars": len(body.message)})
    return 200, reply


@app.post("/api/chat")
def chat_turn(body: ChatIn):
    code, reply = answer(body)
    return reply if code == 200 else JSONResponse(status_code=code, content=reply)


@app.post("/api/chat/stream")
def chat_stream(body: ChatIn):
    """The turn as Server-Sent Events: status events as the work proceeds, then the reply (or an error event)."""
    events: queue.Queue = queue.Queue()

    def work():
        code, reply = answer(body, on_status=lambda name: events.put(("status", {"stage": name, "text": STATUS.get(name, name)})))
        events.put(("reply" if code == 200 else "error", reply))
        events.put(None)

    def stream():
        threading.Thread(target=work, daemon=True).start()
        while (item := events.get()) is not None:
            yield f"event: {item[0]}\ndata: {json.dumps(item[1], ensure_ascii=False)}\n\n"
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/reset")
def reset(body: ResetIn):
    with lock:
        sessions.pop(body.session_id, None)
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
