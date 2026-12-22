"""Lamaa World chat assistant: web interface and API in front of the evaluated small-model pipeline.

    final/chat-system/run_chat.sh                 # pre-flight, model server, then this app on http://127.0.0.1:8000

Endpoints
    GET  /                 the chat page (static/index.html)
    GET  /api/health       which system and models are serving, on which dataset
    POST /api/chat         {"session_id": "...", "message": "..."} -> the reply (toyrec.chat.respond)
    POST /api/reset        {"session_id": "..."} -> forget the conversation

The app binds to 127.0.0.1. Requests are answered one at a time, as the local models have one slot each. A
conversation is remembered as its last preference form only; no message text is stored or logged
(logs/chat/requests.jsonl holds timings, token counts and outcome flags).
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from toyrec import chat
from toyrec.catalog import products, reviews
from toyrec.config import DATASET, ROOT, load
from toyrec.pipeline import is_local, warm_up
from toyrec.systems import SYSTEMS

HERE = Path(__file__).resolve().parent
ALLOWED = ("M6_r", "M_slm_si_final", "M_slm_final", "M_rules_final")     # local systems only: no cloud call at request time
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
    chat.respond("A toy for a 5 year old.", chat.Session(), SYSTEM)     # generic warm request, not an evaluation text
    app.state.ready_s = round(time.perf_counter() - t0, 1)
    app.state.info = describe()
    yield


app = FastAPI(title="Lamaa World chat assistant", lifespan=lifespan)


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


@app.post("/api/chat")
def chat_turn(body: ChatIn):
    t0 = time.perf_counter()
    sid = body.session_id
    try:
        with lock:                                    # one request at a time: each local model has one slot
            sid, session = session_for(body.session_id)
            queued_s = time.perf_counter() - t0
            reply = chat.respond(body.message, session, SYSTEM)
    except Exception as e:                            # a model or server failure must not take the page down
        log({"ts": time.time(), "system": NAME, "ok": False, "error": type(e).__name__})
        return JSONResponse(status_code=503, content={
            "type": "error", "session_id": sid,
            "message": "The assistant is not available right now. Please try again in a moment or contact the store."})
    wall = time.perf_counter() - t0
    reply.update(session_id=sid, wall_s=round(wall, 3), queued_s=round(queued_s, 3), system=NAME)
    log({"ts": time.time(), "system": NAME, "ok": True, "type": reply["type"], "wall_s": reply["wall_s"],
         "timings": reply.get("timings"), "tokens": reply.get("tokens"), "relaxed": reply.get("relaxed"),
         "reader_fallback": reply.get("reader_fallback"), "carried": reply.get("carried"),
         "own_text": [p.get("own_text") for p in reply.get("products", [])], "n_chars": len(body.message)})
    return reply


@app.post("/api/reset")
def reset(body: ResetIn):
    with lock:
        sessions.pop(body.session_id, None)
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
