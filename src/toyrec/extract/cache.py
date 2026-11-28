"""Extraction cache: the same (extractor, model, request text) always gives the same form.

Keeps comparisons between rounds clean (a re-run of the cloud model would give slightly different forms) and
avoids paying twice. The original usage (tokens, latency, cost) is stored with the form and reported on hits.
"""
from __future__ import annotations

import hashlib
import json

from ..config import RESULTS
from .schema import PreferenceForm

PATH = RESULTS / "cache" / "extractions.jsonl"
_mem: dict[str, dict] | None = None


def _key(extractor: str, model_id: str, text: str) -> str:
    return hashlib.sha1(f"{extractor}\n{model_id}\n{text}".encode()).hexdigest()


def _load() -> dict[str, dict]:
    global _mem
    if _mem is None:
        _mem = {}
        if PATH.exists():
            for line in PATH.open():
                r = json.loads(line)
                _mem[r["key"]] = r
    return _mem


def get(extractor: str, model_id: str, text: str) -> tuple[PreferenceForm, dict] | None:
    r = _load().get(_key(extractor, model_id, text))
    if r is None:
        return None
    return PreferenceForm.model_validate(r["form"]), {**r["info"], "cached": True}


def put(extractor: str, model_id: str, text: str, form: PreferenceForm, info: dict) -> None:
    k = _key(extractor, model_id, text)
    rec = {"key": k, "extractor": extractor, "model": model_id, "text": text, "form": form.model_dump(),
           "info": {kk: v for kk, v in info.items() if kk != "raw"}}
    _load()[k] = rec
    PATH.parent.mkdir(parents=True, exist_ok=True)
    with PATH.open("a") as f:
        f.write(json.dumps(rec) + "\n")
