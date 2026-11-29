"""Small-language-model extractor.

Default (M_slm_final): Qwen2.5-0.5B + LoRA adapter, run in-process with MLX. The fine-tuned model needs only a
one-line instruction, which is where most of the token saving over the cloud model comes from.
Round 6: with extractor_opts {"backend": "local", ...} the same job is sent to a local llama.cpp or MLX server
(newer open-weight models, quantized, optionally with JSON-schema constrained decoding).
Invalid JSON or schema violations fall back to the rule-based extractor; so does a failed local server (recorded as
`error`, never cached).
"""
from __future__ import annotations

import json
import time
from functools import cache

from ..config import MODELS, ROOT, load
from . import rules
from .schema import AVOIDS, PRODUCT_TYPES, PreferenceForm, form_json_schema, parse_form

SYSTEM_PROMPT = "Fill the toy preference form as JSON."
SCHEMA_HINT = ("Answer with one JSON object only, with exactly these keys: child_age_years (number or null), "
               "budget_max_lkr (number or null), interests (list of 0-4 short lowercase topics), product_type (one of "
               f"{', '.join(PRODUCT_TYPES)}, or null) and avoid (list drawn from {', '.join(AVOIDS)}).")
NUEXTRACT_TEMPLATE = {"child_age_years": "number", "budget_max_lkr": "number", "interests": ["string"],
                      "product_type": [*PRODUCT_TYPES], "avoid": [[*AVOIDS]]}


@cache
def _model():
    from mlx_lm import load as mlx_load
    cfg = load("extractor")
    path = MODELS / cfg["adapter"]
    if not (path / "adapters.safetensors").exists():          # never silently run the base model (code review C29)
        raise FileNotFoundError(f"LoRA adapter missing: {path}/adapters.safetensors - train it with "
                                f"scripts/training/train_extractor.py --data {cfg['train_data']} --adapter {path}")
    model, tok = mlx_load(cfg["mlx_model"], adapter_path=str(path))
    return model, tok, True


def generate_raw(text: str) -> tuple[str, int, int]:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler
    model, tok, _ = _model()
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    n_in = len(tok.encode(prompt))
    out = generate(model, tok, prompt=prompt, max_tokens=load("extractor")["inference"]["max_tokens"],
                   sampler=make_sampler(temp=0.0), verbose=False)
    return out, n_in, len(tok.encode(out))


@cache
def _fewshot_rows() -> tuple[tuple[str, str], ...]:
    """The (request, form JSON) pairs for the few-shot prompt: training rows listed in configs/local_models.yaml,
    leakage-tested against the evaluation requests (tests/test_local_reader.py)."""
    ids = load("local_models")["reader_prompts"]["guide_v3_fs4"].get("fewshot_rows") or []
    if not ids:
        return ()
    lines = (ROOT / load("extractor")["train_data"] / "train.jsonl").read_text().splitlines()
    out = []
    for i in ids:
        msgs = json.loads(lines[i])["messages"]
        out.append((msgs[1]["content"], msgs[2]["content"]))
    return tuple(out)


def messages(text: str, prompt: str) -> list[dict]:
    """Prompt variants for the local readers (round 6)."""
    if prompt == "finetuned":                       # what the LoRA readers were trained on
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
    if prompt == "guide_v3_fs4":                    # label guide v3 (no evaluation phrases) + training examples
        from .llm import SYSTEM as GUIDE
        msgs = [{"role": "system", "content": f"{GUIDE}\n\n{SCHEMA_HINT}"}]
        for user, form_json in _fewshot_rows():
            msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": form_json}]
        return msgs + [{"role": "user", "content": text}]
    if prompt == "nuextract":                       # NuExtract: the template goes in as a chat-template variable
        return [{"role": "user", "content": text}]
    raise ValueError(f"unknown reader prompt {prompt!r}")


def _extract_local(text: str, opts: dict) -> tuple[PreferenceForm, dict]:
    from .. import local_llm
    extra = {"template": json.dumps(NUEXTRACT_TEMPLATE)} if opts.get("prompt") == "nuextract" else None
    t0 = time.perf_counter()
    try:
        raw, usage = local_llm.chat(messages(text, opts.get("prompt", "finetuned")), role="reader",
                                    max_tokens=load("extractor")["inference"]["max_tokens"],
                                    schema=form_json_schema() if opts.get("constrained") else None,
                                    expect=local_llm.expected_identity(opts), extra_kwargs=extra)
    except local_llm.LocalFailure as e:             # infrastructure failure: rules fallback, recorded, never cached
        info = {"slm_tokens_in": e.usage.get("tokens_in", 0), "slm_tokens_out": e.usage.get("tokens_out", 0),
                "latency_s": time.perf_counter() - t0, "fallback": True, "error": str(e), "backend": "local",
                "local_model": opts.get("local_model"), "raw": ""}
        return rules.extract(text), info
    form = parse_form(local_llm._json_part(raw))
    info = {"slm_tokens_in": usage["tokens_in"], "slm_tokens_out": usage["tokens_out"],
            "latency_s": time.perf_counter() - t0, "fallback": form is None, "raw": raw[:300], "backend": "local",
            "local_model": opts.get("local_model"), "finish_reason": usage.get("finish_reason"),
            "thinking_leak": "<think" in raw or usage.get("reasoning_chars", 0) > 0}
    if form is None:
        form = rules.extract(text)
    return form, info


def extract(text: str, opts: dict | None = None) -> tuple[PreferenceForm, dict]:
    if opts and opts.get("backend") == "local":
        return _extract_local(text, opts)
    _model()                                  # load outside the timed region (code review C33); a missing adapter is loud
    t0 = time.perf_counter()
    try:
        raw, n_in, n_out = generate_raw(text)
    except Exception as e:  # noqa: BLE001 - a generation failure falls back to rules and is recorded (never cached)
        return rules.extract(text), {"slm_tokens_in": 0, "slm_tokens_out": 0, "latency_s": time.perf_counter() - t0,
                                     "adapter": True, "fallback": True, "error": str(e), "raw": ""}
    form = parse_form(raw)
    info = {"slm_tokens_in": n_in, "slm_tokens_out": n_out, "latency_s": time.perf_counter() - t0,
            "adapter": _model()[2], "fallback": form is None, "raw": raw[:300]}
    if form is None:
        form = rules.extract(text)
    return form, info
