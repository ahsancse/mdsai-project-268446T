"""Small-language-model extractor: Qwen2.5 + LoRA adapter, run locally with MLX.

The fine-tuned model needs only a one-line instruction, which is where most of the token saving over the
cloud model comes from. Invalid JSON or schema violations fall back to the rule-based extractor.
"""
from __future__ import annotations

import time
from functools import cache

from ..config import MODELS, load
from . import rules
from .schema import PreferenceForm, parse_form

SYSTEM_PROMPT = "Fill the toy preference form as JSON."
ADAPTER = MODELS / "extractor_lora"


@cache
def _model():
    from mlx_lm import load as mlx_load
    cfg = load("extractor")
    adapter = str(ADAPTER) if (ADAPTER / "adapters.safetensors").exists() else None
    model, tok = mlx_load(cfg["mlx_model"], adapter_path=adapter)
    return model, tok, adapter is not None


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


def extract(text: str) -> tuple[PreferenceForm, dict]:
    t0 = time.perf_counter()
    raw, n_in, n_out = generate_raw(text)
    form = parse_form(raw)
    info = {"slm_tokens_in": n_in, "slm_tokens_out": n_out, "latency_s": time.perf_counter() - t0,
            "adapter": _model()[2], "fallback": form is None, "raw": raw[:300]}
    if form is None:
        form = rules.extract(text)
    return form, info
