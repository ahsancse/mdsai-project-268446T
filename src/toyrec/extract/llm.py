"""Large-model extractor (comparison system): Claude fills the same preference form."""
from __future__ import annotations

from .. import llm
from ..config import load
from . import rules
from .schema import PreferenceForm

SYSTEM = """You read messages that parents send to a Sri Lankan online toy store and fill a preference form.
Rules:
- child_age_years: the child's age in years (convert months: 18 months = 1.5). If several children, use the youngest. null if not stated or clearly implied (toddler = 2, newborn = 0.25, baby = 0.75).
- budget_max_lkr: maximum price in Sri Lankan rupees ("5k" = 5000). null if not stated.
- interests: 1-4 short lowercase topics the child likes or the parent wants (e.g. "cars", "learning"). [] if none.
- product_type: one of the allowed values if the request clearly asks for that kind of toy, else null.
- avoid: only constraints the parent states (small_parts, batteries, noise, screens, mess).
Never guess information that is not in the message."""


def extract(text: str) -> tuple[PreferenceForm, dict]:
    """Returns (form, info). Falls back to the rule extractor if the LLM call fails.

    On a fallback, info still reports the tokens and USD of a billed failed call (refusal, max_tokens cut-off,
    invalid output), taken from LLMFailure.usage; they are 0 only when no response arrived.
    """
    try:
        form, usage = llm.parse(load("llm")["comparison_model"], SYSTEM, text, PreferenceForm,
                                purpose="extract", effort=load("llm")["effort"]["comparison"], max_tokens=2000)
        return form, {**usage, "fallback": False}
    except llm.LLMFailure as e:
        return rules.extract(text), {"tokens_in": 0, "tokens_out": 0, "usd": 0.0, **e.usage,
                                     "fallback": True, "error": str(e)}
