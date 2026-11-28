"""Large-model extractor (comparison system): Claude fills the same preference form."""
from __future__ import annotations

from .. import llm
from ..config import load
from . import rules
from .schema import PreferenceForm

SYSTEM_V1 = """You read messages that parents send to a Sri Lankan online toy store and fill a preference form.
Rules:
- child_age_years: the child's age in years (convert months: 18 months = 1.5). If several children, use the youngest. null if not stated or clearly implied (toddler = 2, newborn = 0.25, baby = 0.75).
- budget_max_lkr: maximum price in Sri Lankan rupees ("5k" = 5000). null if not stated.
- interests: 1-4 short lowercase topics the child likes or the parent wants (e.g. "cars", "learning"). [] if none.
- product_type: one of the allowed values if the request clearly asks for that kind of toy, else null.
- avoid: only constraints the parent states (small_parts, batteries, noise, screens, mess).
Never guess information that is not in the message."""

SYSTEM_V2 = """You read messages that parents send to a Sri Lankan online toy store and fill a preference form.
Rules (the project's annotation guidelines):
- child_age_years: the child's age in years (months / 12, 2 decimals: 18 months = 1.5). Several children: the youngest.
  "almost 4" -> 4, "turns 3 next week" -> 3. Word ages only when no number is given: newborn 0.25, baby 0.75,
  toddler 2. null if no age.
- budget_max_lkr: maximum spend in Sri Lankan rupees. "around/about X" -> X, "5k" -> 5000, a range -> its upper end.
  Words like "cheap" without a number -> null.
- interests: 1-4 short lowercase topics the child likes or the parent asks for, including the kind of toy requested
  ("a puzzle" -> "puzzles"). Keep the parent's words and spelling (fix only obvious typos). If a specific kind and a
  broader topic are named, list both, the specific one first. [] only if the message names no topic at all.
- product_type: one of the allowed values ONLY if the message clearly asks for that kind of toy. Use null for gift
  requests that only say what the child likes ("a gift, she likes unicorns"), for learning goals ("educational",
  "something he can learn from"), for themes ("dinosaur toys"), and for kinds that fit several types (ride-ons,
  bug-catching kits, spy kits). baby_toddler is only for infant/toddler development toys (rattles, stackers, push
  toys), not for every toy for a young child.
- avoid: only constraints the parent states or directly implies: small_parts (also "puts everything in his mouth",
  "safe to chew"), batteries, noise, screens (also apps, tablets, "not electronic"), mess (slime, glitter, paint,
  "no mess").
- Messages may mix Sinhala and English (Singlish); annotate the meaning.
Never guess information that is not in the message."""
# v2 (rounds 4b-5) copied hard cases from specific evaluation requests as examples (final code review, K4); kept for the record


SYSTEM = """You read messages that parents send to a Sri Lankan online toy store and fill a preference form.
Rules:
- child_age_years: the child's age in years (months / 12, 2 decimals: 30 months = 2.5). Several children: the youngest.
  "nearly 7" -> 7, "turning 9 in May" -> 9. Word ages only when no number is given: newborn 0.25, baby 0.75,
  toddler 2. null if no age.
- budget_max_lkr: maximum spend in Sri Lankan rupees. "around/about X" -> X, "8k" -> 8000, a range -> its upper end.
  Words like "affordable" without a number -> null.
- interests: 1-4 short lowercase topics the child likes or the parent asks for, including the kind of toy requested
  ("a kite" -> "kites"). Keep the parent's words and spelling (fix only obvious typos). If a specific kind and a broader
  topic are named, list both, the specific one first ("a telescope" for a child who loves stars -> ["telescope",
  "astronomy"]). [] only if the message names no topic at all.
- product_type: one of the allowed values ONLY if the message clearly asks for that kind of toy. Use null for gift
  requests that only say what the child likes ("a present, he likes pirates"), for learning goals ("something to help
  with spelling"), for themes ("pirate toys"), and for kinds that span several of the allowed types. baby_toddler is
  only for infant/toddler development toys (rattles, activity gyms, pull-along toys), not for every toy for a young child.
- avoid: only constraints the parent states or directly implies: small_parts (also worries about choking), batteries,
  noise, screens (also apps, tablets, gadgets), mess (slime, glitter, paint, "keep the house clean").
- Messages may mix Sinhala and English (Singlish); annotate the meaning.
Never guess information that is not in the message."""
PROMPT_VERSION = "v3"   # generic examples only; v1 and v2 are kept above for the record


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
