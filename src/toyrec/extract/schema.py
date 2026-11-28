"""The preference form: the structured reading of a parent's request."""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

ProductType = Literal["building", "vehicles", "dolls", "plush", "arts_crafts", "puzzles", "games", "stem",
                      "pretend_play", "outdoor", "baby_toddler", "figures", "electronics"]
Avoid = Literal["small_parts", "batteries", "noise", "screens", "mess"]
PRODUCT_TYPES: tuple[str, ...] = ProductType.__args__
AVOIDS: tuple[str, ...] = Avoid.__args__


class PreferenceForm(BaseModel):
    """What the parent asked for. Missing information stays null/empty - never guessed."""
    child_age_years: float | None = Field(None, description="Age of the child in years (months/12).")
    budget_max_lkr: float | None = Field(None, description="Maximum price in Sri Lankan rupees.")
    interests: list[str] = Field(default_factory=list, description="1-4 short lowercase topics, e.g. 'cars', 'dinosaurs'.")
    product_type: ProductType | None = None
    avoid: list[Avoid] = Field(default_factory=list)

    @field_validator("interests")
    @classmethod
    def _norm_interests(cls, v: list[str]) -> list[str]:
        out = []
        for s in v:
            s = s.strip().lower()
            if s and any(c.isalpha() for c in s) and s not in out:   # a topic has words ('5000.0' is not one)
                out.append(s)
        return out[:4]

    @field_validator("avoid")
    @classmethod
    def _dedupe_avoid(cls, v: list[str]) -> list[str]:
        return sorted(set(v))

    def to_json(self) -> str:
        return self.model_dump_json(exclude_none=False)


def parse_form(text: str) -> PreferenceForm | None:
    """Parse model output into a form. Returns None for invalid JSON or schema violations."""
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return PreferenceForm.model_validate(json.loads(text[start:end + 1]))
    except (json.JSONDecodeError, ValidationError):
        return None
