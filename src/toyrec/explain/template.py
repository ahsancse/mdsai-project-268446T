"""Template explanation: always grounded by construction (fallback for model explanations)."""
from __future__ import annotations


def facts_sentence(f: dict) -> str:
    """The listed facts as text (title, category, age range, price if listed, rating)."""
    s = f"{f['title']} ({f['category']}) is recommended for ages {f['age']}"
    s += f" and costs about {f['price']}." if f["price"] else "."
    return f"{s} Rated {f['rating']}."


def render(f: dict, qs: list[dict]) -> str:
    parts = [facts_sentence(f)]
    if qs:
        parts.append(f"A parent wrote: \"{qs[0]['text']}\" [{qs[0]['id']}]")
    return " ".join(parts)
