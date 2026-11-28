"""Template explanation: always grounded by construction (fallback for model explanations)."""
from __future__ import annotations


def render(f: dict, qs: list[dict]) -> str:
    parts = [f"{f['title']} ({f['category']}) is recommended for ages {f['age']}"]
    parts[0] += f" and costs about {f['price']}." if f["price"] else "."
    parts.append(f"Rated {f['rating']}.")
    if qs:
        parts.append(f"A parent wrote: \"{qs[0]['text']}\" [{qs[0]['id']}]")
    return " ".join(parts)
