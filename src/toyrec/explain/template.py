"""Template explanation: always grounded by construction (fallback for model explanations)."""
from __future__ import annotations


def facts_sentence(f: dict) -> str:
    """The listed facts as text (title, category, age range, price if listed, rating)."""
    s = f"{f['title']} ({f['category']}) is recommended for ages {f['age']}"
    s += f" and costs about {f['price']}." if f["price"] else "."
    return f"{s} Rated {f['rating']}."


def render_local(f: dict, qs: list[dict], phrases: dict) -> str:
    """The same grounded explanation with the fixed words in the customer's language (configs/chat.yaml, keys
    reason_facts, reason_price, reason_rating, reason_quote): the listed facts, then the first review quote in its
    original wording. Nothing is translated or paraphrased, so it is grounded by construction like render()."""
    parts = [phrases["reason_facts"].format(title=f["title"], category=f["category"], age=f["age"].replace(" years", ""))]
    if f["price"]:
        parts.append(phrases["reason_price"].format(price=f["price"]))
    parts.append(phrases["reason_rating"].format(rating=f["rating"]))
    if qs:
        parts.append(phrases["reason_quote"].format(quote=qs[0]["text"], id=qs[0]["id"]))
    return " ".join(parts)


def render(f: dict, qs: list[dict]) -> str:
    parts = [facts_sentence(f)]
    if qs:
        parts.append(f"A parent wrote: \"{qs[0]['text']}\" [{qs[0]['id']}]")
    return " ".join(parts)
