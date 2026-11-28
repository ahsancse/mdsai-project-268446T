# Annotation guidelines - parent requests and gold preference forms

Applies to `parent_requests.jsonl` (built by `build_parent_requests.py`). Each record has a request `text`, a gold
`gold` form, a `difficulty` label and a provenance `status`.

## What a request should look like
- A message a real parent, grandparent or relative might send to a Sri Lankan online toy store (web chat or
  WhatsApp). Casual, short or long, Sri Lankan English is welcome ("duwa", "putha", "Rs", "5k", "/-").
- Answerable from a toy catalogue (no services, no clothes, no adult products).
- Text edits are expensive: relevance labels are tied to the exact text. Change a text only if it is clearly
  unnatural or self-contradictory, and keep its meaning.

## Gold form fields
| Field | Rule | Examples |
|---|---|---|
| `child_age_years` | Age in years; months / 12 rounded to 2 dp. Several children: the **youngest**. "almost 4", "turns 3 next week" -> 4, 3. Word ages only when no number: newborn 0.25, baby 0.75, toddler 2. "kids 7 and up" -> 7. null if no age. | "18 month old" -> 1.5; "kids are 6 and 9" -> 6 |
| `budget_max_lkr` | Maximum spend in rupees; "around X" / "about X" -> X; "5k" -> 5000. Words like "cheap" without a number -> null. | "under Rs 5,000" -> 5000 |
| `interests` | 1-4 short lowercase topics the child likes **or the parent asks for**, including the kind of toy requested ("a puzzle" -> "puzzles", "kitchen set" -> "cooking"). Use the parent's own words where possible. [] only when the request names no topic at all. | "loves cars, something he can learn from" -> ["cars", "learning"] |
| `product_type` | One of `building, vehicles, dolls, plush, arts_crafts, puzzles, games, stem, pretend_play, outdoor, baby_toddler, figures, electronics` (mapping in `configs/taxonomy.yaml`) **only if the request clearly asks for that kind of toy**. Open, vague or multi-type requests -> null. `baby_toddler` is for infant/toddler development toys (rattles, stackers, push toys), not for every toy a young child might get. | "a jigsaw" -> puzzles; "a gift, she likes unicorns" -> null |
| `avoid` | Only constraints the parent states or directly implies: `small_parts` (incl. "puts everything in the mouth", "safe to chew"), `batteries`, `noise`, `screens` (incl. apps, tablets, "not electronic"), `mess` (slime, glitter, paint, "no mess"). | "nothing too loud" -> ["noise"] |

## Conventions clarified during the review (2026-11-28)
- **Parent's words and spelling:** keep the parent's phrase and spelling ("aeroplanes", "colours", "ride on",
  "jigsaw puzzles", "party bags"); only fix obvious typos ("drawin" -> "drawing").
- **Kind + broader topic:** when the parent names a specific kind and a broader topic, list both, the specific one
  first ("solar system model kit" -> ["solar system", "space"]).
- **Multi-type kinds -> null:** if a named kind plausibly maps to two or more product types (ride-ons, bug-catching
  kits, spy kits) or names only a theme ("dinosaur toys"), product_type is null. Do not relabel by where the
  catalogue happens to file most matching products.
- **Learning goals are not kinds:** "educational", "something he can learn from", "learn colours and shapes" ->
  product_type null; the goal goes into interests.
- **Code-mixed Sinhala/English (Singlish):** annotate the meaning ("puthata avurudu 5i" = my son is 5).
- **Budget ranges:** "between 5000 and 8000" -> the maximum (8000).

## Difficulty
- **easy**: one clear need, explicit wording.
- **medium**: two or more constraints, or a small inference (months -> years, Sri Lankan words, "5k").
- **hard**: indirect or vague wording, several children, negation, or a need the catalogue can only partly meet.

## Provenance (`status`)
- `draft` - written with AI assistance, not yet checked.
- `ai_reviewed` - independently cross-checked by several AI reviewers against these guidelines, with every
  change recorded in `review_log.jsonl`.
- `reviewed` - checked and corrected by the author. Only the author sets this.
