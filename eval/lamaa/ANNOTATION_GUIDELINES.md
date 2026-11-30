# Annotation guidelines - Lamaa World customer messages (intent, language, slots)

Unit: one customer message from a WhatsApp conversation with the store, read **with the messages just before it**
(the store's replies and the customer's earlier messages). Most conversations start from an advertisement for one
product, so "this", "meka" or a bare "kiyada" refer to the advertised item, which the text does not name.
Personal details were masked before annotation: `<PHONE>`, `<NUMBER>`, `<DATE>`, `<ORDER_DETAILS>`; media appear
as `<IMAGE>`, `<MEDIA>` and the like.

## Primary intent (exactly one)
| Intent | Use when the customer... | Typical wording (examples invented for this guide) |
|---|---|---|
| `opener` | sends the ad's default first message or only a greeting, with no question yet | "Hi", "Hello" |
| `price` | asks what the item costs | "kiyada", "price?", "how much", "gana kiyada", "කීයද" |
| `delivery` | asks about delivery: whether, where, charge, how long, courier, cash on delivery | "delivery kiyada", "courier thiyanawada", "dawas kiyak yanawada", "COD puluwanda" |
| `availability` | asks whether a product, model, colour, size or variant is in stock, or what else the store has | "red eka thiyanawada", "jeep thiyanawada", "wena monawada thiyenne" |
| `product_info` | asks about the product itself: features, size, weight limit, battery, age suitability, quality, how it works | "age limit?", "kg keeyak puluwanda", "battery da", "remote ekak thiyanawada" |
| `media` | asks for photos, videos or a catalogue | "photo ewanna", "video ekak danna" |
| `recommendation` | describes a child or a need (age, boy/girl, interest, budget) and asks what would suit | "awurudu 5 puthekta monawada honda", "a gift for a 3 year old girl" |
| `order` | says they want to buy or order, or chooses the colour, variant or quantity of an order | "order ekak oni", "black one", "mata ekak ewanna" |
| `order_details` | sends a name, address or phone number for an order | `<ORDER_DETAILS>`, a name, a town |
| `payment` | asks about or reports payment: method, bank details, slip | "account details ewanna", "card payment puluwanda" |
| `store_info` | asks where the shop is, opening hours, visiting or collecting, a number to call | "shop eka koheda", "awith balanna puluwanda" |
| `after_sale` | asks about an order already placed, or complains, returns, asks about warranty | "any update?", "thama awe ne" |
| `promotion` | takes part in or asks about a store competition, giveaway, discount or loyalty points | "competition eka thama thiyanawada", "discount ekak nadda" |
| `ack` | acknowledges, thanks, answers yes/no or makes small talk, with no new request | "ok", "thank you", "hari", "ow" |
| `other` | cannot be read, is off-topic or is a fragment | |

Rules
- Read the context. A one-word reply to a store question takes the intent of what it does: a colour name after
  "which colour do you want?" is `order`; "ok" after a price is `ack`.
- Cash on delivery belongs to `delivery`; bank transfer and cards to `payment`.
- "Is there a remote / light / music?" is `product_info` (a feature of the item); "Is there a red one / a bigger
  one / another model?" is `availability`.
- Asking whether the item suits a child of some age is `product_info` when it is about the advertised item, and
  `recommendation` when the customer asks what to buy for the child.
- Two requests in one message: the first is the primary intent, the second the `secondary_intent` (else null).

## Language
`sinhala` (Sinhala script), `singlish` (Sinhala written in Latin letters, with or without English words), `english`,
`tamil` (Tamil in either script), `mixed` (Sinhala script together with Latin-letter words), `none` (numbers, emoji,
placeholders only). A message of only English loan words used in a Sinhala way ("price", "delivery") is `english`.

## Slots (null when the message does not state them)
- `child_age_years`: age of the child in years (months / 12, 2 decimals); several children -> the youngest.
- `budget_max_lkr`: the most the customer wants to spend, in rupees.
- `product_mention`: the product, model or kind of toy the customer names, in the customer's words ("BMW M4",
  "jeep", "scooter"); null for "this", "meka" or no mention.
- `has_personal_data`: true if the message still shows a person's name, an address, a date of birth or another
  identifying detail (such messages are masked in the stored data).
- `english_gloss`: a short, literal English translation (for readers who do not know Sinhala).

## Singlish glossary
kiyada / keeyada / kiyda / gana = how much · thiyanawada / tiyenawada / thiyeda = is there, do you have ·
oni / one / ona = want · ewanna / danna = send · ganna = buy, get · puluwanda = is it possible ·
awurudu / avurudu = years · masa = months · baba / babata = baby / for the baby · putha = son · duwa = daughter ·
kohomada = how · koheda / kohe = where · dawas kiyak = how many days · pata = colour · loku / podi = big / small ·
hari = ok · ow = yes · ne / neh / nha = no · mokakda / monawada = what · meka / eka = this one / the one.
