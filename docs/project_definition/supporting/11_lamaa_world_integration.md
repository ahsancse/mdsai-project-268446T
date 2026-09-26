# 11 - Lamaa World: the business context and the integration path

## The store today (from lamaaworld.lk, checked 26 Sep 2026)
- Sri Lankan kids' store: "Sri Lanka's Favourite Kids Store", toys, educational products and baby products.
- Platform: Odoo website + e-commerce. Payments: PayHere, Mint, KOKO, bank transfer, cash on delivery. Islandwide delivery. WhatsApp ordering (077 127 7112). Wishlist ("My Favourites"), account sign-in, 7-day returns.
- Categories: Kids Learning Products, MODEL CARS, RC & Hobby (Car, Helicopter, Robot), Ride-On Toys (Rechargeable Bikes, Rechargeable Jeeps), Tolo cars, Toys & playtime, Train set.
- Catalogue size: about 36 products online. Product pages show name, price in Rs, discount and stock labels. No customer reviews, no age labels, no detailed attributes yet.
- Two physical branches: Ratnapura and Matale. Promise on the site: "Our team helps you pick the perfect gift for any age" - the human process the assistant will scale.

## Why the research runs on Amazon data, not on the store
| Need | Lamaa World today | Amazon Reviews'23 Toys & Games |
|---|---|---|
| Customer review text as evidence | almost none | 609,590 reviews in the research subset |
| Product age labels | none | 100% of the research catalogue |
| Purchase histories to test against | too few | 67,992 users with held-out purchases |
| Catalogue size for realistic search | ~36 | 31,913 |
The method is therefore developed and graded on the public data, and the store is the final demonstration.

## How the research catalogue matches the store
`Dataset/scripts/06_map_lamaa_categories.py` labels every research product with a Lamaa World category
(keyword and category-path rules). Result: 13,320 of 31,913 toys (42%) fall in categories the store sells
today (Toys & Playtime 6,760; Kids Learning Products 4,322; RC & Hobby 1,288; Model Cars 420; Train Sets 275;
Ride-On Toys 255). The rest are toy types the store could add. Output: `products_lamaa_map.csv`,
`lamaa_category_counts.json`.

## Integration path (stage 3, Weeks 11-12, stretch goal)
1. Export products from Odoo (name, description, list price, category, stock, image URL) via the standard export or XML-RPC.
2. Map them into the same product form used in the research: title, description_text, price (Rs), age_min/max (added by staff from the box), category, plus reviews as they arrive (Odoo website rating module).
3. Build the same BM25 and embedding indexes over the store catalogue; the pipeline code is unchanged.
4. Serve the assistant as a small API (FastAPI) and a chat box embedded in the Odoo website (a snippet); checkout, cart and payments are untouched.
5. Log every conversation anonymously (no name, phone or email) for the staff-judged pilot and for future evaluation.
6. Later, outside this project: Sinhala and Tamil input, WhatsApp channel, and using the store's own reviews as evidence once enough exist.

## Privacy and responsible use
- Pilot questions are anonymised before use; no customer identifiers are stored or sent to the model provider.
- Explanations only use product facts and reviews; the assistant never claims safety certification that is not in the product data.
- Age filtering is a hard rule, never overridden by the model.
