# 10 - Glossary (plain language)

- **BM25** - a classic keyword search formula; scores a product higher when the query words appear often in its text and rarely elsewhere.
- **Dense retrieval / embeddings** - turning text into number vectors so that "dino toy" and "dinosaur figure" end up close together even without shared words.
- **Hybrid retrieval / RRF** - combining keyword and embedding results by merging their rankings (Reciprocal Rank Fusion).
- **Preference extraction** - converting a parent's sentence into fixed fields: age, budget, interests, product type, constraints.
- **Evidence-grounded explanation** - an explanation that only uses facts from the product page and its reviews, with each fact citing where it came from.
- **Hallucination** - a claim in the explanation that no evidence supports.
- **Support rate** - the share of claims that are backed by evidence.
- **Precision@5** - of the top 5 results, how many are relevant. **Recall@10** - of all relevant products, how many appear in the top 10. **NDCG@10** - a ranking score that rewards relevant products appearing near the top. **MRR** - how high the first relevant result appears.
- **Leave-last-out split** - each user's most recent purchase is hidden for testing; earlier ones are history.
- **5-core** - a standard subset where every user and every product has at least five interactions.
- **Ablation** - removing one component to measure how much it contributed.
- **Fallback** - what the system does when the LLM fails: simpler search plus a template explanation.
