# 01 - Scope and research question

## Title
**Evidence-Grounded Generative Recommendation for Children's E-commerce Using Large-Scale Public Data**

## Business context
The student owns and runs Lamaa World (https://lamaaworld.lk), a Sri Lankan online kids' toy store on Odoo (PayHere / Mint / KOKO / COD, islandwide delivery, WhatsApp ordering, branches in Ratnapura and Matale). Parents ask for advice on WhatsApp and staff answer by hand. The research outcome will power an AI chat assistant on the store. Because the store has few products and almost no reviews, the method is developed and evaluated on public Amazon Toys & Games data and demonstrated on the store catalogue as a final pilot. See 11_lamaa_world_integration.md.

## The problem in one paragraph
Parents describe what they want in plain language ("something educational for my 4-year-old who loves
dinosaurs, under $30, no small parts"). Online toy stores expose keyword search and rigid filters, so the
parent has to translate needs into filters themselves. When stores add an "AI assistant", it usually
answers from the model's memory and can invent product facts. This project builds and measures a
recommendation pipeline that (1) turns the natural-language request into structured requirements,
(2) retrieves matching products from a real catalogue, and (3) explains each recommendation using
only evidence that exists in the catalogue and its customer reviews.

## Research question (fixed)
> To what extent do LLM-based preference extraction and evidence-grounded explanation improve the
> relevance and trustworthiness of children's-product recommendations compared with conventional
> keyword retrieval, and at what cost in latency and API spend?

### Sub-questions (each maps to one experiment)
| # | Sub-question | Experiment |
|---|---|---|
| RQ1 | Does structured preference extraction + hybrid retrieval retrieve more relevant products than BM25 on natural-language queries? | E1, E2 (retrieval metrics) |
| RQ2 | How accurately does the LLM extract the parent's requirements (age, budget, interests, constraints)? | E3 (extraction accuracy) |
| RQ3 | How often do generated explanations contain claims not supported by product data or reviews, and does the evidence-validation step reduce this? | E4 (support / hallucination rate) |
| RQ4 | What are the latency and cost trade-offs across LLM tiers? | E5 (latency, cost, failure rate) |

## Bounded scope definition (required by the guide, Section 3)
| Dimension | Choice |
|---|---|
| Problem type | Recommendation / information retrieval |
| Data type | Text (reviews, product descriptions) + structured product attributes |
| Technique category | NLP, information retrieval, recommender systems, LLM/GenAI, experimental evaluation |
| System context | End-to-end pipeline with an interactive prototype (Streamlit) and a comparative evaluation |

## LLM role statement (required by the guide, "Use of LLM API calls")
| The LLM does | My own pipeline does |
|---|---|
| Convert the parent's text into a fixed JSON schema of requirements | Data curation of 16.3M reviews into a 610K-review research dataset |
| Write a short explanation for each recommended product, given the evidence I select | Product representation, BM25 index, dense-embedding index, hybrid fusion |
| (as a judge, separate model) classify whether each explanation claim is supported by the evidence | Structured filtering (age band, budget), ranking, evidence selection |
| | Claim-level support check, fallback logic, caching, latency/cost logging |
| | All evaluation code, query sets, metrics, statistics, ablations |

## In scope / out of scope
**In scope (must have):** dataset, BM25 baseline, dense + hybrid retrieval, preference extraction,
evidence-grounded explanation with support check, five evaluations (E1-E5), fallback path, Streamlit
prototype, public GitHub repo, reproducibility appendix, 25-30 page report.

**Stretch goal (Weeks 11-12, not required for grading):** pilot on the Lamaa World catalogue with 30 anonymised real questions judged by staff.

**Out of scope:** multi-turn conversation, Sinhala/Tamil queries, fine-tuning, WhatsApp channel, image-based retrieval, changes to checkout or payments.
