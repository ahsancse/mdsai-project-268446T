```{=typst}
#page(margin: 0pt, numbering: none, footer: none)[
  #set par(justify: false)
  #set text(hyphenate: false)
  #rect(width: 100%, height: 100%, fill: rgb("#1F3A5F"), inset: 0pt)[
    #pad(x: 2.2cm, top: 2.8cm)[
      #text(fill: rgb("#7FD8CC"), size: 11pt, weight: "bold", tracking: 1.5pt)[CS5998 CAPSTONE PROJECT · FINAL REPORT]
      #v(1.0cm)
      #text(fill: white, size: 27pt, weight: "bold")[Evaluation of Small Language Models for Cost-Effective Toy Recommendation on Small-Business Hardware Infrastructure]
      #v(0.6cm)
      #line(length: 5cm, stroke: 3pt + rgb("#0E9F8E"))
      #v(0.6cm)
      #text(fill: rgb("#DCE6F2"), size: 13.5pt)[A data science problem from the founder's own business, Lamaa World, a toy retailer in Sri Lanka: an intelligent assistant that reads a customer's message, finds the right toys and explains each choice with evidence, built on fine-tuned small language models that run on one affordable machine.]
      #v(1.2cm)
      #grid(columns: (1fr, 1fr, 1fr, 1fr), gutter: 10pt,
        ..(
          ("0.689 vs 0.354", "ranking quality (NDCG@10, 0 to 1) on unseen English requests: our system against keyword search; a cloud model reaches 0.719"),
          ("0.730 vs 0.611", "ranking on a fresh Singlish and Sinhala test set: a small reader trained for the local context against a larger one trained on English data"),
          ("16.7% → 0.8%", "claims shown without support in English answers: an untrained writer, then our fine-tuned writer behind a sentence-level guard"),
          ("$0 vs $12.32", "cloud fees per 1,000 requests against a large-model service; an answer in two to three seconds"),
        ).map(t => rect(fill: rgb("#274B77"), radius: 6pt, inset: 10pt, width: 100%, height: 4.5cm)[
          #text(fill: rgb("#7FD8CC"), size: 12.5pt, weight: "bold")[#t.at(0)]
          #v(0.2cm)
          #text(fill: white, size: 8.8pt)[#t.at(1)]
        ])
      )
      #v(1.6cm)
      #text(fill: white, size: 11.5pt)[Student 268446T, founder of Lamaa World (lamaaworld.lk) · Master of Data Science and Artificial Intelligence (MDSAI) \ December 2026]
      #v(0.3cm)
      #text(fill: rgb("#DCE6F2"), size: 9.5pt)[Repository: github.com/ahsancse/mdsai-project-268446T, branch final \ Benchmark hardware: Apple M5 Pro, 24 GB unified memory · Runtimes: MLX and llama.cpp]
    ]
  ]
]
```

# Summary

**The problem.** I am the founder of Lamaa World (<https://lamaaworld.lk>), a toy retailer in Sri Lanka with an online store and two showrooms. Every day customers ask us the same question, "what should I buy for my child?", mostly on WhatsApp and mostly in Singlish or Sinhala, and my staff answer each message by hand. This project treats that problem from my own business as a data science problem: can a small language model (SLM), fine-tuned for this one job and running on hardware a small business can afford, do what would otherwise need a paid large language model (LLM) service?

**The vision and the focus.** The long-term goal is one intelligent assistant behind every sales channel, online and in the showrooms, connected through an n8n workflow hub (Figure 1). This project builds and proves its core on one channel, WhatsApp messages.

**What was built.** Real WhatsApp chat exports were parsed, cleaned, anonymised and analysed; the aspects they lack for this task were modelled, with a public review dataset as the pattern. A fine-tuned reader turns a message into a preference form, hybrid search with hard filters finds the toys, and a fine-tuned writer explains each choice only from product facts and review quotes, behind a deterministic guard. The system was improved in eleven rounds, compared with keyword search, hand-written rules and a large cloud model, and deployed as a working chat assistant.

```{=typst}
#grid(columns: (1fr, 1fr, 1fr, 1fr), gutter: 8pt,
  ..(
    ("Finds the right toys", "NDCG@10 (0 to 1) of 0.689 against 0.354 for keyword search; a cloud LLM reaches 0.719 (unseen English requests)"),
    ("Local languages", "0.730 against 0.611 with a reader trained for the local context; a cloud LLM reaches 0.856; Sinhala script is behind"),
    ("Can be trusted", "English answers: 0.8% of claims shown lack support and the model writes 99% of them; local-language answers quote directly"),
    ("Affordable, fast", "no cloud fee against $12.32 per 1,000 requests; two to three seconds per answer on one 24 GB machine"),
  ).map(t => rect(fill: rgb("#E7F6F3"), stroke: 0.8pt + rgb("#0E9F8E"), radius: 5pt, inset: 8pt, width: 100%, height: 3.9cm)[
    #set par(justify: false)
    #text(fill: rgb("#0A7D70"), size: 10pt, weight: "bold")[#t.at(0)]
    #v(0.05cm)
    #text(fill: rgb("#1B2430"), size: 8.4pt)[#t.at(1)]
  ])
)
#v(0.3em)
```

**What was gained and what was not.** Against a cloud LLM the small-model system gives up a little ranking quality in English (0.030 NDCG@10) and more in Sinhala script, and gains zero fees, customer messages that never leave the business, a shorter wait and full control over what the assistant may say. Two findings came up again and again: **in these tests, data written for the task mattered more than model size**, and **repairing a sentence worked where filtering whole answers did not**.

**Table 1.** Where each assessment criterion is addressed.

| Criterion | Sections |
|:------------------------------------------------|:------------------------------------------|
| Problem execution and technical depth | 1, 4, 6.1, 7, 8 |
| End-to-end pipeline and system completeness | 4, 8.2 |
| Data preparation and engineering quality | 3 |
| Baseline, improvements and comparative analysis | 6, 7, 8, 9.2 |
| Evaluation, analysis and interpretation | 5, 7, 8, 9.1 |
| Limitations, trade-offs and professional judgement | 9.3 to 9.5 |
| Reproducibility and technical transparency | Appendix A; Sections 3, 4.4, 5 |

<!--@vision-->
<!--landscape-->
![The vision: every online and in-store channel connected to one intelligent assistant through an n8n workflow hub. Teal: built and evaluated in this project. Amber: added for deployment](../architecture/15_vision_all_channels_n8n.png){width=100%}

# 1 Introduction – Problem and Objectives

## 1.1 The business problem

Customers of Lamaa World rarely browse the web shop. They ask the store. What they want to know amounts to "my son is 5 and loves cars, something under Rs 5,000, nothing with small parts", but it arrives in short fragments, phone calls and voice notes, usually in Singlish (Sinhala typed in Latin letters), sometimes in Sinhala script. In one month of WhatsApp chat exports there are 605 conversations and 7,193 messages, and 5,275 of those messages were typed by staff. Answering by hand is slow outside working hours, depends on what a staff member remembers of the catalogue, and does not scale with an advertising campaign. The same questions also arrive by phone, voice message, Messenger, Instagram, TikTok and SMS, and from walk-in customers at two showrooms.

## 1.2 The vision: one intelligent assistant for every channel

The business needs one assistant that knows the catalogue and answers every customer in the same way, wherever the customer asks. Figure 1 shows the target: each channel delivers its messages to an n8n workflow hub, which calls one assistant and returns the reply, and hands orders and complaints to staff. In the showrooms the same assistant runs on a large display and recommends what is on the shelf.

## 1.3 The focus of this project and the idea

Connecting every channel is only worth doing if the assistant at the centre is good enough. This project therefore builds that assistant and proves it on **one channel, WhatsApp messages**, the channel whose conversations can be exported as text today.

There are two obvious ways to build it, and both fall short. Web-shop filters understand a category and a price slider, not a request. A chatbot on a cloud LLM understands the request, but every message is paid for, every customer message leaves the business, and nothing checks whether the answer states a true age range or safety property; for a toy retailer a wrong "safe for a one-year-old" is the most harmful error.

The idea tested here is a third way: **let small language models do only the language work, on hardware the business can afford.** A small model fine-tuned for one narrow job reads the request; ordinary search finds the toys; rules select the evidence; a second fine-tuned small model writes the explanation, and deterministic checks decide what the customer sees. The benchmark hardware is one machine with an Apple M5 Pro chip and 24 GB of unified memory, the class of machine a small business can own. All fine-tuning, serving and evaluation of the small models ran on it.

## 1.4 Objectives and research questions

The objectives are to (1) engineer the WhatsApp messages and a research dataset into data the system can learn from and be tested on, (2) build a complete recommendation pipeline with a baseline and improved versions, (3) compare it with a cloud LLM on quality, trust, speed and cost, (4) select and fine-tune the best small models for the benchmark hardware, and (5) deploy the result as a working chat assistant. Six research questions (RQs) make these measurable (Table 2).

**Table 2.** Research questions and where each is answered.

| RQ | Question | Main measures | Section |
|:-----|:--------------------------------------------------|:----------------------------------|:--------|
| RQ1 | Does a small model read a request as accurately as a large model? | reading score, interests F1 | 7.1 |
| RQ2 | Does the pipeline find the right toys? | NDCG@10, constraint violations | 7.1 |
| RQ3 | Can explanations be kept to what the evidence says? | unsupported claims, share written by the model | 7.3 |
| RQ4 | How much smaller are tokens, waiting time and cost? | tokens, seconds, fee per 1,000 requests | 7.2 |
| RQ5 | Which open model of at most 4B parameters (the largest that fits beside a writer in 24 GB) is best on this hardware? | reading, latency, memory | 6.1 |
| RQ6 | Does it work in Sinhala and Singlish, and what does it take? | reading and ranking by language | 8.1 |

## 1.5 What was delivered

1. **Two engineered datasets** (Section 3): a local-context dataset built on the language of the WhatsApp messages and on the store catalogue, with the missing aspects modelled, and a research dataset of 33,952 products and 648,752 reviews.
2. **A complete pipeline with six comparable approaches** (Sections 4 and 5), from keyword search to a cloud LLM.
3. **Fine-tuned models** (Sections 4.4, 6.1 and 8.1): two request readers and an explanation writer, trained on the benchmark hardware with LoRA, a parameter-efficient fine-tuning method (Section 2), and versioned in the repository.
4. **A guard for trustworthy text** (Section 7.3): quote repair, a deterministic sentence-level check designed in this project.
5. **A working chat assistant** (Sections 4.5 and 8.2) in English, Singlish and Sinhala, tested end to end through its interface.
6. **An evaluation** on frozen test sets with confidence intervals and decision rules fixed in advance (Sections 5 to 8), and an account of what worked, what did not and why (Section 9).

# 2 Background and Related Work

**Small language models and fine-tuning.** Open-weight families such as Qwen2.5 (Qwen Team, 2024) and its successors include instruction-tuned models from 0.5 billion parameters (0.5B). Low-rank adaptation (LoRA) trains small low-rank updates on frozen weights (Hu et al., 2022), and QLoRA shows this works on 4-bit quantised weights (Dettmers et al., 2023), which is what makes fine-tuning possible in 24 GB of memory. Knowledge distillation trains a small student to imitate a larger teacher (Hinton et al., 2015); here it takes a data-level form: a large model writes and labels examples offline and the small model learns from them.

**Retrieval and grounded generation.** The system retrieves with BM25 (Robertson and Zaragoza, 2009) and sentence embeddings (Xiao et al., 2023). Retrieval-augmented generation conditions a generator on retrieved passages (Lewis et al., 2020), yet models still state things the passages do not support. Following FActScore (Min et al., 2023), honesty is measured here by splitting each explanation into atomic claims and checking each against the evidence. Entailment (NLI) models are a common safeguard (Laban et al., 2022); Section 7.3 shows why that safeguard failed here.

**Evaluation.** NDCG rewards relevant items near the top of a list (Järvelin and Kekäläinen, 2002); intervals come from the bootstrap (Efron and Tibshirani, 1993). LLM judges can approach human agreement on relevance (Thomas et al., 2024), with known biases, so the judge used here was checked by two independent model annotators and a test-retest (Section 5.3).

# 3 Data and Evaluation Sets

The data work follows the problem: first the WhatsApp messages the business has (Sections 3.1 and 3.2), then what those messages lack and how the gap was filled (Section 3.3), then the public dataset that supplies scale (Sections 3.4 and 3.5), and finally the training and test sets built from both (Sections 3.6 and 3.7). Every threshold is in `configs/data.yaml`, the random seed is 42, and each dataset has a data-engineering notebook and an exploratory-analysis notebook (`notebooks/01` to `04`).

## 3.1 WhatsApp messages: source, cleaning and transformation

**Source.** The store's WhatsApp chat exports of one month: 605 conversations and 7,193 messages, and the store's catalogue export (product names, categories and prices in rupees).

**Engineering** (`scripts/lamaa/01_parse_chats.py`, unit-tested; Figure 2, Table 3). Each step has a reason. The exports mix staff and customer messages, so the parser separates them: only customer messages show how customers write. Of the 1,918 customer messages, 134 are not text (123 photos and voice notes, 11 deleted messages) and 550 are the default opener that WhatsApp inserts when a customer taps an advertisement; neither carries the customer's wording, so they are removed. The messages are personal data, so phone numbers, dates, amounts and order details are replaced by tokens and 25 messages that consist of order details are masked entirely. This leaves 1,209 customer messages with content (982 distinct). Finally the cleaned messages are transformed into a **language profile**: script and language shares, message lengths, frequent words and word pairs. Only this profile leaves the working files; no message text enters the repository or any dataset.

<!--@wa-->
<!--landscape-->
![From WhatsApp chat exports to the local-context dataset: steps 1 to 5 work on the store's own messages and catalogue; steps 6 to 8 add the aspects the messages lack](../architecture/14_whatsapp_data_engineering.png){width=100%}

**Table 3.** Engineering steps for the WhatsApp messages and the catalogue.

| Step | What is done | Why | Output |
|:----------------|:------------------------------------|:--------------------------|:--------------------------|
| 1 Parse | read the export format; separate staff and customer messages | only customer wording matters for the reader | 1,918 customer messages |
| 2 Clean | drop non-text messages (134), advertising openers (550) and order details (25); de-duplicate | they carry no customer wording | 1,209 with content; 982 distinct |
| 3 Anonymise | replace phone numbers, dates, amounts, order details by tokens | personal data | working files outside the repository |
| 4 Transform | script and language shares, lengths, frequent words | a profile can be shared; messages cannot | the language profile (a statistics file) |
| 5 Clean the catalogue | normalise names and prices; map store categories to 17 subcategories | one taxonomy for both datasets | 118 store products |

## 3.2 WhatsApp messages: exploratory analysis

<!--@wachart-->
![The WhatsApp messages after parsing and cleaning: messages kept at each step, and the script of the customer messages with content](../results/figures/whatsapp_corpus.png){width=92%}

The analysis (Figure 3) produced three findings, and each one shaped the system.

- **Customers write in Latin letters, in fragments.** 87% of the messages with content are in Latin letters (Singlish or English), 7% in Sinhala script and 3% mix the two; the median message has three words, and a customer sends a median of two messages per conversation. *Consequence:* the reader must handle Singlish and mixed script, and the assistant must hold a conversation and assemble a request from several short messages (Section 4.5).
- **Most messages are store questions.** The most frequent words include "price", "kiyada" (how much), "delivery" and "available". *Consequence:* the assistant needs a route for store questions and for questions about a toy already shown, separate from recommendation (Section 4.5).
- **A complete buying request is rare.** A pattern count over the customer text messages (`results/lamaa/request_coverage.json`) finds 13 that state a child's age, 16 that state a budget and 3 that state both, against 226 that ask a price. *Consequence:* the next section.

## 3.3 What the WhatsApp data lacks, and how the gap was filled

The business problem is real, but the WhatsApp messages alone cannot train or test a recommender: three messages in a month state both an age and a budget. The buying conversation exists, but much of it happens outside the chat text. From my own observation in the business, customers call the hotline or send a voice note to describe the child (123 customer messages are photos or voice notes), and staff answer from memory. Two things are therefore needed besides the messages: the aspects of a buying conversation that the chat text does not contain, and a pattern to model them on. The pattern is a public dataset of toy products and customer reviews, Amazon Reviews'23 (Section 3.4), which has the structure the task needs: products with attributes, and reviews per product. Table 4 lists what the objective needs, what the WhatsApp data provides and how each missing aspect was supplied.

**Table 4.** What a recommendation assistant needs, what the WhatsApp data provides, and how the gap was filled.

| What the objective needs | In the WhatsApp data? | How it was supplied |
|:--------------------------------|:----------------------------------|:----------------------------------------|
| How customers write: language, script, length, vocabulary | **Yes**: measured on 1,209 messages | the language profile of Section 3.1 |
| The store's products and prices | **Partly**: catalogue export with names, categories, prices | cleaned and mapped to the research taxonomy |
| Product attributes: age range, features, pieces, batteries | **No**: not in the export | modelled per product, with the attribute set of the Amazon dataset |
| Complete buying requests (age, interests, budget) | **Rare**: details are given in calls, voice messages or several fragments | written in the measured language profile from seeded scenario grids |
| Customer reviews to ground an explanation | **No**: the store has no review corpus | modelled per product, 15 to 20 each, with the rating shares of the Amazon dataset |
| Enough volume for confidence intervals | **No**: one store, one month | the Amazon research dataset (Section 3.4) |

The Amazon review dataset served as the **pattern** for every modelled aspect: the same tables and columns, the same range of 15 to 20 reviews per product, the same rating distribution (67.9% five-star against 67.4%). The modelled aspects were written offline by a large model (Claude Opus 5.5) from seeded grids of subcategory, age and price; none of them is customer data. The result is the **local-context dataset**. It has 598 products: the 118 products of the catalogue export with modelled attributes, and 480 further products that extend it to the range a Sri Lankan toy retailer carries, because 118 products are too few to test search and filters over every age and price band. It has 10,410 modelled reviews that follow the measured script mix: about nine in ten in Latin letters (54% Singlish, 35% English), 7% in Sinhala script and 3% mixed. Figure 4 compares it with the Amazon dataset. Because the two share one schema, every script and system runs on both by a configuration switch. The dataset is built on the store's catalogue and on the language of its WhatsApp conversations; the conversations themselves are not part of it.

<!--@localvs-->
![The local-context dataset (labelled Lamaa World in the legend) beside the Amazon research dataset: ratings, reviews per product, minimum age and price band](../docs/data/figures/local/local_vs_amazon.png){width=56%}

## 3.4 Amazon review dataset: source, engineering and cleaning

To compare approaches with confidence intervals the study needs far more products, reviews and requests than one store has. The research dataset is an engineered subset of Amazon Reviews'23, Toys and Games (Hou et al., 2024): 16.3 million reviews on about 890 thousand products. The work starts from the dataset's benchmark subset, called 5-core, in which every user and product has at least five reviews (3.9 million reviews), streamed and never stored in full; prices are converted at Rs 300 per US dollar (`scripts/data/01-06`; Figure 5, Table 5).

<!--@funnel-->
![Engineering funnel of the Amazon research dataset: reviews and products kept at each step](../results/figures/data_funnel.png){width=84%}

**Table 5.** Cleaning and filtering steps of the Amazon research dataset, with the reason for each.

| Step | What is done | Why |
|:------------------|:--------------------------------------------------|:------------------------------------------|
| De-duplicate | exact 5-core pairs; one review per user and item | repeated reviews would count evidence twice |
| Clean reviews | 30 to 5,000 characters; year 2015 or later | very short reviews carry no evidence; products reviewed only before 2015 are rarely on sale |
| Clean products | title and text present; at least 10 ratings | a product needs facts to be recommended |
| Parse and scope | parse age range, price, pieces, batteries from free text; keep children's products with a known minimum age of at most 12 years | the store sells toys for children; age is the safety filter |
| Evidence depth | at least 15 reviews; keep the 20 most helpful | three quotes per toy need a pool to choose from; a cap keeps the evidence even across products |
| Sample | seeded, subcategory-stratified sample to a budget of 650,000 reviews fixed in the configuration | a fixed size for the indexes; keeps the category mix |

The result is **33,952 products and 648,752 reviews**. Each product is mapped to a Lamaa World store category; 41% fall in categories the store sells today, so the research data overlaps the store's range. One cleaning detail mattered: an early age parser read "4 - 8 years" as a minimum age of 8. Unit tests exposed it, and the fix corrected the age of 3,659 products, about one in nine.

## 3.5 Amazon review dataset: exploratory analysis

The exploratory notebook (`notebooks/02_amazon_eda.ipynb`, 15 figures) covers the funnel, product attributes, reviews and users; Figure 6 shows six views. Four findings changed the system design.

<!--@azeda-->
![Amazon research dataset: ratings, reviews per product, review length, reviews per year, interactions per user and price](../docs/data/figures/overview.png){width=66%}

- **Age excludes well but ranks poorly.** Every product has a minimum age, but 39.7% state exactly three years and 50.9% have no maximum. *Decision:* age is a hard filter that is never relaxed, not a ranking signal.
- **A quarter of the products have no price** (26.9%). *Decision:* unknown prices pass the budget filter and are marked "price not listed".
- **Ratings are skewed** (67.4% five-star). *Decision:* rank by the request and the product content, not by rating.
- **The battery field is almost always missing** (99.8%). *Decision:* "no batteries" is checked against the product text.

## 3.6 Training data: distillation from a large model

Small models learn from examples, and the first attempt, requests composed from templates, did not transfer to real phrasing (Section 6). The approach that worked is **distillation at the data level**: a large model (Claude Sonnet 5.5) is used offline as a teacher that writes and labels examples; the small models learn from them, and no large model is called when a customer asks. Table 6 lists the sets.

**Table 6.** Training data, how each set was made and how it was checked.

| Set | Rows (training / validation) | How it was made | Quality check |
|:--------------------|:--------------|:------------------------------------------|:----------------------------------|
| Reader, English | 4,485 / 498 | teacher writes a realistic request for a random catalogue product and labels it; plus templates and paraphrases | labelled with one label guide; leak check |
| Reader, translated | 810 / 88 | English rows rewritten into Sinhala script and Singlish (an early remedy, Section 8.1) | age and budget must survive the rewrite |
| Reader, local context | 1,050 / 105 | teacher writes requests from scratch in Singlish, Sinhala, mixed script and Sri Lankan English, from a seeded grid and the WhatsApp language profile | kept only if a second, separate labelling call agrees on age and budget; script check; leak check |
| Reader, fragments | 420 / 42 | follow-up fragments ("under 4000", "awurudu 6") composed from phrase lists | the form holds only what the fragment states |
| Writer | 3,283 / 365 | teacher writes an answer from the evidence the pipeline itself selects | kept only if it passes the system's deterministic checks (99.7% did) |

The local reader is trained on all four reader sets together: 6,765 training rows. The total teacher cost was $23.23, a one-off. Every training script drops rows that share wording with a test request, so the evaluation stays clean; two leaks found in code review were removed and the affected rounds were redone.

## 3.7 Evaluation sets

One rule governs the splits: nothing used to choose a model or a rule is used to report its final quality (Table 7). The test sets were written from seeded scenario grids by a different model (Claude Opus 5.5) than the teacher, so that the readers are not tested on their teacher's own phrasing. Each request received a gold preference form from two annotation passes that work independently from written guidelines, on two different language models, with an adjudication pass for disagreements, and each set was frozen by checksum before any system ran on it. On the held-out set the two passes agreed on age and budget for 99.2% of requests and on kind of toy for 85.8%; I checked a sample of 100 forms by hand, and 98 were correct. The set sizes (90 and 120) are what the judging budget allowed; they give intervals of about plus or minus 0.05 on NDCG@10.

**Table 7.** Evaluation sets and their roles.

| Set | Size | Role |
|:----------------------------|:----------------------------------|:----------------------------------------|
| Development requests | 90 English | used in every improvement round |
| Held-out test requests | 120 English | final comparison; each system run once |
| Local requests, first set | 90 (Singlish, Sinhala, English) | development for the local context |
| Local requests, fresh set | 120 (Singlish, Sinhala, mixed, English) | confirmation; each system run once |

# 4 System Design and Architecture

## 4.1 Design principles

Three principles follow from the problem. **Language models do the language work only**: one reads the request and one phrases the explanation, while ordinary code applies the constraints, ranks the toys and chooses the evidence; a small model is reliable on a narrow job and unreliable on a broad one. **Every answer is traceable to evidence**: an explanation may use only product facts and review sentences the system selected, because a wrong safety claim is the costliest error. **Every component fails safely**: an invalid model output falls back to a simpler answer instead of stopping the conversation. Figure 7 shows the whole process these principles produce.

<!--@process-->
<!--landscape-->
![The end-to-end process: data sources, data engineering, pre-processing, training data, fine-tuning, evaluation, hosting and the chat reply](../architecture/10_end_to_end_process.png){width=100%}

## 4.2 The pipeline: from a message to a reply

Figure 8 follows one message.

<!--@workflow-->
<!--landscape-->
![How one message becomes a reply: rules decide the route, small models read and write, checks repair](../architecture/08_message_workflow.png){width=100%}

- **Reader.** A fine-tuned SLM turns the message into a preference form with five fields: the child's age, the budget in rupees, interests, kind of toy and things to avoid. Output that fails the form's schema goes to a rule reader.
- **Search and filters.** Keyword search (BM25) and an embedding index each propose 200 candidates, enough to survive the filters, fused by reciprocal rank; the form's interests and kind of toy extend the query. Hard filters remove toys outside the child's age, above the budget, or matching an avoid term. If fewer than ten remain, avoid and then budget are relaxed and the reply says so; age never is.
- **Evidence.** For each of the top three toys (a chat reply has room for three): the listed facts and up to three review sentences, chosen by rules.
- **Writer and guard.** A fine-tuned SLM writes two or three sentences from that evidence. **Quote repair** then checks each sentence: a sentence that cites a review must share 85% of its content words, in order, with the cited quote (a threshold set before any result, strict enough to stop paraphrase and loose enough for a changed word ending), or it is replaced by the quote itself; a fact sentence must be covered by the listed facts, or it becomes the template sentence. Rule checks follow (numbers, prices, ages, citations, safety claims), and a failed answer is replaced by an evidence template.

## 4.3 Models used, and why

Each model was chosen for a reason that was measured; Table 8 gives the choice and the reason in one line, and Sections 6.1 and 8.1 give the evidence. The cloud models appear only offline.

**Table 8.** Models, their role, why each was chosen and how it was adapted.

| Role | Model | Why this model (evidence) | How it was adapted |
|:------------------|:--------------------|:--------------------------------------------|:--------------------------|
| Reader, English | Qwen3.5-4B, 4-bit | best reading score of the candidates screened under a rule fixed in advance (Section 6.1) | LoRA on 4,485 rows; under 3 hours |
| Reader, local chat | Qwen2.5-0.5B, 4-bit | retrains in 7 minutes, so the local data could be tried quickly; it then ranked above the 4B reader on local requests (Section 8.1) | LoRA on 6,765 rows; 7 minutes |
| Writer | Qwen2.5-1.5B, 4-bit | fits beside a 4B reader with memory left to fine-tune on the same machine; newer small writers were no better (Section 6.1) | LoRA on 3,283 checked answers; 22 minutes |
| Embeddings | bge-small-en-v1.5 | small enough to run beside the models; a multilingual model gave no gain (Section 8.1) | used as released |
| Teacher (offline) | Claude Sonnet 5.5 | writes and labels training data; also the cloud comparison system | never at request time |
| Judge (offline) | Claude Opus 5.5 | a different model than the teacher, to grade relevance and claims and to write the test sets | never at request time |

**The two final configurations.** The project ends with one pipeline in two configurations, and every result in this report names the one it belongs to:

- **English, research data:** the 4B reader, hybrid search and filters, the fine-tuned writer, quote repair and rule checks.
- **Local chat (Singlish, Sinhala, English), local-context data:** the 0.5B reader trained for the local context, the same search and filters; English messages get the fine-tuned writer, Singlish and Sinhala messages get reasons built from the listed facts and the original review quote. Since most customers write Singlish or Sinhala, most replies of the local chat are of the second kind (91% in the system test), and the writer results of Section 7.3 describe English answers.

## 4.4 Model training and fine-tuning

**Why LoRA on 4-bit weights.** Full fine-tuning of a 4B model does not fit in 24 GB. LoRA trains a small share of the parameters (1.8% for the 0.5B reader) as low-rank updates on frozen 4-bit weights, which keeps memory in budget and the adapter small (35 to 130 MB) enough to version in the repository.

**Settings.** The settings of the first reader were kept for every later reader, without tuning, so that results differ by data and base model and not by tuning: rank 16, alpha 32, dropout 0.05, learning rate 2e-4, effective batch 8, 1,000 optimiser steps (1.8 passes over the English set, 1.2 over the larger local set), maximum sequence 512, seed 42 (`scripts/training/train_extractor.py`). The 4B reader needs micro-batches of one with eight accumulation steps and gradient checkpointing to stay inside 24 GB; its run is the one exception to the common settings: it was resumed once and the checkpoint at 800 steps was accepted, where the validation loss had been flat for three evaluations. The writer was trained for 600 steps, about one and a half passes (`train_writer.py`); its validation loss fell from 1.79 to about 0.30.

**The reader** learns one mapping, message to form, from a one-line instruction, so at request time it needs 78 to 82 input tokens where a prompted model needs over 900. **The writer** learns a style rule: every sentence states a listed fact or reports one cited review quote, with no judgement and no promise.

**Selection.** Candidates are screened on validation rows; eligibility (valid output, latency, memory) and adoption rules were committed to the repository before any candidate was run (Section 5.4).

## 4.5 The working chat system: how it is built, deployed and how it works

The selected models run as a working chat assistant (repository folder `final2/chat-system/`, named after the submission version in which it was first built; Figure 9). Its web chat page stands in for the WhatsApp channel: a WhatsApp webhook would deliver the same text to the same interface.

<!--@shot-->
![The working chat assistant on the local-context dataset (a frame of the recorded demo): three toys with price, age range and rating, and a reason that cites quotes from the modelled reviews](assets/chat-english.png){width=70%}

**How it is built.** Three parts: a messenger-style web page; a chat service (FastAPI) with the dialogue manager, the search indexes and the writer; and a model server (MLX) that hosts the reader. The dialogue manager (`src/toyrec/chat.py`) is rule-based, because routing must be predictable:

- **Routing.** Greetings, store questions (delivery, payment, orders) and follow-ups about a toy already shown ("how much is number 2?", "which is the cheapest?", "can it be charged?") are answered from catalogue fields without a model, so a price or an age cannot be wrong. Everything else goes to the reader.
- **Conversation memory.** WhatsApp customers write fragments, so a follow-up such as "under 2000" keeps the child's age and the topic. Only the last form and the ids of the toys shown are kept; no message text is stored.
- **Safety question.** If no age was read, the assistant asks for it before recommending.
- **The customer's language.** The lead-in and the fixed sentences follow the language of the message. For Singlish and Sinhala customers each reason is built from the listed facts and the review quote in its original wording, with fixed local words; English customers get the fine-tuned writer. The reason for the difference is measured in Section 7.3: on Singlish and Sinhala evidence the guard had to replace a sentence in 87% of the writer's answers, so quoting directly is as informative, faster and in the customer's language.

**How it is deployed.** The system is deployed on the benchmark machine as a local service. One script (`run_chat.sh`) runs a hardware pre-flight check, starts the model server on the machine's own address, starts the chat service and stops both when it exits. The service exposes `POST /api/chat` (and a streaming variant), which is exactly the interface an n8n workflow would call for any channel.

**How it works at run time.** A message arrives, rules pick the route, the reader fills the form (0.2 s), search and filters run (0.02 s), the writer and the guard produce three reasons (about 2 s; none for Singlish and Sinhala messages), and the reply is streamed. Section 8.2 tests this system end to end.

## 4.6 Running models safely on small hardware

Running and fine-tuning several models on one 24 GB machine needs discipline, encoded here in code (`scripts/local/preflight.py`, `src/toyrec/local_monitor.py`). A pre-flight check runs before every model start (power, free memory, swap, temperature); a monitor samples the machine every second and stops a run that leaves its budget; model files are pinned by revision and checksum; servers listen on the machine's own address only. The monitor stopped several runs during the project; they were redesigned to fit, never forced.

# 5 Evaluation Methodology

## 5.1 What is compared

Six approaches share the catalogue, the indexes, the evidence selection and the judge, so they differ only in how the request is read and how the explanation is written (Table 9). The keyword baseline is what a store can do today; rules show what the pipeline achieves with no language model; the cloud model is what a business would otherwise pay for.

**Table 9.** The approaches compared.

| Approach | How the request is read | Explanations |
|:--------------------------|:--------------------------------------------|:----------------------------------|
| Keyword baseline | rule reader for age and budget; BM25 on the raw message | template |
| Rules + template | hand-written rules; hybrid search and all filters | template |
| SLM pipeline, 0.5B reader | Qwen2.5-0.5B with LoRA | small writer behind checks |
| SLM pipeline, 4B reader | Qwen3.5-4B with LoRA | small writer behind checks |
| Prompted 4B reader | no training; few-shot prompt and JSON grammar | none (retrieval only) |
| Large cloud model | Claude Sonnet 5.5 | Claude Sonnet 5.5 behind rule checks |

## 5.2 What is measured

The measures follow the business question: does it understand, does it find, can it be trusted, what does it cost (Table 10).

**Table 10.** The measures.

| Aspect | Measure | Meaning | Better is |
|:------------|:------------------|:--------------------------------------------------------|:--------|
| Understanding | reading score | accuracy of the preference form: mean over age, budget, kind of toy, avoid and interests (`form_score5` in the result files) | higher |
| Finding | NDCG@10 | how well the ten recommended toys match the request, top places weighted most | higher |
| Safety | violations | share of the ten toys that break the stated age, budget or thing to avoid | lower |
| Trust | unsupported claims | share of statements in an explanation that the evidence does not support; "raw" counts the writer's text before any safeguard, "shown" counts what the customer finally sees | lower |
| Trust | written by the model | share of explanations written by the model, not replaced by the template | higher |
| Cost | tokens, seconds, fee | per request; cloud fee per 1,000 requests at list prices | lower |

## 5.3 Judging and statistics

A large model (Claude Opus 5.5) grades relevance on a pool of every system's top ten (2 good fit, 1 partial, 0 otherwise) and labels each atomic claim of an explanation supported or unsupported against exactly the evidence its writer saw. The request is the unit of analysis: 95% bootstrap intervals from 10,000 resamples, paired bootstrap differences with Wilcoxon tests, and Holm correction on confirmatory tests. Two checks support the judge: a blind audit of 120 judged pairs by two independent model annotators gave a weighted kappa of 0.862 with the judge, and a test-retest of 487 claim judgments gave the same verdict in 93.4% of cases.

## 5.4 Decision rules fixed in advance

Every model choice followed a rule committed to the repository before the results existed: adopting a new reader (a reading gain with an interval above zero, ranking not worse, stress cases, latency), adopting a writer (at most 2% of claims shown unsupported, the level the cloud model reaches, and at most 10% of its answers containing one), and confirming the local reader on a fresh set. The rules rejected this project's own work three times (a newer writer and a local model as judge in round 6, the first fine-tuned writer in round 8), which is the evidence that they were binding.

# 6 Iterative Development

The system was developed in evaluate-analyse-improve rounds, each with one hypothesis, one main change, results with confidence intervals and a decision (`docs/iterations/`). Table 11 traces the path from the baseline to the final system; Figure 10 shows the round that set the direction of the whole project.

**Table 11.** Improvement rounds.

| Round | Change | Key result | Decision |
|:------|:--------------------------------------|:----------------------------------------|:----------------------|
| 1 | Keyword baseline and evaluation harness | first end-to-end numbers | add meaning-based search |
| 2 | Hybrid retrieval | +0.103 NDCG@10 over keyword search | kept |
| 3 | Fine-tuned 0.5B reader: templates, a larger model, then distilled data | only realistic distilled data helped | adopt distilled reader |
| 4 | Transparent hand-tuned scorer | changed NDCG@10 by less than 0.01 | dropped |
| 5 | Evidence-grounded writers, rule checks and an entailment (NLI) verifier | development: 1.0% unsupported, but 93% template | keep the checks; improve the writer |
| 6 | Newer open models as reader and writer | development: 4B reader lifts reading 0.840 to 0.864 | reader adopted; writer rejected |
| 7 | Held-out test set; local-context dataset | held-out: fine-tuned readers clearly ahead of rules | results in Sections 7 and 8 |
| 8 | Fine-tuned writer | held-out: raw unsupported claims 36.0% to 2.0%; one limit missed (Section 7.3) | not adopted |
| 9 | Quote repair | held-out: 0.8% of claims shown unsupported; both limits met (Section 7.3) | adopted |
| 10 | Reader trained for the local context | fresh local set: 0.730 against 0.611 (Section 8.1) | adopted for the local chat |
| 11 | Reasons in the customer's language | no model call; grounded by construction | chat default for local languages |

<!--@iters-->
![Round 3 (on the 80 draft requests of that time): realistic distilled training data, not model size, fixed the small reader. The chart shows two parts of the reading score: kind of toy, and four fields exactly right](../results/figures/slm_iterations.png){width=72%}

A 0.5B reader trained on template data scored below hand-written rules, and a model three times larger on the same data gained nothing; realistic requests written and labelled by a large model closed most of the gap for a few dollars. From round 3 on the project invested in data before model size.

## 6.1 Choosing the models for the benchmark hardware (RQ5)

Six newer open models of 0.8B to 4B parameters (Qwen3.5 in three sizes, Granite 4.2, LFM3 and NuExtract 2.0) were screened as readers beside the existing 0.5B reader on the 498 validation rows, under rules fixed in advance (Figure 11).

<!--@readers-->
![Candidate readers on the validation rows: fine-tuned models against prompted models](../results/figures/round6_readers.png){width=62%}

- **Fine-tuning beat prompting on the validation rows.** No prompted model reached the fine-tuned 0.5B reader (best prompted 0.904 against 0.953); the fine-tuned Qwen3.5-4B was best at 0.966 and, having met every part of the rule on the development requests, was adopted for English. Section 7.1 shows that on held-out requests the prompted 4B model is closer than this suggests.
- **Constrained decoding buys validity, not accuracy.** A JSON grammar gave 99.8 to 100% valid forms and no gain in accuracy.
- **Four-bit weights cost nothing measurable** in the comparison made (Qwen3.5-2B: 0.841 against 0.837 for 8-bit) at half the memory.
- **The hardware sets the ceiling.** A 9B model did not pass the memory pre-flight, which keeps a reserve for the system, the writer and peaks. A 4B reader beside a 1.5B writer uses 8.7 GB when serving and is the largest pair that also leaves room to fine-tune on the same machine.
- **Newer small writers were rejected**: none showed its own text more often than the existing writer, so the writer was improved by fine-tuning instead (Section 7.3).
- **A local model as judge was rejected.** A 4B model graded the audit pairs with an agreement of 0.62 against the 0.70 required, so the cloud judge was kept for every reported number.

# 7 Results on English Requests (RQ1–RQ4)

## 7.1 Reading the request and finding the toys

Every system was run once on the 120 held-out requests (Table 12).

**Table 12.** Held-out English requests (120), each system run once.

| System | NDCG@10 [95% CI] | Violations | Reading | Interests F1 | Fee per 1,000 |
|:----------------------------------|:----------------------|----------:|---------:|-----------:|-----------:|
| Keyword baseline | 0.354 [0.302, 0.407] | 21.8% | 0.628 | 0.281 | $0 |
| Rules + template | 0.536 [0.485, 0.588] | 20.3% | 0.628 | 0.281 | $0 |
| SLM pipeline, 0.5B reader | 0.656 [0.607, 0.704] | 8.7% | 0.795 | 0.631 | $0 |
| **SLM pipeline, 4B reader** | **0.689 [0.643, 0.734]** | **4.6%** | **0.862** | **0.744** | **$0** |
| Prompted 4B reader (retrieval only) | 0.692 [0.648, 0.737] | 0.8% | 0.856 | 0.779 | $0 |
| Large cloud model | 0.719 [0.678, 0.760] | 1.5% | 0.936 | 0.887 | $12.32 |

- **Each step of understanding adds quality.** From keyword search to rules to fine-tuned readers, NDCG@10 rises from 0.354 to 0.536 to 0.689 and violations fall from 21.8% to 4.6%.
- **The fine-tuned reader generalises; rules do not.** The 0.5B pipeline beats rules by +0.120 NDCG@10 [+0.079, +0.160]. On the development requests the two had tied (0.745 against 0.735): the rules had been written against the development phrasing, and their accuracy on age, budget, kind of toy and avoid fell from 0.900 to 0.715 on unseen requests. Without a frozen held-out set the project would have concluded that rules are as good as a model.
- **The gap to the cloud model is small.** The difference is -0.030 with an interval of [-0.062, +0.000] that only just includes zero. An error analysis locates it in reading, mainly interests and kind of toy: given the gold form, the same search reaches 0.792 on the development requests against 0.805 for the cloud model.
- **Rules barely reduce violations** (20.3% against 21.8%): the filters work only on what was read, and the rule reader misses many ages and constraints in unseen phrasing.
- **Prompting the 4B model without training is as good here, and safer.** It ties with the fine-tuned reader on ranking and breaks fewer constraints (0.8% against 4.6%), mostly because it misreads fewer ages. On the first local set the prompted model also read and ranked a little better (reading 0.771 against 0.665; NDCG@10 0.586 against 0.556) but broke far more constraints (24.0% against 13.8%). The fine-tuned reader was kept for three reasons: it had been adopted under the rule fixed in advance; it needs 82 input tokens against 984, twelve times fewer, so it reads in a fraction of the time; and its constraint errors on local requests are fewer. The honest conclusion is that fine-tuning wins on cost and prompting is a strong alternative on quality when no training data exists.

## 7.2 Tokens, time and cost

The fine-tuned readers need 78 to 82 input tokens to read a held-out request against 1,469 for the prompted cloud model, about 18 times fewer (and 12 times fewer than the prompted 4B model), because the adapter has learned the instructions that the cloud model must be sent every time. With the adopted writer the working system answers in 2.8 s at the median with the 4B reader and 2.1 s with the 0.5B local reader (both measured through the served system), against 4.5 s for the cloud service. Its cost is a fixed machine that the business buys once: no fee per request against $12.32 per 1,000.

## 7.3 Trustworthy explanations

Explanations were the hardest part of the project (Table 13, Figure 12).

**Table 13.** What the customer is shown at each stage.

| Stage | Request set | Writer and safeguards | Written by the model | Claims shown unsupported |
|:--------------------|:------------|:--------------------------------------------|------------:|--------------:|
| Round 7 | held-out | base writer; rule checks and NLI verifier | 1.7% | 0.4% |
| (comparison) | held-out | base writer; rule checks only | 47.2% | 16.7% |
| (comparison) | held-out | base writer; quote repair, rule checks | 94.7% | 1.2% |
| Round 8 | held-out | fine-tuned writer; rule checks | 98.6% | 1.9% |
| **Round 9, adopted** | held-out | fine-tuned writer; quote repair, rule checks | **98.9%** | **0.8%** |
| Round 9 | local | same (87% of answers with a sentence replaced by its quote) | 100% | 0.2% |
| Cloud model | held-out | its own writer; rule checks | 67.2% | 1.9% |

The table counts what the customer finally sees, whether the model or the template wrote it. The cloud model writes only 67.2% of its answers because the same rule checks replaced a third of them by the template.

<!--@writers-->
![Rounds 8 and 9 on the held-out requests: three writer configurations against the limits fixed in advance (dashed lines)](../results/figures/writer_rounds.png){width=82%}

- **What did not work: filtering whole answers.** The base writer left 36.0% of its raw claims unsupported. An entailment (NLI) verifier kept the shown rate low only by rejecting nearly everything, so 98% of answers were the template: its confidence was almost unrelated to whether a text was supported (rank correlation -0.08), and it accepted only 29% of faithful teacher answers.
- **What worked: a better writer.** Fine-tuning on 3,283 checked answers cut unsupported claims from 36.0% to 2.0%. It still missed the second limit narrowly (11.5% of its answers contained an unsupported claim against a limit of 10%), so by the rule it was not adopted.
- **What closed the gap: a guard at sentence level.** Reading the faulty answers showed one pattern: the facts were right, and the errors sat in sentences that report a review. Quote repair brought the claims shown without support to 0.8% and the answers containing one to 4.8%, under the unchanged limits. The guard alone is strong: on the base writer it also meets both limits (1.2% of claims; 5.3% of answers), but only by rewriting a sentence in every one of its answers. With the fine-tuned writer it changes a quarter of the English answers, and three quarters are shown exactly as written: fine-tuning is what makes the text the model's own, and the guard is what makes it safe. On Singlish and Sinhala evidence it had to replace a sentence in 87% of the answers, which is why the local chat quotes directly (Section 4.5).

The lesson is general: a small model's text is made trustworthy by training it on checked examples and repairing it sentence by sentence, not by throwing whole answers away.

# 8 Local Languages and the Working System (RQ6)

## 8.1 The customers' own languages

The systems built on English data did poorly on the first local set: the 4B pipeline reached NDCG@10 0.556 against 0.805 for the cloud model, and hand-written rules read the child's age in 2 of 30 Sinhala-script requests. A first remedy, 810 training requests translated into Sinhala and Singlish, lifted the 0.5B reader's reading score from 0.574 to 0.691 but its ranking only within noise.

**Why translation was not enough, and what was done.** Translated rows keep English sentence shapes. For round 10 the teacher wrote requests from scratch, guided by the language profile measured on the WhatsApp messages (Section 3.1). The 0.5B reader was chosen for this test because it retrains in seven minutes against three hours for the 4B reader. In the chat it first made conversations worse: for a fragment such as "under 4000" it invented interests, because its data had almost no short messages. Adding 462 follow-up fragments (420 for training, 42 for validation) fixed this (62 of 63 scripted turns correct, against 56).

**Confirmation.** Because the first local set had been used in several rounds, a fresh set of 120 requests was written, annotated twice and frozen, and the rule was fixed before any system ran on it (Table 14, Figure 13).

**Table 14.** Fresh local test set (120 requests in Singlish, Sinhala script, mixed script and English; each system run once). The last column is NDCG@10 by language.

| System | NDCG@10 [95% CI] | Violations | Reading | Interests F1 | Singlish / mixed / Sinhala |
|:------------------------------------|:----------------------|----------:|---------:|----------:|:----------------------|
| Keyword baseline | 0.340 [0.281, 0.402] | 38.7% | 0.549 | 0.478 | 0.457 / 0.346 / 0.118 |
| Rules + template | 0.383 [0.324, 0.444] | 56.2% | 0.549 | 0.478 | 0.505 / 0.356 / 0.180 |
| 0.5B reader, translated rows | 0.617 [0.554, 0.679] | 16.0% | 0.694 | 0.411 | 0.717 / 0.636 / 0.408 |
| 4B reader (selected on English data) | 0.611 [0.542, 0.677] | 15.8% | 0.684 | 0.262 | 0.760 / 0.679 / 0.301 |
| **0.5B reader trained for the local context** | **0.730 [0.676, 0.779]** | **10.7%** | **0.854** | **0.836** | 0.816 / 0.747 / 0.598 |
| Large cloud model | 0.856 [0.821, 0.887] | 4.4% | 0.929 | 0.926 | 0.872 / 0.811 / 0.877 |

<!--@round10-->
![Fresh local test set: ranking quality by language of the request](../results/figures/round10_local_confirmation.png){width=100%}

- **Confirmed and adopted.** Against the previous local reader, reading rises by +0.160 [+0.127, +0.193] and NDCG@10 by +0.112 [+0.057, +0.169]; against the 4B reader NDCG@10 is higher by +0.119 [+0.065, +0.174] with fewer violations.
- **A model eight times smaller won**, with data written for the context. The 4B reader, trained on English data, leaves the interests of local requests mostly unread (F1 0.262), which is where it loses. The gap to the cloud model was halved (0.126 against 0.245). This compares the two systems as built: the 4B reader was not retrained on the local data, which is the next experiment.
- **English.** On the two English sets the retrained reader's reading score is not lower than the original 0.5B reader's (+0.057 and +0.007); on the 12 English requests of this set it ranks lower than the other readers (0.743 against about 0.81), a small sample. The follow-up fragments cost nothing measurable: over the whole set the reader without them ranks within noise of the adopted one, and the fragments improved reading by +0.044.
- **Rules break more constraints than keyword search here** (56.2% against 38.7%): keyword search returns few or no toys for many Singlish and Sinhala requests, while the rule pipeline always returns ten through the embedding search but has not read the age it should filter on.
- **What did not help:** a multilingual embedding model (+0.030, interval includes zero).
- **What remains:** Sinhala script (0.598 against 0.877); the catalogue text and the embedding model are English.

These results cover the first two findings of the WhatsApp analysis (Section 3.2): messages in Latin letters and mixed script, and fragments.

## 8.2 The working system under test

The chat assistant in its local configuration was tested through its HTTP interface with no cloud call (`scripts/evaluation/system_eval.py`; Table 15).

**Table 15.** System test of the working chat assistant (`results/system_v3`, `results/system_v2`).

| Test | Result |
|:----------------------------------------|:----------------------------------------------------------------|
| Fresh local requests (120), one message each | 120 answered: 103 with toys, 17 with a question back (13 of these requests state no age); reading 0.854 |
| Ranking of the first reply | NDCG@10 0.741 over the requests that received toys; 0.636 over all requests |
| Scripted conversations (26, three languages) | 62 of 63 turns correct; 13 of 13 follow-up answers; 40 of 40 result lists within age and budget |
| Stress cases and malformed requests | all answered; 10 of 13 written expectations met; the service stayed healthy |
| Speed | 2.1 s per answer with model-written reasons; 0.2 s with local-language reasons |
| Load (English configuration, 4B reader) | 122 requests in five minutes, no error; six simultaneous requests in 16 to 17 s |
| Resources (English configuration, 4B reader) | 8.7 GB of 24 GB memory; 52 to 57 W; no cloud token |

The served system is the evaluated system: for every request that received toys, the form and the top ten returned by the interface are identical to the offline run of the same reader. It asks before it guesses, which costs first-turn ranking (0.636 over all requests) and is repaid when the customer answers. In this configuration the fine-tuned writer wrote 9% of the replies (the English requests); the others carry reasons built from facts and quotes. The conversations were scripted for the test, so this shows that the system works end to end, not how customers will use it.

# 9 Discussion: What Was Gained, What Worked and What Did Not

## 9.1 Answers to the research questions

In short: a small model reads English requests nearly as well as a large one for age, budget and things to avoid, and less well for interests and kind of toy (RQ1). The pipeline finds the right toys far better than keyword search and rules and close to the cloud model (RQ2). Explanations can be kept to the evidence with a fine-tuned writer and quote repair (RQ3). The small-model system needs about 18 times fewer reading tokens, answers sooner and has no fee (RQ4). The best reader for this hardware is a fine-tuned 4B model; the same model prompted without training ranks as well on English requests but needs twelve times the input tokens (RQ5). In Singlish and mixed script the approach works once the reader is trained for the local context; in Sinhala script it does not yet (RQ6).

## 9.2 What was gained over using a large language model service

Table 16 sets the small-model system against the cloud LLM it replaces, on what was measured.

**Table 16.** Small models on the business's machine against a cloud LLM service.

| Aspect | Small-model system (this project) | Cloud LLM service | Verdict |
|:--------------------------|:------------------------------------|:------------------------------|:--------------|
| Ranking, English | 0.689 | 0.719 | small loss (0.030) |
| Ranking, Singlish and mixed script | 0.816 and 0.747 | 0.872 and 0.811 | moderate loss |
| Ranking, Sinhala script | 0.598 | 0.877 | **large loss** |
| Constraint violations, English / local | 4.6% / 10.7% | 1.5% / 4.4% | loss |
| Unsupported claims shown, English | 0.8% (fine-tuned writer with quote repair) | 1.9% (its own text or the template, behind rule checks) | lower; no interval computed |
| Fee per 1,000 requests | $0; training data $23.23 once | $12.32 | **gain** |
| Time per answer | 2.1 to 2.8 s | 4.5 s | **gain** |
| Customer messages | stay on the business's machine | go to a provider abroad | **gain** |
| Control over what is said | every sentence tied to evidence by our own guard | the provider's model decides | **gain** |
| Hardware | one 24 GB machine (a one-off purchase; 52 to 57 W while serving), 8.7 GB used | none | cost of the gain |

The honest summary: at the volume of one channel a cloud service would also be affordable (605 conversations a month cost a few tens of dollars at these fees), so the gain is not mainly money. It is privacy, a fixed cost that does not grow when every channel is connected, speed, and a guard the business controls. The price is quality in Sinhala script, and the remedy for that is known from this project: data written for the context.

## 9.3 What worked and what did not

**Table 17.** Techniques tried and what happened. Negative results are kept because they tell a small business what not to spend on.

| Worked | Evidence | Did not work | Evidence |
|:------------------------------|:----------------------|:------------------------------|:----------------------|
| Hybrid search | +0.103 NDCG@10 | A hand-tuned scorer | less than 0.01 |
| Training data distilled from a large model | closed most of the reading gap | Template training data; a larger model on the same data | at or below rules |
| Fine-tuning small readers | 12 to 18 times fewer input tokens; best on validation rows | Newer small writers, untrained | own text in under 4% |
| 4-bit quantisation | no measurable loss | An NLI verifier as a filter | rejects 71% of faithful answers |
| Fine-tuned writer with quote repair | 0.8% unsupported | A local model as judge (Section 6.1) | agreement 0.62, below 0.70 |
| Requests written for the local context, and fragments | +0.112 NDCG@10 on a fresh set | Translated training rows; a multilingual embedding model | within noise |
| Asking for a missing age; rules for routing | 62 of 63 turns correct | Fine-tuned writer alone | missed one limit |

## 9.4 Limitations and trade-offs

Independent reviews of the work found the following limits that could not be removed within the project:

1. **The test requests and their labels were produced by models** under written guidelines and audited. This allows frozen, repeatable test sets, but it is not the same as customers' own requests with human labels, and it may favour the cloud model and readers that imitate the teacher. Collecting such a sample is the first step of the future work.
2. **Parts of the local-context dataset are modelled** (Section 3.3): product attributes, reviews and requests follow the WhatsApp language profile and the Amazon pattern. The local results must be confirmed on requests collected in the pilot.
3. **Age safety depends on the reader.** A misread age is not caught by the filter (in the English configuration 3.4% of the top-10 toys fall outside the child's true age, the largest part of the 4.6% violations); the assistant asks when no age is read, and the form is shown to the customer.
4. **Sinhala script is far behind** (0.598 against 0.877), and for Singlish and Sinhala customers the reasons are fixed local sentences around facts and the original quote, not model-written text.
5. **Statistical power and controls.** With 90 to 120 requests per set some gains are within noise; each adapter was trained once; the 4B reader was not retrained on the local data; and the same model wrote the test sets and judged the results.
6. **System scope.** One machine, one request at a time (about 24 answers a minute); scripted conversations; one store and one channel; no voice.

The main **trade-offs** were deliberate. Quality was traded for privacy and a fixed cost (Table 16). Coverage was traded for trust: under the 2% limit most answers were template text until round 9, when the writer could meet it. First-turn ranking was traded for safety: asking for a missing age lowers it from 0.741 to 0.636. And naturalness was traded for checkability in the local languages.

## 9.5 Professional judgement and reflection

- **A problem from my own business.** Knowing the customers, the catalogue and the staff's daily work shaped the scope: the form's five fields, the age rule that is never relaxed, and the store-question route all come from how the business works.
- **The cheap question first.** The assistant was proven on one channel before any money goes into connecting the others.
- **Guarding the evaluation.** Leaks of test phrasing were found and removed; a frozen held-out set was added because the development requests had been used too often, and it changed a conclusion; a fresh local set was built before claiming the local result.
- **Rules before results.** In round 8 the writer missed its limit by 1.5 points. The method was improved, not the rule.
- **What I would do differently.** Freeze the held-out set before development, include Sinhala and Singlish from the first round, and collect a human-labelled sample early.

# 10 Ethics and AI Use

**Children's safety.** The age filter is never relaxed, the assistant asks for a missing age, and no explanation may claim a safety property the evidence does not state. An explanation is still not a safety assessment, so a deployment should show the manufacturer's age label beside every recommendation.

**Privacy.** The WhatsApp exports are personal data: they were parsed and anonymised on my own machine, stay outside the repository, and only aggregate counts were used. The working system keeps a customer's message on the business's machine and stores no message text.

**AI use.** In line with the course rules, a coding assistant (Claude Code) wrote most of the code, documents and figures under my direction. Large models served offline as teacher, comparison system, judge and annotators under written protocols, and modelled the missing aspects of the local-context dataset; the logged API cost of the project is $150.10. No cloud model is called at request time. I defined the problem and scope from my own business, set the research questions and took the decisions at each checkpoint.

# 11 Conclusion and Future Work

**Conclusion.** I started from a problem my own business has every day and asked whether small language models on affordable hardware could solve it. For WhatsApp-style requests, on the modelled test sets of this project, they can. A fine-tuned small reader ranks far above keyword search and hand-written rules (0.689 against 0.354 and 0.536) and close to a large cloud model (0.719). A fine-tuned writer with quote repair writes 99% of the English answers with 0.8% of the claims shown unsupported, against 1.9% in what the cloud model's pipeline shows. In Singlish and mixed script a reader retrained with data written for the local context comes within reach of the cloud model, and in Sinhala script it does not yet. The whole system runs as a working chat assistant on one 24 GB machine, in about two seconds per answer, with no cloud fee and no customer message leaving the business.

Two lessons carry beyond this project: **in these tests, data written for the task mattered more than model size**, and **a guard that repairs a sentence worked where filters that reject whole answers did not**.

**Future work: back to the vision** (Figure 14). The assistant at the centre of Figure 1 now exists. The next steps connect it in the three stages of the figure, each with a criterion to meet before the next begins:

1. **Data consolidation.** Collect real requests from the channels with consent, starting with WhatsApp; label at least 300 by hand; retrain the reader, first for Sinhala script.
2. **Online pilot through n8n.** One messaging channel first: the WhatsApp Business webhook calls the existing `POST /api/chat` through an n8n workflow, and staff approve every reply.
3. **Showroom assistant and the remaining channels.** A showroom display with a stock filter per showroom; then Messenger, Instagram, TikTok and SMS through the same n8n hub, and speech recognition for calls and voice messages.

<!--@plan-->
![From this project to the vision: a staged plan in which each stage starts only when the one before it has met its criterion](../architecture/12_staged_plan.png){width=92%}

# References

Dettmers, T., Pagnoni, A., Holtzman, A. and Zettlemoyer, L. (2023) 'QLoRA: efficient finetuning of quantized LLMs', *NeurIPS*.

Efron, B. and Tibshirani, R. J. (1993) *An Introduction to the Bootstrap*. New York: Chapman & Hall.

Hinton, G., Vinyals, O. and Dean, J. (2015) 'Distilling the knowledge in a neural network', arXiv:1503.02531.

Hou, Y. et al. (2024) 'Bridging language and items for retrieval and recommendation', arXiv:2403.03952 (Amazon Reviews'23).

Hu, E. J. et al. (2022) 'LoRA: low-rank adaptation of large language models', *ICLR*.

Järvelin, K. and Kekäläinen, J. (2002) 'Cumulated gain-based evaluation of IR techniques', *ACM Transactions on Information Systems*, 20(4).

Laban, P. et al. (2022) 'SummaC: re-visiting NLI-based models for inconsistency detection in summarization', *Transactions of the ACL*, 10.

Lewis, P. et al. (2020) 'Retrieval-augmented generation for knowledge-intensive NLP tasks', *NeurIPS*.

Min, S. et al. (2023) 'FActScore: fine-grained atomic evaluation of factual precision in long form text generation', *Proceedings of EMNLP*.

Qwen Team (2024) 'Qwen2.5 technical report', arXiv:2412.15115.

Robertson, S. and Zaragoza, H. (2009) 'The probabilistic relevance framework: BM25 and beyond', *Foundations and Trends in Information Retrieval*, 3(4).

Thomas, P., Spielman, S., Craswell, N. and Mitra, B. (2024) 'Large language models can accurately predict searcher preferences', *Proceedings of SIGIR*.

Xiao, S. et al. (2023) 'C-Pack: packaged resources to advance general Chinese embedding', arXiv:2309.07597 (BGE models).

Software: MLX and mlx-lm (github.com/ml-explore); llama.cpp (github.com/ggml-org/llama.cpp); n8n (n8n.io).

# Appendix A Reproducibility checklist

**Code and environment**

- **Dependencies listed: yes.** `requirements.txt` and `requirements-lock.txt` (for example torch 2.15.0, mlx 0.32.5, mlx-lm 0.32.2, transformers 5.24.1, sentence-transformers 6.3.0, bm25s 0.3.17, fastapi 0.168.3); Python 3.11; llama.cpp 1.1.0 for GGUF models. The only secret is an API key for the comparison system and the judge (`.env.example`); the working system needs none.
- **Hardware specified: yes.** One machine, Apple M5 Pro (6 performance and 12 efficiency CPU cores, 20-core GPU), 24 GB unified memory, macOS 26. Training: 0.5B reader 7 minutes, writer 22 minutes, 4B reader under 3 hours.
- **Random seeds: yes.** Seed 42 for data, training, retrieval and statistics (10,000 bootstrap resamples); local models decode at temperature 0. Cloud outputs cannot be seeded, so all judgments and cloud outputs are cached and every table can be recomputed without new calls.

**Data**

- **Data availability: public, with one exception.** Amazon Reviews'23 Toys and Games (Hou et al., 2024); `scripts/data/run_all.sh` rebuilds the research dataset in about 20 minutes. The repository holds the request files with gold forms, annotation records, cached judgments, all training data and the local-context tables. The exception is the store's WhatsApp and catalogue exports, which are personal or business data and stay outside the repository; their aggregate statistics are in `data/local/corpus_stats.json` and `style_profile.json`.
- **Splits defined: yes.** Tables 6 and 7; request files `eval/queries/parent_requests.jsonl` (90), `test_requests.jsonl` (120), `lamaa_requests.jsonl` (90), `lamaa2_requests.jsonl` (120), the last three fixed by checksum files.
- **Preprocessing: yes.** Section 3, `configs/data.yaml`, notebooks 01 to 04.

**Model and training**

- **Hyperparameters: yes.** `configs/*.yaml` and Section 4.4. Inference: at most 160 tokens (reader) and 120 (writer) at temperature 0. Retrieval: BM25 k1 1.5, b 0.75; 200 candidates per retriever; RRF k = 60. Quote repair: overlap 0.85, fact coverage 0.9.
- **Architecture: cited.** Table 8. Base model files are pinned by repository revision and SHA-256 (`configs/local_model_pins.yaml`); the fine-tuned adapters are in `models/` with checksums (the three in use and three earlier versions; `models/README.md`).
- **Scripts and decision rules: yes.** `reproduce.sh` lists the ordered commands; decision rules are in `configs/local_models.yaml`, `configs/explain.yaml` and `configs/round10.yaml` as committed before the runs; each round has a record in `docs/iterations/`; 697 unit tests.
- **Known gaps.** The 4B adapter cannot be rebuilt exactly (training resumed once, accepted at 800 of 1,000 steps); cloud calls do not reproduce exactly and are cached.

**Running the system**

```
git lfs pull
uv venv --python 3.11 && uv pip install -r requirements-lock.txt && uv pip install -e .
final2/chat-system/run_chat.sh                  # chat on http://127.0.0.1:8000
DATASET=amazon final2/chat-system/run_chat.sh   # English configuration
python scripts/evaluation/system_eval.py --out system_v3 && pytest -q
```
