```{=typst}
#page(margin: 0pt, numbering: none, footer: none)[
  #set par(justify: false)
  #set text(hyphenate: false)
  #rect(width: 100%, height: 100%, fill: rgb("#1F3A5F"), inset: 0pt)[
    #pad(x: 2.2cm, top: 2.8cm)[
      #text(fill: rgb("#7FD8CC"), size: 11pt, weight: "bold", tracking: 1.5pt)[CS5998 CAPSTONE PROJECT · FINAL REPORT · AN EXPERIMENTAL STUDY]
      #v(1.0cm)
      #text(fill: white, size: 27pt, weight: "bold")[Evaluation of Small Language Models for Cost-Effective Toy Recommendation on Small-Business Hardware Infrastructure]
      #v(0.6cm)
      #line(length: 5cm, stroke: 3pt + rgb("#0E9F8E"))
      #v(0.6cm)
      #text(fill: rgb("#DCE6F2"), size: 13.5pt)[A founder's experimental study for Lamaa World, a toy retailer in Sri Lanka: before investing in the consolidation of customer data from many sales channels, test on a modelled local-context dataset whether a small-model chat assistant can guide customers in English, Singlish and Sinhala, online and in the showrooms.]
      #v(1.2cm)
      #grid(columns: (1fr, 1fr, 1fr, 1fr), gutter: 10pt,
        ..(
          ("0.689 vs 0.354", "ranking quality (NDCG@10) on unseen English requests: selected system against keyword search"),
          ("$0 vs $12.32", "cloud fees per 1,000 requests against a large-model service"),
          ("16.7% → 0.8%", "claims shown without support: base writer behind rule checks, to our fine-tuned writer with quote repair"),
          ("0.730 vs 0.856", "ranking quality in the customers' own languages against a large cloud model, after the reader was retrained for the local context (0.611 before)"),
        ).map(t => rect(fill: rgb("#274B77"), radius: 6pt, inset: 11pt, width: 100%, height: 3.9cm)[
          #text(fill: rgb("#7FD8CC"), size: 12.5pt, weight: "bold")[#t.at(0)]
          #v(0.2cm)
          #text(fill: white, size: 8.8pt)[#t.at(1)]
        ])
      )
      #v(0.5cm)
      #rect(fill: rgb("#0E9F8E"), radius: 6pt, inset: 12pt, width: 100%)[
        #text(fill: white, size: 10.5pt, weight: "bold")[Outcome of the study: ]
        #text(fill: white, size: 10.5pt)[the evidence supports going ahead with the data consolidation in stages, starting with real local-language requests and a pilot under staff control; what the investment costs and returns is the first thing the next stage must establish.]
      ]
      #v(1.0cm)
      #text(fill: white, size: 11.5pt)[Student 268446T, founder of Lamaa World (lamaaworld.lk) · Master of Data Science and Artificial Intelligence (MDSAI) \ December 2026]
      #v(0.3cm)
      #text(fill: rgb("#DCE6F2"), size: 9.5pt)[Repository: github.com/ahsancse/mdsai-project-268446T \ Benchmark hardware: Apple M5 Pro, 24 GB unified memory · Runtimes: MLX and llama.cpp]
    ]
  ]
]
```

# Executive Summary

**Who asks, and why.** This study was carried out by the founder of Lamaa World (<https://lamaaworld.lk>), a toy retailer in Sri Lanka with an online store and two large showrooms. Customers ask the same question everywhere, "what should I buy for my child?", on hotline calls, WhatsApp calls, voice messages and chats, Messenger, Instagram, TikTok, SMS and at the counter. The founder's larger goal is one chat assistant that guides these customers, online and on a large display in each showroom, according to what is available.

**Why a study first.** Building that assistant on real data means collecting, transcribing, anonymising and unifying conversations from all these channels, which is expensive. This project therefore answers a cheaper question first, on a public research dataset and on a local-context dataset modelled on the store's catalogue and on the language of its customers: *is a small-model assistant good enough, cheap enough and safe enough to justify that investment?*

```{=typst}
#v(0.2em)
#grid(columns: (1fr, 1fr, 1fr, 1fr), gutter: 8pt,
  ..(
    ("2", "engineered datasets: a public research set and a modelled local-context set"),
    ("6", "approaches compared, from keyword search to a large cloud model"),
    ("9", "improvement rounds; model choices under rules committed in advance"),
    ("300", "evaluation requests in three sets and three languages"),
  ).map(t => rect(fill: rgb("#E7F6F3"), stroke: 0.8pt + rgb("#0E9F8E"), radius: 5pt, inset: 8pt, width: 100%, height: 3.1cm)[
    #text(fill: rgb("#0A7D70"), size: 17pt, weight: "bold")[#t.at(0)]
    #v(0.05cm)
    #text(fill: rgb("#1B2430"), size: 8.2pt)[#t.at(1)]
  ])
)
#v(0.4em)
```

**What was done.** Two datasets were engineered, a reader and a writer model were fine-tuned on one small-business machine, six approaches were compared on three request sets, and the selected models were put behind a working multi-turn chat assistant that was tested through its interface (Figure 2 shows the whole process).

**What was found** (Table 1; the measures are explained in Table 2).

```{=typst}
#grid(columns: (1fr, 1fr, 1fr, 1fr, 1fr), gutter: 6pt,
  ..(
    ("Understands requests", "Yes, in English", "#0E9F8E"),
    ("Singlish and Sinhala", "Largely; Sinhala script behind", "#F2994A"),
    ("Trustworthy answers", "Yes for the text; age needs oversight", "#0E9F8E"),
    ("Affordable", "Yes; cost alone does not decide", "#0E9F8E"),
    ("Works as a chat", "Yes, in scripted tests", "#0E9F8E"),
  ).map(t => rect(fill: rgb(t.at(2)), radius: 5pt, inset: 8pt, width: 100%, height: 2.5cm)[
    #text(fill: white, size: 8pt, weight: "bold")[#upper(t.at(0))]
    #v(0.05cm)
    #text(fill: white, size: 9pt)[#t.at(1)]
  ])
)
#v(0.3em)
```

**Table 1.** The study's questions and answers in brief; details in Section 11.1.

| Question for the business | Evidence | Answer |
|:----------------------------|:--------------------------------------------------|:------------------------|
| Does a small model understand what customers ask? | Unseen English requests: ranking quality 0.689 against 0.719 for a large cloud model and 0.354 for keyword search | **Yes, in English** |
| Does it work in Singlish and Sinhala? | On a fresh local test set a reader retrained with requests modelled for the local context ranks 0.730 against 0.611 before and 0.856 for the cloud model; Sinhala script stays weakest (0.598 against 0.877) | **Largely, after local retraining; Sinhala script still behind** |
| Can its answers be trusted? | 0.8% of claims shown are unsupported, with 99% of answers written by the model (in a quarter of them the guard replaced a sentence by the original quote); but 3.4% (English) and 12.2% (local) of the top-10 toys fall outside the child's true age when the age is misread | **Yes for the text; age reading needs staff oversight** |
| Is it affordable? | No cloud fee against $12.32 per 1,000 requests, on one machine with 24 GB; at today's volume a cloud service would also be cheap | **Yes; cost alone does not decide** |
| Does it work as a chat? | 90 of 90 requests answered, 61 of 63 scripted conversation turns correct, 2.8 s per answer | **Yes, in scripted tests** |

**The outcome.** The evidence supports going ahead in stages (Figure 22): consolidate the data, starting with real local-language requests and a human-labelled sample; run an online pilot in which staff approve every reply; then bring the assistant to the showroom displays. The largest gap was the customers' own languages, and a follow-up round (Section 8.8) showed how to narrow it: a small reader retrained with requests modelled for the Sri Lankan context halved the gap to the cloud model on a fresh local test set, at a data cost of under $3. Requests in Sinhala script remain the weak spot. What the study could not do is price the investment: the cost of the data work, the total volume across channels and the staff time saved are the first things stage 1 must establish (Section 11.1).

**Table 2.** How to read the measures used in this report.

| Measure | Meaning | Better is |
|:------------------------|:----------------------------------------------------------------------|:---------|
| NDCG@10 (ranking quality) | how well the ten recommended toys match the request, with more weight on the top places; 0 to 1 | higher |
| Reading score | how accurately the request was turned into the preference form: mean over age, budget, kind of toy, things to avoid and interests | higher |
| Violations | share of the ten recommended toys that break the stated age, budget or thing to avoid | lower |
| Unsupported claims | share of the statements in an explanation that the evidence (product facts and review quotes) does not support | lower |
| Own words | share of explanations written by the model and not replaced by the fixed evidence template; with quote repair, single sentences may have been replaced by the original review quote | higher |
| Median and 95th-percentile time | the time within which half, and 95%, of the answers arrive | lower |
| Held-out requests | requests written and frozen after development and run once, so the result is not tuned to them | - |

# Abstract

Customers of Lamaa World, a toy retailer in Sri Lanka, ask for buying advice on many channels (calls, voice messages, messaging applications and two showrooms) in English, Singlish and Sinhala, and no single dataset of these conversations exists. Before investing in the consolidation of that data, the founder carried out this experimental study: can small language models (SLMs) on one modest machine provide a useful and honest toy-recommendation chat assistant? The study uses an engineered subset of Amazon Reviews'23 (33,952 products, 648,752 reviews) and a local-context dataset in the same schema, modelled on the store's catalogue and on the language of its customers (598 products, 10,410 reviews). A fine-tuned SLM reads a request into a preference form, hybrid retrieval with hard filters finds the toys, and a second fine-tuned SLM explains each recommendation only from product facts and review text, behind deterministic checks. Six approaches were compared in nine improvement rounds. On 120 held-out English requests the selected pipeline reached NDCG@10 0.689 against 0.354 for keyword search, 0.536 for rules and 0.719 for a large cloud model, at no cloud fee. Fine-tuning the writer and adding quote repair, a deterministic sentence-level guard, raised the share of answers written by the model, not by a template, from about 2% to 99% while 0.8% of the claims shown lack support, under limits fixed in advance. In the customers' own languages the selected system reached only 0.556 against 0.805 for the cloud model; in a follow-up round a 0.5B reader retrained with requests modelled for the local context reached 0.730 against 0.856 on a fresh local test set (0.611 for the 4B reader), and the chat now answers Singlish and Sinhala customers in their own language. The selected models serve a multi-turn chat assistant on the benchmark machine, tested through its interface. The study concludes that the approach is worth pursuing in stages, states what the data consolidation must deliver and what remains unpriced, and reports the limits found by independent reviewers.

<!--@context-->
<!--landscape-->
![The study in its business context: scattered channels today, the experimental study, and the larger goal](../architecture/09_study_in_business_context.png){width=100%}

# 1 Introduction – The Business Problem and the Study

## 1.1 The founder's problem: one question on many channels

Lamaa World (<https://lamaaworld.lk>) is a toy retailer in Sri Lanka, founded and run by the author of this report (referred to as the founder), with an online store and two large showrooms. Its customers rarely browse a web shop. They ask: "my son is 5 and loves cars, something he can learn from, under Rs 5,000, nothing with small parts", often in Singlish (Sinhala typed in Latin letters) or in Sinhala script. The same question arrives on every sales channel the business has (Table 3, Figure 1), and staff answer each one by hand. Answering is slow outside working hours, it depends on what a staff member remembers of the catalogue, and it does not scale with advertising campaigns. One channel alone illustrates the load: in one month of WhatsApp chat exports there are 605 conversations and 7,193 messages, of which 5,275 were written by staff.

**Table 3.** Where customers ask for buying advice today, and what each channel would need before its conversations could be used as data.

| Channel | Form of the conversation | What using it as data would need |
|:------------------------------|:----------------------------|:--------------------------------------------|
| Hotline calls and WhatsApp calls | speech, not recorded as text | recording with consent, speech recognition for Sinhala and English |
| WhatsApp voice messages | audio files | speech recognition, linking to the text thread |
| WhatsApp messages | text in three languages, media | export, parsing, anonymisation |
| Messenger, Instagram and TikTok messages | text in each platform's own format | one export and parser per platform |
| SMS messages | short text | export from the handset or gateway |
| Two showrooms (walk-in customers) | spoken, not recorded | a way to capture questions, for example the assistant itself |

## 1.2 Why an experimental study comes first

The founder's larger goal is a single chat assistant for all customers: behind the online messaging channels, and on a large display in each showroom, where it guides walk-in customers according to what that showroom has available. Building it on the business's own data means aggregating, transcribing, anonymising, transforming and consolidating conversations from every source in Table 3. That data engineering is the expensive part of the plan, in money, in time and in the care that personal data requires.

This project is therefore designed as an **experimental study that comes before that investment**. It asks whether the idea is worth pursuing at all, using data that can be prepared at low cost:

- a **public research dataset** (Amazon Reviews'23, toys and games), large enough for rigorous comparisons in English;
- a **local-context dataset** in the same schema, modelled on the store's product catalogue and on the language of its customer conversations, in English, Singlish and Sinhala. The conversations themselves are not part of the dataset; only an aggregate language profile was taken from them.

The study's decision question is: **can a small-model assistant answer well enough, cheaply enough and safely enough to justify the investment in data consolidation and deployment?** A clear "no" would save that investment; a "yes" should also say what the consolidated data must contain.

## 1.3 The idea: small models on small-business hardware

Two obvious remedies fall short. Web-shop filters understand only a category and a price slider, so the meaning of a request is lost. A chatbot built on a large cloud model keeps the meaning, but every message is paid for by the token, every customer message leaves the business, and nothing checks whether the answer states a true age range or safety property. For a toy retailer the last point matters most: a wrong "safe for a one-year-old" is the most harmful error the assistant can make.

The study tests a simple proposition: **a small business can keep most of the work of an LLM assistant on hardware it already has or can rent cheaply, and pay a large model only where it is worth its price.** A small model, fine-tuned for one narrow job, reads the request; conventional retrieval finds the toys; rules select the evidence; and a second small model writes the explanation behind automatic checks.

The hardware is deliberately a benchmark for what a small business can run: one machine with an Apple M5 Pro chip (6 performance and 12 efficiency CPU cores, 20-core GPU) and 24 GB of unified memory, the class of machine a small business already owns or can rent as one small virtual machine (VM). All training, fine-tuning and evaluation of the small models ran on it.

## 1.4 Objectives and research questions

The objectives are (1) to engineer a research dataset and a local-context dataset for toy recommendation, (2) to build a complete SLM recommendation pipeline with a baseline and improved versions, (3) to measure how it compares with a large-model version in quality, trust, speed and cost, (4) to select and validate the best small models for the benchmark hardware, (5) to build and test a working chat assistant on the selected models, and (6) to answer the founder's decision question and define the staged path to the online and showroom assistant. Six research questions (RQs) make these measurable, and each serves one part of the decision question (Table 4).

**Table 4.** Research questions, the part of the decision question each one serves, main measures and where each is answered.

| RQ | Question | Part of the decision | Main measures | Section |
|:-----|:----------------------------------------|:--------------------|:------------------------------|:---------|
| RQ1 | Does the small model read a parent's request (age, interests, budget) as accurately as a large model? | well enough | Accuracy of each form field; interests F1 | 7.1, 7.6 |
| RQ2 | Does the pipeline find the right toys at least as well as keyword search and the large-model version? | well enough | NDCG@10, Recall@10, constraint violations in the top 10 | 7.2, 7.6 |
| RQ3 | Does writing only from selected evidence keep untrue claims out of the answers? | safely enough | Share of unsupported claims; share of explanations shown as model text | 7.3, 7.4, 8.6, 8.7 |
| RQ4 | How much smaller are token use, waiting time and cost? | cheaply enough | Tokens, median and 95th-percentile latency, cloud fee per 1,000 requests | 7.5 |
| RQ5 | Can a newer open-weight model of at most 4B parameters, quantised and run locally, close the gap to the cloud model? | cheaply enough: on affordable hardware | Reader and writer quality, latency, memory | 8.1 to 8.4 |
| RQ6 | Does the approach carry over to Sinhala, Singlish and Sri Lankan English on a local catalogue, and what does it take to adapt the reader? | well enough in the customers' languages | Reading accuracy by language; ranking on the local-context dataset | 8.5 |

## 1.5 How the study was carried out

Figure 2 (at the end of this section) shows the whole process, from the data sources to a hosted chat reply. Every stage was built and run in this project, and Table 5 maps each stage to the section that describes it and to its code.

**Table 5.** The stages of the study, with the method used, the main output and where to find them.

| Stage | Method | Main output | Section | Code |
|:----------------|:------------------------------------|:--------------------------|:---------|:--------------------------|
| 1 Data sources | public review dump; catalogue export; aggregate language profile | raw inputs | 3.1, 3.3 | `scripts/data/01-02` |
| 2 Data engineering | streaming ingest, cleaning, tested parsers, scoping, stratified sampling | two datasets in one schema | 3.1 to 3.4 | `scripts/data/` |
| 3 Pre-processing | evidence sentences, BM25 and embedding indexes, frozen evaluation sets, leak checks | indexes; 300 evaluation requests | 3.6, 4.2 | `src/toyrec/`, `eval/` |
| 4 Training data | distillation: a large model writes and labels requests and answers offline | 4,485 + 810 reader rows; 3,283 writer rows | 3.5, 8.6 | `scripts/training_data/` |
| 5 Fine-tuning | LoRA on 4-bit open models with MLX | 0.5B and 4B readers; 1.5B writer | 4.3, 8.2, 8.6 | `scripts/training/` |
| 6 Evaluation and selection | four measure groups, paired statistics, rules fixed in advance | selected system; negative results | 5 to 10 | `scripts/evaluation/` |
| 7 Hosting | local model server, chat service, pre-flight check and monitor | working chat assistant | 4.4, 4.5 | `final2/chat-system/` |
| 8 Chat reply | routing rules, reader, retrieval, evidence, writer, quote repair | checked answers in about three seconds | 4.5, 9 | `src/toyrec/chat.py` |

## 1.6 Contributions: our own work at a glance

Everything below was designed, built and measured in this project; open models and one cloud model were used as components, teacher and judge, never as the solution itself. The last column gives the section.

| What we did ourselves | Why it is not routine | Where |
|:---------------------------------------|:-----------------------------------------------|:---------|
| **Engineered two datasets** from raw sources: a 16.3-million-review dump cut to 33,952 products with tested parsers, and a local-context dataset aligned to the same schema | found and fixed an age-parsing bug affecting 11.5% of products; one pipeline runs on both datasets | 3 |
| **Distilled a large model into a 0.5B and a 4B reader** with LoRA on one 24 GB machine | showed that realistic training data, not model size, closes the gap in English; 18 to 38 times fewer input tokens to read a request than the prompted large model | 6, 8.2 |
| **Six approaches compared on three request sets**, from keyword search to a large cloud model | every technique tried is listed with its finding and decision, including the ones rejected | 10 |
| **A frozen held-out test set** written and double-annotated after development | it reversed a conclusion: rules that tied with the reader on development requests fell far behind | 3.6, 7.6 |
| **Decision rules fixed in advance** for every model choice (reader, writer, quantisation, judge) | negative results were kept: a new writer, a local judge and the first fine-tuned writer were rejected by our own rules | 8.4, 8.6 |
| **Risk-coverage analysis** of explanation trust | showed that a popular safeguard (an NLI verifier) protects by abstaining, not by telling good text from bad | 7.4 |
| **Fine-tuned the writer and added quote repair**, a deterministic sentence-level guard | answers in the model's own words rose from about 2% to 99% on held-out requests, with 0.8% of the claims shown unsupported (16.7% for the base writer behind the same checks) | 8.6, 8.7 |
| **A working multi-turn chat assistant** in three languages with conversation memory, follow-up answers from catalogue facts, age-safety questions and streaming | every factual statement is deterministic or evidence-checked; tested through its API, not only offline | 4.5, 9 |
| **Hardware safety protocol** (pre-flight, monitor, pinned models) | all training and serving stayed inside one small-business machine | 4.4 |
| **Independent reviews** of the submission, with the limitations written from them | the system was changed, not only the text: age question, store-question guard, privacy fix | 11.4 |
| **A study designed around a business decision**: test the idea on modelled local-context data before the costly data consolidation | ends in a staged plan and in requirements for the data engineering, not only in scores | 1.2, 11.1, 11.2 |

<!--@process-->
<!--landscape-->
![The end-to-end process of the study: data sources, data engineering, pre-processing, training data, fine-tuning, evaluation, hosting and the chat reply](../architecture/10_end_to_end_process.png){width=100%}

# 2 Background and Related Work

**Small language models and fine-tuning.** Open-weight model families such as Qwen2.5 (Qwen Team, 2024) include instruction-tuned models from 0.5 billion parameters (0.5B) under permissive licences. Low-rank adaptation (LoRA) trains small low-rank updates on frozen weights (Hu et al., 2022), and QLoRA shows that this works on 4-bit quantised weights (Dettmers et al., 2023), which is what makes fine-tuning possible on a 24 GB machine. Knowledge distillation trains a small student to imitate a larger teacher (Hinton et al., 2015); here it takes a data-level form, in which a large model writes and labels realistic parent messages offline and the small model learns from them.

**Serving small models.** Three runtimes matter for this project. MLX and mlx-lm (Apple ml-explore) run and fine-tune models on Apple silicon; llama.cpp (ggml-org) runs 4-bit GGUF files on CPU or GPU and can constrain the output to a JSON schema (Willard and Louf, 2023); and vLLM (Kwon et al., 2023) is a serving engine with an OpenAI-compatible interface that is widely used on cloud VMs. All three expose the same chat interface, so the pipeline's model client does not depend on the runtime.

**Grounding and verification.** Retrieval-augmented generation conditions a generator on retrieved passages (Lewis et al., 2020), yet models still state things the passages do not support (Ji et al., 2023). Following FActScore (Min et al., 2023), honesty is measured here by splitting each explanation into atomic claims and checking each against the evidence. Natural language inference (NLI) models offer a cheap check at request time (Laban et al., 2022); the pipeline's verifier is such a model, built on DeBERTaV3 (He et al., 2023).

**Evaluation.** NDCG rewards relevant items near the top of a list (Järvelin and Kekäläinen, 2002). Relevance is judged on a pool of every system's top results, because unjudged items distort measures (Buckley and Voorhees, 2004), and conclusions rest on paired differences, which are stable under assessor disagreement (Voorhees, 2000). LLM judges can approach human agreement on relevance (Thomas et al., 2024), with known biases (Zheng et al., 2023; Faggioli et al., 2023), so the judge used here was audited (Section 5.4).

**Position of this work.** The individual methods used here are established: LoRA-tuned small models are known to approach large models on structured extraction at far lower cost, and review-style explanations in recommender systems are known to read well while failing factual checks (Xie, McAuley and Majumder, 2022). What the literature lacks, to the founder's knowledge, is the combination studied here: preference extraction and recommendation from code-mixed Sinhala and Singlish shopping requests, for which existing resources cover language modelling and transliteration (a 2026 benchmark of language models on Unicode and romanized Sinhala, arXiv:2601.14958) but not this task; a risk-coverage view of review-grounded explanations written by small models; and an end-to-end account, with measured memory, latency and fees, of what one affordable machine can serve.

<!--@dataeng-->
<!--landscape-->
![Data engineering pipeline for the Amazon research dataset and the Lamaa World local-context dataset](../architecture/02_data_engineering_pipeline.png){width=84%}

# 3 Data and Evaluation Sets

Both datasets pass through the same engineering stages (Figure 3): ingest, clean, enrich, filter, freeze, explore and index. Every threshold lives in `configs/data.yaml`, the random seed is 42, and each dataset has one notebook for the engineering steps and one for the exploratory data analysis (EDA).

## 3.1 Amazon research dataset: source and engineering

The research dataset gives the study what the business cannot yet provide: enough products, reviews and requests for comparisons with confidence intervals.

**Source.** Amazon Reviews'23, released for research by the McAuley Lab (Hou et al., 2024). Its Toys_and_Games category holds 16.3 million reviews on about 890 thousand products. Three files are used: the official 5-core benchmark interactions (3.86 million rows in which every user and item has at least five interactions), the product metadata and the raw review text, which is streamed and never stored in full.

**Engineering steps** (`scripts/data/01-06`, shown step by step in `notebooks/01_amazon_data_engineering.ipynb`; Table 6 and Figure 4).

**Table 6.** Engineering funnel of the Amazon research dataset (`data/amazon/processed/stats.json`).

| Step | What is done | Rows after the step |
|:-----------------|:-------------------------------------------------------|:----------------------------|
| 1 Ingest | Download the 5-core file and the metadata; stream 7.3 GB of reviews and keep 5-core rows | 3,906,002 reviews |
| 2 De-duplicate | Exact 5-core pairs, one review per user and item (latest) | 3,861,886 reviews; 162,035 products |
| 3 Clean reviews | 30 to 5,000 characters, year 2015 or later | 2,829,886 reviews |
| 4 Clean products | Title and text present, main category Toys & Games, at least 10 ratings | 133,912 products |
| 5 Parse and scope | Parse age range, price, pieces and batteries from free text; keep children's products (minimum age known and at most 12 years) | 101,685 products |
| 6 Evidence depth | At least 15 qualifying reviews per product; keep the 20 most helpful | 34,621 products; 661,541 reviews |
| 7 Sample to budget | Seeded, subcategory-stratified sample to 650,000 reviews | **33,952 products; 648,752 reviews** |
| 8 Split and label | Leave-last-out split for users with three or more interactions; store-category label | 269,413 users; 74,127 in the split cohort |

Two engineering details mattered. First, the age parser: an early version read "4 - 8 years" as a minimum age of 8; unit tests exposed it, and the fix corrected the age of 3,659 products (11.5%) and grew the dataset. Second, the children's-scope rule mirrors the store's customers, and step 8 maps every product to a Lamaa World store category: 14,025 products (41%) fall in categories the store sells today, so the research data resembles the target catalogue.

<!--@funnel-->
![Engineering funnel of the Amazon research dataset: reviews and products kept at each step](../results/figures/data_funnel.png){width=100%}

## 3.2 Amazon dataset: exploratory analysis

The EDA notebook (`notebooks/02_amazon_eda.ipynb`, 15 figures) covers the funnel, product attributes, reviews, users and the store-category mapping. Figure 5 shows six of its views.

<!--@azeda-->
![Amazon research dataset: ratings, reviews per product, review length, reviews per year, interactions per user and price](../docs/data/figures/overview.png){width=92%}

Four findings shaped the system design:

- **Age excludes well but targets poorly.** Every product has a minimum age, but 39.7% state exactly three years and 50.9% have no maximum. Age is therefore a hard filter that is never relaxed, not a ranking signal.
- **A quarter of the products have no price** (26.9%). Unknown prices pass the budget filter, and their share in the top 10 is measured; prices are converted at Rs 300 per US dollar.
- **Ratings are skewed** (67.4% five-star) and evidence depth is uniform (15 to 20 reviews), so ranking uses the request and the product content, not ratings or user histories.
- **The battery field is almost always missing** (99.8%), so "no batteries" is checked against the product text.

## 3.3 Lamaa World local-context dataset: sources and engineering

The second dataset puts the same study in the store's own context: products modelled on its catalogue (118 of the 598 are the store's own), prices in rupees and its customers' languages. It is the instrument of the experimental study: a real consolidated dataset does not exist yet (Section 1.1), so a local-context dataset was modelled at low cost to find out whether building the real one is worthwhile. The dataset is modelled on the store's product catalogue and on the language of its customer conversations; the conversations themselves are not part of the dataset. It has exactly the tables and columns of the Amazon research dataset, so every script and every system runs on it unchanged (`TOYREC_DATASET=local`).

**Sources.** (a) The store's product catalogue export from its inventory system: product names, categories and prices in rupees. (b) One month of the store's WhatsApp chat exports (605 conversations and 7,193 messages), the one channel that can be exported as text today, used only to measure how customers write.

**Engineering steps** (`scripts/lamaa/01_parse_chats.py`, `scripts/local_data/build_local_dataset.py`, shown in `notebooks/03_lamaa_data_engineering.ipynb`; Table 7).

**Table 7.** Engineering steps of the Lamaa World local-context dataset.

| Step | What is done | Output |
|:------------------|:------------------------------------------------------|:----------------------------|
| 1 Parse conversations (for counts only) | Read the exports; separate staff and customer messages; drop media and advertising openers | 1,918 customer messages; 1,209 with content |
| 2 Anonymise | Replace phone numbers, dates, amounts and order details with tokens; all later steps use counts only | anonymised working files, kept outside the repository |
| 3 Language profile (the only output taken from the conversations) | Script and language shares, message length, words and word pairs used in many conversations | `data/local/style_profile.json` |
| 4 Clean the catalogue | Normalise names and prices; map store categories to the 17 subcategories of the Amazon taxonomy | 118 store products |
| 5 Enrich and extend | Model the attributes the export lacks (age range, features, description, pieces, batteries); extend the catalogue to the range of a Sri Lankan toy retailer over subcategory, age and price bands | 598 products |
| 6 Review table | Model 15 to 20 reviews per product in the customers' language mix, with the rating shares of the Amazon dataset | 10,410 reviews |
| 7 Validate and freeze | Schema identical to the Amazon tables; checks on nulls, duplicates, ranges and language shares; statistics file | `data/local/processed/` |

The language profile is the key output of steps 1 to 3: 87% of customer messages are typed in Latin letters (Singlish or English), 7% in Sinhala script and 3% mix the two; the median message has three words. This is very different from the long English requests of the Amazon setting, and it is why RQ6 exists.

## 3.4 Local-context dataset: exploratory analysis

The EDA notebook (`notebooks/04_lamaa_eda.ipynb`) mirrors the Amazon one. The catalogue covers 17 subcategories, led by tricycles, scooters and ride-ons (61 products), preschool toys (50) and baby and toddler toys (48). Prices range from Rs 30 to Rs 119,000 with a median of Rs 3,875; every product has a price and an age range, and 492 of the 598 are in stock. The modelled reviews are short (median 98 characters) and use the customers' language mix: 54% Singlish, 35% English, 7% Sinhala script and 3% mixed (Figure 6).

<!--@localeda-->
```{=typst}
#figure(
  grid(columns: (1fr), gutter: 10pt,
    image("docs/data/figures/local/local_language_mix.png", width: 78%),
    image("docs/data/figures/local/local_vs_amazon.png", width: 92%)),
  caption: [Lamaa World local-context dataset: language of the reviews, overall and by subcategory (top), and comparison with the Amazon research dataset on ratings, reviews per product, minimum age and price band (bottom)]
)
```

Compared with the Amazon dataset, the local one is smaller, complete in price and age, and multilingual. The first two properties make filtering easier; the third is the real test for a pipeline whose reader, embedding model and verifier were all built for English.

## 3.5 Training data for the request reader

The reader is trained on pairs of a request and a filled preference form (`data/training/`). Template requests composed from catalogue products did not transfer to real phrasing, so a large model (Claude Sonnet 5.5) was used offline as a teacher: it wrote 1,997 realistic parent messages, each seeded by a random catalogue product, and labelled them. The final set has 4,485 training rows and 498 validation rows; for the Sri Lankan context a further 810 rows rewritten in Sinhala script and Singlish (and 88 validation rows) were added. Every training-data script drops rows that share wording with an evaluation request, so the evaluation stays clean. Building the training data cost $9.03 in API fees, a one-off cost.

## 3.6 Evaluation sets

One rule governs the splits: nothing used to choose a model or a rule is used to report its final quality (Table 8).

**Table 8.** Data splits and their roles.

| Split | Size | Role |
|:--------------------------|:----------------------------------|:----------------------------------------|
| Reader training | 4,485 request-form pairs | fits the small reader (LoRA) |
| Reader validation | 498 pairs | screening of candidate models (the "development rows" of Section 8.2) |
| Writer training | 3,283 answers written from pipeline evidence; 365 for validation | fits the small writer (LoRA, Section 8.6) |
| Development requests | 90 | every development round |
| Held-out test requests | 120 | final comparison; each system run once |
| Local-context requests | 90 (40 Singlish, 30 Sinhala script, 20 English) | reading and ranking in the customers' languages |
| Reader training, local languages | 4,485 + 810 rows | retrains the reader for Sinhala and Singlish |

Each request has a gold preference form. The held-out and local-context sets were written from seeded scenario grids, written by a large model (Claude Opus 5.5), annotated twice by two model annotators working independently on different models (Claude agents) with a third, blinded model adjudicator for disagreements, and frozen by checksum before any system was run on them. On the held-out set the two annotators agreed on age and budget for 99.2% of requests and on product type for 85.8% (Cohen's kappa 0.78). The founder then checked a stratified sample of 100 forms by hand and judged 98 fully correct. The held-out set is harder by design: its requests are longer (median 36 words against 11) and 53 of the 120 state something to avoid.

> **For the decision.** Two datasets in one schema mean that everything built in this study runs unchanged on consolidated real data. The exploratory analysis also shows which catalogue fields the real data must have: a verified age range and a price for every product.

# 4 System Design and Architecture

## 4.1 Design principles

Three principles guide the design. **Language models do the language work only**: one reads the request and one phrases the explanation, while conventional code applies the constraints, ranks the toys and chooses the evidence. **Every answer must be traceable to evidence**: an explanation may use only product facts and review sentences that the system selected. **Every component can fail safely**: if a model output is invalid or fails a check, the system falls back to a simpler answer instead of stopping. All variants are named systems on one code path (`src/toyrec/systems.py`), with tunable values in `configs/*.yaml`.

## 4.2 Inference pipeline: from a message to a reply

One message passes through four steps; Figure 8 in Section 4.5 shows them inside the working chat.

**Reading the request.** The reader turns the message into a preference form with five fields: the child's age, the maximum budget in rupees, interests, product type and things to avoid. The selected reader is Qwen3.5-4B (4-bit) with a rank-16 LoRA adapter; the first reader, Qwen2.5-0.5B with the same kind of adapter, remains the option for smaller hardware. Either receives a one-line instruction and the request: 38 to 82 input tokens, depending on the reader and the length of the request. Output that fails the form's schema goes to a rule-based reader, and range guards catch implausible ages or budgets.

**Finding toys.** BM25 and a dense index (bge-small-en-v1.5) each propose up to 200 candidates, fused with RRF (k = 60); the form's interests and product type extend the query. Hard filters then remove candidates that break the form: the child's age must lie in the product's range, the price must not exceed the budget, and avoid terms are matched in the product text with negation handling ("no small parts" is not a hit). If fewer than ten candidates survive, avoid and then budget are relaxed, never age.

**Selecting evidence.** For each of the top three toys the system collects the facts (title, category, age range, price, rating) and up to three review sentences, labelled [R1] to [R3], ranked by their overlap with the request.

**Writing and checking.** The writer (Qwen2.5-1.5B-Instruct, 4-bit) receives the request and the evidence and writes two or three sentences that cite the reviews. In rounds 5 to 7 its text was shown only if it passed three checks; the configuration adopted in round 9 uses the fine-tuned writer, keeps G0 and G1 and replaces G2 by quote repair, a guard at sentence level (Section 8.7):

- **G0 rule check:** every number appears in the evidence; a money amount is the listed price; an age stated for the product lies in its range; at least one valid review citation.
- **G1 constraint-claim rule:** a claim such as "no small parts", "needs no batteries", "quiet" or "safe" must itself appear in the evidence.
- **G2 NLI verifier:** a local entailment model (nli-deberta-v3-small) must find every sentence supported by the evidence.

If any check fails, the parent sees a template built from the same facts and the first review quote, which is grounded by construction (the judge still marked 2 of 1,549 template claims on the held-out set as unsupported, which gives the scale of judging noise).

## 4.3 Model training and fine-tuning pipeline

Figure 7 shows how the reader is produced. The pipeline has four stages, all implemented and run in this project.

1. **Training data** (`scripts/training_data/`): templates, paraphrases, teacher-written and teacher-labelled requests, relabelling with the final label guide, Sinhala and Singlish rewrites, and a leakage check against every evaluation request.
2. **Fine-tuning** (`scripts/training/train_extractor.py`): LoRA with rank 16, alpha 32, learning rate 2e-4 and 1,000 optimiser steps on the 4-bit base model with MLX. The 0.5B reader trains in about five minutes; the 4B reader needs micro-batches of one with eight accumulation steps and gradient checkpointing to stay inside 24 GB. Its run was interrupted by power losses and resumed once; the adapter used is the checkpoint at 800 of the 1,000 planned steps, where the validation loss had been flat at 0.069 for three evaluations.
3. **Selection** (`scripts/evaluation/local_screen.py`, `round6_decide.py`): candidates are screened on development rows; eligibility (valid JSON, latency, memory) and adoption rules were fixed in `configs/local_models.yaml` before any candidate was run; a quantisation check compares 4-bit with 8-bit weights.
4. **Validation** (`scripts/evaluation/run_eval.py`): the selected models are run once on the held-out and local-context requests.

## 4.4 Running models safely on small hardware

Running several models on one 24 GB machine needs discipline, and the project encodes it in code (`scripts/local/preflight.py`, `src/toyrec/local_monitor.py`). A pre-flight check runs before every model start (power, temperature, free memory for the model's estimated footprint), and a monitor samples memory, swap, power and temperature every second and stops a run that leaves its budget. Model servers listen only on the machine's own address, one request at a time. Every model file is pinned to a repository revision and verified by checksum. This is the operating practice a small business would need on its own machine, and it kept the benchmark machine stable through every run.

## 4.5 The working system: a natural chat on locally hosted models

The selected pipeline runs as a working chat assistant on the benchmark machine (source in `final2/chat-system/`). A parent opens the Lamaa World chat page, writes in English, Singlish or Sinhala as in any messenger, and receives three toys with price, age range, rating, a reason in the assistant's own words and the evidence behind it, with no cloud call. Figure 8 follows one message through its parts.

- **Dialogue manager** (`src/toyrec/chat.py`, rule-based, 54 unit tests). Before any model is called, rules decide the route. Greetings, thanks, "start over" and short store questions (delivery, orders, payment) are answered directly. Follow-up questions about a toy already shown ("how much is number 2?", "is the first one in stock?", "which is the cheapest?", "compare 1 and 3", "why this one?", "more options") are answered from the catalogue row and the stored evidence only, so they cannot be wrong about a price or an age. Everything else is a request and goes to the reader.
- **Conversation memory.** A follow-up such as "under 2000" keeps the child's age and the topic from the earlier message, a new topic replaces the old one, and things to avoid accumulate. A conversation is remembered as its last form and the ids of the toys shown; no message text is stored, logged or cached.
- **Safety questions.** If no age was read, the assistant asks for it before recommending, because the age filter only protects when an age is known; what the parent already said is kept and completed by the next message.
- **Natural replies.** The lead-in is built from the form ("For a 5-year-old who loves cars, here are three picks under Rs 5,000"), with fixed phrases in English, Singlish and Sinhala chosen by the language of the message. The reason for each toy is written by the fine-tuned writer and repaired sentence by sentence (Sections 8.6 and 8.7); quick-reply chips offer the likely next questions.
- **Chat page and service** (`static/index.html`, `server.py`). A messenger-style page with a typing indicator, replies that appear progressively (server-sent events), product cards with a "why this?" view of the evidence, and a drawer that shows how the answer was made: the form, the time per stage, the tokens and the models. The service listens on the machine's own address only, answers one request at a time, and turns any model failure into a polite message.
- **Model hosting** (`run_chat.sh`). The fine-tuned Qwen3.5-4B reader is served by an MLX model server; the fine-tuned 1.5B writer and the retrieval indexes run inside the service. The launch script runs the pre-flight check, starts the monitored model server and stops it when the service exits. Lighter configurations (0.5B readers, the rule system) start with the same script.

For a one-message conversation the reader, retrieval, filters and evidence selection are the evaluated pipeline, unchanged, so the ranking is the one the offline evaluation scored (verified in Section 9).

## 4.6 From the study to the larger goal: online channels and showrooms

The working chat is built so that the larger goal can reuse its core (Figure 9), with the additions named below. Every channel reaches the assistant through the same `POST /api/chat` endpoint: a gateway (for example a workflow tool such as n8n behind each platform's business interface) receives a message, calls the endpoint and sends the reply, with hand-off to staff for orders, delivery questions and complaints. Calls and voice messages add a speech-recognition step in front of the same endpoint. The showroom assistant is the same chat page on a large display, with one addition: a live stock table per showroom and a filter on it, so that it recommends only what is on the shelf there (the study's pipeline shows stock but does not filter on it, so this feature is untested). Serving more than one customer at a time also needs more than the single request slot used here. For a hosted service the model client already speaks the OpenAI-style interface that vLLM and llama.cpp servers expose, so the runtime is a configuration choice.

These integrations need business accounts, public endpoints, speech recognition and the consolidated data, and they are outside the scope of this study; the web chat exercises the same API end to end. Section 11.1 sets out the order in which they would be added.

<!--@train-->
<!--landscape-->
![Model training and fine-tuning pipeline: training data, LoRA fine-tuning, model selection and validation](../architecture/03_model_training_and_finetuning_pipeline.png){width=84%}

<!--@workflow-->
<!--landscape-->
![How one message becomes a reply: rules decide the route, small models read and write, checks repair](../architecture/08_message_workflow.png){width=100%}

<!--@target-->
<!--landscape-->
![The larger goal: one assistant for online and showroom customers. Teal parts were built and evaluated in this study; amber parts are what a deployment would add](../architecture/11_target_assistant_online_and_showroom.png){width=100%}

# 5 Evaluation Methodology

The evaluation uses three request sets, four core systems with two further reader variants (six approaches in all), four groups of measures and paired statistics (Figure 10).

## 5.1 Systems compared

The four core systems share the catalogue, the indexes, the evidence selection and the template; they differ in reader, retrieval set-up and writer (Table 9). The SLM pipeline exists with two fine-tuned readers (0.5B and 4B), and a prompted 4B reader was run for retrieval only; with these the comparison of Section 10 has six approaches. The rule-based system shows what the pipeline achieves with no language model at all, and the large-model version is the reference a business would otherwise pay for.

**Table 9.** The systems compared.

| System | Reader | Retrieval and filters | Explanations |
|:--------------------|:------------------------|:------------------------------|:--------------------------|
| Keyword baseline | rule reader for the age and budget filters | BM25 on the raw request; age and budget filters | template |
| Rules + template | rule reader | hybrid retrieval with the query from the form; age, budget and avoid filters | template |
| **SLM pipeline** | Qwen2.5-0.5B with LoRA; from round 6 Qwen3.5-4B with LoRA (selected) | as above | rounds 5 to 7: Qwen2.5-1.5B writer, checks G0 to G2; from round 9: fine-tuned writer, quote repair, checks G0 and G1 (adopted); template fallback |
| Large-model reference | Claude Sonnet 5.5 | as above | Claude Sonnet 5.5 writer; checks G0 and G1; template fallback |

## 5.2 Measures

- **Reading (RQ1):** accuracy of age, budget, product type and avoid; a soft F1 for interests; and the reading score `form_score5`, the mean of the five.
- **Ranking (RQ2):** NDCG@10, Recall@10, and violations@10, the share of top-10 products that break the gold age, budget or avoid constraint.
- **Trust (RQ3):** the share of unsupported claims in the writer's raw text and in what the parent is shown, and the share of explanations shown in the model's own words (coverage).
- **Cost (RQ4):** tokens, median (p50) and 95th-percentile (p95) latency per request, and cloud fee per 1,000 requests at list prices.

## 5.3 Judging relevance and claims

A large model (Claude Opus 5.5) grades relevance. The top 10 products of every system for every request form one pool, and each pooled pair is graded once: 2 for a good fit, 1 for a partial fit, 0 otherwise. Grades are cached, and earlier systems are re-scored whenever the pool grows. For trust, the judge receives each explanation with exactly the evidence its writer saw, splits it into atomic claims and labels each supported or unsupported.

## 5.4 Statistics and quality checks

The request is the unit of analysis. Confidence intervals (CIs) are 95% percentile bootstrap intervals from 10,000 resamples (Efron and Tibshirani, 1993). Paired comparisons report the mean difference with a paired bootstrap CI and a Wilcoxon signed-rank test (Wilcoxon, 1945); per-field reading is compared with an exact McNemar test (McNemar, 1947); the two confirmatory tests of the model-selection study are Holm-corrected (Holm, 1979). The bootstrap interval of the mean difference is the primary result; the signed-rank test looks at ranks, not means, so with many tied and skewed per-request differences the two can disagree, and both are reported.

Four checks support the numbers. A blind audit of 120 judged pairs by two model annotators (Claude agents, working independently of the judge) found a weighted kappa of 0.862 between the judge and their consensus. A test-retest of 487 claim judgments gave the same verdict in 93.4% of cases. The test sets were double-annotated, frozen by checksum and spot-checked by the founder (98 of 100 forms correct). And each run records its commit, models and prompt versions (`run_meta.json`), with 691 unit tests on the pipeline and chat code.

## 5.5 System test of the working assistant

The working system is tested through its HTTP API with `scripts/evaluation/system_eval.py`, which calls no cloud model. It has four parts: (1) every request of an evaluation set is sent as a one-message conversation, and the reply is scored on the cached judgments and compared with the offline evaluation run of the same system (same form, same top 10); (2) 26 scripted multi-turn conversations in English, Singlish and Sinhala, written for this test, check that the form is right after every turn, that the toys returned lie within the expected age range and budget, that a store question in mid-conversation does not trigger a recommendation, and that a request without an age is answered with a question; (3) the 13 stress cases of the pipeline's stress test, three malformed HTTP bodies and one over-long message check that the service answers and stays healthy; (4) a burst of simultaneous requests and five minutes of continuous requests check that all are answered, in turn and without slowing down. Latency is measured per stage and end to end.

<!--@evalm-->
<!--landscape-->
![Evaluation methodology: request sets, systems compared, measures, judging and statistics, and decision rules fixed before the final runs](../architecture/06_evaluation_methodology.png){width=100%}

# 6 Iterative Development

The system was developed in evaluate-analyse-improve rounds, each with a hypothesis, one main change, results with CIs and a decision (`docs/iterations/round_1.md` to `round_9.md`). Table 10 summarises the path from the baseline to the selected pipeline.

**Table 10.** Development rounds: from the keyword baseline to the selected SLM pipeline.

| Round | Change | Key result | Decision |
|:-------|:---------------------------------|:----------------------------------------|:--------------------|
| 1 | Keyword baseline (BM25 + filters); evaluation harness | First end-to-end numbers; showed that all systems must share one judged pool | Add meaning-based retrieval |
| 2 | Dense and hybrid retrieval | Hybrid minus keyword: NDCG@10 +0.103 [+0.067, +0.139] | Keep hybrid; read the request into a form |
| 3a-3d | Fine-tuned 0.5B reader on template data; phrasing, label fixes, a 1.5B model | Reader stayed at or below the rule reader; a larger model brought no gain | Fix the data, not the size |
| 3e | Training data distilled from a large model (1,997 realistic requests) | Reader's field accuracy within 0.006 of the large model; NDCG@10 +0.051 | Adopt the distilled reader |
| 4 | Reviewed request set; transparent scorer; label guide v3 | Scorer effect below 0.01; training labels aligned | Drop the scorer; retrain |
| 5 | Evidence-grounded writers; checks G0 to G2 | Unsupported claims shown: 1.1% for the small writer | Trust-first configuration |
| 6 | Newer open-weight models as reader and writer (Section 8) | Fine-tuned Qwen3.5-4B reader adopted | New reader selected |
| 7 | Held-out test set; local-context dataset (Sections 7.6, 8.5) | SLM pipeline clearly ahead of rules on unseen requests | Final comparison |
| 8 | Writer fine-tuned on 3,283 checked teacher answers (Section 8.6) | Unsupported claims 36.0% to 2.0% on held-out requests; one limit missed narrowly | Improved, not adopted |
| 9 | Quote repair, a sentence-level guard (Section 8.7) | 0.8% of claims shown unsupported; both limits met on both test sets | Adopted; chat default |
| 10 (follow-up) | Reader retrained with requests modelled for the local context, and follow-up fragments (Section 8.8) | Fresh local set: NDCG@10 0.730 against 0.611 for the 4B reader | Adopted for the local chat |
| 11 (follow-up) | Reasons in the customer's language from listed facts and the original quote (Section 8.8) | No model call for Singlish and Sinhala customers; grounded by construction | Chat default for local languages |

Three lessons stand out (Figure 11 shows the first).

<!--@iters-->
![Round 3 (run on the 80 draft requests of that time): realistic (distilled) training data, not model size, fixed the small reader](../results/figures/slm_iterations.png){width=92%}

- **Data, not size.** A 0.5B reader trained on template data scored below hand-written rules, and a model three times larger on the same data gained nothing. Realistic messages written and labelled by a large model closed most of the gap at a one-off cost of a few dollars.
- **Simple ranking is enough.** A hand-tuned visible score changed NDCG@10 by less than 0.01 and amplified reading errors, so the final systems rank by fused retrieval rank after the hard filters.
- **Evidence alone does not make a small writer honest.** Evidence cut the large model's unsupported claims from 38.5% to 0.7%, but the 1.5B writer's only from 35.8% to 24.7% (round 5; later rounds re-generated and re-judged the texts and give 23.4% to 24.1%). The constraint-claim rule and the NLI verifier brought what parents see to about 1%.

> **For the decision.** The most valuable input was realistic data, bought for a few dollars, not a bigger model. For the business this is the argument for consolidating its own requests: they are the kind of data that moved the results.

# 7 Results on Amazon Data (RQ1–RQ4)

Sections 7.1 to 7.5 report the four core systems on the 90 development requests, where the system was developed; Section 7.6 reports the held-out test set, which carries the conclusions. The explanations of Sections 7.3 and 7.4 come from the base writer; the writer adopted in the end is evaluated in Sections 8.6 and 8.7, and Table 14 lists the trust numbers of every stage in one place. Square brackets give 95% CIs. Figure 12 gives the headline comparison on all three request sets.

<!--@threesets-->
![NDCG@10 with 95% confidence intervals for the baseline, the improved systems and the large-model reference on the three request sets](../results/figures/three_sets_ndcg.png){width=100%}

## 7.1 RQ1: Reading the request

**Table 11.** Reading accuracy on the 90 development requests. Field accuracy is the mean of age, budget, type and avoid; the reading score used from Section 7.6 on (`form_score5`) also includes the interests F1 and is 0.797, 0.840 and 0.958 for the three readers.

| Reader | Field accuracy | Age | Budget | Type | Avoid | Interests F1 |
|:----------------------------------|--------------:|--------:|---------:|--------:|--------:|-------------:|
| Rule reader | 0.900 | 0.933 | 1.000 | 0.722 | 0.944 | 0.386 |
| Small model (0.5B, fine-tuned) | 0.903 | 0.956 | 1.000 | 0.678 | 0.978 | 0.589 |
| Large model | 0.969 | 1.000 | 1.000 | 0.878 | 1.000 | 0.911 |

The small reader reads age, budget and avoid constraints almost as well as the large model (Table 11). Its gaps are product type (0.678 against 0.878) and interests (F1 0.589 against 0.911), the two fields that need the most world knowledge. On these development requests it is level with the rule reader; Section 7.6 shows that this understates it (Figure 13 gives the per-field picture on the held-out requests).

<!--@fields-->
![Reading accuracy by form field on the held-out requests: rule reader, the two fine-tuned readers and the large model](../results/figures/reading_fields_heldout.png){width=82%}

## 7.2 RQ2: Finding the right toys

**Table 12.** Recommendation quality on the 90 development requests.

| System | NDCG@10 | Recall@10 | P@10 | Violations@10 |
|:--------------------------|:------------------------|-------------:|----------:|:------------------------|
| Keyword baseline | 0.619 [0.562, 0.676] | 0.334 | 0.766 | 0.070 [0.036, 0.110] |
| Rules + template | 0.735 [0.688, 0.780] | 0.396 | 0.898 | 0.036 [0.009, 0.069] |
| SLM pipeline | 0.745 [0.702, 0.786] | 0.394 | 0.896 | 0.021 [0.003, 0.050] |
| Large-model reference | 0.805 [0.769, 0.839] | 0.418 | 0.944 | 0.010 [0.000, 0.030] |

The SLM pipeline ranks far better than the keyword baseline: NDCG@10 0.745 against 0.619, a paired gain of +0.126 [+0.082, +0.169] (p < 0.0001), and its top 10 breaks fewer stated constraints (2.1% against 7.0%). The large-model reference is ahead by +0.060 [+0.038, +0.084]. An error analysis locates that gap in reading, not retrieval: with the gold form the same retrieval reaches 0.792, with no significant difference from the large model, and swapping only the interests between the two readers moves NDCG@10 by about 0.035, so interests explain a little over half of the gap.

## 7.3 RQ3: Trustworthy explanations

**Table 13.** Unsupported claims in the explanations (270 per system). "Raw" is the writer's text before the checks; "shown" is what the parent sees.

| System | Variant | Claims unsupported | Explanations with any unsupported claim | Template shown |
|:--------------------------|:----------|------------------:|----------------------------:|--------------:|
| SLM pipeline | raw | 24.1% | 73.7% | - |
| SLM pipeline | **shown** | **1.0%** | 3.7% | 93.0% |
| Large-model reference | raw | 1.0% | 5.6% | - |
| Large-model reference | shown | 1.0% | 5.2% | 14.1% |

What parents see is equally well supported in both systems, although the two run behind different checks (the reference without the NLI verifier, Table 9): 1.0% of shown claims are unsupported (13 of 1,243 for the SLM pipeline, 14 of 1,466 for the reference; Table 13). The two systems get there differently. The large writer is accurate on its own. The small writer is not (24.1% of its raw claims are unsupported), so the checks replace most of its text with the evidence template: its own words are shown in 7.0% of explanations, against 85.9% for the large model.

**Table 14.** Trust numbers at each stage of the project: what the customer is shown. Rates differ slightly between rounds for the same writer because each round's texts were generated and judged separately.

| Stage | Request set | Writer and safeguards | Own words shown | Claims shown unsupported |
|:----------------------|:--------------|:----------------------------------------|------------:|--------------:|
| Rounds 5 to 7 | development | base writer (0.5B-reader pipeline); rule checks and NLI verifier | 7.0% | 1.0% |
| Round 7 | held-out | base writer; rule checks and NLI verifier | 1.7% | 0.4% |
| Round 7 | local-context | base writer; rule checks and NLI verifier | 14.8% | 3.6% |
| Round 8 | held-out | fine-tuned writer; rule checks | 98.6% | 1.9% |
| **Round 9, adopted** | held-out | fine-tuned writer; quote repair and rule checks | **98.9%** | **0.8%** |
| **Round 9, adopted** | local-context | fine-tuned writer; quote repair and rule checks | 100% | 0.2% |

Until round 7 the low rates were bought with the template: almost no answer was in the model's own words. Rounds 8 and 9 kept the rate low while the model wrote nearly every answer.

## 7.4 What the checks buy: risk and coverage

A sweep of the verifier's threshold gives, for three writers, the share of unsupported claims in the model's own text against the share of explanations shown as model text (`results/analysis/`). For the 1.5B writer, the rule checks alone give 55.2% coverage with 16.3% risk; adding the verifier gives 7.0% coverage with 11.5% risk (mean per explanation; 12.4% of claims), and a pooled rate of 1.0% only because the template replaces the rest. Counted by text, the picture is plainer: of the 19 small-model texts that passed all three checks on the development requests, 10 contain an unsupported claim; on the held-out requests 4 of 6 do, and on the local-context requests 29 of 40, against 34 of 242 for the large model. The verifier's confidence is almost unrelated to whether a text is supported (rank correlation -0.08), so it protects by abstention only. The practical reading is that this verifier is the wrong tool: a base small writer cannot be made trustworthy by filtering whole answers. Sections 8.6 and 8.7 take the other route, a better writer and a check at sentence level. A pooled unsupported-claim rate should always be reported together with its coverage (Figure 14).

<!--@risk-->
![Risk against coverage for three writers as the verifier's threshold is varied](../results/figures/risk_coverage.png){width=80%}

## 7.5 RQ4: Tokens, latency and cost

To read a development request the 0.5B reader uses 37 input tokens against 1,412 for the large model, 38 times fewer (on the longer held-out requests: 78 for the 0.5B reader and 82 for the 4B reader against 1,469, about 18 times fewer), because the fine-tuned model has learned the labelling instructions that the large model must be sent with every request. Over the whole request the SLM pipeline uses 1,539 local tokens and no cloud tokens; the reference uses 3,612 paid tokens. The SLM pipeline answers in 1.46 s at the median and 1.68 s at p95, against 4.17 s and 10.27 s.

## 7.6 Held-out test set

Every system was run once on the 120 held-out requests and scored on one judged pool (Table 15); the large-model reference cost $12.32 per 1,000 requests here.

**Table 15.** Held-out test set (120 requests). "Violations" is violations@10; "reading" is `form_score5`; "own text" is the share of explanations shown in the model's own words.

| System | NDCG@10 [95% CI] | Violations | Reading | Interests | Own text | Median s |
|:------------------------------|:----------------------|------------:|---------:|----------:|---------:|---------:|
| Keyword baseline | 0.354 [0.302, 0.407] | 21.8% | 0.628 | 0.281 | - | 0.01 |
| Rules + template | 0.536 [0.485, 0.588] | 20.3% | 0.628 | 0.281 | - | 0.02 |
| SLM pipeline (0.5B reader) | 0.656 [0.607, 0.704] | 8.7% | 0.795 | 0.631 | 1.9% | 1.56 |
| SLM pipeline (4B reader) | 0.689 [0.643, 0.734] | 4.6% | 0.862 | 0.744 | 1.7% | 2.08 |
| Large-model reference | 0.719 [0.678, 0.760] | 1.5% | 0.936 | 0.887 | 67.2% | 4.46 |

Three results stand out.

- **The fine-tuned reader generalises; the rules do not.** On unseen requests the SLM pipeline is clearly better than rules + template: NDCG@10 0.656 against 0.536, a paired difference of +0.120 [+0.079, +0.160] (p < 0.0001). The rule reader's field accuracy falls from 0.900 on the development requests to 0.715 here, because its patterns had been written against the development phrasing.
- **The gap to the large model is stable and modest.** The reference stays ahead of the 0.5B pipeline by +0.063 [+0.024, +0.103], the same margin as on the development requests.
- **The 4B reader narrows the gap, within the noise of 120 requests.** With the fine-tuned Qwen3.5-4B reader the pipeline reaches 0.689. Its gain over the 0.5B pipeline (+0.033 [-0.003, +0.070], p = 0.34) is not significant. Its difference from the large-model reference is -0.030, with a bootstrap interval of [-0.062, +0.000] that only just includes zero, and the reference reads requests significantly better (0.936 against 0.862) and breaks fewer constraints (1.5% against 4.6%), so a small real gap is likely. What is established is that the 4B reader reads better than the 0.5B reader (Section 8.4) and that its top 10 breaks fewer constraints (4.6% against 8.7%).

The trust profile repeats and sharpens: 0.3% (0.5B reader) and 0.4% (4B reader) of the claims shown by the SLM pipeline are unsupported, with the template carrying 98% of the explanations, against 1.9% for the large-model reference, which shows its own text in 67% of explanations.

> **For the decision.** On unseen English requests the fine-tuned small models are clearly better than search and rules and close to a paid cloud model. Understanding requests is therefore not the obstacle in English; the next sections test newer models, the customers' own languages and trust.

# 8 Newer Models, the Sri Lankan Context and the Writer Rounds (RQ3, RQ5, RQ6)

## 8.1 Candidate models and feasibility on the benchmark hardware

RQ5 asks whether newer open-weight models of at most 4B parameters can improve the pipeline on the same hardware. The candidates were Qwen3.5 at 0.8B, 2B and 4B, Granite 4.2 3B, LFM3 1.7B and NuExtract 2.0 2B (a model trained for structured extraction), served with llama.cpp (4-bit GGUF, optional JSON grammar) and MLX (4-bit, LoRA training). The decision rules were committed before any candidate was run.

All six candidates loaded and answered on the benchmark machine. Peak GPU memory stayed at or below 5.85 GB and the GPU below 54 °C in the size-ladder runs (up to 85 °C in a longer determinism run, and 84 °C with the reader and the writer serving in the system test, Section 9); generation speed ranged from 236 tokens per second (0.8B) to 72 (4B), and a reading request took 0.24 to 0.69 s on average. A 9B model did not pass the memory pre-flight check, which sets the practical ceiling for this class of machine: a 4B model beside a 1.5B one.

## 8.2 Reader selection and fine-tuning

Each candidate read the 498 validation rows (Table 16).

**Table 16.** Readers on the 498 development rows: each model's best eligible run.

<!-- R6:reader_m2 -->
| Reader | Condition (best eligible) | JSON valid | Reading score [95% CI] | p95 s | Decision |
|:--------------------------------|:--------------------------|----------:|----------------------:|-------:|:----------------|
| Qwen3.5-4B | LoRA (MLX) | 99.6% | 0.966 [0.959, 0.973] | 0.91 | chosen |
| Qwen2.5-0.5B + LoRA (first reader) | in-process | 98.0% | 0.953 [0.943, 0.962] | 0.25 | earlier baseline |
| Granite-4.2-3B | few-shot + JSON grammar | 99.8% | 0.867 [0.855, 0.879] | 0.64 | eligible |
| Qwen3.5-2B | few-shot + JSON grammar | 100.0% | 0.841 [0.829, 0.853] | 0.33 | eligible |
| NuExtract-2.0-2B | own template + grammar | 100.0% | 0.826 [0.812, 0.840] | 0.28 | eligible |
| LFM3-1.7B | few-shot + JSON grammar | 100.0% | 0.819 [0.805, 0.832] | 0.32 | eligible |
| Qwen3.5-0.8B | few-shot + JSON grammar | 100.0% | 0.734 [0.719, 0.748] | 0.21 | eligible |
<!-- /R6:reader_m2 -->

Two findings guide model choice for a small business. **Fine-tuning beats prompting on the task's own data**: no prompted model reached the fine-tuned 0.5B reader (the best prompted run, Qwen3.5-4B with the JSON grammar, scored 0.904 against 0.953; Table 16 lists each model's best eligible run), and the fine-tuned Qwen3.5-4B was best of all at 0.966 [0.959, 0.973], with valid JSON on 99.6% of rows and a p95 latency of 0.91 s. **Constrained decoding buys validity, not accuracy**: with the JSON grammar 99.8 to 100% of outputs were valid forms, against 59 to 99% without it.

**Quantisation check.** For Qwen3.5-2B the 4-bit file scored 0.841 against 0.837 for the 8-bit file (difference +0.004 [-0.006, +0.014]) and was faster (p95 0.33 s against 0.44 s). Four-bit weights are therefore the right choice on this hardware: half the memory at no measurable loss.

## 8.3 Writer selection

Four writers were screened on 60 development requests through all three checks. Qwen3.5-2B showed its own text in 3.9% of explanations, the current 1.5B writer in 3.3%, LFM3-1.7B and Qwen3.5-0.8B in 1.7% each. Newer small writers did not pass the checks more often, so the writer was not replaced.

## 8.4 Decision and confirmation

The adoption checks were fixed in advance and evaluated on the 90 development requests (`results/round_6/stage_c/adoption.csv`). The reader passed all four of its checks: a reading gain whose Holm-corrected interval excludes zero, NDCG@10 not lower by more than 0.01, 11 of 13 stress expectations and a reading latency under 2 s. The writer passed the limit on unsupported claims shown (0.8% against 2%) but failed both coverage checks (5.9% against the required gain over 7.0%). The pipeline checks (a component adopted, end-to-end p95 2.21 s against 8 s, 5.99 GB of models against 10 GB, no stress regression) all passed.

**Reader: adopted.** The fine-tuned Qwen3.5-4B reader raised the reading score from 0.840 to 0.864 (Holm-adjusted p = 0.013), product type from 0.678 to 0.800 and NDCG@10 from 0.745 to 0.764, at a p95 reading latency of 0.85 s. **Writer: not adopted** (own text shown in 5.9% against 7.0%). The selected pipeline is therefore the fine-tuned 4B reader with the 1.5B writer: p95 latency 2.21 s end to end and 5.99 GB of models.

**Confirmation on held-out data.** The adopted reader keeps its advantage on the 120 held-out requests: reading score 0.862 against 0.795 (+0.067 [+0.040, +0.097], p < 0.0001), and the pipeline's NDCG@10 rises from 0.656 to 0.689 (Table 15; +0.033 [-0.003, +0.070], p = 0.34, not significant). A prompted Qwen3.5-4B with the JSON grammar is a useful alternative that needs no training data: it reads equally well on the held-out requests (0.856) but uses 984 input tokens per request instead of 82 (943 against 41 on the development requests).

A local 4B model was also tried as a replacement for the paid judge. Its agreement with the audit consensus (weighted kappa 0.62) stayed below the threshold of 0.70 set in advance, so the large-model judge was kept for all reported numbers.

## 8.5 The Sri Lankan context (RQ6)

The systems were run unchanged on the Lamaa World local-context dataset with the 90 local-context requests, then with adapted readers (Table 17, Figure 15).

**Table 17.** Local-context dataset (90 requests in Sinhala script, Singlish and Sri Lankan English; 598 products).

| System | NDCG@10 [95% CI] | Violations | Reading | English / Singlish / Sinhala | Median s |
|:---------------------------------|:---------------------|-----------:|---------:|:-------------------|--------:|
| Keyword baseline | 0.282 [0.217, 0.351] | 33.7% | 0.539 | 0.768 / 0.529 / 0.400 | 0.00 |
| Rules + template | 0.336 [0.272, 0.402] | 54.6% | 0.539 | 0.768 / 0.529 / 0.400 | 0.01 |
| SLM pipeline, English-trained reader | 0.447 [0.372, 0.522] | 36.8% | 0.574 | 0.805 / 0.530 / 0.480 | 1.37 |
| SLM pipeline, reader retrained with Sinhala and Singlish rows | 0.491 [0.417, 0.568] | 17.0% | 0.691 | 0.757 / 0.682 / 0.660 | 1.42 |
| SLM pipeline, fine-tuned 4B reader | 0.556 [0.480, 0.628] | 13.8% | 0.665 | 0.819 / 0.607 / 0.640 | 1.89 |
| Prompted 4B reader (retrieval only) | 0.586 [0.515, 0.654] | 24.0% | 0.771 | 0.869 / 0.684 / 0.822 | 0.55 |
| Large-model reference | 0.805 [0.761, 0.846] | 1.1% | 0.935 | 0.924 / 0.920 / 0.963 | 5.79 |

<!--@locallang-->
![Reading score by request language on the local-context requests](../results/figures/local_reading_by_language.png){width=100%}

- **Hand-written rules do not carry over.** The rule reader reads the child's age correctly in 19 of 20 English requests but in 7 of 40 Singlish and 2 of 30 Sinhala-script requests, and keyword search returns nothing for 26 of the 90 requests.
- **The SLM pipeline degrades more gracefully.** Even with its English-trained reader it ranks above the rules (0.447 against 0.336), because dense retrieval partly bridges the languages.
- **A small amount of local-language training data clearly helps reading.** Retraining the reader with 810 Sinhala and Singlish rows raises the reading score from 0.574 to 0.691 (+0.117 [+0.073, +0.160], p < 0.0001), the share of requests with the age read correctly from 51% to 81%, and halves constraint violations (36.8% to 17.0%), with no loss on the English development and held-out requests (reading score 0.838 against 0.840, and 0.796 against 0.795). The gain in NDCG@10, from 0.447 to 0.491, is not significant (+0.045 [-0.034, +0.123], p = 0.16).
- **The newer 4B model helps ranking more.** Fine-tuned on English data only it reaches NDCG@10 0.556 (+0.109 over the 0.5B pipeline, p = 0.005); prompted, it reaches 0.586 and reads Sinhala script well (0.822).
- **The large model is the reference to reach** (0.805) at $13.46 per 1,000 requests and a median of 5.79 s against 1.4 to 1.9 s.

The selected 4B reader was chosen on English data under the rules fixed in advance, and on these requests it is not the best reader: its reading score (0.665) is below the 0.5B local-language reader (0.691) and the prompted 4B (0.771), and its interests F1 (0.248) is below even the rule reader's (0.363). It is still the configuration served, because it ranks best among the fine-tuned pipelines (0.556) and breaks the fewest constraints (13.8% against 17.0% and, for the prompted 4B, 24.0%). Of those violations nearly all are age violations (12.2% of the top-10 items, in 14 of the 90 requests; held-out: 3.4%, in 5 of 120), which is why the working system asks for the age when none was read (Section 4.5).

The remaining gap lies in the interests field, where the reader must turn Sinhala words into English search topics, and in the verifier, an English model: with local-language evidence the small writer's own text is shown more often (14.8% with the 4B reader, 18.1% with the 0.5B readers) and less reliably. Over everything shown, 3.5 to 4.1% of the small pipelines' claims on this dataset are unsupported (10.7 to 11.9% of explanations contain one), against 1.4% for the large model: above the 2% limit of the trust-first rule. This is the problem that the fine-tuned writer and quote repair of Sections 8.6 and 8.7 solve for local-language evidence.

## 8.6 Fine-tuning the writer (round 8)

The base writer is the weakest component, so a last round fine-tuned it. **Data.** For 3,283 training requests of the reader's data (none of them an evaluation request) the unchanged pipeline retrieved toys and selected the evidence exactly as at chat time: 1,778 examples on the Amazon data and 1,505 on the local-context data, of which 805 are Singlish or Sinhala requests. The large model, as an offline teacher, wrote each answer from that evidence under strict style rules (every sentence states a listed fact or reports one cited review quote; no judgement, no promise). An answer became a training row only if it passed the deterministic checks of the chat system; 99.7% did (3,648 of 3,660 including the validation rows), 43 of them after one rewrite. The NLI verifier accepted only 29% of these faithful answers, which again shows that it is a blunt filter, so it was recorded but not used to select rows. **Training.** LoRA (rank 16, learning rate 2e-4, 600 optimiser steps at an effective batch of 8) on the 4-bit Qwen2.5-1.5B writer took 22 minutes on the benchmark machine and 8.6 GB of wired memory; the validation loss fell from 1.79 to about 0.30. **Rule.** Before training, a decision rule was committed (`configs/explain.yaml`, commit `5eeed3c`): the fine-tuned writer replaces the template only if at most 2% of all claims shown are unsupported and at most 10% of its own shown answers contain an unsupported claim, with the gate set chosen on the development requests and confirmed once on each dataset's test set.

**Table 18.** The base and the fine-tuned 1.5B writer on the same requests, toys and evidence (the explanations of the selected system), judged by the same judge. "Rule checks" is the gate set chosen on the development requests (rule check and constraint-claim rule, without the NLI verifier).

| Set (explanations) | Writer | Raw claims unsupported | Own words shown, rule checks | Own answers with an unsupported claim | Claims shown unsupported |
|:-------------------------|:-----------|-----------:|-----------:|-----------------:|-----------:|
| Development (270) | base | 23.4% | 57.0% | 57.8% (89 of 154) | 9.9% |
| Development (270) | fine-tuned | 1.6% | 97.4% | 9.9% (26 of 263) | 1.6% |
| Held-out (360) | base | 36.0% | 47.2% | 84.1% (143 of 170) | 16.7% |
| Held-out (360) | fine-tuned | 2.0% | 98.6% | 11.5% (41 of 355) | 1.9% |
| Local-context (270) | base | 29.3% | 77.8% | 86.7% (182 of 210) | 23.3% |
| Local-context (270) | fine-tuned | 10.1% | 99.6% | 49.8% (134 of 269) | 10.0% |

Fine-tuning changed the writer more than any check had (Table 18). On the held-out requests its unsupported claims fell from 36.0% to 2.0%, and with the rule checks alone its own words would be shown in 98.6% of explanations with 1.9% of the claims shown unsupported, where the base writer behind the same checks shows 16.7%. On the development requests it met both limits (1.6% and 9.9%), and the rule chose the gate set without the verifier, which would have cut coverage to 24% without making the surviving answers better (10.9% with an unsupported claim).

**Decision in round 8: improved, not adopted.** On the held-out requests the fine-tuned writer met the first limit (1.9% against 2%) and missed the second narrowly: 41 of its 355 own answers (11.5%) contain an unsupported claim, against the limit of 10%. On the local-context requests, where most evidence is in Singlish or Sinhala, it is far from both limits (10.0% of claims shown, 49.8% of answers), so translating and reporting local-language quotes remains beyond a 1.5B model trained on 1,505 such examples. Under the rule the template would have stayed. It writes one answer in 0.67 s at the median.

## 8.7 Quote repair (round 9): from "rejected" to "adopted"

Reading the 26 faulty development answers showed one pattern: the facts were right, and the errors sat in sentences that report a review, where two quotes were merged, a detail was added or the wrong review was cited. A whole-answer check cannot fix that; a sentence-level one can. **Quote repair** (`src/toyrec/explain/repair.py`) is a deterministic guard with no model. A sentence that cites a review must stay close to it: at least 85% of its content words must occur, in order, in the cited quote; otherwise the sentence is replaced by the quote itself ("One parent wrote: ..."). A sentence without a citation may only use words of the listed facts and a small neutral vocabulary; otherwise it becomes the fact sentence of the template. Because the test is lexical it works in any language: an English paraphrase of a Singlish or Sinhala quote has little overlap with it and is replaced by the original quote. The thresholds were set a priori and the round-8 limits were kept unchanged; both were committed (`3e9270f`) before any repaired text was judged.

**Table 19.** The fine-tuned writer with quote repair and the rule checks, judged as shown to the parent. "Changed" is the share of answers in which the repair replaced at least one sentence.

| Set (explanations) | Own words shown | Own answers with an unsupported claim (limit 10%) | Claims shown unsupported (limit 2%) | Changed by repair |
|:-------------------------|-----------:|-----------------:|-----------:|-----------:|
| Development (270) | 97.4% | 4.6% (12 of 263) | 0.8% | 20.7% |
| Held-out (360) | 98.9% | 4.8% (17 of 356) | 0.8% | 25.8% |
| Local-context (270) | 100% | 1.1% (3 of 270) | 0.2% | 87.4% |

<!--@writers-->
![Rounds 8 and 9 on the held-out requests: the three writer configurations against the limits fixed in advance (dashed lines)](../results/figures/writer_rounds.png){width=100%}

**Decision in round 9: adopted for both datasets.** The repaired writer meets both limits on the development requests and on both test sets (Table 19, Figure 16): on the held-out requests 0.8% of the claims shown are unsupported, against 16.7% for the base writer behind the same rule checks and 1.9% for the large cloud model, and the answers are written by the model in 98.9% of cases instead of the template (in 25.8% of the answers the guard replaced at least one sentence by the original quote; 74% are shown exactly as written). It is now the default of the working system. Three things qualify the result. The held-out set was used a second time for this component, after round 8. On local-language evidence the repair replaces a sentence in 87% of the answers, so there the model mainly writes the product sentence and the reviews are quoted in the original language. And the repair alone is strong: applied to the base writer it also meets the limits (5.3% and 1.2% on held-out), but it then rewrites every answer, so fine-tuning is what makes the text natural and the repair is what makes it safe. A reversed meaning that reuses the quote's own words is not caught; the judge measures that residual.

## 8.8 Follow-up: a reader for the local context (rounds 10 and 11)

The local-language gap of Section 8.5 was the largest limitation of the study, so two follow-up rounds addressed it after the main results (`docs/iterations/round_10.md`). They were run as a quick test with a rule fixed in advance, then confirmed on a fresh test set.

**Round 10: data written for the context.** The 810 local-language rows of round 7 were English requests rewritten into Sinhala and Singlish, so they kept English sentence shapes. For round 10 the teacher wrote 1,430 requests from scratch, each for a seed product of one of the two catalogues and a specification drawn from a seeded grid: language (Singlish, Sinhala script, mixed, Sri Lankan English), length, and which facts the customer states. A second call labelled each request, and a row was kept only if the label agreed with the specification on age and budget, the script was right and no wording was shared with an evaluation request; 1,155 rows were kept, at a teacher cost of $2.77. The 0.5B reader was retrained with the unchanged settings in seven minutes. A multilingual embedding model was tested in the same round.

**A fault found in the chat, and its fix.** In the chat the retrained reader read single requests better but made scripted conversations worse (56 of 63 turns correct against 61): for a follow-up that is only a fragment, such as "under 4000", it invented interests, because its training data had two requests of four words or fewer. Adding 462 follow-up fragments in three languages, composed from phrase lists at no cost, fixed this (62 of 63 turns).

**Confirmation on a fresh set.** Because the 90 local requests had been used since round 7, a second local set was built for a clean check: 120 requests written by a different model than the training data, with a mixed-script class, annotated twice independently with 34 adjudications, and frozen by checksum before any system was run on it. The rule was fixed in advance: the retrained reader is confirmed if reading and ranking both beat the previous local reader with intervals above zero, and it becomes the reader of the local chat if it also ranks no worse than the 4B reader and breaks no more constraints (Table 20, Figure 17).

**Table 20.** Confirmation test on the fresh local set (120 requests, each system run once; `results/round_10/confirm/`).

| System | NDCG@10 [95% CI] | Violations | Reading | Interests F1 | Singlish / mixed / Sinhala |
|:--------------------------------------|:---------------------|---------:|-------:|--------:|:---------------------|
| Keyword baseline | 0.340 [0.281, 0.402] | 38.7% | 0.549 | 0.478 | 0.457 / 0.346 / 0.118 |
| Rules + template | 0.383 [0.324, 0.444] | 56.2% | 0.549 | 0.478 | 0.505 / 0.356 / 0.180 |
| 0.5B reader, translated rows (previous local reader) | 0.617 [0.554, 0.679] | 16.0% | 0.694 | 0.411 | 0.717 / 0.636 / 0.408 |
| 4B reader (selected system of Section 8.4) | 0.611 [0.542, 0.677] | 15.8% | 0.684 | 0.262 | 0.760 / 0.679 / 0.301 |
| **0.5B reader trained for the local context** | **0.730 [0.676, 0.779]** | **10.7%** | **0.854** | **0.836** | 0.816 / 0.747 / 0.598 |
| Large cloud model | 0.856 [0.821, 0.887] | 4.4% | 0.929 | 0.926 | 0.872 / 0.811 / 0.877 |

<!--@round10-->
![Round 10, fresh local test set: ranking quality by language of the request for the previous local reader, the 4B reader, the reader trained for the local context and the large cloud model](../results/figures/round10_local_confirmation.png){width=100%}

- **Confirmed.** Against the previous local reader, reading rises by +0.160 [+0.127, +0.193] and NDCG@10 by +0.112 [+0.057, +0.169]. Against the 4B reader NDCG@10 is higher by +0.119 [+0.065, +0.174] with fewer violations, so the retrained 0.5B reader is now the reader of the local chat; the 4B reader stays the default on the Amazon data.
- **The gap to the cloud model is halved**: 0.126 on this set against 0.245 for the 4B reader. The interests field, the largest reading gap, rose from 0.262 (4B reader) to 0.836 F1.
- **It holds without shared phrases.** Twenty-six of the 120 requests share a three-word phrase of everyday Singlish with some training row; on the other 94 the retrained reader still gains +0.122 [+0.057, +0.190] over the previous local reader.
- **No loss in English.** On the English development and held-out requests its reading score is not below the original 0.5B reader's (+0.057 and +0.007).
- **A multilingual embedding model did not help** (+0.030 [-0.004, +0.062] with the previous reader, nothing on top of the new one) and was not adopted.
- **Sinhala script remains the weak spot** (0.598 against 0.877): the catalogue text and the embedding model are English.

**Round 11: reasons in the customer's language.** For a customer who writes in Singlish or Sinhala the chat now builds each reason from the listed facts and the first review quote in its original wording, with the fixed words in the customer's language. It is grounded by construction and needs no model call, so such an answer arrives in 0.2 s at the median. A fine-tuned local-language writer was not pursued: on local-language evidence quote repair already replaced a sentence in 87% of the writer's answers (Section 8.7), and the guard for fact sentences relies on an English word list. English customers still get the fine-tuned writer.

**The chat with both changes** (`results/system_v3/`): on the fresh set 120 of 120 requests are answered, 103 with toys and 17 with a question back; reading 0.854; scripted conversations 62 of 63 turns, 13 of 13 follow-up answers and 40 of 40 result lists within age and budget.

The finding repeats the lesson of Section 6 in a new place: a smaller model with data written for the context beat a model eight times larger trained on English data.

> **For the decision.** Trust in the text is solved to the limit set in advance, for English and for local-language evidence, by a writer and a guard built in this study. The customers' own languages were the open gap, and Section 8.8 shows that it can be narrowed cheaply with training requests written for the local context; Sinhala script still needs work.

# 9 The Working System Under Test

The chat assistant of Section 4.5 was started with `final2/chat-system/run_chat.sh` and tested through its HTTP API as described in Section 5.5, with the fine-tuned reader and the fine-tuned, repaired writer serving on the benchmark machine: on the Lamaa World local-context dataset (90 requests, 26 scripted conversations, 13 stress cases, five minutes of continuous load) and on the Amazon dataset (120 held-out requests). The model-free rule system through the same interface is the baseline (Tables 21 and 22).

**Table 21.** System test through the API: quality. "Recom." is the number of requests that received a recommendation and "asked back" the number answered with a question (for the child's age, or for more detail). Reading is the reading score over all requests. "NDCG served" is NDCG@10 over the requests that received a recommendation, "NDCG offline" the offline evaluation of the same reader over all requests; "same top 10" compares the served ranking with the offline run. "Turns" are scripted conversation turns after which the form was right, "answers" follow-up questions answered with the correct catalogue value.

<!-- SYS:quality -->
| Configuration | Answered | Recom. | Asked back | Reading | NDCG served | NDCG offline | Same top 10 | Turns | Answers | Stress |
|:--------------------------|----------:|---------:|---------:|----------:|----------:|----------:|---------:|---------:|----------:|---------:|
| Local: rules, no model | 90/90 | 20 | 70 | 0.539 | 0.655 | 0.336 | 100% | 47/63 | 11/13 | 11/13 |
| **Local: selected system** | 90/90 | 80 | 10 | 0.665 | 0.570 | 0.556 | 100% | 61/63 | 13/13 | 11/13 |
| **Held-out: selected system** | 120/120 | 109 | 11 | 0.862 | 0.688 | 0.689 | 100% | - | - | - |
<!-- /SYS:quality -->

**Table 22.** System test through the API: median reading and writing time, median and 95th-percentile total time, local tokens per answer, share of explanations in the model's own words, time to answer a burst of six simultaneous requests, and peak wired memory, mean power and peak GPU temperature of the whole machine during the run.

<!-- SYS:ops -->
| Configuration | Read s | Write s | p50 s | p95 s | Tokens | Own text | Burst s | Wired GB | Mean W | GPU °C |
|:--------------------------|---------:|---------:|---------:|---------:|----------:|---------:|---------:|---------:|---------:|---------:|
| Local: rules, no model | 0.00 | 0.00 | 0.01 | 0.01 | 0 | 0.0% | 0.1 | - | - | - |
| **Local: selected system** | 0.75 | 2.05 | 2.81 | 3.15 | 1,085 | 100.0% | 16.1 | 8.6 | 57 | 84 |
| **Held-out: selected system** | 0.76 | 2.04 | 2.84 | 3.16 | 1,249 | 99.1% | 16.7 | 8.7 | 52 | 78 |
<!-- /SYS:ops -->

<!--@shots-->
```{=typst}
#figure(
  grid(columns: (1fr, 1fr), gutter: 8pt,
    grid.cell(colspan: 2, image("final2/demo/screenshots/chat_english.png", width: 100%)),
    image("final2/demo/screenshots/chat_singlish.png", width: 100%),
    image("final2/demo/screenshots/chat_followups.png", width: 100%)),
  caption: [The working chat assistant in a recorded session: an English request with the reply in the assistant's own words and its evidence (top), a Singlish request (bottom left) and follow-up questions answered from catalogue facts (bottom right)]
)
```

<!--@latency-->
![Where the time of one answer goes: median seconds per stage of the served system](../results/figures/latency_breakdown.png){width=92%}

Figure 18 shows the chat page in a recorded session (the reviews it quotes are the modelled reviews of the local-context dataset) and Figure 19 where the time of one answer goes.

- **The served system is the evaluated system.** For every request that received a recommendation, on both datasets, the form and the top 10 returned by the API are identical to the offline evaluation run of the same reader (Table 21). This is a consistency check of the service, not a second evaluation. Counted over all requests, with a request that was answered by a question scored as zero, the first reply reaches NDCG@10 0.625 on the held-out requests and 0.507 on the local ones: asking before guessing costs first-turn ranking and is repaid only when the customer answers. "NDCG served" covers only the requests that received a recommendation, which is why the rule system shows 0.655 on the 20 requests it answered with toys against 0.336 offline over all 90: the two columns are comparable only for a system that recommends for most requests.
- **The model writes the answers, and they are checked.** 100% of the explanations on the local requests and 99.1% on the held-out requests were written by the fine-tuned writer and passed quote repair and the rule checks; the rest fell back to the template. Section 8.7 gives the judged quality of exactly these texts.
- **It asks before it guesses.** All 90 local and all 120 held-out requests were answered. The assistant recommended toys for 80 and 109 of them and asked back in the other cases, nearly always for the child's age, which most of those requests do not state.
- **Conversations work.** After 61 of 63 scripted turns the form was right (every Singlish and Sinhala turn; the two misses are one English conversation in which the reader filed "dolls" as an interest), all 13 follow-up questions about a shown toy were answered with the correct catalogue value, and all 40 result lists checked contained only toys within the expected age range and budget. The rule system managed 47 turns and 11 answers. These conversations were scripted by the founder and several rules were fixed on them, so the score is not a held-out result.
- **It is fast enough for chat.** An answer with three model-written reasons takes 2.8 s at the median and 3.2 s at the 95th percentile, of which 0.75 s is reading and 2.0 s writing and repairing; replies are streamed, so the parent sees progress at once. Follow-up answers from the catalogue are immediate. In five minutes of continuous requests the system answered 122 requests without an error, 24 per minute, with the 95th percentile steady at 2.9 s.
- **It fails safely.** All 13 stress cases were answered and 11 of the 13 written expectations were met; the two misses are reading errors (a newborn age not kept; not all five things to avoid returned). Malformed requests received a client error and the service stayed healthy.
- **It fits the hardware.** With the reader and the writer loaded the machine's wired memory peaked at 8.7 GB of 24 GB at a mean system power of 52 to 57 W, with no cloud token: about 150 J, or 0.04 Wh, per answer.

## 9.1 Failure modes and how the system handles them

**Table 23.** Failure modes observed, how often, what the system does and what remains.

| Failure mode | Measured | Handling in the system | What remains |
|:-----------------------------|:-----------------------------|:----------------------------------|:---------------------------|
| Reader misreads the kind of toy or the interests | held-out: product type 0.742, interests F1 0.744 (4B reader) | the raw message is still part of the search query; the form is shown to the parent, who can correct it | the main source of the ranking gap to the large model |
| Reader output is not a valid form, or an implausible age or budget | 0.4% of development rows; 2 of 120 held-out requests offline (1 of the 109 recommended in the system test); 1 range guard | validation against the form's schema, then the rule reader; range guards | the rule reader is weaker, most of all in Sinhala and Singlish |
| No age read (not stated, or missed by the reader) | 9 of 90 local and 10 of 120 held-out requests; 4 of them reader misses | the assistant asks for the age before recommending and keeps the rest of the request | an invented age (1 request per set) is not caught |
| Wrong age read | top-10 items outside the true age: 3.4% (held-out), 12.2% (local, 14 of 90 requests) in the offline runs | the form is shown to the parent with every answer | the main safety residual, above all in Sinhala and Singlish |
| Nothing to search on in the message | 1 of 90 local and 1 of 120 held-out requests | the assistant asks for the child's age and interests | - |
| Writer states something the evidence does not say | base writer: 24 to 36% of raw claims; fine-tuned: 2.0%; fine-tuned and repaired: 0.8% of claims shown (held-out) | fine-tuning, quote repair sentence by sentence, rule checks, template fallback | a distortion that reuses the quote's own words; 4.8% of answers still contain one unsupported claim |
| Products without a price pass the budget filter | about half of the top 10 on budgeted Amazon requests | "price not listed" is shown; ranking them last was tested (share 0.095) | not part of the final systems |
| Too few toys match every constraint | none in the three request sets | avoid, then budget are relaxed and the reply says so; age is never relaxed | - |
| Adversarial or odd input | 11 of 13 stress expectations met | input cut at 600 characters; form validation; no instruction in the message can change the pipeline | a stated newborn age was not kept in one case |
| Model server fails or the machine leaves its budget | run stopped by the monitor several times during development | pre-flight, monitor, a polite error from the API | no automatic restart |

> **For the decision.** The assistant exists and runs on one small-business machine: it answers every request, asks before it guesses, and serves what was evaluated. What it has not met is a real customer; the conversations were scripted.

# 10 Comparative Analysis of the Approaches

This section brings the approaches of Sections 6 to 9 side by side. Figure 20 compares five systems on the held-out requests (the prompted 4B reader, run for retrieval only, is in Table 24); Table 24 gives the verdict on each system and Table 25 on each technique that was tried.

<!--@scorecard-->
![Five systems side by side on the 120 held-out requests: ranking, reading, constraint violations, cloud fee, time per request (the selected system as served with the adopted writer), and unsupported claims for three writers behind the rule checks](../results/figures/approach_scorecard.png){width=100%}

**Table 24.** The systems compared on the held-out requests, with the reason each was or was not selected. The prompted 4B reader was run for retrieval only.

| Approach | NDCG@10 | Violations | Fee per 1,000 | Strength | Weakness | Outcome |
|:------------------------|--------:|----------:|---------:|:--------------------------|:----------------------------|:--------------|
| Keyword search | 0.354 | 21.8% | $0 | instant, no model | misses the meaning of a request | baseline |
| Rules + template | 0.536 | 20.3% | $0 | transparent, instant | patterns do not carry over to new phrasing or other languages | baseline |
| SLM pipeline, fine-tuned 0.5B reader | 0.656 | 8.7% | $0 | 78 tokens to read a request; trains in five minutes | weaker on kind of toy and interests | option for smaller hardware |
| **SLM pipeline, fine-tuned 4B reader** | **0.689** | **4.6%** | **$0** | best fine-tuned reading; fits beside the writer in 24 GB | slower to train; gain over 0.5B within noise for ranking | **selected** |
| Prompted 4B reader with JSON grammar | 0.692 | 0.8% | $0 | needs no training data | 984 input tokens per request instead of 82; breaks more constraints on local-language requests (24.0% against 13.8%); exploratory, outside the pre-registered rule | alternative |
| Large cloud model | 0.719 | 1.5% | $12.32 | best quality in every language | fee per message; messages leave the business | reference; paid fallback |

Three patterns run through the comparison. **Each step of understanding adds quality**: from keyword search to rules to a fine-tuned reader, NDCG@10 rises from 0.354 to 0.536 to 0.656 and 0.689, and constraint violations fall from 21.8% to 4.6%. **The last step to the cloud model is small in English and large in the local languages** (0.030 against 0.249 in NDCG@10), which locates the remaining work precisely. **Fees and speed favour the small models**: no fee per request, and an answer in 2.8 s as served against 4.5 s for the cloud service.

**Why the fine-tuned 4B reader was selected.** The choice followed the rule committed before the candidates were run (Section 8.4): a reading gain on development data whose interval excludes zero, ranking not worse, the stress cases and the latency limit. The prompted 4B reader was not a candidate under that rule. On the held-out requests it ranks level with the selected reader and breaks fewer constraints (0.8% against 4.6%); on the local-language requests it reads better but breaks more constraints (24.0% against 13.8%), and it needs twelve times the input tokens. It is kept as the alternative that needs no training data.

**Table 25.** Techniques tried during the nine rounds, what was found and what was decided. Negative results are kept because they tell a small business what not to spend on.

| Technique | Finding | Decision |
|:------------------------------|:--------------------------------------------------|:----------------------|
| Hybrid retrieval (BM25 + embeddings) | +0.103 NDCG@10 over keyword search | kept |
| Reader fine-tuned on template data | at or below the rule reader | replaced |
| A larger reader (1.5B) on the same data | no gain | rejected |
| Training data distilled from a large model | field accuracy within 0.006 of the large model on development data | kept; the largest single gain |
| Transparent hand-tuned scorer | changed NDCG@10 by less than 0.01 | dropped |
| Constrained decoding (JSON grammar) | valid forms in 99.8 to 100% of outputs, no gain in accuracy | kept for prompted models |
| 4-bit quantisation | 0.841 against 0.837 for 8-bit; faster | kept |
| Newer 4B reader with LoRA | reading 0.862 against 0.795 on held-out requests | adopted |
| Newer small writers | own text shown in 1.7 to 3.9% | rejected |
| NLI verifier as a filter | protects only by abstaining; accepted 29% of faithful teacher answers | not used for the adopted writer |
| Local 4B model as judge | weighted kappa 0.62, below the 0.70 set in advance | rejected |
| Fine-tuned writer | unsupported claims 36.0% to 2.0%; missed one limit narrowly | improved, not adopted alone |
| Quote repair | claims shown unsupported 0.8%; both limits met | adopted |
| 810 Sinhala and Singlish training rows (translated) | reading 0.574 to 0.691 on local requests | superseded in round 10 |
| 1,155 requests modelled for the local context, and 462 follow-up fragments | fresh local set: NDCG@10 0.730 against 0.617 (translated rows) and 0.611 (4B reader) | adopted for the local chat |
| Multilingual embedding model | +0.030 NDCG@10, interval includes zero | not adopted |
| Reasons in the customer's language from facts and the original quote | grounded by construction; no model call | chat default for Singlish and Sinhala |
| Asking for the child's age | closes the "no age read" case before any recommendation | kept |

Figure 16 (Section 8.7) and Figure 21 show the two model-selection comparisons in detail: the three writer configurations of rounds 8 and 9 against the limits fixed in advance, and the candidate readers of round 6.

<!--@readers-->
![Candidate readers on the development rows (round 6): fine-tuned models against prompted models](../results/figures/round6_readers.png){width=92%}

> **For the decision.** Each step of understanding paid off, and most rejected techniques would have cost more hardware or more fees for nothing. The business can take over a short list: hybrid search, a fine-tuned reader, a fine-tuned writer with quote repair, 4-bit models.

<!--@plan-->
<!--landscape-->
![From the study to deployment: a staged plan in which each stage starts only when the one before it has met its criteria](../architecture/12_staged_plan.png){width=100%}

# 11 Discussion: Outcome for the Business, Trade-offs and Limitations

## 11.1 The outcome: is the investment in data worth making?

The study was designed to inform one decision (Section 1.2). Table 26 sets the evidence against each part of the decision question.

**Table 26.** The decision question, part by part.

| Question | Evidence from the study | Answer | What it means for the next stage |
|:--------------------|:------------------------------------------|:----------------|:------------------------------|
| **Well enough:** does it understand and find the right toys? | English held-out requests: NDCG@10 0.689, within 0.030 of the cloud model (0.719) and nearly twice keyword search (0.354) | Yes, in English | the pipeline design can be kept |
| **Well enough in the customers' languages?** | Fresh local set: 0.730 against 0.856 for the cloud model after retraining the reader for the local context (0.611 before); Sinhala script 0.598 against 0.877 | Largely, after local retraining | real requests in Sinhala script first; catalogue text and search in Sinhala |
| **Safely enough:** can the answers be trusted? | 0.8% of claims shown unsupported (limit 2%); on local-language evidence most review sentences are shown as original quotes; 3.4% (English) and 12.2% (local) of top-10 toys are outside the child's true age when the age is misread | Yes for the text; age reading needs oversight | staff approve replies in the pilot; show the manufacturer's age label |
| **Cheaply enough?** | no cloud fee against $12.32 per 1,000 requests; $20.46 one-off for training data; 8.7 GB of a 24 GB machine. At the volume measured on one channel a cloud service would cost little as well | Yes; cost alone does not decide | measure the volume over all channels before choosing local, cloud or hybrid |
| **Does it work as a product?** | 90 of 90 and 120 of 120 requests answered; 61 of 63 scripted conversation turns; 2.8 s per answer; no error in five minutes of load | Yes, in scripted tests | real customers are the next test |

**Answer to the main question.** A small model trained for one narrow task can support useful and honest toy recommendations with far fewer tokens than a large model. For reading and finding in English the answer is yes: clearly better than keyword search and rules on held-out requests (0.656 and 0.689 against 0.354 and 0.536), a small gap to the large model (0.719), 82 against 1,469 input tokens to read a request and no cloud fee. For writing it is yes after two more rounds: fine-tuning cut the writer's unsupported claims from 36.0% to 2.0% on held-out requests, and quote repair brought the claims shown to 0.8% under limits fixed in advance. In the customers' own languages it is not yet: the adapted readers reach 0.491 to 0.556 against 0.805.

**Outcome.** On this evidence the approach is worth pursuing, and starting the data consolidation is justified if it is done in stages (Figure 22). The study does not show that the assistant is ready for customers: its local-context results come from a modelled dataset and must be confirmed on real requests, which is what the first stage delivers.

**What the outcome does and does not rest on.** It does not rest on cloud fees. On the one channel that was measured there are 605 conversations a month; even with several requests in each, a cloud service at $12.32 per 1,000 requests would cost a few tens of dollars a month, and the cloud model is clearly better in the customers' languages today. The outcome rests on four other things. Customer messages stay inside the business. The cost is fixed and known, whatever the volume across all channels and showrooms turns out to be. The trust guard built here (evidence selection, quote repair, rule checks) is under the business's control and applies to any writer, small or large. And the consolidated data is needed for every option: a cloud assistant would need the same catalogue, the same evidence and the same real requests for testing. Table 27 compares the options; the choice between them does not have to be made before the pilot.

**Table 27.** Three ways to run the assistant, with what this study measured for each.

| Option | English ranking | Local ranking | Fee per 1,000 | Customer messages | Unsupported claims shown | Status |
|:----------------------------------|----------:|----------:|:------------|:------------------|:--------------------|:----------------------|
| A. Small models on the business's machine | 0.689 | 0.556 with the 4B reader; 0.730 on the fresh local set with the reader of Section 8.8 | $0 | stay in the business | 0.8% (English), 0.2% (local) | built and tested here |
| B. Large cloud model only | 0.719 | 0.805 | $11.45 to $13.46 | go to a provider abroad | 1.9% (English), 1.4% (local) | measured as the reference |
| C. Hybrid: small models first, cloud model for difficult local-language requests | between A and B | between A and B | paid per fallback only | only fallback messages leave | the same guard on both writers | recommended to test in the pilot; not measured |

**What the study could not price.** Three numbers that a go or no-go decision needs are outside this study: the cost of consolidating each channel, the number of buying-advice requests across all channels (the staff wrote 5,275 messages in one month on one channel, but the share that is buying advice was not measured), and the staff time an assistant would save. The thresholds for the business decision were also not fixed in advance; only the model-adoption rules were. Stage 1 therefore begins with these measurements; Table 28 proposes the criteria for each stage and Table 29 lists the main risks with the stage that handles each.

**Table 28.** Proposed stage criteria, to be fixed before each stage starts. The limits on claims reuse the rule of rounds 8 and 9.

| Stage | First task | Exit criterion | Stop or rethink if |
|:----------------|:----------------------------|:--------------------------------------------|:------------------------------|
| 1 Data consolidation | price each channel; count buying-advice requests on the text channels | 300 or more real requests with blind human labels; reading and ranking measured on them; catalogue with verified age range, price and stock | buying-advice requests are too few to matter, or consent cannot be obtained |
| 2 Online pilot | one messaging channel; staff approve every reply | at most 2% of claims unsupported; no approved reply outside the child's age; staff accept most suggested replies unchanged | local-language quality stays far below the cloud option after retraining: choose option B or C |
| 3 Showroom assistant | one display in one showroom | stock filter verified against the shelf; staff sign-off after a trial period | customers do not use it |

**Table 29.** Main risks, the evidence for each in this study, and how the staged plan handles them.

| Risk | Evidence in this study | Mitigation | Stage |
|:------------------------------|:----------------------------------|:----------------------------------------|:-------|
| A misread age leads to an unsuitable toy | 3.4% (English) and 12.2% (local) of top-10 toys outside the child's true age | ask for a missing age; show the form and the manufacturer's age label; staff approval | 2 |
| Local-language understanding stays too weak | fresh local set: NDCG@10 0.730 against 0.856; Sinhala script 0.598 against 0.877 | real requests for training; Sinhala text in the catalogue and the search; cloud fallback (option C) | 1, 2 |
| An answer states something the evidence does not say | 0.8% of claims shown; 4.8% of the model-written answers contain one | quote repair, rule checks, template fallback; staff approval | 2 |
| Modelled data does not represent real requests | no real request has been through the system | the human-labelled real sample is the exit criterion of stage 1 | 1 |
| Personal data in conversations | conversations used only as an aggregate profile | consent, anonymisation and retention rules before any use | 1 |
| Capacity at peak times | one request at a time: 24 answers a minute; six simultaneous requests take 16 to 17 s | queueing, a second instance or cloud overflow | 2, 3 |
| The showroom display recommends what is not on the shelf | the pipeline does not filter on stock | stock table per showroom and a tested filter | 3 |
| The data work costs more than it returns | not priced in this study | price each channel first; text channels first; a stop rule at every stage | 1 |

## 11.2 What the study tells us about the data engineering to come

The study also shows what the consolidated data must contain, so that the expensive work is aimed where it pays (Table 30).

**Table 30.** Findings of the study that set requirements for the data consolidation.

| Finding in this study | Requirement for the consolidated data |
|:--------------------------------------------------|:--------------------------------------------------|
| Realistic requests closed the English reader's gap (Section 6); 810 local-language rows lifted reading clearly, and a newer model lifted ranking (Section 8.5) | a few thousand real, anonymised requests in Singlish and Sinhala are the first thing to collect, starting with the text channels; they are expected to help reading, and ranking also needs multilingual search |
| The largest local-language gap is in interests and kind of toy (Section 8.5) | label a sample of real requests with the preference form, by people, blind to any model |
| Every evaluation label in this study came from models (Section 11.4) | a blind human-labelled sample is the criterion for leaving stage 1 |
| The age filter is the main safety rule and is only as good as the catalogue's age ranges (Section 3.2) | every product needs a verified age range, a price and, for the showrooms, stock per location |
| Explanations are written from product facts and review quotes (Section 4.2); the local reviews in this study are modelled | an evidence source must be built: product descriptions, supplier facts and collected customer feedback |
| One schema let every script run on both datasets (Section 3.3) | consolidate all channels into the same tables, so the pipeline and its tests run unchanged |
| The store's conversations were used only as an aggregate language profile (Section 3.3) | consent, anonymisation and retention rules come before any conversation is used as data |
| Voice channels were not studied | speech recognition for Sinhala and code-mixed speech needs its own feasibility test |

## 11.3 Trade-offs for a small business

**Cost** (Figure 23). The large-model version costs $11.45 to $13.46 per 1,000 requests at list prices, about 70% of it for writing explanations. The SLM pipeline has no per-request fee: its costs are a fixed machine and a one-off $20.46 for training data ($9.03 for the reader and $11.43 for the writer), which equals the fees for about 1,660 large-model requests. The reference was not optimised for cost (no prompt caching, no cheaper model tier), so its fee is an upper bound.

<!--@costvol-->
![Cloud fees per month against request volume, at the fees per request measured on the held-out and local-language requests](../results/figures/cost_volume.png){width=74%}

At 3,000 requests a month (about 100 a day) the large-model service costs $37 to $40 in fees, at 10,000 requests $123 to $135 and at 50,000 requests $616 to $673, while the SLM pipeline has no fee at any volume. The break-even depends on the machine: a business that already owns a suitable computer saves from the first request, and one that rents a VM saves once its monthly volume exceeds the VM's price divided by about $0.012 per request. Just as important, the cost of the SLM pipeline is predictable, and it does not grow with a successful advertising campaign; its capacity does not grow either, and one machine serves about 24 answers a minute.

**Speed.** As served with the adopted writer, the SLM pipeline answers in 2.8 s at the median on the benchmark hardware, against 4.2 to 5.8 s for the large-model service (1.5 to 2.1 s in the offline runs, where the template wrote most answers). Most of the local time goes into writing and checking explanations, so a template-only configuration answers in well under a second.

**Privacy.** With the SLM pipeline a customer's message stays on the business's own machine; with a cloud model every message goes to a provider abroad.

**Hardware.** The selected models take 5.99 GB as files, and the serving machine's wired memory peaked at 8.7 GB. A 4B reader beside a 1.5B writer is the practical ceiling on a 24 GB machine when a reserve is kept for other work; 4-bit quantisation is what makes this possible.

**What to run where.** The evidence supports a clear division of labour (Table 31).

**Table 31.** Recommended division of labour for the store.

| Task | Recommendation | Why |
|:--------------------------|:----------------------------------|:----------------------------------------|
| Reading English requests | Local fine-tuned reader (4B, or 0.5B on smaller hardware) | Within reach of the large model; 18 to 38 times fewer input tokens |
| Retrieval, filters, evidence | Local, conventional code | No model needed; age filter never relaxed |
| Explanations | Fine-tuned writer with quote repair behind the rule checks; evidence template as fallback | 0.8% of claims shown unsupported on held-out requests, written by the model in 99% of answers |
| Requests in Sinhala and Singlish | Local 0.5B reader trained for the local context (Section 8.8); reasons in the customer's language; large model as a fallback for Sinhala script | Halves the gap to the cloud model; Sinhala script still behind |
| Richer explanations in the model's own words | Optional paid large-model writer | Its text passes the checks in 67 to 86% of cases |

## 11.4 Limitations

The submission was reviewed in several rounds by independent AI reviewer agents acting as examiners, as an auditor of the numbers and as a business reader, each without sight of the others' reports. What they found and could be fixed was fixed. The largest finding, that the base writer could not be trusted, led to the two writer rounds of Sections 8.6 and 8.7. Other findings changed the system and the report: the assistant asks for the child's age before recommending; a store question in mid-conversation no longer triggers a recommendation; claims about non-significant gains and headline numbers were reworded; the system test was extended to the held-out set, follow-up checks and continuous load; and the decision analysis of Section 11.1 (options, stage criteria and risks) was added. What could not be achieved within the project is stated here, most important first.

1. **No human-labelled ground truth, and no real requests.** All 300 evaluation requests were written by a language model from scenario grids, and their gold forms, the relevance grades and the claim judgments come from models of the same family, which also served as teacher, comparison system and judge. This plausibly favours the cloud reference and readers that imitate the teacher (on the development requests even the gold form scores below the cloud reader's form, 0.792 against 0.805), so the measured gap to the reference is not a neutral estimate. The judge audit (kappa 0.862 on 120 pairs) compared the judge with model annotators, and the founder's check of 100 forms was done with the labels visible. A blind human-labelled sample needs annotators and time that the project did not have.
2. **Explanations: improved, with qualifications.** The adopted writer leaves 0.8% of the claims shown unsupported and 4.8% of its answers still contain one such claim, mostly a distortion that reuses the quote's own words, which a lexical check cannot catch. The held-out set was used twice for the writer (rounds 8 and 9), so its second result is not as clean as a first look. On local-language evidence the repair replaces a sentence in 87% of the answers: the model writes the product sentence and the reviews are quoted in the original language, without translation. The writer was trained on answers from the model family that also judges it, the cloud reference runs behind different checks, and how helpful parents find the answers was not measured.
3. **Age safety depends on the reader.** In the offline runs 3.4% (held-out) and 12.2% (local, 14 of 90 requests) of the selected system's top-10 items lie outside the child's true age, because an age was misread or not read. Asking for a missing age closes one part of this; a wrong or invented age is not caught, the age filter is only as good as the parsed age ranges (39.7% of the Amazon products state exactly three years, 50.9% have no maximum, and the parser's accuracy was not audited), and in one stress case a stated newborn age was not kept.
4. **The local-context dataset is modelled.** It rests on 118 catalogue products extended to 598; all 10,410 reviews and the 90 requests are modelled. No real customer request or review has been through the system, so the results for the Sri Lankan context describe a modelled setting and must be confirmed in a pilot.
5. **A gap remains in the customers' languages.** With the selected 4B reader NDCG@10 was 0.556 against 0.805 for the cloud model, and the reader had been chosen on English data. The follow-up of Section 8.8 narrowed the gap on a fresh local set to 0.730 against 0.856, but requests in Sinhala script stay far behind (0.598 against 0.877), the embedding model and the catalogue text are English, a multilingual embedding model did not help, and a 4B reader was not trained on the new data. The follow-up rests on one training run, its requests, labels and judgments are model-made like the rest of the study, and 26 of the 120 fresh requests share an everyday phrase with a training row (the result holds without them). For Singlish and Sinhala customers the reasons are fixed local sentences around the listed facts and the original quote, not model-written text, and their wording has not been reviewed by a native speaker.
6. **Statistical power and selection.** With 90 to 120 requests per set, the ranking gains of the 4B reader over the 0.5B reader and of the local-language reader are not significant, and the gap to the cloud model on held-out ranking is borderline, not absent. The 90 development requests were reused in every round, the held-out set was created late and has no component ablation of its own, and readers were screened on teacher-labelled rows.
7. **Scope of the system test.** One machine and one request at a time, queued; 26 conversations scripted by the founder, scored after fixes developed on some of them and checked on form fields and on age and budget of the results, not on relevance; a chat rule was adjusted after it caught two evaluation requests; five minutes of continuous load, not hours; no real users. The parity check is a consistency check, not an independent validation. The demonstration video is an automated screen recording of the running system with a synthesized narration.
8. **Chat memory and dialogue are rule-based.** Follow-up questions are recognised by rules and answered from catalogue fields, so an unusual phrasing falls through to the reader; the Singlish and Sinhala phrases of the assistant were written for the project and need a native review; only the lead-in is in the parent's language, the reasons are in English. A conversation is one merged form: a follow-up search sees only the latest message text, a budget or an avoid constraint cannot be withdrawn except by starting a new chat, and the state is lost when the service restarts. There is no staff hand-off, order or delivery handling, authentication or messaging-channel integration.
9. **Other safety residuals.** 26.9% of the Amazon products have no price and pass the budget filter; stock is shown but not filtered; avoid constraints are matched as keywords in the product text; and review quotes are chosen from positive reviews first.
10. **Reproducibility gaps.** The fine-tuned adapters are in the repository (`models/`, weights through Git LFS), but the 4B adapter cannot be rebuilt exactly; the revisions of the embedding model and the verifier are not pinned; results are for one Apple-silicon machine with MLX, and serving on a cloud instance was not measured.
11. **Cost comparison.** It uses list prices and leaves out the machine, electricity and maintenance; the training data ($9.03 for the reader, $11.43 for the writer) and the judging (most of the $140.18 logged API cost) show that the approach still depends on a large model offline.
12. **Scope.** One store, one product domain, no Tamil, no personalisation and no online measure such as conversion or satisfaction.
13. **The business case is not priced.** The cost of consolidating each channel, the number of buying-advice requests across channels and the staff time saved were not measured, and no threshold for the business decision was fixed in advance. At the volume measured on one channel a cloud service would cost little, so the fee comparison alone does not justify local models; the cloud reference was also not optimised for cost.
14. **The modelled requests were not validated against real ones.** The real messages have a median of three words, and the 90 local requests were not compared with that profile; no native speaker checked how natural the modelled Singlish and Sinhala are; and the share of real messages that ask for buying advice is unknown. A labelled sample of real requests from the text channel would have answered this, but the conversations were deliberately kept out of every dataset until consent and anonymisation rules exist.
15. **One training run per model.** Each adapter was trained once with one seed, so small differences between models (such as 0.033 in NDCG@10) may lie within training noise.
16. **First-turn quality as served.** Because the assistant asks back for about one request in ten, its first reply scores NDCG@10 0.625 on the held-out requests and 0.507 on the local ones when every request is counted, below the offline 0.689 and 0.556. The cloud reference was not run through the same chat layer.
17. **What fine-tuning the writer adds was not measured.** Quote repair on the base writer already meets both limits (1.2% of claims shown), at the price of rewriting every answer. The benefit claimed for fine-tuning is natural text, and no reader study measured it.
18. **The hybrid option is a proposal.** Option C of Table 27 needs a signal that tells a difficult request from an easy one; none was built or tested.
19. **The rule fixed in advance did not pick the reader with the fewest violations.** On the held-out requests the prompted 4B reader breaks fewer constraints than the selected reader (0.8% against 4.6%) at equal ranking; on the local requests the order is reversed. The language breakdowns rest on 40 Singlish and 30 Sinhala requests, without intervals of their own.
20. **Explanations quote modelled reviews.** The assistant shows sentences such as "One parent wrote: ..." taken from the modelled reviews of the local-context dataset. A deployment has no such review corpus yet and must build its evidence source first (Table 30).
21. **Capacity and transfer.** One request slot gives about 24 answers a minute, and six simultaneous requests take 16 to 17 s. The Apple-silicon and MLX stack is not what a typical rented virtual machine offers, and latency on a CPU-only server was not measured. The showroom stock filter and the voice channels are untested.

## 11.5 Professional judgement and reflection

- **The cheap question first.** The study was scoped to answer whether the assistant is feasible before any money went into consolidating data, and it used modelled data and aggregate statistics to do so without touching a customer conversation.
- **Data before model size.** A reader trained on template data was worse than rules, and a model three times larger did not help. The decision to spend a few dollars on distilled, realistic training data, instead of more compute, produced the largest single gain of the project.
- **Guarding the evaluation.** Two leaks of evaluation phrasing into training material were found by code review and removed, the affected rounds were redone, and every training-data script now runs an automatic wording check. A frozen held-out set was added late because the development requests had been used too often; it changed a conclusion, showing that the tie between rules and the small reader was an artefact.
- **Fixing decision rules in advance.** The rules for adopting a new reader or writer were committed before any candidate was run. They kept an attractive exploratory result (a prompted 4B reader that looked better on development requests and was level on held-out requests) apart from the decision, and they led to the unglamorous outcomes that a newer writer was not adopted in round 6 and that the first fine-tuned writer was rejected in round 8.
- **Trust first.** A threshold of at most 2% unsupported claims was chosen over showing more model text, because a false "safe" or "no small parts" is the most harmful error for a toy store. Until round 9 the price was that most answers were template text; the rule was kept, and the writer was improved until it met it.
- **Safety of the hardware over speed.** The pre-flight check and the resource monitor stopped several runs, including two long fine-tuning runs. Working inside those limits (micro-batching with gradient accumulation, one model server at a time, an accepted checkpoint) was preferred to raising them.
- **Privacy.** The store's customer conversations were used only for aggregate language statistics, and the working system stores no message text.

**What worked.** Building the whole loop and its evaluation first, changing one main component per round with paired tests, and treating negative results (a larger reader, a transparent scorer, newer writers, a local judge) as findings. **What did not.** Small writers stayed unreliable whatever the prompt, English-only embeddings and verifier limited the local-language results, and screening readers on teacher-labelled rows favoured the candidate that imitates the teacher. **What would be done differently.** Write and freeze the held-out set before development, collect a blind human-labelled sample early, include Sinhala and Singlish requests from the first round, choose multilingual retrieval and verification components from the start, and spread the work more evenly over the semester.

# 12 Ethics, AI Use and Responsible Deployment

**Children's safety.** A false safety claim is the most harmful error a toy recommender can make. The age filter is never relaxed, the assistant asks for the age when none was read, and no explanation may claim "no small parts" or "safe" unless the evidence says so. An explanation is still not a safety assessment, so a deployment should show the manufacturer's age label beside every recommendation.

**Privacy.** The store's customer conversations are personal data. The exports are parsed and anonymised on the founder's machine, they stay outside the repository, and only aggregate counts are used. At request time the SLM pipeline keeps a parent's message on the business's own machine.

**Fairness and inclusion.** The preference form has no gender field. Language is the main inclusion risk: customers who write in Sinhala or Singlish must be served as well as those who write in English, which is why local-language reading is the first item of future work. Tamil requests are a further step.

**Balanced evidence.** Review quotes are chosen from positive reviews first, so explanations make the case for a toy; the reply should say that the quotes are selected.

**AI use.** AI tools were used in line with the course rules. A coding assistant (Claude Code) wrote most of the code, documents and figures under the founder's direction. Large models (Claude) served as the offline teacher for the reader's training data, as the comparison system, as the judge and annotators under written protocols, and to model the parts of the local-context dataset; the total logged API cost of the project was $140.18. No cloud model is called by the SLM pipeline at request time. The narration of the demonstration video is the founder's voice synthesized locally from a short sample of the founder's own recording and given a British accent by local voice conversion; no audio left the machine, and the screen recording is automated.

**Founder's role.** The founder defined the business problem and its scope from the founder's own store, set the research questions, took the decisions at each checkpoint (for example, retrying the 4B fine-tune with safer memory settings, and keeping customer conversations out of every dataset), and personally checked 100 test forms.

**Responsible deployment.** A launch, online or in a showroom, should wait for a blind human-labelled sample and a pilot on live requests in which staff see every suggested reply before it is sent, and should keep the trust-first checks and the template fallback, show the evidence and the age label, mark unknown prices and treat every incoming message as untrusted input.

# 13 Conclusion and Future Work

**Conclusion.** The founder of Lamaa World wanted to know, before paying for the consolidation of customer data from many channels, whether a small-model chat assistant could do the job at all, and built one on low-cost data to find out. In English it can: on held-out requests the selected pipeline ranks far above keyword search and rules (0.689 against 0.354 and 0.536) and close to a large cloud model (0.719), with no cloud fee. Its answers can be trusted to the limit fixed in advance: a fine-tuned writer with quote repair writes 99% of the answers and 0.8% of the claims shown lack support. In the store's own languages the selected system could not (0.556 against 0.805), and a follow-up showed the way: a 0.5B reader retrained with requests modelled for the local context reached 0.730 against 0.856 on a fresh local set, and the chat now answers Singlish and Sinhala customers in their own language. Sinhala script remains behind. The models run as a working multi-turn chat assistant on one 24 GB machine, and the system test shows that the assistant serves exactly the ranking that was evaluated wherever it recommends.

**What it means for the business.** The idea is worth pursuing, and the data consolidation is worth starting, in stages and with its first tasks now clear: price the work, count the requests, and collect real requests in Singlish and Sinhala, labelled by people. The recommended design is a hybrid: the fine-tuned reader, retrieval, filters and the fine-tuned, repaired writer run locally, and a large model remains a paid fallback for difficult local-language requests. The same assistant, behind one interface, can then serve the online channels and the showroom displays.

**Future work**, in the order of the staged plan (Figure 22):

1. **Stage 1, data consolidation.** Text channels first, with consent and anonymisation; one schema for all channels; a verified catalogue with age range, price and stock per showroom; and a blind human-labelled sample of relevance grades, claim judgments and gold forms.
2. **Close the rest of the local-language gap.** Real requests in Sinhala script, Sinhala text in the catalogue and the search, the 4B reader trained on the local data, and Tamil.
3. **Stage 2, an online pilot.** One messaging channel behind the existing API, with staff approving every reply, and a measure of time saved and conversion.
4. **Stage 3, the showroom assistant.** The chat on a large display, limited to the stock of that showroom; then voice channels, after a feasibility test of speech recognition for Sinhala and code-mixed speech.
5. **Explanations in the customer's language.** A writer that reports Singlish and Sinhala reviews faithfully in the language of the request, and a check for distortions that reuse the quote's own words; rank unpriced items last.

# References

Buckley, C. and Voorhees, E. M. (2004) 'Retrieval evaluation with incomplete information', *Proceedings of SIGIR*.

Cormack, G. V., Clarke, C. L. A. and Buettcher, S. (2009) 'Reciprocal rank fusion outperforms Condorcet and individual rank learning methods', *Proceedings of SIGIR*.

Dettmers, T., Pagnoni, A., Holtzman, A. and Zettlemoyer, L. (2023) 'QLoRA: efficient finetuning of quantized LLMs', *NeurIPS*.

Efron, B. and Tibshirani, R. J. (1993) *An Introduction to the Bootstrap*. New York: Chapman & Hall.

Faggioli, G. et al. (2023) 'Perspectives on large language models for relevance judgment', *Proceedings of ICTIR*.

He, P., Gao, J. and Chen, W. (2023) 'DeBERTaV3: improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing', *ICLR*.

Hinton, G., Vinyals, O. and Dean, J. (2015) 'Distilling the knowledge in a neural network', arXiv:1503.02531.

Holm, S. (1979) 'A simple sequentially rejective multiple test procedure', *Scandinavian Journal of Statistics*, 6(2).

Hou, Y. et al. (2024) 'Bridging language and items for retrieval and recommendation', arXiv:2403.03952 (Amazon Reviews'23).

Hu, E. J. et al. (2022) 'LoRA: low-rank adaptation of large language models', *ICLR*.

Järvelin, K. and Kekäläinen, J. (2002) 'Cumulated gain-based evaluation of IR techniques', *ACM Transactions on Information Systems*, 20(4).

Ji, Z. et al. (2023) 'Survey of hallucination in natural language generation', *ACM Computing Surveys*, 55(12).

Kwon, W. et al. (2023) 'Efficient memory management for large language model serving with PagedAttention', *Proceedings of SOSP* (vLLM).

Laban, P. et al. (2022) 'SummaC: re-visiting NLI-based models for inconsistency detection in summarization', *Transactions of the ACL*, 10.

Lewis, P. et al. (2020) 'Retrieval-augmented generation for knowledge-intensive NLP tasks', *NeurIPS*.

McNemar, Q. (1947) 'Note on the sampling error of the difference between correlated proportions or percentages', *Psychometrika*, 12(2).

Min, S. et al. (2023) 'FActScore: fine-grained atomic evaluation of factual precision in long form text generation', *Proceedings of EMNLP*.

Qwen Team (2024) 'Qwen2.5 technical report', arXiv:2412.15115.

Reimers, N. and Gurevych, I. (2019) 'Sentence-BERT: sentence embeddings using Siamese BERT-networks', *Proceedings of EMNLP*.

Robertson, S. and Zaragoza, H. (2009) 'The probabilistic relevance framework: BM25 and beyond', *Foundations and Trends in Information Retrieval*, 3(4).

Thomas, P., Spielman, S., Craswell, N. and Mitra, B. (2024) 'Large language models can accurately predict searcher preferences', *Proceedings of SIGIR*.

Voorhees, E. M. (2000) 'Variations in relevance judgments and the measurement of retrieval effectiveness', *Information Processing & Management*, 36(5).

Wilcoxon, F. (1945) 'Individual comparisons by ranking methods', *Biometrics Bulletin*, 1(6).

Willard, B. T. and Louf, R. (2023) 'Efficient guided generation for large language models', arXiv:2307.09702.

Xie, Z., McAuley, J. and Majumder, B. P. (2022) 'On faithfulness and coherence of language explanations for recommendation systems', arXiv:2209.05409.

Xiao, S. et al. (2023) 'C-Pack: packaged resources to advance general Chinese embedding', arXiv:2309.07597 (BGE models).

Zheng, L. et al. (2023) 'Judging LLM-as-a-judge with MT-Bench and Chatbot Arena', *NeurIPS Datasets and Benchmarks*.

'A comprehensive benchmark of language models on Unicode and romanized Sinhala' (2026), arXiv:2601.14958.

Software: MLX and mlx-lm (Apple ml-explore, github.com/ml-explore); llama.cpp (github.com/ggml-org/llama.cpp); vLLM (github.com/vllm-project/vllm); n8n (n8n.io); WhatsApp Business Platform (developers.facebook.com/docs/whatsapp).

# Appendix A Reproducibility checklist

- **Dependencies listed - yes.** `requirements.txt` lists the packages and `requirements-lock.txt` pins the versions used (for example torch 2.15.0, mlx 0.32.5, mlx-lm 0.32.2, transformers 5.24.1, sentence-transformers 6.3.0, bm25s 0.3.17, fastapi 0.168.3); Python 3.11. The GGUF models need llama.cpp 1.1.0. The only secret is an API key for the comparison system and the judges (`.env.example`); the working system needs none.
- **Hardware specified - yes.** One machine with an Apple M5 Pro chip (6 performance and 12 efficiency CPU cores, 20-core GPU) and 24 GB of unified memory, macOS 26. Training the 0.5B adapter takes about 5 minutes, the 4B adapter under 3 hours.
- **Random seeds - yes.** Seed 42 in the data, training, retrieval and statistics configurations (10,000 bootstrap resamples); local models decode at temperature 0. Cloud outputs cannot be seeded, so all judgments and cloud reader outputs are cached and every table can be recomputed without new calls.
- **Data availability - public, with one exception.** Amazon Reviews'23 Toys & Games (Hou et al., 2024); `scripts/data/run_all.sh` rebuilds `data/amazon/processed/` in about 20 minutes. The repository holds the three request files with gold forms, the annotation records, cached judgments, the reader's training data and the local-context tables (`data/local/processed/`). The exception is the store's catalogue export and conversation exports, which stay outside the repository.
- **Splits defined - yes.** Table 8. Reader: 4,485 training and 498 validation rows (`data/training/extractor_distil_v3`); with local-language rows 5,295 and 586. Requests: `eval/queries/parent_requests.jsonl` (90), `test_requests.jsonl` (120) and `lamaa_requests.jsonl` (90); the two test files are fixed by checksum files.
- **Preprocessing - yes.** Section 3 and `configs/data.yaml`; step by step in notebooks 01 and 03.
- **Hyperparameters - yes.** `configs/*.yaml`. Reader LoRA: rank 16, alpha 32, dropout 0.05, learning rate 2e-4, effective batch 8, 1,000 steps (4B adapter: accepted at 800), maximum sequence 512; inference at most 160 tokens at temperature 0. Writer: at most 120 tokens, one worked example. Verifier threshold 0.5. Retrieval: BM25 k1 1.5, b 0.75; 200 candidates per retriever; RRF k = 60.
- **Trained models - in the repository.** The four fine-tuned adapters (three readers, one writer) are in `models/` with versions and checksums (`models/README.md`); base models are downloaded on first use.
- **Model architecture - cited.** Reader: Qwen2.5-0.5B-Instruct and Qwen3.5-4B, 4-bit, with LoRA (Hu et al., 2022; Dettmers et al., 2023). Writer: Qwen2.5-1.5B-Instruct, 4-bit. Verifier: nli-deberta-v3-small (He et al., 2023). Embeddings: bge-small-en-v1.5 (Xiao et al., 2023). Local model files are pinned by repository revision and SHA-256 in `configs/local_model_pins.yaml`.
- **Scripts and decision rules - yes.** `reproduce.sh` lists the ordered commands behind the development-round results and points to the scripts of the later rounds (`scripts/local/stage_c.sh` for model selection and the held-out set, `scripts/local_data/run_local_study.sh` for the local context); the model-selection rules are in `configs/local_models.yaml` as committed before any screening run; `final2/chat-system/run_chat.sh` starts the working system and `scripts/evaluation/system_eval.py` tests it.

**Known gaps.** The 4B adapter cannot be rebuilt exactly, because its training was resumed once and stopped at 800 of 1,000 steps; the revisions of the embedding model and the verifier are not pinned; uncached cloud calls need an API key and do not reproduce exactly; the development request file has no checksum of its own.

# Appendix B Running and testing the working system

```
uv venv --python 3.11 && uv pip install -r requirements-lock.txt && uv pip install -e .
final2/chat-system/run_chat.sh                     # pre-flight, model server, chat page on http://127.0.0.1:8000
SYSTEM=M_rules_final final2/chat-system/run_chat.sh # the same page with no language model
python scripts/evaluation/system_eval.py --out system_v2   # system test through the API -> results/system_v2/
pytest -q                                          # unit tests, including the chat layer
```

The map from each part of the project to its code, outputs and notebooks is in `final3/README.md`, `final2/README.md` and `docs/methodology.md`.
