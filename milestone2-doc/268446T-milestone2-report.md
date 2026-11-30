```{=typst}
#page(margin: 0pt, numbering: none, footer: none)[
  #set par(justify: false)
  #set text(hyphenate: false)
  #rect(width: 100%, height: 100%, fill: rgb("#1F3A5F"), inset: 0pt)[
    #pad(x: 2.2cm, top: 3.2cm)[
      #text(fill: rgb("#7FD8CC"), size: 11pt, weight: "bold", tracking: 1.5pt)[CS5998 CAPSTONE PROJECT · MILESTONE 2 · TECHNICAL CHECKPOINT REPORT]
      #v(1.1cm)
      #text(fill: white, size: 29pt, weight: "bold")[Evaluation of Small Language Models for Cost-Effective Toy Recommendation on Small-Business Hardware Infrastructure]
      #v(0.7cm)
      #line(length: 5cm, stroke: 3pt + rgb("#0E9F8E"))
      #v(0.7cm)
      #text(fill: rgb("#DCE6F2"), size: 14pt)[A case study for Lamaa World, an online toy store in Sri Lanka: reading parents' WhatsApp requests, finding the right toys and explaining each choice with evidence, on hardware a small business can afford.]
      #v(2.2cm)
      #grid(columns: (1fr, 1fr, 1fr, 1fr), gutter: 10pt,
        ..(
          ("0.656 vs 0.354", "ranking quality (NDCG@10) against keyword search, held-out requests"),
          ("$0 vs $12.32", "cloud fees per 1,000 requests against a large-model service"),
          ("1.6 s vs 4.5 s", "median time per answer against a large-model service"),
          ("1% or less", "of claims shown to parents lack support in the evidence"),
        ).map(t => rect(fill: rgb("#274B77"), radius: 6pt, inset: 11pt, width: 100%, height: 3.5cm)[
          #text(fill: rgb("#7FD8CC"), size: 12.5pt, weight: "bold")[#t.at(0)]
          #v(0.2cm)
          #text(fill: white, size: 8.8pt)[#t.at(1)]
        ])
      )
      #v(2.4cm)
      #text(fill: white, size: 11.5pt)[Student 268446T · Master of Data Science and Artificial Intelligence (MDSAI) \ 30 November 2026]
      #v(0.3cm)
      #text(fill: rgb("#DCE6F2"), size: 9.5pt)[Repository: github.com/ahsancse/mdsai-project-268446T (branch milestone2) \ Benchmark hardware: Apple M5 Pro, 24 GB unified memory · Runtimes: MLX and llama.cpp]
    ]
  ]
]
```

# Summary

Small businesses want the convenience of a chat assistant without paying a large language model (LLM) for every message or sending their customers' messages abroad. This project evaluates how far small language models (SLMs), running on one modest machine, can take over that work for Lamaa World, an online toy store in Sri Lanka whose customers ask for advice on WhatsApp in Sinhala, Singlish and English.

The system reads a parent's message into a preference form with a fine-tuned SLM, retrieves suitable toys with hybrid search and hard filters for age, budget and things to avoid, and explains each recommendation only from product facts and customer reviews, with checks that fall back to a safe template. It was built and evaluated end to end on two datasets: an engineered subset of Amazon Reviews'23 Toys & Games (33,952 products, 648,752 reviews) and a Lamaa World local-context dataset (598 products, 10,410 reviews in Singlish, English and Sinhala).

**Main results.**

- **Better recommendations than the baselines.** On 120 held-out requests the SLM pipeline reached NDCG@10 0.656, against 0.354 for keyword search and 0.536 for a hand-written rule system; with a fine-tuned 4B reader it reached 0.689, with no significant difference from a large cloud model (0.719).
- **No cloud fees and faster answers.** The SLM pipeline answers in about 1.6 s at the median with no cloud call; the large-model version takes about 4.5 s and costs $11.45 to $13.46 per 1,000 requests.
- **Trustworthy explanations.** At most 1.0% of the claims shown to parents on the Amazon data lacked support in the evidence, because every model text passes three checks before it is shown.
- **Fits small-business hardware.** The selected models take 5.99 GB of memory; the whole study, including fine-tuning, ran on one machine with an Apple M5 Pro chip and 24 GB of memory.
- **Sri Lankan context.** Retraining the reader with 810 Sinhala and Singlish rows raised its reading score from 0.574 to 0.691; the 4B reader lifted ranking to NDCG@10 0.556. Local-language requests remain the main area for improvement before launch.

The model training, fine-tuning, selection, validation and evaluation are complete. Serving the selected models on a cloud virtual machine and connecting them to WhatsApp through an n8n workflow is the planned next step (Sections 4.6 and 11).

**Milestone 2 deliverables.**

| Deliverable | Where |
|:----------------------------|:------------------------------------------------------------------------|
| Data preprocessing completed | `notebooks/01_amazon_data_engineering.ipynb`, `notebooks/03_lamaa_data_engineering.ipynb`; `scripts/data/`, `scripts/local_data/`; Section 3 |
| Exploratory data analysis | `notebooks/02_amazon_eda.ipynb`, `notebooks/04_lamaa_eda.ipynb`; Sections 3.2 and 3.4 |
| Baseline and improved method | keyword baseline, rules, SLM pipeline, large-model reference; `notebooks/05_results_baseline_vs_improved.ipynb`; Sections 6 to 8 |
| System architecture diagrams | `architecture/` (six diagrams); Sections 1, 3, 4 and 5 |
| Code and system link | <https://github.com/ahsancse/mdsai-project-268446T> (branch `milestone2`); demo app `app/streamlit_app.py` |
| Demo video (6 minutes) | `milestone2-doc/268446T-milestone2-demo-video.mp4` |

# 1 Introduction – Problem and Objectives

## 1.1 The business problem

Lamaa World (<https://lamaaworld.lk>) is the author's own online toy store in Sri Lanka. Most of its customers do not browse a web shop: they send a WhatsApp message such as "my son is 5 and loves cars, something he can learn from, under Rs 5,000, nothing with small parts", often in Singlish (Sinhala typed in Latin letters) or in Sinhala script, and staff answer by hand. In one month of the store's conversation exports there are 605 conversations and 7,193 messages, of which 5,275 were written by staff. Answering is slow outside working hours, it depends on what the staff member remembers of the catalogue, and it does not scale with advertising campaigns.

Two obvious remedies fall short (Figure 1). Web-shop filters understand only a category and a price slider, so the meaning of a request is lost. A chatbot built on a large cloud model keeps the meaning, but every message is paid for by the token, every customer message leaves the business, and nothing checks whether the answer states a true age range or safety property. For a toy store the last point matters most: a wrong "safe for a one-year-old" is the most harmful error the assistant can make.

![The business problem and the proposed solution: a small-language-model recommendation service on the store's own modest hardware](../architecture/01_business_problem_and_solution.png){width=100%}

## 1.2 The idea: small models on small-business hardware

The project tests a simple proposition: **a small business can keep most of the work of an LLM assistant on hardware it already has or can rent cheaply, and pay a large model only where it is worth its price.** A small model, fine-tuned for one narrow job, reads the request; conventional retrieval finds the toys; rules select the evidence; and a second small model writes the explanation behind automatic checks.

The hardware used in this study is deliberately a benchmark for what a small business can run: one machine with an Apple M5 Pro chip (6 performance and 12 efficiency CPU cores, 20-core GPU) and 24 GB of unified memory, the class of machine a small business already owns or can rent as one small virtual machine (VM). All training, fine-tuning and evaluation of the small models ran on it.

## 1.3 Objectives and research questions

The objectives are (1) to engineer a research dataset and a local-context dataset for toy recommendation, (2) to build a complete SLM recommendation pipeline with a baseline and improved versions, (3) to measure how it compares with a large-model version in quality, trust, speed and cost, (4) to select and validate the best small models for the benchmark hardware, and (5) to define the deployment architecture for the store's WhatsApp channel. Six research questions (RQs) make these measurable (Table 1).

**Table 1.** Research questions, main measures and where each is answered.

| RQ | Question | Main measures | Section |
|:------|:--------------------------------------------|:------------------------------------|:----------|
| RQ1 | Does the small model read a parent's request (age, interests, budget) as accurately as a large model? | Accuracy of each form field; interests F1 | 7.1, 7.6 |
| RQ2 | Does the pipeline find the right toys at least as well as keyword search and the large-model version? | NDCG@10, Recall@10, constraint violations in the top 10 | 7.2, 7.6 |
| RQ3 | Does writing only from real evidence reduce untrue claims? | Share of unsupported claims; share of explanations shown as model text | 7.3, 7.4 |
| RQ4 | How much smaller are token use, waiting time and cost? | Tokens, median and 95th-percentile latency, cloud fee per 1,000 requests | 7.5 |
| RQ5 | Can a newer open-weight model of at most 4B parameters, quantised and run locally, close the gap to the cloud model? | Reader and writer quality, latency, memory | 8.1 to 8.4 |
| RQ6 | Does the approach carry over to Sinhala, Singlish and Sri Lankan English on a local catalogue, and what does it take to adapt the reader? | Reading accuracy by language; ranking on the local-context dataset | 8.5 |

## 1.4 What was delivered

1. **Two engineered datasets**: the Amazon research dataset (33,952 children's products, 648,752 reviews) and the Lamaa World local-context dataset (598 products, 10,410 reviews), each with a data-engineering notebook and an exploratory-analysis notebook.
2. **A working recommendation pipeline** with four comparable systems: a keyword baseline, a rule-based system, the SLM pipeline and a large-model reference.
3. **A training and fine-tuning pipeline** for the request reader: training-data generation by distillation, LoRA fine-tuning of a 0.5B and a 4B model, selection under decision rules fixed in advance, and a quantisation check.
4. **A three-set evaluation**: 90 development requests, 120 held-out test requests and 90 local-context requests, with confidence intervals and paired tests.
5. **A deployment design** for AWS EC2 with vLLM, an n8n workflow and the WhatsApp Business webhook, to be implemented next.

# 2 Background and Related Work

**Small language models and fine-tuning.** Open-weight model families such as Qwen2.5 (Qwen Team, 2024) include instruction-tuned models from 0.5 billion parameters (0.5B) under permissive licences. Low-rank adaptation (LoRA) trains small low-rank updates on frozen weights (Hu et al., 2022), and QLoRA shows that this works on 4-bit quantised weights (Dettmers et al., 2023), which is what makes fine-tuning possible on a 24 GB machine. Knowledge distillation trains a small student to imitate a larger teacher (Hinton et al., 2015); here it takes a data-level form, in which a large model writes and labels realistic parent messages offline and the small model learns from them.

**Serving small models.** Three runtimes matter for this project. MLX and mlx-lm (Apple ml-explore) run and fine-tune models on Apple silicon; llama.cpp (ggml-org) runs 4-bit GGUF files on CPU or GPU and can constrain the output to a JSON schema (Willard and Louf, 2023); and vLLM (Kwon et al., 2023) is a serving engine with an OpenAI-compatible interface that is widely used on cloud VMs. All three expose the same chat interface, so the pipeline's model client does not depend on the runtime. At the store's load of tens to low hundreds of conversations per day, single-request latency and memory matter more than batch throughput.

**Retrieval.** BM25 weights query terms that are rare in the collection (Robertson and Zaragoza, 2009) but matches words, not meaning. Dense retrieval compares embeddings of the query and the documents (Reimers and Gurevych, 2019), here with bge-small-en-v1.5 (Xiao et al., 2023). Reciprocal rank fusion (RRF) merges ranked lists without training (Cormack et al., 2009).

**Grounding and verification.** Retrieval-augmented generation conditions a generator on retrieved passages (Lewis et al., 2020), yet models still state things the passages do not support (Ji et al., 2023). Following FActScore (Min et al., 2023), honesty is measured here by splitting each explanation into atomic claims and checking each against the evidence. Natural language inference (NLI) models offer a cheap check at request time (Laban et al., 2022); the pipeline's verifier is such a model, built on DeBERTaV3 (He et al., 2023).

**Evaluation.** NDCG rewards relevant items near the top of a list (Järvelin and Kekäläinen, 2002). Relevance is judged on a pool of every system's top results, because unjudged items distort measures (Buckley and Voorhees, 2004), and conclusions rest on paired differences, which are stable under assessor disagreement (Voorhees, 2000). LLM judges can approach human agreement on relevance (Thomas et al., 2024), with known biases (Zheng et al., 2023; Faggioli et al., 2023), so the judge used here was audited (Section 5.4).

**Conversational commerce.** WhatsApp is the main sales channel of many small retailers in South Asia. The WhatsApp Business Platform delivers each incoming message to a webhook, and low-code workflow tools such as n8n connect that webhook to business systems. The contribution of this project is the data-science core behind such a workflow: a recommendation service that is cheap enough, fast enough and trustworthy enough to answer in the store's name.

# 3 Data and Evaluation Sets

Both datasets pass through the same engineering stages (Figure 2): ingest, clean, enrich, filter, freeze, explore and index. Every threshold lives in `configs/data.yaml`, the random seed is 42, and each dataset has one notebook for the engineering steps and one for the exploratory data analysis (EDA).

![Data engineering pipeline for the Amazon research dataset and the Lamaa World local-context dataset](../architecture/02_data_engineering_pipeline.png){width=100%}

## 3.1 Amazon research dataset: source and engineering

**Source.** Amazon Reviews'23, released for research by the McAuley Lab (Hou et al., 2024). Its Toys_and_Games category holds 16.3 million reviews on about 890 thousand products. Three files are used: the official 5-core benchmark interactions (3.86 million rows in which every user and item has at least five interactions), the product metadata and the raw review text, which is streamed and never stored in full.

**Engineering steps** (`scripts/data/01-06`, shown step by step in `notebooks/01_amazon_data_engineering.ipynb`; Table 2).

**Table 2.** Engineering funnel of the Amazon research dataset (`data/amazon/processed/stats.json`).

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

## 3.2 Amazon dataset: exploratory analysis

The EDA notebook (`notebooks/02_amazon_eda.ipynb`, 15 figures) covers the funnel, product attributes, reviews, users and the store-category mapping. Figure 3 shows six of its views.

![Amazon research dataset: ratings, reviews per product, review length, reviews per year, interactions per user and price](../docs/data/figures/overview.png){width=92%}

Four findings shaped the system design:

- **Age excludes well but targets poorly.** Every product has a minimum age, but 39.7% state exactly three years and 50.9% have no maximum. Age is therefore a hard filter that is never relaxed, not a ranking signal.
- **A quarter of the products have no price** (26.9%). Unknown prices pass the budget filter, and their share in the top 10 is measured; prices are converted at Rs 300 per US dollar.
- **Ratings are skewed** (67.4% five-star) and evidence depth is uniform (15 to 20 reviews), so ranking uses the request and the product content, not ratings or user histories.
- **The battery field is almost always missing** (99.8%), so "no batteries" is checked against the product text.

## 3.3 Lamaa World local-context dataset: sources and engineering

The second dataset puts the same study in the store's own context: its products, its prices in rupees and its customers' languages. The dataset is modelled on the store's product catalogue and on the language of its customer conversations; the conversations themselves are not part of the dataset. It has exactly the tables and columns of the Amazon research dataset, so every script and every system runs on it unchanged (`TOYREC_DATASET=local`).

**Sources.** (a) The store's product catalogue export from its inventory system: product names, categories and prices in rupees. (b) The store's WhatsApp conversation exports for one month: 605 conversations and 7,193 messages.

**Engineering steps** (`scripts/lamaa/01_parse_chats.py`, `scripts/local_data/build_local_dataset.py`, shown in `notebooks/03_lamaa_data_engineering.ipynb`; Table 3).

**Table 3.** Engineering steps of the Lamaa World local-context dataset.

| Step | What is done | Output |
|:------------------|:------------------------------------------------------|:----------------------------|
| 1 Parse conversations | Read the exports; separate staff and customer messages; drop media and advertising openers | 1,918 customer messages; 1,209 with content |
| 2 Anonymise | Replace phone numbers, dates, amounts and order details with tokens; all later steps use counts only | anonymised working files, kept outside the repository |
| 3 Language profile | Script and language shares, message length, words and word pairs used in many conversations | `data/local/style_profile.json` |
| 4 Clean the catalogue | Normalise names and prices; map store categories to the 17 subcategories of the Amazon taxonomy | 118 store products |
| 5 Enrich and extend | Model the attributes the export lacks (age range, features, description, pieces, batteries); extend the catalogue to the range of a Sri Lankan toy retailer over subcategory, age and price bands | 598 products |
| 6 Review table | Model 15 to 20 reviews per product in the customers' language mix, with the rating shares of the Amazon dataset | 10,410 reviews |
| 7 Validate and freeze | Schema identical to the Amazon tables; checks on nulls, duplicates, ranges and language shares; statistics file | `data/local/processed/` |

The language profile is the key output of steps 1 to 3: 87% of customer messages are typed in Latin letters (Singlish or English), 7% in Sinhala script and 3% mix the two; the median message has three words. This is very different from the long English requests of the Amazon setting, and it is why RQ6 exists.

## 3.4 Local-context dataset: exploratory analysis

The EDA notebook (`notebooks/04_lamaa_eda.ipynb`) mirrors the Amazon one. The catalogue covers 17 subcategories, led by tricycles, scooters and ride-ons (61 products), preschool toys (50) and baby and toddler toys (48). Prices range from Rs 30 to Rs 119,000 with a median of Rs 3,875; every product has a price and an age range, and 492 of the 598 are in stock. Reviews are short (median 98 characters) and follow the customers' languages: 54% Singlish, 35% English, 7% Sinhala script and 3% mixed (Figure 4).

```{=typst}
#figure(
  grid(columns: (1.3fr, 1fr), gutter: 12pt, align: horizon,
    image("docs/data/figures/local/local_language_mix.png", width: 100%),
    image("docs/data/figures/local/local_vs_amazon.png", width: 100%)),
  caption: [Lamaa World local-context dataset: language of the reviews, overall and by subcategory (left), and comparison with the Amazon research dataset on ratings, reviews per product, minimum age and price band (right)]
)
```

Compared with the Amazon dataset, the local one is smaller, complete in price and age, and multilingual. The first two properties make filtering easier; the third is the real test for a pipeline whose reader, embedding model and verifier were all built for English.

## 3.5 Training data for the request reader

The reader is trained on pairs of a request and a filled preference form (`data/training/`). Template requests composed from catalogue products did not transfer to real phrasing, so a large model (Claude Sonnet 5.5) was used offline as a teacher: it wrote 1,997 realistic parent messages, each seeded by a random catalogue product, and labelled them. The final set has 4,485 training rows and 498 validation rows; for the Sri Lankan context a further 810 rows rewritten in Sinhala script and Singlish (and 88 validation rows) were added. Every training-data script drops rows that share wording with an evaluation request, so the evaluation stays clean. Building the training data cost $9.03 in API fees, a one-off cost.

## 3.6 Evaluation sets

One rule governs the splits: nothing used to choose a model or a rule is used to report its final quality (Table 4).

**Table 4.** Data splits and their roles.

| Split | Size | Role |
|:--------------------------|:----------------------------------|:----------------------------------------|
| Reader training | 4,485 request-form pairs | fits the small reader (LoRA) |
| Reader validation | 498 pairs | screening of candidate models |
| Development requests | 90 | every development round |
| Held-out test requests | 120 | final comparison; each system run once |
| Local-context requests | 90 (40 Singlish, 30 Sinhala script, 20 English) | reading and ranking in the customers' languages |
| Reader training, local languages | 4,485 + 810 rows | retrains the reader for Sinhala and Singlish |

Each request has a gold preference form. The held-out and local-context sets were written from seeded scenario grids, annotated twice by independent annotators with a third, blinded adjudicator for disagreements, and frozen by checksum before any system was run on them. On the held-out set the two annotators agreed on age and budget for 99.2% of requests and on product type for 85.8% (Cohen's kappa 0.78). The author then checked a stratified sample of 100 forms by hand and judged 98 fully correct. The held-out set is harder by design: its requests are longer (median 36 words against 11) and 53 of the 120 state something to avoid.

# 4 System Design and Architecture

## 4.1 Design principles

Three principles guide the design. **Language models do the language work only**: one reads the request and one phrases the explanation, while conventional code applies the constraints, ranks the toys and chooses the evidence. **Every answer must be traceable to evidence**: an explanation may use only product facts and review sentences that the system selected. **Every component can fail safely**: if a model output is invalid or fails a check, the system falls back to a simpler answer instead of stopping. All variants are named systems on one code path (`src/toyrec/systems.py`), with tunable values in `configs/*.yaml`.

## 4.2 Inference pipeline: from a WhatsApp message to a reply

Figure 5 follows one message through the pipeline.

![Inference pipeline for one WhatsApp message: reader, retrieval and filters, evidence selection, writer and checks](../architecture/04_whatsapp_inference_pipeline.png){width=100%}

**Reading the request.** The reader turns the message into a preference form with five fields: the child's age, the maximum budget in rupees, interests, product type and things to avoid. It is Qwen2.5-0.5B-Instruct (4-bit) with a rank-16 LoRA adapter; it receives a one-line instruction and the request, about 37 input tokens. Output that fails the form's schema goes to a rule-based reader, and range guards catch implausible ages or budgets.

**Finding toys.** BM25 and a dense index (bge-small-en-v1.5) each propose up to 200 candidates, fused with RRF (k = 60); the form's interests and product type extend the query. Hard filters then remove candidates that break the form: the child's age must lie in the product's range, the price must not exceed the budget, and avoid terms are matched in the product text with negation handling ("no small parts" is not a hit). If fewer than ten candidates survive, avoid and then budget are relaxed, never age.

**Selecting evidence.** For each of the top three toys the system collects the facts (title, category, age range, price, rating) and up to three review sentences, labelled [R1] to [R3], ranked by their overlap with the request.

**Writing and checking.** The writer (Qwen2.5-1.5B-Instruct, 4-bit) receives the request and the evidence and writes two or three sentences that cite the reviews. Its text is shown only if it passes three checks:

- **G0 rule check:** every number appears in the evidence; a money amount is the listed price; an age stated for the product lies in its range; at least one valid review citation.
- **G1 constraint-claim rule:** a claim such as "no small parts", "needs no batteries", "quiet" or "safe" must itself appear in the evidence.
- **G2 NLI verifier:** a local entailment model (nli-deberta-v3-small) must find every sentence supported by the evidence.

If any check fails, the parent sees a template built from the same facts and the first review quote, which is grounded by construction.

## 4.3 Worked example

Figure 6 shows a recorded run of the selected pipeline on a held-out request, "Grandson 7, mad about dinosaurs. 5k max. What figures do you have?". The fine-tuned reader fills the form correctly, including the budget written as "5k"; retrieval and the filters return three dinosaur figure sets for ages three and up within the budget; and the writer drafts an explanation for each. The verifier rejects the first draft because "perfect for a 7-year-old" is not supported by the evidence, and the rule check rejects the second because it states the parent's budget as the toy's price, so the parent is shown the evidence template instead. The whole answer took 2.31 s with no cloud tokens. The example shows the design at work: the model proposes, the checks decide.

![Worked example: recorded output of the selected pipeline for one held-out request, shown in a mock-up of the target WhatsApp interface](assets/demo_english.png){width=100%}

## 4.4 Model training and fine-tuning pipeline

Figure 7 shows how the reader is produced. The pipeline has four stages, all implemented and run in this project.

![Model training and fine-tuning pipeline: training data, LoRA fine-tuning, model selection and validation](../architecture/03_model_training_and_finetuning_pipeline.png){width=100%}

1. **Training data** (`scripts/training_data/`): templates, paraphrases, teacher-written and teacher-labelled requests, relabelling with the final label guide, Sinhala and Singlish rewrites, and a leakage check against every evaluation request.
2. **Fine-tuning** (`scripts/training/train_extractor.py`): LoRA with rank 16, alpha 32, learning rate 2e-4 and 1,000 optimiser steps on the 4-bit base model with MLX. The 0.5B reader trains in about five minutes; the 4B reader needs micro-batches of one with eight accumulation steps and gradient checkpointing to stay inside 24 GB, and takes under three hours.
3. **Selection** (`scripts/evaluation/local_screen.py`, `round6_decide.py`): candidates are screened on development rows; eligibility (valid JSON, latency, memory) and adoption rules were fixed in `configs/local_models.yaml` before any candidate was run; a quantisation check compares 4-bit with 8-bit weights.
4. **Validation** (`scripts/evaluation/run_eval.py`): the selected models are run once on the held-out and local-context requests.

## 4.5 Running models safely on small hardware

Running several models on one 24 GB machine needs discipline, and the project encodes it in code (`scripts/local/preflight.py`, `src/toyrec/local_monitor.py`). A pre-flight check runs before every model start (power, temperature, free memory for the model's estimated footprint), and a monitor samples memory, swap, power and temperature every second and stops a run that leaves its budget. Model servers listen only on the machine's own address, one request at a time. Every model file is pinned to a repository revision and verified by checksum. This is the operating practice a small business would need on its own machine, and it kept the benchmark machine stable through every run.

## 4.6 Target deployment: AWS EC2, vLLM and WhatsApp through n8n

The evaluated pipeline is designed to be served as an API. Figure 8 shows the target deployment; the teal parts are implemented and evaluated, the amber parts are the next step.

![Target deployment: WhatsApp Business webhook, n8n workflow, recommendation API and vLLM model serving on AWS EC2](../architecture/05_deployment_aws_vllm_n8n.png){width=100%}

- **WhatsApp Business Platform.** Each incoming customer message is delivered to a webhook.
- **n8n workflow.** Receives the webhook, keeps the conversation context, calls the recommendation API, formats the reply (three toys with reasons and links) and sends it back; messages about orders, delivery or complaints, and low-confidence cases, are handed to staff.
- **Recommendation API.** A thin REST service around the pipeline's `recommend` function: reader, retrieval, filters, evidence selection, writer and checks.
- **Model serving.** vLLM on a CPU instance of AWS EC2 serves the fine-tuned reader and the writer behind an OpenAI-compatible endpoint. The pipeline's model client (`src/toyrec/local_llm.py`) already speaks this interface to llama.cpp and MLX servers, so the runtime is a configuration choice; llama.cpp is the validated fallback.
- **Catalogue sync.** A scheduled export from the store's inventory system refreshes products, prices and stock, and the indexes are rebuilt.

The memory measured in this study (5.99 GB for the selected models, on a 24 GB benchmark machine) sizes the instance: a general-purpose CPU instance with 16 to 32 GB of memory. Latency on that instance will be benchmarked as the first deployment task.

# 5 Evaluation Methodology

Figure 9 summarises the evaluation design: three request sets, four systems, four groups of measures and paired statistics.

![Evaluation methodology: request sets, systems compared, measures, judging and statistics](../architecture/06_evaluation_methodology.png){width=100%}

## 5.1 Systems compared

The four systems share the catalogue, the indexes, the evidence selection and the template; they differ in reader, retrieval set-up and writer (Table 5). The rule-based system shows what the pipeline achieves with no language model at all, and the large-model version is the reference a business would otherwise pay for.

**Table 5.** The systems compared.

| System | Reader | Retrieval and filters | Explanations |
|:--------------------|:------------------------|:------------------------------|:--------------------------|
| Keyword baseline | rule reader for the age and budget filters | BM25 on the raw request; age and budget filters | template |
| Rules + template | rule reader | hybrid retrieval with the query from the form; age, budget and avoid filters | template |
| **SLM pipeline** | Qwen2.5-0.5B with LoRA (later also Qwen3.5-4B with LoRA) | as above | Qwen2.5-1.5B writer; checks G0 to G2; template fallback |
| Large-model reference | Claude Sonnet 5.5 | as above | Claude Sonnet 5.5 writer; checks G0 and G1; template fallback |

## 5.2 Measures

- **Reading (RQ1):** accuracy of age, budget, product type and avoid; a soft F1 for interests; and the reading score `form_score5`, the mean of the five.
- **Ranking (RQ2):** NDCG@10, Recall@10, and violations@10, the share of top-10 products that break the gold age, budget or avoid constraint.
- **Trust (RQ3):** the share of unsupported claims in the writer's raw text and in what the parent is shown, and the share of explanations shown in the model's own words (coverage).
- **Cost (RQ4):** tokens, median (p50) and 95th-percentile (p95) latency per request, and cloud fee per 1,000 requests at list prices.

## 5.3 Judging relevance and claims

A large model (Claude Opus 5.5) grades relevance. The top 10 products of every system for every request form one pool, and each pooled pair is graded once: 2 for a good fit, 1 for a partial fit, 0 otherwise. Grades are cached, and earlier systems are re-scored whenever the pool grows. For trust, the judge receives each explanation with exactly the evidence its writer saw, splits it into atomic claims and labels each supported or unsupported.

## 5.4 Statistics and quality checks

The request is the unit of analysis. Confidence intervals (CIs) are 95% percentile bootstrap intervals from 10,000 resamples (Efron and Tibshirani, 1993). Paired comparisons report the mean difference with a paired bootstrap CI and a Wilcoxon signed-rank test (Wilcoxon, 1945); per-field reading is compared with an exact McNemar test (McNemar, 1947); the two confirmatory tests of the model-selection study are Holm-corrected (Holm, 1979).

Four checks support the numbers. A blind audit of 120 judged pairs by two independent annotators found a weighted kappa of 0.862 between the judge and their consensus. A test-retest of 487 claim judgments gave the same verdict in 93.4% of cases. The test sets were double-annotated, frozen by checksum and spot-checked by the author (98 of 100 forms correct). And each run records its commit, models and prompt versions (`run_meta.json`), with 630 unit tests on the pipeline code.

# 6 Iterative Development

The system was developed in evaluate-analyse-improve rounds, each with a hypothesis, one main change, results with CIs and a decision (`docs/iterations/round_1.md` to `round_7.md`). Table 6 summarises the path from the baseline to the selected pipeline.

**Table 6.** Development rounds: from the keyword baseline to the selected SLM pipeline.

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

![Round 3: what improved the small reader was realistic training data, not model size](../results/figures/slm_iterations.png){width=92%}

Three lessons stand out (Figure 10).

- **Data, not size.** A 0.5B reader trained on template data scored below hand-written rules, and a model three times larger on the same data gained nothing. Realistic messages written and labelled by a large model closed most of the gap at a one-off cost of a few dollars.
- **Simple ranking is enough.** A hand-tuned visible score changed NDCG@10 by less than 0.01 and amplified reading errors, so the final systems rank by fused retrieval rank after the hard filters.
- **Evidence alone does not make a small writer honest.** Evidence cut the large model's unsupported claims from 38.5% to 0.7%, but the 1.5B writer's only from 35.8% to 24.7%. The constraint-claim rule and the NLI verifier brought what parents see to about 1%.

# 7 Results on Amazon Data (RQ1–RQ4)

Sections 7.1 to 7.5 report the four systems on the 90 development requests; Section 7.6 reports the held-out test set. Square brackets give 95% CIs. Figure 11 gives the headline comparison on all three request sets.

![NDCG@10 with 95% confidence intervals for the baseline, the improved systems and the large-model reference on the three request sets](../results/figures/three_sets_ndcg.png){width=100%}

## 7.1 RQ1: Reading the request

**Table 7.** Reading accuracy on the 90 development requests.

| Reader | Field accuracy | Age | Budget | Type | Avoid | Interests F1 |
|:------------------------------|----------------:|---------:|----------:|---------:|---------:|-----------------:|
| Rule reader | 0.900 | 0.933 | 1.000 | 0.722 | 0.944 | 0.386 |
| Small model (0.5B, fine-tuned) | 0.903 | 0.956 | 1.000 | 0.678 | 0.978 | 0.589 |
| Large model | 0.969 | 1.000 | 1.000 | 0.878 | 1.000 | 0.911 |

The small reader reads age, budget and avoid constraints almost as well as the large model (Table 7). Its gaps are product type (0.678 against 0.878) and interests (F1 0.589 against 0.911), the two fields that need the most world knowledge. On these development requests it is level with the rule reader; Section 7.6 shows that this understates it.

## 7.2 RQ2: Finding the right toys

**Table 8.** Recommendation quality on the 90 development requests.

| System | NDCG@10 | Recall@10 | P@10 | Violations@10 |
|:--------------------------|:------------------------|-------------:|----------:|:------------------------|
| Keyword baseline | 0.619 [0.562, 0.676] | 0.334 | 0.766 | 0.070 [0.036, 0.110] |
| Rules + template | 0.735 [0.688, 0.780] | 0.396 | 0.898 | 0.036 [0.009, 0.069] |
| SLM pipeline | 0.745 [0.702, 0.786] | 0.394 | 0.896 | 0.021 [0.003, 0.050] |
| Large-model reference | 0.805 [0.769, 0.839] | 0.418 | 0.944 | 0.010 [0.000, 0.030] |

The SLM pipeline ranks far better than the keyword baseline: NDCG@10 0.745 against 0.619, a paired gain of +0.126 [+0.082, +0.169] (p < 0.0001), and its top 10 breaks fewer stated constraints (2.1% against 7.0%). The large-model reference is ahead by +0.060 [+0.038, +0.084]. An error analysis locates that gap in reading, not retrieval: with the gold form the same retrieval reaches 0.792, with no significant difference from the large model, and swapping only the interests between the two readers moves NDCG@10 by about 0.035, so interests explain a little over half of the gap.

## 7.3 RQ3: Trustworthy explanations

**Table 9.** Unsupported claims in the explanations (270 per system). "Raw" is the writer's text before the checks; "shown" is what the parent sees.

| System | Variant | Claims unsupported | Explanations with any unsupported claim | Template shown |
|:--------------------------|:----------|------------------:|------------------------------:|----------------:|
| SLM pipeline | raw | 24.1% | 73.7% | - |
| SLM pipeline | **shown** | **1.0%** | 3.7% | 93.0% |
| Large-model reference | raw | 1.0% | 5.6% | - |
| Large-model reference | shown | 1.0% | 5.2% | 14.1% |

What parents see is equally trustworthy in both systems: 1.0% of shown claims are unsupported (13 of 1,243 for the SLM pipeline, 14 of 1,466 for the reference; Table 9). The two systems get there differently. The large writer is accurate on its own. The small writer is not (24.1% of its raw claims are unsupported), so the checks replace most of its text with the evidence template: its own words are shown in 7.0% of explanations, against 85.9% for the large model.

![Unsupported claims by writer: without evidence, with evidence (raw text) and as shown to the parent after the checks](../results/figures/grounding.png){width=88%}

Figure 12 shows the same pattern for every writer tried: evidence is necessary for all of them, sufficient only for the large one, and the checks close the remaining gap for the small ones.

## 7.4 What the checks buy: risk and coverage

![Risk-coverage curves of three writers as the verifier threshold is swept](../results/figures/risk_coverage.png){width=80%}

Figure 13 plots, for three writers, the share of unsupported claims in the model's own text against the share of explanations shown as model text. For the 1.5B writer, the rule checks alone give 55.2% coverage with 16.3% risk; adding the verifier gives 7.0% coverage with 11.5% risk, and a pooled rate of 1.0% because the template replaces the rest. The practical reading for the business is clear: with today's small writers, the safe configuration is the trust-first one, in which the evidence template carries most answers and the model's own wording is a bonus. A pooled unsupported-claim rate should always be reported together with its coverage.

## 7.5 RQ4: Tokens, latency and cost

**Table 10.** Tokens, latency and cloud fee per request (reading plus three explanations), development requests.

| System | Cloud tokens in / out | Local tokens in / out | Latency p50 / p95 (s) | Cloud fee per 1,000 requests |
|:------------------------|-------------------:|-------------------:|-------------------:|-------------------:|
| Keyword baseline | 0 / 0 | 0 / 0 | 0.01 / 0.01 | $0.00 |
| Rules + template | 0 / 0 | 0 / 0 | 0.02 / 0.05 | $0.00 |
| SLM pipeline | 0 / 0 | 1,254 / 285 | 1.46 / 1.68 | $0.00 |
| Large-model reference | 3,084 / 528 | 0 / 0 | 4.17 / 10.27 | $11.45 |

To read a request the small model uses 37 input tokens against 1,412 for the large model, 38 times fewer, because the fine-tuned model has learned the labelling instructions that the large model must be sent with every request. Over the whole request the SLM pipeline uses 1,539 local tokens and no cloud tokens; the reference uses 3,612 paid tokens. The SLM pipeline answers in 1.46 s at the median and 1.68 s at p95, against 4.17 s and 10.27 s (Table 10; Figure 14 shows the held-out requests).

![Cloud fee per 1,000 requests and median time per request on the held-out requests](../results/figures/cost_latency_heldout.png){width=100%}

## 7.6 Held-out test set

Every system was run once on the 120 held-out requests and scored on one judged pool (Table 11).

**Table 11.** Held-out test set (120 requests). "Violations" is violations@10; "reading" is `form_score5`; "own text" is the share of explanations shown in the model's own words.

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
- **The 4B reader closes most of it.** With the fine-tuned Qwen3.5-4B reader the pipeline reaches 0.689 and shows no significant NDCG@10 difference from the large-model reference (-0.030 [-0.062, +0.000]), with 4.6% constraint violations against 8.7%.

The trust profile repeats: 0.3% of the claims shown by the SLM pipeline are unsupported, with the template carrying nearly all explanations.

# 8 Local Models and Sri Lankan Context (RQ5–RQ6)

## 8.1 Candidate models and feasibility on the benchmark hardware

RQ5 asks whether newer open-weight models of at most 4B parameters can improve the pipeline on the same hardware. The candidates were Qwen3.5 at 0.8B, 2B and 4B, Granite 4.2 3B, LFM3 1.7B and NuExtract 2.0 2B (a model trained for structured extraction), served with llama.cpp (4-bit GGUF, optional JSON grammar) and MLX (4-bit, LoRA training). The decision rules were committed before any candidate was run.

All six candidates loaded and answered on the benchmark machine. Peak GPU memory stayed at or below 5.85 GB and the GPU below 54 °C; generation speed ranged from 236 tokens per second (0.8B) to 72 (4B), and a reading request took 0.24 to 0.69 s on average. A 9B model did not pass the memory pre-flight check, which sets the practical ceiling for this class of machine: a 4B model beside a 1.5B one.

## 8.2 Reader selection and fine-tuning

Each candidate read the 498 validation rows (Table 12, Figure 15).

**Table 12.** Readers on the 498 development rows: each model's best eligible run.

<!-- R6:reader_m2 -->
| Reader | Condition (best eligible) | JSON-valid | form_score5 [95% CI] | p95 s | Decision |
|:-----------------------------|:------------------------|----------:|-------------------:|------:|:-----------|
| Qwen3.5-4B | LoRA (MLX) | 99.6% | 0.966 [0.959, 0.973] | 0.91 | chosen |
| M2 reader (Qwen2.5-0.5B + LoRA) | in-process (as deployed) | 98.0% | 0.953 [0.943, 0.962] | 0.25 | M2 baseline |
| Granite-4.2-3B | few-shot + JSON grammar | 99.8% | 0.867 [0.855, 0.879] | 0.64 | eligible |
| Qwen3.5-2B | few-shot + JSON grammar | 100.0% | 0.841 [0.829, 0.853] | 0.33 | eligible |
| NuExtract-2.0-2B | own template + grammar | 100.0% | 0.826 [0.812, 0.840] | 0.28 | eligible |
| LFM3-1.7B | few-shot + JSON grammar | 100.0% | 0.819 [0.805, 0.832] | 0.32 | eligible |
| Qwen3.5-0.8B | few-shot + JSON grammar | 100.0% | 0.734 [0.719, 0.748] | 0.21 | eligible |
<!-- /R6:reader_m2 -->

![Reading quality against latency of local readers on the development rows](../results/figures/round6_readers.png){width=72%}

Two findings guide model choice for a small business. **Fine-tuning beats prompting on the task's own data**: no prompted model reached the fine-tuned 0.5B reader (best prompted 0.904 against 0.953), and the fine-tuned Qwen3.5-4B was best of all at 0.966 [0.959, 0.973], with valid JSON on 99.6% of rows and a p95 latency of 0.91 s. **Constrained decoding buys validity, not accuracy**: with the JSON grammar 99.8 to 100% of outputs were valid forms, against 59 to 99% without it.

**Quantisation check.** For Qwen3.5-2B the 4-bit file scored 0.841 against 0.837 for the 8-bit file (difference +0.004 [-0.006, +0.014]) and was faster (p95 0.33 s against 0.44 s). Four-bit weights are therefore the right choice on this hardware: half the memory at no measurable loss.

## 8.3 Writer selection

Four writers were screened on 60 development requests through all three checks. Qwen3.5-2B showed its own text in 3.9% of explanations, the current 1.5B writer in 3.3%, LFM3-1.7B and Qwen3.5-0.8B in 1.7% each. Newer small writers did not pass the checks more often, so the writer was not replaced.

## 8.4 Decision and confirmation

**Table 13.** Final run on the 90 development requests: the four systems, the two Qwen3.5-4B readers and the two pipelines with one new component.

<!-- R6:stage_c_m2 -->
| System | NDCG@10 [95% CI] | form score5 | Interests F1 | Own text shown | p95 s |
|:-----------------------------------------|--------------------:|---------:|---------:|---------:|------:|
| Keyword baseline | 0.619 [0.562, 0.676] | 0.797 | 0.386 | - | 0.01 |
| Rules + template | 0.735 [0.688, 0.780] | 0.797 | 0.386 | - | 0.05 |
| Small-model pipeline (M2) | 0.745 [0.702, 0.786] | 0.840 | 0.589 | 7.0% | 1.68 |
| Large-model version | 0.805 [0.769, 0.839] | 0.958 | 0.911 | 85.9% | 10.27 |
| Qwen3.5-4B reader (LoRA (MLX)), retrieval only | 0.764 [0.718, 0.808] | 0.864 | 0.566 | - | 0.87 |
| Qwen3.5-4B reader (few-shot + JSON grammar), retrieval only | 0.783 [0.746, 0.819] | 0.926 | 0.873 | - | 0.65 |
| M2 reader + Qwen3.5-2B writer | 0.745 [0.702, 0.786] | 0.840 | 0.589 | 5.9% | 2.04 |
| Qwen3.5-4B (LoRA (MLX)) + M2 writer | 0.764 [0.718, 0.808] | 0.864 | 0.566 | 8.1% | 2.21 |
<!-- /R6:stage_c_m2 -->

**Table 14.** Adoption checks fixed in advance, evaluated on the 90 development requests.

<!-- R6:adoption_short -->
| Component | Check | Value | Rule | Result |
|:-------|:-------------------------|------:|:------------------|:-------|
| reader | form_score5 gain (Holm) | 0.0244 | CI excludes 0, gain | pass |
| reader | NDCG@10 non-inferior | 0.0194 | >= -0.01 | pass |
| reader | stress expectations met | 11 | >= 11 | pass |
| reader | reading p95 latency (s) | 0.848 | <= 2.0 | pass |
| writer | shown unsupported claims | 0.0082 | <= 0.02 | pass |
| writer | shown share | 0.0593 | > 0.07 | **fail** |
| writer | shown-share gain (Holm) | -0.0111 | CI excludes 0, gain | **fail** |
| pipeline | a component is adopted | True | reader or writer | pass |
| pipeline | end-to-end p95 latency (s) | 2.209 | <= 8.0 | pass |
| pipeline | all models (GB) | 5.99 | <= 10.0 | pass |
| pipeline | no stress regression | 11 | >= 11 (M_slm_final) | pass |
<!-- /R6:adoption_short -->

**Reader: adopted.** The fine-tuned Qwen3.5-4B reader raised the reading score from 0.840 to 0.864 (Holm-adjusted p = 0.013), product type from 0.678 to 0.800 and NDCG@10 from 0.745 to 0.764, at a p95 reading latency of 0.85 s (Tables 13 and 14). **Writer: not adopted** (own text shown in 5.9% against 7.0%). The selected pipeline is therefore the fine-tuned 4B reader with the 1.5B writer: p95 latency 2.21 s end to end and 5.99 GB of models.

**Confirmation on held-out data.** The adopted reader keeps its advantage on the 120 held-out requests: reading score 0.862 against 0.795 (+0.067 [+0.040, +0.097], p < 0.0001), and the pipeline's NDCG@10 rises from 0.656 to 0.689 (Table 11). A prompted Qwen3.5-4B with the JSON grammar is a useful alternative that needs no training data: it reads equally well on the held-out requests (0.856) but uses 943 input tokens per request instead of 41.

A local 4B model was also tried as a replacement for the paid judge. Its agreement with the audit consensus (weighted kappa 0.62) stayed below the threshold of 0.70 set in advance, so the large-model judge was kept for all reported numbers.

## 8.5 The Sri Lankan context (RQ6)

The systems were run unchanged on the Lamaa World local-context dataset with the 90 local-context requests, then with adapted readers (Table 15, Figure 16).

**Table 15.** Local-context dataset (90 requests in Sinhala script, Singlish and Sri Lankan English; 598 products).

| System | NDCG@10 [95% CI] | Violations | Reading | English / Singlish / Sinhala | Median s |
|:---------------------------------|:---------------------|-----------:|---------:|:-------------------|--------:|
| Keyword baseline | 0.282 [0.217, 0.351] | 33.7% | 0.539 | 0.768 / 0.529 / 0.400 | 0.00 |
| Rules + template | 0.336 [0.272, 0.402] | 54.6% | 0.539 | 0.768 / 0.529 / 0.400 | 0.01 |
| SLM pipeline, English-trained reader | 0.447 [0.372, 0.522] | 36.8% | 0.574 | 0.805 / 0.530 / 0.480 | 1.37 |
| SLM pipeline, reader retrained with Sinhala and Singlish rows | 0.491 [0.417, 0.568] | 17.0% | 0.691 | 0.757 / 0.682 / 0.660 | 1.42 |
| SLM pipeline, fine-tuned 4B reader | 0.556 [0.480, 0.628] | 13.8% | 0.665 | 0.819 / 0.607 / 0.640 | 1.89 |
| Prompted 4B reader (retrieval only) | 0.586 [0.515, 0.654] | 24.0% | 0.771 | 0.869 / 0.684 / 0.822 | 0.55 |
| Large-model reference | 0.805 [0.761, 0.846] | 1.1% | 0.935 | 0.924 / 0.920 / 0.963 | 5.79 |

![Reading score by request language on the local-context requests](../results/figures/local_reading_by_language.png){width=100%}

- **Hand-written rules do not carry over.** The rule reader reads the child's age correctly in 19 of 20 English requests but in 7 of 40 Singlish and 2 of 30 Sinhala-script requests, and keyword search returns nothing for 26 of the 90 requests.
- **The SLM pipeline degrades more gracefully.** Even with its English-trained reader it ranks above the rules (0.447 against 0.336), because dense retrieval partly bridges the languages.
- **A small amount of local-language training data helps a lot.** Retraining the reader with 810 Sinhala and Singlish rows raises the reading score from 0.574 to 0.691 (+0.117 [+0.073, +0.160], p < 0.0001), the share of requests with the age read correctly from 51% to 81%, and halves constraint violations (36.8% to 17.0%), with no loss on the English development and held-out requests (reading score 0.838 against 0.840, and 0.796 against 0.795).
- **The newer 4B model helps more.** Fine-tuned on English data only it reaches NDCG@10 0.556 (+0.109 over the 0.5B pipeline, p = 0.005); prompted, it reaches 0.586 and reads Sinhala script well (0.822).
- **The large model is the reference to reach** (0.805) at $13.46 per 1,000 requests and a median of 5.79 s against 1.4 to 1.9 s.

The remaining gap lies in the interests field, where the reader must turn Sinhala words into English search topics, and in the verifier, an English model: with local-language evidence the small writer's own text is shown more often (18.1%) and less reliably. For the local context the template should therefore carry all explanations until a multilingual verifier is in place.

# 9 Discussion and Business Implications

## 9.1 Answers to the research questions

**Table 16.** Short answers to the research questions.

| RQ | Short answer | Main evidence |
|:---------------|:------------------------------------------|:-------------------------------------------|
| RQ1 Reading | Close to the large model on age, budget and avoid; behind on product type and interests; clearly better than rules on unseen requests | Held-out reading score 0.795 (0.5B), 0.862 (4B), 0.628 (rules), 0.936 (large) |
| RQ2 Ranking | Better than keyword search and rules; with the 4B reader no significant difference from the large model on held-out requests | Held-out NDCG@10 0.354, 0.536, 0.656, 0.689, 0.719 |
| RQ3 Trust | What parents see is as well supported as the large model's answers, achieved by checks and a template fallback | Shown claims unsupported: 1.0% (development), 0.3% (held-out) |
| RQ4 Cost | Far fewer tokens, lower latency, no cloud fee | 37 against 1,412 reading tokens; 1.46 s against 4.17 s; $0 against $11.45 per 1,000 |
| RQ5 Local models | A fine-tuned 4B reader was adopted and confirmed; newer small writers were not better; 4-bit weights lose nothing measurable | Reading 0.864 against 0.840 (development), 0.862 against 0.795 (held-out) |
| RQ6 Local context | The pipeline structure carries over; the reader needs local-language data; ranking improves from 0.447 to 0.556 with adapted readers | Reading 0.574, 0.691, 0.771; NDCG@10 0.447, 0.491, 0.556, 0.586; large 0.805 |

## 9.2 What it means for a small business

**Cost.** The large-model version costs $11.45 to $13.46 per 1,000 requests at list prices, about two thirds of it for writing explanations. The SLM pipeline has no per-request fee: its costs are a fixed machine and a one-off $9.03 for the reader's training data, which equals the fees for about 790 large-model requests. Table 17 shows what this means at three volumes.

**Table 17.** Cloud fees at three monthly volumes, from the measured fee per 1,000 requests (development and local-context rates).

| Requests per month | Large-model service | SLM pipeline |
|------------------------------:|:------------------------------|:----------------------------------------|
| 3,000 (about 100 a day) | $34 to $40 | $0 in fees; fixed machine cost |
| 10,000 | $115 to $135 | $0 in fees; fixed machine cost |
| 50,000 | $573 to $673 | $0 in fees; fixed machine cost |

The break-even depends on the machine: a business that already owns a suitable computer saves from the first request, and one that rents a VM saves once its monthly volume exceeds the VM's price divided by about $0.012 per request. Just as important, the cost of the SLM pipeline is predictable, and it does not grow with a successful advertising campaign.

**Speed.** The SLM pipeline answers in 1.5 to 2.1 s at the median on the benchmark hardware, against 4.2 to 5.8 s for the large-model service. Most of the local time goes into writing and checking explanations, so a template-only configuration answers in well under a second.

**Privacy.** With the SLM pipeline a customer's message stays on the business's own machine; with a cloud model every message goes to a provider abroad.

**Hardware.** The selected models take 5.99 GB. A 4B reader beside a 1.5B writer is the practical ceiling on a 24 GB machine when a reserve is kept for other work; 4-bit quantisation is what makes this possible.

**What to run where.** The evidence supports a clear division of labour (Table 18).

**Table 18.** Recommended division of labour for the store.

| Task | Recommendation | Why |
|:--------------------------|:----------------------------------|:----------------------------------------|
| Reading English requests | Local fine-tuned reader (4B, or 0.5B on smaller hardware) | Within reach of the large model; 38 times fewer tokens |
| Retrieval, filters, evidence | Local, conventional code | No model needed; age filter never relaxed |
| Explanations | Evidence template by default; small-model wording only when it passes all checks | Keeps unsupported claims at about 1% |
| Requests in Sinhala and Singlish | Local reader retrained with local-language rows; large model as a fallback for low-confidence readings | Largest remaining quality gap |
| Richer explanations in the model's own words | Optional paid large-model writer | Its text passes the checks in 67 to 86% of cases |

## 9.3 Challenges and how they were handled

- **Small models imitate their training data.** Template data produced a reader worse than rules; distilled, realistic data fixed it. The lesson for practitioners is to invest in data before model size.
- **Evaluation data can leak into training.** Two leaks of evaluation phrasing were found by code review and removed; every training-data script now runs an automatic wording check.
- **Development sets flatter rule systems.** Rules tuned on the development requests tied with the reader there and fell far behind on held-out requests. A frozen held-out set is essential.
- **Memory is the binding constraint.** Fine-tuning the 4B model first exhausted GPU memory; micro-batching with gradient accumulation and checkpointing solved it, and the monitor stopped every run that left its budget.
- **Small writers over-claim.** They restate the parent's wishes as product facts. The constraint-claim rule and the verifier catch this at the price of coverage.
- **English-only components limit the local context.** The embedding model and the verifier are English models; multilingual replacements are the next technical step.

## 9.4 Scope of the results

The results come from one benchmark machine, request sets of 90 to 120 items and judgments by a large model that was audited against independent annotators; paired differences are therefore more reliable than absolute values. The local-context results are an expectation for the store's setting, to be confirmed in a pilot with live requests after deployment.

# 10 Ethics, AI Use and Responsible Deployment

**Children's safety.** A false safety claim is the most harmful error a toy recommender can make. The age filter is never relaxed, and no explanation may claim "no small parts" or "safe" unless the evidence says so. An explanation is still not a safety assessment, so a deployment should show the manufacturer's age label beside every recommendation.

**Privacy.** The store's customer conversations are personal data. The exports are parsed and anonymised on the author's machine, they stay outside the repository, and only aggregate counts are used. At request time the SLM pipeline keeps a parent's message on the business's own machine.

**Fairness and inclusion.** The preference form has no gender field. Language is the main inclusion risk: customers who write in Sinhala or Singlish must be served as well as those who write in English, which is why local-language reading is the first item of future work. Tamil requests are a further step.

**Balanced evidence.** Review quotes are chosen from positive reviews first, so explanations make the case for a toy; the reply should say that the quotes are selected.

**AI use.** AI tools were used in line with the course rules. A coding assistant (Claude Code) wrote most of the code, documents and figures under the author's direction. Large models (Claude) served as the offline teacher for the reader's training data, as the comparison system, as the judge and annotators under written protocols, and to model the parts of the local-context dataset; the total logged API cost of the project was $115.62. No cloud model is called by the SLM pipeline at request time.

**Author's role.** The author defined the business problem and its scope from the author's own store, set the research questions, took the decisions at each checkpoint (for example, retrying the 4B fine-tune with safer memory settings, and keeping customer conversations out of every dataset), and personally checked 100 test forms.

**Responsible deployment.** The launch should start with a pilot in which staff see every suggested reply before it is sent, keep the trust-first checks and the template fallback, show the evidence and the age label, mark unknown prices and treat every incoming message as untrusted input.

# 11 Conclusion and Future Work

**Conclusion.** This project evaluated whether a small business can keep most of the work of an LLM assistant on hardware it can afford. For toy recommendation the answer is yes for understanding requests and finding products, and yes for trustworthy explanations when checks and an evidence template are part of the design. On held-out requests a pipeline around a fine-tuned small reader ranked clearly above keyword search and a hand-written rule system (NDCG@10 0.656 against 0.354 and 0.536); with a fine-tuned 4B reader it reached 0.689, with no significant difference from a large cloud model (0.719), at no cloud fee and less than half the response time. About 1% of the claims shown to parents lacked support. In the store's own languages the adapted readers lifted ranking from 0.447 to 0.556, with the large model at 0.805 as the reference still to reach.

The practical recommendation for Lamaa World is a hybrid by design: run the fine-tuned reader, retrieval, filters and evidence template locally, and keep a large model as an optional paid extra for richer wording and as a fallback for difficult local-language requests.

**Future work**, in order:

1. **Model serving and integration (next step).** Deploy the selected models with vLLM on an AWS EC2 CPU instance behind the recommendation API, connect the WhatsApp Business webhook through an n8n workflow, and benchmark latency and cost on the instance (Section 4.6).
2. **Pilot with live requests.** Run the service with staff approval of every reply, on the store's live catalogue, and measure acceptance, corrections and response time.
3. **Close the local-language gap.** More Sinhala and Singlish training rows with attention to interests, a multilingual embedding model and a multilingual verifier; then Tamil.
4. **Better small-model explanations.** Fine-tune the writer on verified explanations so that more of its own text passes the checks.
5. **Operations.** Scheduled catalogue sync from the inventory system, monitoring of fallbacks and low-confidence readings, and periodic re-evaluation on the frozen test sets.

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

Xiao, S. et al. (2023) 'C-Pack: packaged resources to advance general Chinese embedding', arXiv:2309.07597 (BGE models).

Zheng, L. et al. (2023) 'Judging LLM-as-a-judge with MT-Bench and Chatbot Arena', *NeurIPS Datasets and Benchmarks*.

Software: MLX and mlx-lm (Apple ml-explore, github.com/ml-explore); llama.cpp (github.com/ggml-org/llama.cpp); vLLM (github.com/vllm-project/vllm); n8n (n8n.io); WhatsApp Business Platform (developers.facebook.com/docs/whatsapp).

# Appendix A Repository map and reproducibility

**Table 19.** Engineering workflow: step, code, output and notebook.

| Step | Code | Output | Notebook or document |
|:----------------------|:----------------------------------|:--------------------------|:------------------|
| 1 Amazon data engineering | `scripts/data/01-06`, `configs/data.yaml` | `data/amazon/processed/` | notebook 01 |
| 2 Amazon EDA | notebook | `docs/data/figures/` | notebook 02 |
| 3 Local data engineering | `scripts/lamaa/`, `scripts/local_data/` | `data/local/processed/` | notebook 03 |
| 4 Local EDA | notebook | `docs/data/figures/local/` | notebook 04 |
| 5 Reader training data | `scripts/training_data/` | `data/training/` | data card |
| 6 Fine-tuning | `scripts/training/train_extractor.py`, `configs/extractor.yaml` | `models/` (adapters, rebuilt by script) | training records |
| 7 Model selection | `scripts/local/`, `scripts/evaluation/local_screen.py`, `round6_decide.py`, `configs/local_models.yaml` | `results/round_6/` | round 6 report |
| 8 Evaluation | `scripts/evaluation/run_eval.py`, `eval_explanations.py`, `eval/queries/` | `results/round_final/`, `round_test/`, `round_local/` | notebook 05 |
| 9 Reports and figures | `scripts/reports/` | `results/summary.md`, `results/figures/` | this report |
| 10 Demo | `app/streamlit_app.py` | interactive demo | demo video |

**Reproducibility.** Dependencies are listed in `requirements.txt` and pinned in `requirements-lock.txt` (Python 3.11). Hardware: Apple M5 Pro, 24 GB unified memory, macOS 26. Seeds: 42 throughout; local models decode at temperature 0. Data: Amazon Reviews'23 is public and `scripts/data/run_all.sh` rebuilds the research dataset in about 20 minutes; the local-context tables are in the repository. Splits: Table 4; the two test files are fixed by checksum. Hyperparameters: `configs/*.yaml` (reader LoRA rank 16, alpha 32, dropout 0.05, learning rate 2e-4, effective batch 8, 1,000 steps, maximum sequence 512). Models: every local model file is pinned by repository revision and SHA-256 in `configs/local_model_pins.yaml`. Scripts: `reproduce.sh` lists the ordered commands behind the results; cloud judgments are cached, so every table can be recomputed without new API calls.
