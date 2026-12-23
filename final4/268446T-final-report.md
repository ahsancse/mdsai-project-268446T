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
      #text(fill: rgb("#DCE6F2"), size: 13.5pt)[A founder's study for Lamaa World, a toy retailer in Sri Lanka. Starting from one channel, WhatsApp, it engineers the data, builds a working chat assistant on fine-tuned small models and tests whether an intelligent messaging system is worth building for every sales channel, online and in the showrooms.]
      #v(1.2cm)
      #grid(columns: (1fr, 1fr, 1fr, 1fr), gutter: 10pt,
        ..(
          ("0.689 vs 0.354", "ranking quality (NDCG@10) on unseen English requests: selected system against keyword search"),
          ("0.730 vs 0.611", "ranking on a fresh Singlish and Sinhala test set: reader retrained for the local context against the larger reader"),
          ("16.7% → 0.8%", "claims shown without support: base writer behind rule checks, to our fine-tuned writer with quote repair"),
          ("$0 vs $12.32", "cloud fees per 1,000 requests against a large-model service; 2.1 s per answer on one 24 GB machine"),
        ).map(t => rect(fill: rgb("#274B77"), radius: 6pt, inset: 11pt, width: 100%, height: 3.9cm)[
          #text(fill: rgb("#7FD8CC"), size: 12.5pt, weight: "bold")[#t.at(0)]
          #v(0.2cm)
          #text(fill: white, size: 8.8pt)[#t.at(1)]
        ])
      )
      #v(0.5cm)
      #rect(fill: rgb("#0E9F8E"), radius: 6pt, inset: 12pt, width: 100%)[
        #text(fill: white, size: 10.5pt, weight: "bold")[Outcome: ]
        #text(fill: white, size: 10.5pt)[on the WhatsApp channel the assistant is good enough, cheap enough and, with staff oversight of age reading, safe enough to justify extending the work to the other channels in stages.]
      ]
      #v(1.0cm)
      #text(fill: white, size: 11.5pt)[Student 268446T, founder of Lamaa World (lamaaworld.lk) · Master of Data Science and Artificial Intelligence (MDSAI) \ December 2026]
      #v(0.3cm)
      #text(fill: rgb("#DCE6F2"), size: 9.5pt)[Repository: github.com/ahsancse/mdsai-project-268446T (branch `final`) \ Benchmark hardware: Apple M5 Pro, 24 GB unified memory · Runtimes: MLX and llama.cpp]
    ]
  ]
]
```

# Executive Summary

**The founder's question.** Lamaa World (<https://lamaaworld.lk>) is a toy retailer in Sri Lanka with an online store and two showrooms. Its customers ask "what should I buy for my child?" on WhatsApp, in Singlish, Sinhala and English, and staff answer by hand: in one month of WhatsApp chat exports there are 605 conversations and 7,193 messages, 5,275 of them typed by staff. The founder wants one intelligent messaging assistant for every channel, online and in the showrooms. Building it for all channels is expensive, so this study answers a narrower question first, on the WhatsApp channel alone: *does a small-model assistant answer buying questions well enough, cheaply enough and safely enough to justify extending the effort to every channel?*

**What was done.** The WhatsApp exports were parsed, cleaned, anonymised and transformed into a language profile; with the store catalogue they define a local-context dataset. A public research dataset gives the scale needed for rigorous comparison. A reader and a writer model were fine-tuned on one small-business machine, six approaches were compared on frozen test sets in eleven improvement rounds, and the selected models run as a working multi-turn chat assistant (Figure 5).

```{=typst}
#grid(columns: (1fr, 1fr, 1fr, 1fr, 1fr), gutter: 6pt,
  ..(
    ("Understands requests", "Yes, in English", "#0E9F8E"),
    ("Singlish and Sinhala", "Largely; Sinhala behind", "#F2994A"),
    ("Trustworthy answers", "Yes for the text; age needs oversight", "#0E9F8E"),
    ("Affordable", "Yes; cost alone does not decide", "#0E9F8E"),
    ("Works as a chat", "Yes, in scripted tests", "#0E9F8E"),
  ).map(t => rect(fill: rgb(t.at(2)), radius: 5pt, inset: 8pt, width: 100%, height: 2.4cm)[
    #text(fill: white, size: 8pt, weight: "bold")[#upper(t.at(0))]
    #v(0.05cm)
    #text(fill: white, size: 9pt)[#t.at(1)]
  ])
)
#v(0.3em)
```

**Table 1.** The answer in brief; the evidence is in Sections 5 to 7.

| Question for the business | Evidence | Answer |
|:---------------------------|:----------------------------------------------------|:------------------------|
| Does a small model understand what customers ask? | Unseen English requests: ranking quality 0.689 against 0.719 for a large cloud model and 0.354 for keyword search | **Yes, in English** |
| Does it work in Singlish and Sinhala? | Fresh local test set: 0.730 after the reader was retrained for the local context, against 0.611 before and 0.856 for the cloud model; Sinhala script 0.598 | **Largely; Sinhala script still behind** |
| Can its answers be trusted? | 0.8% of claims shown lack support; a misread age can still let an unsuitable toy through (3.4% of top-10 toys in English) | **Yes for the text; age reading needs staff oversight** |
| Is it affordable? | No cloud fee against $12.32 per 1,000 requests, on one 24 GB machine; at today's WhatsApp volume a cloud service would also be cheap | **Yes; cost alone does not decide** |
| Does it work as a chat? | 120 of 120 fresh requests answered, 62 of 63 scripted conversation turns correct, 2.1 s per answer | **Yes, in scripted tests** |

**Outcome.** The evidence supports extending the assistant beyond WhatsApp in stages: first real WhatsApp requests with human labels, then a pilot in which staff approve every reply, then the other channels and the showroom displays (Section 7). The study's recurring finding is that data written for the context, not model size, is what improves a small model.

**Table 2.** Where each assessment criterion is addressed.

| Criterion | Sections |
|:------------------------------------------------|:------------------------------------------|
| Problem execution and technical depth | 1, 3, 5 |
| End-to-end pipeline and system completeness | 3, 5.5 |
| Data preparation and engineering quality | 2 |
| Baseline, improvements and comparative analysis | 4.3, 5, 6 |
| Evaluation, analysis and interpretation | 4, 5, 6 |
| Limitations, trade-offs and professional judgement | 7, 8 |
| Reproducibility and technical transparency | Appendix A, Appendix B |

# 1 The Problem and the Study

## 1.1 The founder's problem

Lamaa World is founded and run by the author of this report (referred to as the founder). Its customers rarely browse the web shop. They message the store: "my son is 5 and loves cars, something under Rs 5,000, nothing with small parts", usually in Singlish (Sinhala typed in Latin letters), sometimes in Sinhala script. Staff answer each message by hand, which is slow outside working hours, depends on what a staff member remembers of the catalogue and does not scale with advertising campaigns. The same questions also arrive by phone, voice message, Messenger, Instagram, TikTok, SMS and at the counter of two showrooms.

The founder's goal is a single intelligent messaging system behind all of these channels, including a large display in each showroom that guides walk-in customers according to what is available there. Doing this for every channel means recording, transcribing, anonymising and unifying conversations from many sources, the expensive part of the plan. This study therefore starts with **one channel, WhatsApp**, the channel whose conversations can be exported as text today, and uses it to decide whether the larger effort is worth making (Figure 1).

<!--@scope-->
![The study's scope: the WhatsApp channel first; its result decides whether to extend the assistant to every channel](../architecture/13_whatsapp_first_scope.png){width=100%}

## 1.2 The idea and the decision question

Two obvious remedies fall short. Web-shop filters understand a category and a price slider, not a request. A chatbot on a large cloud model understands the request, but every message is paid for, every customer message leaves the business, and nothing checks whether the answer states a true age range or safety property; for a toy retailer a wrong "safe for a one-year-old" is the most harmful error.

The study tests this proposition: **a small business can keep most of the work of an LLM assistant on hardware it can afford.** A small language model (SLM), fine-tuned for one narrow job, reads the request; ordinary retrieval finds the toys; rules select the evidence; and a second fine-tuned SLM writes the explanation behind deterministic checks. The benchmark hardware is one machine with an Apple M5 Pro chip and 24 GB of unified memory, the class of machine a small business owns or rents as one small virtual machine. All fine-tuning, serving and evaluation of the small models ran on it.

The decision question has three parts, and six research questions (RQs) make them measurable (Table 3).

**Table 3.** Research questions, the part of the decision each serves, and where each is answered.

| RQ | Question | Part of the decision | Main measures | Section |
|:-----|:----------------------------------------|:------------------|:------------------------------|:--------|
| RQ1 | Does a small model read a request as accurately as a large model? | well enough | reading score, accuracy per field | 5.1 |
| RQ2 | Does the pipeline find the right toys? | well enough | NDCG@10, constraint violations | 5.1 |
| RQ3 | Can explanations be kept to what the evidence says? | safely enough | unsupported claims, share written by the model | 5.3 |
| RQ4 | How much smaller are tokens, waiting time and cost? | cheaply enough | tokens, seconds, fee per 1,000 requests | 5.2 |
| RQ5 | Can a newer open model of at most 4B parameters close the gap on this hardware? | cheaply enough | reading, latency, memory | 5.2 |
| RQ6 | Does it work in Sinhala and Singlish, and what does it take? | well enough, locally | reading and ranking by language | 5.4 |

## 1.3 Our own work at a glance

Open models and one cloud model were used as components, teacher and judge, never as the solution itself. Table 4 lists what was designed, built and measured in this project.

**Table 4.** The project's own work and why each part is not routine.

| What we did ourselves | Why it is not routine | Section |
|:--------------------------------------------|:------------------------------------------------|:--------|
| **Engineered two datasets**: the WhatsApp exports and the catalogue into a local-context dataset, and a 16.3-million-review dump into 33,952 products | tested parsers found an age-parsing bug in 11.5% of products; one schema, so one pipeline runs on both | 2 |
| **Distilled a large model into small readers** with LoRA on one 24 GB machine | realistic data, not model size, closed the gap, twice: in English and again for the local context | 5.2, 5.4 |
| **Frozen test sets** written, double-annotated and checksummed before any run | a held-out set reversed a development-set conclusion | 4.1, 5.1 |
| **Decision rules fixed in advance** for every model choice | negative results kept: a new writer, a local judge and our first fine-tuned writer were rejected by our own rules | 4.3 |
| **Fine-tuned writer with quote repair**, a deterministic sentence-level guard | answers written by the model rose from about 2% to 99% with 0.8% of claims unsupported | 5.3 |
| **A working multi-turn chat assistant** in three languages | every factual statement is deterministic or evidence-checked; tested through its API | 3.3, 5.5 |
| **Hardware safety protocol** (pre-flight, monitor, pinned models) | training and serving stayed inside one small-business machine | 3.4 |
| **Independent reviews** of the submission, with the limitations written from them | the system was changed, not only the text | 8 |

# 2 Data Preparation and Engineering

Two datasets pass through the same stages (ingest, clean, enrich, filter, validate, freeze) and share one schema, so every script and system runs on both by a configuration switch. Every threshold is in `configs/data.yaml`; the random seed is 42; each dataset has a data-engineering notebook and an exploratory-analysis notebook (`notebooks/01` to `04`).

## 2.1 The WhatsApp channel: from chat exports to a local-context dataset

**Sources.** (a) The store's WhatsApp chat exports of one month (19 September to 21 October 2026): 605 conversations and 7,193 messages. (b) The store's catalogue export from its inventory system: product names, categories and prices in rupees.

**Engineering the chats** (`scripts/lamaa/01_parse_chats.py`, unit-tested on made-up messages; Figure 2, Figure 3). The parser reads the export format, separates staff from customer messages, removes the 550 advertising openers that WhatsApp inserts when a customer taps an ad and 123 media messages, and keeps 1,209 customer messages with content (982 distinct). Phone numbers, dates, amounts and order details are replaced by tokens, and 25 order-detail messages are masked entirely. The cleaned messages are then transformed into an aggregate **language profile**: script and language shares, message length, frequent words and word pairs.

<!--@wa-->
<!--landscape-->
![From WhatsApp chat exports to the local-context dataset: steps 1 to 5 are measured on the store's own data, steps 6 to 8 are modelled from those measurements](../architecture/14_whatsapp_data_engineering.png){width=100%}

<!--@wachart-->
![The WhatsApp exports after parsing and cleaning: messages kept at each step, and the script of the customer messages with content](../results/figures/whatsapp_corpus.png){width=100%}

**What the chats showed.** Of the customer messages with content, 87% are typed in Latin letters (Singlish or English), 7% in Sinhala script and 3% mix the two; the median message has three words and a customer sends a median of two messages per conversation. Customers write fragments, not paragraphs, and most messages ask about price, stock or delivery; a complete buying request (age, interest, budget in one message) is rare. Two design decisions follow: the assistant must hold a conversation and assemble a request over several short messages (Section 3.3), and a test set of buying requests cannot simply be sampled from the chats.

**From profile to dataset.** The chats are personal data, and they contain too few complete buying requests for training or testing. The local-context dataset is therefore **modelled on the store's product catalogue and on the language of its WhatsApp conversations; the conversations themselves are not part of the dataset** (Table 5). The 118 catalogue products were cleaned, mapped to the research taxonomy and extended to 598 products over subcategory, age and price bands; 10,410 reviews were modelled in the measured language mix (54% Singlish, 35% English, 7% Sinhala script, 3% mixed). The course guide asks for real or realistic data; this dataset is the realistic part, and Section 8 states what that limits.

**Table 5.** Engineering steps of the local-context dataset (`scripts/local_data/build_local_dataset.py`).

| Step | What is done | Output |
|:------------------|:--------------------------------------------------------|:----------------------------|
| 1 Parse | read the WhatsApp exports; separate staff and customer messages; drop ad openers and media | 1,918 customer messages; 1,209 with content |
| 2 Anonymise | replace phone numbers, dates, amounts and order details by tokens | working files outside the repository |
| 3 Transform | script and language shares, lengths, frequent words | `data/local/style_profile.json` (counts only) |
| 4 Clean the catalogue | normalise names and prices; map categories to 17 subcategories | 118 store products |
| 5 Enrich and extend | model age range, features, description, pieces, batteries; extend over subcategory, age and price | 598 products |
| 6 Reviews | model 15 to 20 reviews per product in the measured language mix | 10,410 reviews |
| 7 Validate and freeze | identical schema; checks on nulls, duplicates, ranges, language shares | `data/local/processed/` |

## 2.2 The research dataset

To compare approaches with confidence intervals the study needs more products, reviews and requests than one store has. The research dataset is an engineered subset of Amazon Reviews'23, Toys and Games (Hou et al., 2024): 16.3 million reviews on about 890 thousand products, streamed and never stored in full (`scripts/data/01-06`; Figure 4).

<!--@funnel-->
![Engineering funnel of the research dataset: reviews and products kept at each step](../results/figures/data_funnel.png){width=100%}

The funnel keeps exact 5-core pairs, reviews of 30 to 5,000 characters from 2015 on, products with title, text and at least ten ratings, children's products with a known minimum age of at most 12 years, and products with at least 15 reviews (the 20 most helpful are kept); a seeded, stratified sample gives **33,952 products and 648,752 reviews**. Each product is mapped to a Lamaa World store category; 41% fall in categories the store sells, so the research data resembles the target catalogue. Two details mattered. An early age parser read "4 - 8 years" as a minimum age of 8; unit tests exposed it, and the fix corrected 3,659 products (11.5%). And the exploratory analysis shaped the system: 39.7% of products state exactly three years and 50.9% have no maximum age, so age is a hard filter that is never relaxed, not a ranking signal; 26.9% have no price, so unknown prices pass the budget filter and are marked.

## 2.3 Training data and evaluation sets

**Training data by distillation.** A large model (Claude Sonnet 5.5) is used offline as a teacher. For the reader it wrote and labelled 1,997 realistic requests seeded by catalogue products (4,485 training rows with templates and paraphrases); for the local context it wrote 1,155 further requests from scratch in Singlish, Sinhala script, mixed script and Sri Lankan English, each kept only if an independent label agreed with the specification on age and budget (Section 5.4); 462 follow-up fragments were composed from phrase lists. For the writer it wrote 3,283 answers from the evidence the pipeline itself selects, kept only if they passed the system's deterministic checks. Total teacher cost: $23.23.

**Evaluation sets** (Table 6). One rule governs the splits: nothing used to choose a model or a rule is used to report its final quality. Every training-data script drops rows that share wording with an evaluation request; two leaks found in code review were removed and the affected rounds redone.

**Table 6.** Data splits and their roles.

| Split | Size | Role |
|:----------------------------|:----------------------------------|:----------------------------------------|
| Reader training | 4,485 English rows; 6,765 with local rows and fragments | fits the readers (LoRA) |
| Writer training | 3,283 answers (365 validation) | fits the writer (LoRA) |
| Development requests | 90 English | every improvement round |
| Held-out test requests | 120 English | final comparison; each system run once |
| Local requests, first set | 90 (Singlish, Sinhala, English) | development for the local context |
| Local requests, fresh set | 120 (Singlish, Sinhala, mixed, English) | confirmation; each system run once |

The held-out and local sets were written from seeded scenario grids by a different model (Claude Opus 5.5) than the teacher, annotated twice by independent model annotators with a blinded adjudicator, and frozen by checksum before any system ran on them. On the held-out set the annotators agreed on age and budget for 99.2% of requests and on kind of toy for 85.8%; the founder checked a sample of 100 forms by hand and judged 98 correct.

> **For the decision.** The WhatsApp channel could be engineered into a usable profile at low cost and without exposing a customer message. It also showed what the next stage must collect: complete buying requests are rare in the chats, so real requests have to be gathered deliberately.

# 3 System Design and Pipeline

## 3.1 End to end

Figure 5 shows the whole process from data sources to a hosted chat reply; every stage was built and run in this project. Three principles guide the design. **Language models do the language work only**: one reads the request, one phrases the explanation; code applies constraints, ranks and chooses evidence. **Every answer is traceable to evidence**: an explanation may use only product facts and review sentences the system selected. **Every component fails safely**: an invalid model output falls back to a simpler answer.

<!--@process-->
<!--landscape-->
![The end-to-end process: data sources, data engineering, pre-processing, training data, fine-tuning, evaluation, hosting and the chat reply](../architecture/10_end_to_end_process.png){width=100%}

## 3.2 The pipeline for one request

- **Reader.** A fine-tuned SLM turns the message into a preference form: the child's age, the budget in rupees, interests, kind of toy and things to avoid. The local chat uses Qwen2.5-0.5B with a LoRA adapter trained for the local context; on English data the selected reader is Qwen3.5-4B with LoRA. Output that fails the form's schema goes to a rule reader.
- **Retrieval and filters.** BM25 and a dense index (bge-small) each propose 200 candidates, fused by reciprocal rank; the form's interests and kind of toy extend the query. Hard filters remove toys outside the child's age, above the budget, or matching an avoid term. If fewer than ten remain, avoid and then budget are relaxed and the reply says so; age never is.
- **Evidence.** For each of the top three toys: the listed facts and up to three review sentences, chosen by rules.
- **Writer and guard.** A fine-tuned Qwen2.5-1.5B writes two or three sentences from that evidence. **Quote repair** then checks each sentence: a sentence that cites a review must share 85% of its content words, in order, with the cited quote, or it is replaced by the quote itself; a fact sentence must be covered by the listed facts, or it becomes the template sentence. Rule checks follow (numbers, prices, ages, citations, safety claims); a failed answer is replaced by the evidence template.

LoRA (Hu et al., 2022) on 4-bit weights (Dettmers et al., 2023) is what makes fine-tuning possible in 24 GB: rank 16, alpha 32, learning rate 2e-4, 1,000 steps. The 0.5B reader trains in seven minutes; the 4B reader needs micro-batches with gradient accumulation and under three hours; the writer 22 minutes.

## 3.3 The working chat assistant

The selected models run as a web chat (`final2/chat-system/`): a messenger-style page, a chat service with streaming replies, the reader on a local model server and the writer inside the service. Figure 6 follows one message.

<!--@workflow-->
<!--landscape-->
![How one message becomes a reply: rules decide the route, small models read and write, checks repair](../architecture/08_message_workflow.png){width=100%}

- **Routing by rules** (`src/toyrec/chat.py`, unit-tested). Greetings, store questions (delivery, payment, orders) and follow-ups about a toy already shown ("how much is number 2?", "which is the cheapest?", "can it be charged?") are answered from catalogue fields, so a price or an age cannot be wrong.
- **Conversation memory.** Because WhatsApp customers write fragments, a follow-up such as "under 2000" keeps the age and the topic of the conversation; only the last form and the ids of the toys shown are kept, and no message text is stored.
- **Safety question.** If no age was read, the assistant asks for it before recommending.
- **The customer's language.** The lead-in and fixed sentences follow the language of the message. For Singlish and Sinhala customers each reason is built from the listed facts and the original review quote with fixed local words; English customers get the fine-tuned writer. Figure 7 shows the chat page.

<!--@shot-->
![The working chat assistant in a recorded session: the request as understood, three toys with price, age range and rating, a reason and the evidence behind it](../final2/demo/screenshots/chat_english.png){width=78%}

## 3.4 Operating safely on small hardware, and the path to other channels

A pre-flight check runs before every model start (power, free memory, swap, temperature) and a monitor samples the machine every second and stops a run that leaves its budget; it stopped several runs during the project, which were redesigned and never forced. Model files are pinned by revision and checksum, and servers listen on the machine's own address only.

Every channel can reach the assistant through the same `POST /api/chat` endpoint: a gateway receives a message from a platform's business interface and calls it; voice adds speech recognition in front; the showroom display is the same chat page with a stock filter per showroom. These integrations are outside this study; the web chat exercises the same interface end to end.

# 4 Evaluation Method

## 4.1 Systems compared and measures

Six approaches share the catalogue, the indexes, the evidence selection and the judge (Table 7).

**Table 7.** The approaches compared.

| Approach | How the request is read | Explanations |
|:------------------------------|:-------------------------------------------|:----------------------------------|
| Keyword baseline | rule reader for age and budget; BM25 on the raw message | template |
| Rules + template | hand-written rules; hybrid search and all filters | template |
| SLM pipeline, 0.5B reader | Qwen2.5-0.5B with LoRA | small writer behind checks |
| SLM pipeline, 4B reader | Qwen3.5-4B with LoRA | small writer behind checks |
| Prompted 4B reader | no training; few-shot prompt and JSON grammar | none (retrieval only) |
| Large cloud model | Claude Sonnet 5.5 | Claude Sonnet 5.5 behind rule checks |

**Table 8.** How to read the measures.

| Measure | Meaning | Better is |
|:----------------------|:------------------------------------------------------------------|:---------|
| NDCG@10 | how well the ten recommended toys match the request, top places weighted most; 0 to 1 | higher |
| Reading score | accuracy of the preference form: mean over age, budget, kind of toy, avoid and interests | higher |
| Violations | share of the ten toys that break the stated age, budget or thing to avoid | lower |
| Unsupported claims | share of statements in an explanation that the evidence does not support | lower |
| Written by the model | share of explanations written by the model, not replaced by the template | higher |

## 4.2 Judging and statistics

A large model (Claude Opus 5.5) grades relevance on a pool of every system's top ten (2 good fit, 1 partial, 0 otherwise) and labels each atomic claim of an explanation supported or unsupported against exactly the evidence its writer saw, following FActScore (Min et al., 2023). The request is the unit of analysis: 95% bootstrap intervals from 10,000 resamples, paired bootstrap differences and Wilcoxon tests, Holm correction on confirmatory tests. A blind audit of 120 judged pairs by two independent model annotators gave a weighted kappa of 0.862 against the judge; a test-retest of 487 claim judgments gave the same verdict in 93.4% of cases.

## 4.3 Decision rules fixed in advance

Every model choice followed a rule committed to the repository before the results existed: adopting a new reader (reading gain with an interval above zero, ranking not worse, stress cases, latency), adopting a writer (at most 2% of claims shown unsupported and at most 10% of its answers containing one), and confirming the local reader on a fresh set. The rules rejected the project's own work three times (Section 6), which is the evidence that they were binding.

# 5 Results

## 5.1 Reading and ranking in English (RQ1, RQ2)

Every system was run once on the 120 held-out requests (Table 9, Figure 8).

**Table 9.** Held-out English requests. Time is the median per request; the selected system as served with the adopted writer takes 2.8 s.

| System | NDCG@10 [95% CI] | Violations | Reading | Interests F1 | Fee per 1,000 | Median s |
|:----------------------------|:----------------------|----------:|---------:|----------:|----------:|---------:|
| Keyword baseline | 0.354 [0.302, 0.407] | 21.8% | 0.628 | 0.281 | $0 | 0.01 |
| Rules + template | 0.536 [0.485, 0.588] | 20.3% | 0.628 | 0.281 | $0 | 0.02 |
| SLM pipeline, 0.5B reader | 0.656 [0.607, 0.704] | 8.7% | 0.795 | 0.631 | $0 | 1.56 |
| **SLM pipeline, 4B reader** | **0.689 [0.643, 0.734]** | **4.6%** | **0.862** | **0.744** | **$0** | 2.08 |
| Large cloud model | 0.719 [0.678, 0.760] | 1.5% | 0.936 | 0.887 | $12.32 | 4.46 |

<!--@scorecard-->
![Five systems side by side on the held-out requests: ranking, reading, constraint violations, cloud fee, time per request, and unsupported claims for three writers](../results/figures/approach_scorecard.png){width=100%}

- **The fine-tuned reader generalises; rules do not.** The 0.5B pipeline beats rules by +0.120 NDCG@10 [+0.079, +0.160]. On the development requests the two had tied (0.745 against 0.735): the rule reader's patterns had been written against the development phrasing, and its field accuracy fell from 0.900 to 0.715 on unseen requests. Without a frozen held-out set the study would have concluded that rules are as good as a model.
- **The gap to the cloud model is small.** The difference is -0.030 with an interval of [-0.062, +0.000] that only just includes zero; the cloud model reads better (0.936 against 0.862), so a small real gap is likely.
- **Where the gap is.** With the gold form the same retrieval reaches 0.792 on development requests, level with the cloud model, so the gap lies in reading, mainly interests and kind of toy, not in retrieval.

## 5.2 Cost, speed and the choice of models (RQ4, RQ5)

The fine-tuned readers need 78 to 82 input tokens to read a held-out request against 1,469 for the prompted cloud model, about 18 times fewer, because the adapter has learned the instructions the cloud model must be sent every time. The served system answers in 2.8 s at the median against 4.5 s, with no fee.

Six newer open models of 0.8B to 4B parameters were screened on 498 validation rows under rules fixed in advance (Figure 9). Two findings guide model choice for a small business. **Fine-tuning beats prompting on the task's own data**: no prompted model reached the fine-tuned 0.5B reader (best prompted 0.904 against 0.953), and the fine-tuned Qwen3.5-4B was best at 0.966. **Constrained decoding buys validity, not accuracy**: a JSON grammar gave 99.8 to 100% valid forms and no gain in accuracy. Four-bit weights cost nothing measurable against eight-bit (0.841 against 0.837) at half the memory. A 9B model did not pass the memory pre-flight: a 4B reader beside a 1.5B writer is the practical ceiling of a 24 GB machine.

<!--@readers-->
![Candidate readers on the validation rows: fine-tuned models against prompted models](../results/figures/round6_readers.png){width=78%}

## 5.3 Trustworthy explanations (RQ3)

Explanations were the hard part (Table 10, Figure 10).

**Table 10.** What the customer is shown at each stage. Until round 7 low rates were bought with the template; rounds 8 and 9 kept the rate low while the model wrote the answers.

| Stage | Request set | Writer and safeguards | Written by the model | Claims shown unsupported |
|:--------------------|:------------|:----------------------------------------|------------:|--------------:|
| Round 7 | held-out | base writer; rule checks and NLI verifier | 1.7% | 0.4% |
| Round 8 | held-out | fine-tuned writer; rule checks | 98.6% | 1.9% |
| **Round 9, adopted** | held-out | fine-tuned writer; quote repair, rule checks | **98.9%** | **0.8%** |
| **Round 9, adopted** | local | same | 100% | 0.2% |

<!--@writers-->
![Rounds 8 and 9 on the held-out requests: three writer configurations against the limits fixed in advance (dashed lines)](../results/figures/writer_rounds.png){width=100%}

- **The base writer could not be trusted, and filtering whole answers did not fix it.** 36.0% of its raw claims on held-out requests were unsupported. A popular safeguard, an entailment (NLI) verifier, protected only by rejecting nearly everything: its confidence was almost unrelated to whether a text was supported (rank correlation -0.08), and it accepted only 29% of faithful teacher answers.
- **Fine-tuning helped most.** Trained on 3,283 checked teacher answers, the writer's unsupported claims fell from 36.0% to 2.0%. It still missed the second limit narrowly (11.5% of its answers contained an unsupported claim against a limit of 10%), so by the rule it was **not adopted**.
- **Quote repair closed the gap.** Reading the faulty answers showed one pattern: the facts were right, and the errors sat in sentences that report a review. The sentence-level guard brought the claims shown without support to 0.8% and the answers containing one to 4.8%, under the unchanged limits: **adopted**. In 25.8% of the answers the guard replaced a sentence by the original quote; 74% are shown exactly as written.

## 5.4 The customers' own languages (RQ6)

On the first local set the systems built on English data did poorly: the selected 4B pipeline reached NDCG@10 0.556 against 0.805 for the cloud model, and hand-written rules read the child's age in 2 of 30 Sinhala-script requests. A first remedy, 810 training requests translated into Sinhala and Singlish, lifted reading from 0.574 to 0.691 but ranking only within noise. Two follow-up rounds then addressed the gap.

**Data written for the context.** Translated rows keep English sentence shapes. For round 10 the teacher wrote requests from scratch, guided by the language profile measured on the WhatsApp chats (Section 2.1) and a seeded grid of language, length and stated facts; 1,155 of 1,430 passed the checks, at a cost of $2.77. The 0.5B reader was retrained in seven minutes. In the chat it first made conversations worse (56 of 63 scripted turns correct against 61): for a fragment such as "under 4000" it invented interests, because its data had two requests of four words or fewer. Adding 462 follow-up fragments fixed this (62 of 63).

**Confirmation on a fresh set.** Because the first local set had been used in several rounds, a second set of 120 requests was written, double-annotated and frozen, and the rule was fixed before any system ran on it (Table 11, Figure 11).

**Table 11.** Fresh local test set (120 requests in Singlish, Sinhala script, mixed script and English; each system run once).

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

- **Confirmed and adopted.** Against the previous local reader, reading rises by +0.160 [+0.127, +0.193] and NDCG@10 by +0.112 [+0.057, +0.169]; against the 4B reader NDCG@10 is higher by +0.119 [+0.065, +0.174] with fewer violations. The retrained 0.5B reader is now the reader of the local chat.
- **The gap to the cloud model is halved**: 0.126 against 0.245 for the 4B reader. English reading did not suffer (+0.057 and +0.007 on the two English sets).
- **A smaller model with the right data beat a model eight times larger**, the lesson of the English rounds repeated.
- **What did not help:** a multilingual embedding model (+0.030, interval includes zero).
- **What remains:** Sinhala script (0.598 against 0.877); the catalogue text and the embedding model are English.

## 5.5 The working system under test

The chat was tested through its HTTP interface with no cloud call (`scripts/evaluation/system_eval.py`; Table 12, Figure 12).

**Table 12.** System test of the chat with the adopted reader and writer (`results/system_v3`, `results/system_v2`).

| Test | Result |
|:--------------------------------------------|:------------------------------------------------------------|
| Fresh local requests (120), one message each | 120 answered; 103 with toys, 17 with a question back; reading 0.854 |
| Ranking of the first reply | NDCG@10 0.741 over the requests that received toys; 0.636 over all requests |
| Scripted conversations (26, three languages) | 62 of 63 turns correct; 13 of 13 follow-up answers; 40 of 40 result lists within age and budget |
| Stress cases and malformed requests | all answered; 10 of 13 written expectations met; service stayed healthy |
| Speed | 2.1 s per answer with model-written reasons; 0.2 s with local-language reasons |
| Load (4B configuration) | 122 requests in five minutes, no error; six simultaneous requests in 16 to 17 s |
| Resources (4B configuration) | 8.7 GB wired memory of 24 GB; 52 to 57 W; no cloud token |

<!--@latency-->
![Where the time of one answer goes: median seconds per stage (4B reader and fine-tuned writer)](../results/figures/latency_breakdown.png){width=88%}

The served system is the evaluated system: for every request that received toys, the form and the top ten returned by the API are identical to the offline run of the same reader. It asks before it guesses, which costs first-turn ranking (0.636 over all requests) and is repaid only when the customer answers. The conversations were scripted by the founder and several rules were fixed on them, so this is a system test, not a user study.

> **For the decision.** On WhatsApp-style requests the assistant understands English well, Singlish and mixed script well after local retraining, and Sinhala script poorly; its text is checked to a limit fixed in advance; and it runs on one small machine. What it has not yet met is a real customer.

# 6 Comparative Analysis: Baseline to Final System

Table 13 traces the path from the baseline to the final system and Table 14 lists every technique tried with its decision; Figure 13 shows the lesson that recurs.

**Table 13.** Improvement rounds: one hypothesis and one main change per round (`docs/iterations/`).

| Round | Change | Key result | Decision |
|:------|:--------------------------------------|:----------------------------------------|:----------------------|
| 1 | Keyword baseline and evaluation harness | first end-to-end numbers | add meaning-based search |
| 2 | Hybrid retrieval | +0.103 NDCG@10 over keyword search | kept |
| 3 | Fine-tuned 0.5B reader: templates, a larger model, then distilled data | only realistic distilled data helped | adopt distilled reader |
| 4 | Transparent hand-tuned scorer | changed NDCG@10 by less than 0.01 | dropped |
| 5 | Evidence-grounded writers and checks | 1.0% unsupported, but 93% template | trust-first |
| 6 | Newer open models as reader and writer | 4B reader: reading 0.840 to 0.864 | reader adopted; writer rejected |
| 7 | Held-out test set; local-context dataset | fine-tuned readers clearly ahead of rules | final comparison |
| 8 | Fine-tuned writer | unsupported claims 36.0% to 2.0%; one limit missed | not adopted |
| 9 | Quote repair | 0.8% unsupported; both limits met | adopted |
| 10 | Reader trained for the local context | fresh local set: 0.730 against 0.611 | adopted for the local chat |
| 11 | Reasons in the customer's language | no model call; grounded by construction | chat default for local languages |

<!--@iters-->
![Round 3 (on the 80 draft requests of that time): realistic distilled training data, not model size, fixed the small reader](../results/figures/slm_iterations.png){width=88%}

**Table 14.** Techniques tried, what was found, and what was decided. Negative results are kept: they tell a small business what not to spend on.

| Technique | Finding | Decision |
|:------------------------------|:------------------------------------------------------|:--------------|
| Hybrid retrieval | +0.103 NDCG@10 over keyword search | kept |
| Reader on template data; a larger reader on the same data | at or below the rule reader; no gain from size | replaced |
| Training data distilled from a large model | closed most of the reading gap for a few dollars | kept |
| JSON grammar for prompted models | validity, not accuracy | kept for prompted models |
| 4-bit quantisation | no measurable loss; half the memory | kept |
| Newer small writers | own text shown in 1.7 to 3.9% | rejected |
| NLI verifier as a filter | protects only by rejecting; blocks 71% of faithful answers | not used |
| Local 4B model as judge | weighted kappa 0.62, below the 0.70 fixed in advance | rejected |
| Fine-tuned writer alone | 2.0% raw unsupported claims; one limit missed | improved, not adopted |
| Quote repair | both limits met | adopted |
| Translated local training rows | reading up, ranking within noise | superseded |
| Requests written for the local context, and fragments | +0.112 NDCG@10 on a fresh set | adopted |
| Multilingual embedding model | interval includes zero | not adopted |
| Prompted 4B reader | level with the selected reader in English; 12 times the tokens; more violations on local requests | alternative, needs no training |

Three patterns run through the comparison. **Each step of understanding adds quality**: from keyword search to rules to fine-tuned readers, held-out NDCG@10 rises from 0.354 to 0.536 to 0.689 and violations fall from 21.8% to 4.6%. **Data beats size**: twice, a small model with data written for the task beat a larger model. **Guards beat filters**: repairing a sentence kept the model's text and its honesty, where rejecting whole answers kept neither.

# 7 Outcome for the Business: Is It Worth Extending to All Channels?

**Table 15.** The decision question, part by part.

| Question | Evidence | Answer | What it means for the next stage |
|:--------------|:--------------------------------------------|:----------------------|:------------------------|
| **Well enough?** | English: 0.689, within 0.030 of the cloud model; local: 0.730 against 0.856 after local retraining | Yes in English and Singlish; Sinhala script behind | collect real requests in Sinhala script first |
| **Safely enough?** | 0.8% of claims unsupported; age never relaxed; asks for a missing age; 3.4% (English) of top-10 toys outside the true age when age is misread | Yes for the text; age reading needs oversight | staff approve replies in the pilot |
| **Cheaply enough?** | no fee against $12.32 per 1,000; $23.23 of training data; 8.7 GB of a 24 GB machine | Yes; cost alone does not decide | measure volume over all channels |
| **Does it work as a product?** | 120 of 120 answered; 62 of 63 conversation turns; 2.1 s | Yes, in scripted tests | real customers are the next test |

**What the outcome rests on.** It does not rest on cloud fees: at the volume measured on WhatsApp (605 conversations a month) a cloud service at $12.32 per 1,000 requests would cost a few tens of dollars a month (Figure 14), and the cloud model is still better in Sinhala script. It rests on four other things: customer messages stay inside the business; the cost is fixed whatever the volume across channels and showrooms becomes; the guard built here (evidence selection, quote repair, rule checks) is under the business's control and applies to any writer; and the engineered data is needed for every option. Table 16 compares the options; the choice between them can wait for the pilot.

<!--@costvol-->
![Cloud fees per month against request volume, at the fees measured per request](../results/figures/cost_volume.png){width=66%}

**Table 16.** Three ways to run the assistant.

| Option | English ranking | Local ranking (fresh set) | Fee per 1,000 | Customer messages | Status |
|:------------------------------------|---------:|-----------:|:--------------|:------------------|:----------------------|
| A. Small models on the business's machine | 0.689 | 0.730 | $0 | stay in the business | built and tested here |
| B. Large cloud model only | 0.719 | 0.856 | $11.45 to $13.46 | go to a provider abroad | measured as the reference |
| C. Hybrid: small models first, cloud model for Sinhala-script requests | between | between | per fallback | only fallbacks leave | to test in the pilot; not measured |

**The staged path** (Figure 15, Table 17). Each stage starts only when the one before has met its criterion.

<!--@plan-->
<!--landscape-->
![From the study to deployment: a staged plan with a criterion for every stage](../architecture/12_staged_plan.png){width=100%}

**Table 17.** Proposed stage criteria and the main risk each stage handles. The limits on claims reuse the rule of rounds 8 and 9.

| Stage | First task | Exit criterion | Main risk handled |
|:----------------|:--------------------------|:------------------------------------|:----------------------------------|
| 1 WhatsApp, real data | count buying-advice requests in the chats; price the work per channel | 300 or more real requests with blind human labels; catalogue with verified age range, price and stock | modelled data may not represent real requests; personal data needs consent and anonymisation first |
| 2 WhatsApp pilot | staff approve every reply | at most 2% of claims unsupported; no approved reply outside the child's age | a misread age (3.4% English, 12.2% first local set); weak Sinhala-script reading |
| 3 Other channels and showrooms | one more channel; one showroom display | stock filter verified against the shelf; staff sign-off | capacity (one request at a time, about 24 answers a minute); voice needs speech recognition |

**What the study could not price.** The cost of extending each channel, the number of buying-advice requests across channels and the staff time saved are outside this study, and the business thresholds were not fixed in advance; only the model rules were. Stage 1 begins with these measurements.

# 8 Limitations, Trade-offs and Professional Judgement

## 8.1 Limitations

The submission was reviewed in several rounds by independent AI reviewer agents (examiners, an auditor of the numbers and a business reader), each without sight of the others' reports. What they found and could be fixed was fixed; what remains is stated here, most important first.

1. **No human-labelled ground truth and no real requests.** Every evaluation request was written by a language model, and gold forms, relevance grades and claim judgments come from models of one family, which also served as teacher and reference. This plausibly favours the cloud reference and readers that imitate the teacher. The founder's check of 100 forms was not blind.
2. **The local-context dataset is modelled.** The WhatsApp chats supplied the language profile only; the 598 products extend 118 real ones, and all reviews and requests are modelled. The modelled requests were not validated against real ones by a native speaker. The local results describe a realistic setting and must be confirmed on real requests.
3. **Age safety depends on the reader.** A misread or invented age is not caught; the age filter is only as good as the parsed age ranges; one stress case lost a newborn age.
4. **Sinhala script is far behind** (0.598 against 0.877), and the local-language reasons are fixed local sentences around facts and the original quote, not model-written text; their wording needs a native speaker's review.
5. **Explanations.** 4.8% of the model-written answers still contain an unsupported claim, mostly a distortion that reuses the quote's own words, which a lexical guard cannot catch. Repair on the base writer already meets both limits; what fine-tuning adds is natural text, which no reader study measured. The held-out set was used twice for the writer.
6. **Statistical power and selection.** With 90 to 120 requests per set, several gains are within noise; each adapter was trained once with one seed; the development sets were reused across rounds.
7. **System test.** One machine, one request at a time; conversations scripted by the founder with rules fixed on them; five minutes of load; no real users. First-turn ranking as served (0.636) is below the offline figure because the assistant asks back. Stress expectations met fell from 11 to 10 of 13 with the 0.5B reader.
8. **The business case is not priced**, and at today's WhatsApp volume a cloud service would also be cheap; the cloud reference was not optimised for cost.
9. **Scope and transfer.** One store, one product domain, one channel, no Tamil, no voice; the Apple-silicon stack is not a typical rented virtual machine; the showroom stock filter is untested.
10. **Reproducibility gaps.** The 4B adapter cannot be rebuilt exactly (resumed once, accepted at 800 of 1,000 steps); the embedding model's revision was pinned only in round 10; cloud calls do not reproduce exactly and are cached.

## 8.2 Trade-offs for a small business

**Table 18.** The trade-offs the results put numbers on.

| Trade-off | What was chosen | What it cost |
|:------------------------------|:----------------------------------------|:------------------------------------------|
| Quality against fee and privacy | small models on the business's machine | 0.030 NDCG@10 in English, 0.126 on local requests |
| Trust against natural text | a 2% limit on unsupported claims | template answers until round 9; a quarter of answers still carry a quoted sentence |
| Asking against guessing | ask for a missing age | first-turn ranking 0.636 instead of 0.741 |
| Model size against data | a 0.5B reader with local data over a 4B reader | lower English ranking on a small sample; one more stress expectation missed |
| Local-language naturalness against checkability | fixed local sentences around facts and quotes | no model-written Singlish or Sinhala |
| Speed against machine safety | pre-flight and monitor obeyed | several stopped runs, redesigned |

## 8.3 Professional judgement and reflection

- **The cheap question first.** The study was scoped to one channel and to modelled data so that the idea could be tested before money went into every channel, and without using a customer message as data.
- **Guarding the evaluation.** Leaks of evaluation phrasing were found and removed; a frozen held-out set was added because the development requests had been used too often, and it changed a conclusion; a fresh local set was built before claiming the local result.
- **Rules before results.** The rules rejected a newer writer, a local judge and the first fine-tuned writer. In round 8 the writer missed its limit by 1.5 points; the method was improved, not the rule.
- **Trust first.** A wrong "safe" or "no small parts" is the most harmful error for a toy retailer, so coverage was sacrificed to the 2% limit until the writer could meet it.
- **What would be done differently.** Freeze the held-out set before development, collect a blind human-labelled sample early, include Sinhala and Singlish from the first round, and choose multilingual components from the start.

# 9 Ethics, AI Use and Conclusion

**Children's safety and privacy.** The age filter is never relaxed, the assistant asks for a missing age, and no explanation may claim a safety property the evidence does not state; an explanation is still not a safety assessment, so a deployment should show the manufacturer's age label. The WhatsApp exports are personal data: they were parsed and anonymised on the founder's machine, stay outside the repository, and only counts were used. The working system stores no message text.

**AI use.** A coding assistant (Claude Code) wrote most of the code, documents and figures under the founder's direction. Large models served as offline teacher, comparison system, judge and annotators under written protocols, and modelled parts of the local-context dataset; the logged API cost of the project is $150.10. No cloud model is called at request time. The founder defined the problem and scope from the founder's own business, set the research questions, took the decisions at each checkpoint and checked 100 test forms by hand.

**Conclusion.** Starting from one channel, the study engineered the WhatsApp data into a usable profile, built the assistant on small models and measured it against every reasonable alternative. In English a fine-tuned small reader ranks far above keyword search and rules (0.689 against 0.354 and 0.536) and close to a large cloud model (0.719), at no fee. Its explanations are held to a limit fixed in advance: 0.8% of claims unsupported, with the model writing 99% of the answers. In the customers' own languages a small reader retrained with data written for the local context reaches 0.730 against 0.856, half the earlier gap, with Sinhala script still behind. The models run as a working chat assistant on one 24 GB machine. For the founder the answer is yes, in stages: the approach is worth extending beyond WhatsApp, beginning with real requests and human labels, and the showroom assistant is the same system behind one more interface.

**Future work**: real WhatsApp requests with consent and human labels; Sinhala-script data and Sinhala text in the catalogue and the search; a pilot with staff approval; the other channels and the showroom display; a writer for the local languages with a guard that can check it.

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

Willard, B. T. and Louf, R. (2023) 'Efficient guided generation for large language models', arXiv:2307.09702.

Xiao, S. et al. (2023) 'C-Pack: packaged resources to advance general Chinese embedding', arXiv:2309.07597 (BGE models).

Software: MLX and mlx-lm (github.com/ml-explore); llama.cpp (github.com/ggml-org/llama.cpp).

# Appendix A Reproducibility checklist

**Code and environment**

- **Dependencies listed: yes.** `requirements.txt` and `requirements-lock.txt` (for example torch 2.15.0, mlx 0.32.5, mlx-lm 0.32.2, transformers 5.24.1, sentence-transformers 6.3.0, bm25s 0.3.17, fastapi 0.168.3); Python 3.11; llama.cpp 1.1.0 for GGUF models. The only secret is an API key for the comparison system and the judge (`.env.example`); the working system needs none.
- **Hardware specified: yes.** One machine, Apple M5 Pro (6 performance and 12 efficiency CPU cores, 20-core GPU), 24 GB unified memory, macOS 26. Training: 0.5B reader 7 minutes, writer 22 minutes, 4B reader under 3 hours.
- **Random seeds: yes.** Seed 42 for data, training, retrieval and statistics (10,000 bootstrap resamples); local models decode at temperature 0. Cloud outputs cannot be seeded, so all judgments and cloud outputs are cached and every table can be recomputed without new calls.

**Data**

- **Data availability: public, with one exception.** Amazon Reviews'23 Toys and Games (Hou et al., 2024); `scripts/data/run_all.sh` rebuilds the research dataset in about 20 minutes. The repository holds the four request files with gold forms, annotation records, cached judgments, all training data and the local-context tables. The exception is the store's WhatsApp and catalogue exports, which are personal or business data and stay outside the repository; their aggregate statistics are in `data/local/corpus_stats.json` and `style_profile.json`.
- **Splits defined: yes.** Table 6; request files `eval/queries/parent_requests.jsonl` (90), `test_requests.jsonl` (120), `lamaa_requests.jsonl` (90), `lamaa2_requests.jsonl` (120), the last three fixed by checksum files.
- **Preprocessing: yes.** Section 2, `configs/data.yaml`, notebooks 01 to 04.

**Model and training**

- **Hyperparameters: yes.** `configs/*.yaml`. LoRA rank 16, alpha 32, dropout 0.05, learning rate 2e-4, effective batch 8, 1,000 steps for readers (4B adapter accepted at 800), 600 for the writer, maximum sequence 512; inference at most 160 tokens (reader) and 120 (writer) at temperature 0. Retrieval: BM25 k1 1.5, b 0.75; 200 candidates per retriever; RRF k = 60. Quote repair: overlap 0.85, fact coverage 0.9.
- **Architecture: cited.** Readers: Qwen2.5-0.5B-Instruct and Qwen3.5-4B, 4-bit, with LoRA. Writer: Qwen2.5-1.5B-Instruct, 4-bit, with LoRA. Embeddings: bge-small-en-v1.5. Model files are pinned by repository revision and SHA-256 (`configs/local_model_pins.yaml`); the six fine-tuned adapters are in `models/` with checksums (`models/README.md`).
- **Scripts and decision rules: yes.** `reproduce.sh` lists the ordered commands; decision rules are in `configs/local_models.yaml`, `configs/explain.yaml` and `configs/round10.yaml` as committed before the runs; each round has a record in `docs/iterations/`; 697 unit tests.

# Appendix B Running the system

```
git lfs pull && uv venv --python 3.11 && uv pip install -r requirements-lock.txt && uv pip install -e .
final2/chat-system/run_chat.sh                            # chat on http://127.0.0.1:8000 (local dataset, adopted models)
DATASET=amazon final2/chat-system/run_chat.sh             # the same chat on the research dataset
python scripts/evaluation/system_eval.py --out system_v3  # system test through the API
python scripts/reports/make_figures.py && pytest -q       # figures from results/; unit tests
```
