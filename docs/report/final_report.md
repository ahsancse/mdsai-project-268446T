# Small Models, Big Trust: Building Evidence-Grounded Toy Recommendations with Small Language Models
<!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 1-2) -->
<!-- Source comments ("src") give paths relative to the repository root. Citations with line numbers were written for the draft of 29 November 2026: files under src/ and scripts/ are cited as in commit 7aebb1f (check with "git show 7aebb1f:<path>") unless a comment names commit 9465d3a, and all other repository files as in commit 5f74228. Citations added on 30 November 2026 name the file and the field, table or section, as on the main branch. PDF line numbers refer to pdftotext -layout output; the Student Guide lies outside the repository (../Capstone Project – Student Guide.pdf). -->

**CS5998 Capstone - Final Report**

Student 268446T · Master of Data Science & Artificial Intelligence (MDSAI) · 30 November 2026
<!-- src: ../Capstone Project – Student Guide.pdf (pdftotext -layout, line 2) -->

Repository (public): <https://github.com/ahsancse/mdsai-project-268446T>; this report describes the main branch of the repository. <!-- src: .git/config:9 (remote origin) -->

*Use of artificial intelligence (AI) tools.* Claude Code wrote most of the code, documents and figures under the author's direction, and Claude models wrote and annotated the request sets and the local-context dataset under written protocols (Section 3.4). <!-- src: README.md:132-135; README.md:78; docs/data/evaluation_sets_card.md (Held-out test requests; Lamaa-style requests; Local-context dataset) --> This report was also prepared with Claude Code (Section 10, Appendix F).

# Abstract

Small businesses can cut the cost of large language model (LLM) services by running small, specialised models on hardware they already have, keeping a large cloud model only where it is worth its price. This project tests that idea for Lamaa World, a Sri Lankan online toy store. A fine-tuned small language model reads a parent's request into a preference form, hybrid retrieval finds toys, and explanations use only product facts and customer reviews, all on one machine with an Apple M5 Pro chip and 24 GB of memory. <!-- src: README.md:5-10; README.md:58-67; docs/iterations/round_6.md (Setup, Machine) --> On Amazon Reviews'23 data (33,952 products) and 90 development requests, the pipeline raised ranking quality (NDCG@10) over keyword search from 0.619 to 0.745, showed no significant difference from a rules + template system and stayed below a cloud-model version (0.805), at no cloud cost. <!-- src: data/README.md:12-13; results/summary.md:11-14, 24, 122 --> Only 1.0% of the claims it showed were unsupported, but through abstention: its writer's own text appeared in 7.0% of explanations, with 12.4% of its claims unsupported. <!-- src: results/summary.md:63, 70, 72 --> Under pre-registered rules, a fine-tuned Qwen3.5-4B reader was adopted (NDCG@10 0.764) and no newer local writer was. <!-- src: results/round_6/stage_c/adoption.json (decision); results/round_6/stage_c/summary.csv (M6_r, ndcg@10) --> On 120 held-out requests the rule reader's field accuracy fell from 0.900 to 0.715, and on 90 requests in Sinhala, Singlish (Sinhala in Latin letters) and English to 0.583, while the cloud reader kept 0.948 and 0.931. <!-- src: results/round_test/pre/summary.csv (form_field_accuracy); results/round_local/parts/cloud/summary.csv (form_field_accuracy) --> All request sets and labels were written and annotated by LLMs under written protocols. <!-- src: docs/data/evaluation_sets_card.md --> Small-pipeline results on the held-out and local-context requests, and a local-judge study, are pending.

# Contents

- Abstract
- 1 Introduction
- 2 Background and related work
- 3 Data and evaluation sets
- 4 System design
- 5 Evaluation methodology
- 6 Iterative development
- 7 Results on the Amazon data (RQ1-RQ4)
- 8 Local open-weight models (RQ5) and the local context (RQ6)
- 9 Discussion
- 10 Ethics, AI use and responsible deployment
- 11 Conclusion and future work
- References
- Appendices A-F: reproducibility checklist; configuration; prompts and labelling conventions; failure modes; changes since Milestone 1; AI-use statement

# 1 Introduction

## 1.1 Problem and context: Lamaa World

Lamaa World is the author's own online toy store in Sri Lanka (https://lamaaworld.lk). <!-- src: data/README.md:33; docs/milestones/m1_project_definition.pdf (pdftotext -layout, line 3) --> Parents message the store to ask what to buy, for example "my son is 5 and loves cars, something he can learn from, under Rs 5,000, nothing with small parts", and staff answer by hand. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 3-4); README.md:5-6 --> A web store understands only categories and a price slider, so most of the meaning is lost; chat assistants built on large language models (LLMs) keep the meaning, but nothing checks their answers, which may state an untrue age or feature, and every message goes to a paid service abroad (Figure 1). <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 12-16) -->

![The two problems seen at Lamaa World](../project_definition/supporting/figures/problem.png){width=80%}

Figure 1: Store filters lose the meaning of a parent's request; a general chatbot keeps it, but nothing checks the answer (Milestone 1 report). <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 21-22); docs/project_definition/README.md:32 -->

The motivation is practical. Small businesses can cut LLM and token costs by running small, specialised models on hardware they already have, keeping a large cloud model only where it is worth its price. The hardware of this study is therefore a benchmark of what a small business can run: one machine with an Apple M5 Pro chip (6 performance and 12 efficiency central processing unit (CPU) cores, a 20-core graphics processing unit (GPU)) and 24 GB of unified memory, the class of machine a small business already owns or can rent as one small virtual machine. <!-- src: docs/iterations/round_6.md (Setup, Machine) -->

In this project a small language model (SLM) of 0.5 billion parameters (0.5B), fine-tuned for one job, reads the request into a preference form; conventional retrieval finds matching toys; and each choice is explained only from product facts and customer reviews. <!-- src: README.md:7-9; README.md:58-60 --> A cloud LLM is the comparison system, the judge and the offline teacher for training labels, but never part of the small-model pipeline at request time, in line with the Student Guide's rule that LLM calls "must not be the project". <!-- src: README.md:80; docs/architecture.md:35-40; ../Capstone Project – Student Guide.pdf (pdftotext -layout, line 384) --> The store's catalogue export lists names, categories and prices but no reviews or age labels, so the method was developed on the public Amazon Reviews'23 Toys & Games data (Hou et al., 2024). <!-- src: docs/data/evaluation_sets_card.md (Local-context dataset, What is real, What is modelled); data/README.md:3-6 --> The study was then extended in two directions: newer open-weight models run locally, and a modelled local-context dataset with requests and reviews in Sinhala, Singlish (Sinhala written in Latin letters) and Sri Lankan English. <!-- src: docs/iterations/round_6.md (Why this round); docs/data/evaluation_sets_card.md (Roles of the splits) --> The main question, fixed in Milestone 1, is whether a small model trained for one narrow task can support useful and honest toy recommendations while using far fewer tokens than a large model. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 23-25) -->

## 1.2 Research questions (RQ1-RQ6)

Six research questions (RQs) break this down (Table 1). RQ1-RQ4 keep their Milestone 1 wording; RQ5 and RQ6 were added in the final phase. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 26-29); docs/iterations/round_6.md (Why this round); docs/data/evaluation_sets_card.md (Local-context dataset, Question it answers) -->

RQ1-RQ4 compare four systems: the keyword baseline (B0_bm25), standing in for the store's search today; rules + template (M_rules_final), the same retrieval as the proposed system with a rule-based reader and template explanations; the small-model pipeline (M_slm_final); and the large-model version (L_llm_final), in which Claude Sonnet 5.5 reads the request and writes the explanations. <!-- src: README.md:35; src/toyrec/systems.py:7,30-38; docs/architecture.md:37; results/summary.md:9-14 --> Throughout, the *reader* turns a request into the preference form (age, maximum budget in Sri Lankan rupees (Rs), interests, product type, things to avoid), and the *writer* produces the explanation. <!-- src: docs/architecture.md:20; src/toyrec/extract/schema.py:19 -->

Table 1: Research questions, main measures and where each is answered.

| RQ | Question | Main measures | Section |
|:----|:----------------------------------------------|:-------------------------------------|:---------|
| RQ1 | Does the small model read a parent's request (age, interest, budget) as accurately as a large model? | Accuracy of each form field; interests F1 | 7.1, 7.7 |
| RQ2 | Does the new pipeline find the right toys at least as well as keyword search and the large-model version? | NDCG@10, Recall@10, share of top-10 items breaking a stated constraint | 7.2, 7.7 |
| RQ3 | Does writing only from real evidence reduce untrue claims? | Share of unsupported claims in raw and shown explanations; share of explanations shown as model text | 7.3, 7.4 |
| RQ4 | How much smaller are the token use, waiting time and cost? | Cloud and local tokens; median and 95th-percentile latency; cloud cost per 1,000 requests | 7.5 |
| RQ5 | Can a newer open-weight model of at most 4B parameters, quantised and run locally with llama.cpp or MLX, close the gap to the cloud model as reader and writer, and can a local model stand in for the cloud judge - at what latency, memory and energy cost? | Reader and writer quality against the cloud model; agreement with the cloud judge; latency and memory | 8.1-8.6 (judge pending) |
| RQ6 | Does the approach carry over to the local context - requests and reviews in Sinhala, Singlish and Sri Lankan English and a local catalogue - and what does it take to adapt the reader? | Reading accuracy by language; ranking and honesty on the local-context dataset | 8.7 (partly pending) |

<!-- src: RQ1-RQ4 wording: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 26-29); measures: results/summary.md:9, 33, 57, 118; RQ5 wording: docs/iterations/round_6.md (Why this round); RQ5 design: configs/local_models.yaml (decision:); RQ6: docs/data/evaluation_sets_card.md (Roles of the splits; Local-context dataset) -->

## 1.3 Contributions and limitations

The project makes six contributions:

1. **A documented research dataset** of 33,952 children's products and 648,752 reviews from a seeded script pipeline, with an age-parsing bug affecting 3,659 products (11.5%) fixed (Section 3). <!-- src: data/README.md:12-13; data/README.md:25-30; configs/data.yaml:13 -->
2. **A local small-model pipeline**: a 0.5B reader fine-tuned with low-rank adaptation (LoRA) on 4,485 request-form pairs, form-driven hybrid retrieval, rule-based evidence selection and a 1.5B writer behind three checks, with a template as fallback (Section 4). <!-- src: README.md:58-67; docs/milestones/m2_checkpoint.md:41; data/extractor_distil_v3/train.jsonl (4,485 lines) -->
3. **A controlled comparison with a held-out test set**: four systems on 90 development requests, with pooled relevance judging, 95% bootstrap confidence intervals (CIs) and paired tests, and 120 double-annotated test requests frozen before any system ran on them (Sections 3.4, 5 and 7). <!-- src: results/summary.md:3, 18, 40, 94; docs/data/evaluation_sets_card.md (Held-out test requests) -->
4. **A risk-coverage analysis of the explanation checks**, which shows that the small pipeline is honest mainly by abstaining (Section 7.4). <!-- src: results/analysis/risk_coverage_summary.csv; scripts/evaluation/risk_coverage.py (docstring) -->
5. **A pre-registered study of newer local models** under a hardware safety protocol, in which a fine-tuned 4B reader was adopted and no local writer was (Section 8). <!-- src: docs/iterations/round_6.md (Pre-registered decisions; Decision) -->
6. **A local-context dataset and request set** in Sinhala, Singlish and Sri Lankan English, built on the store's catalogue, with reader training data in those languages (Sections 3.5 and 8.7). <!-- src: docs/data/evaluation_sets_card.md (Local-context dataset); data/local/processed/stats.json -->

Section 9.3 discusses the limitations: how the labels were produced, the reuse of the development requests, the modelled local data and the results still pending.

## 1.4 Structure

Sections 2-6 cover related work, data, system design, evaluation method and the development rounds. Section 7 reports RQ1-RQ4, including the held-out test set, and Section 8 reports RQ5 and RQ6. Sections 9-11 discuss the results, cover ethics and AI use, and conclude. Appendix A is the reproducibility checklist required by the Student Guide. <!-- src: ../Capstone Project – Student Guide.pdf (pdftotext -layout, lines 98-103 and 161-168) -->

# 2 Background and related work

## 2.1 Small language models on small-business hardware

The open-weight Qwen2.5 family (Qwen Team, 2024) includes instruction-tuned models from 0.5B parameters under an Apache 2.0 licence. <!-- src: docs/project_definition/supporting/12_slm_design_and_training.md:11-18; configs/local_model_pins.yaml (q25_0p5b, q25_1p5b: license) --> The reader is built on Qwen2.5-0.5B-Instruct and the writer is Qwen2.5-1.5B-Instruct, both as 4-bit builds run with MLX and mlx-lm (Apple ml-explore); llama.cpp (ggml-org) is the second runtime of the local-model study. <!-- src: docs/cost_and_dependencies.md:32-34; configs/extractor.yaml:3-4; configs/explain.yaml:8; configs/local_models.yaml (runtimes:) --> Batched-serving techniques such as PagedAttention (Kwon et al., 2023) matter little at the store's estimated load of tens to low hundreds of chats per day; what matters is single-request latency and memory on one machine. <!-- src: docs/project_definition/supporting/14_end_to_end_feasibility.md:52 -->

## 2.2 Distillation, fine-tuning and constrained output

Knowledge distillation trains a small student to imitate a larger teacher, originally by matching its softened output probabilities (Hinton et al., 2015). This project uses a data-level form: an offline teacher, Claude Sonnet 5.5, wrote and labelled realistic parent messages, and the student learns from that text and those labels. <!-- src: README.md:75; docs/iterations/round_3.md:72-77 --> LoRA freezes the pretrained weights and trains small low-rank update matrices (Hu et al., 2022), and QLoRA keeps the frozen base in 4-bit precision (Dettmers et al., 2023); the reader's adapter combines the two. <!-- src: configs/extractor.yaml:4, 10-12; scripts/training/train_extractor.py:25-31 --> Guided generation enforces an output format during decoding with a finite-state machine (Willard and Louf, 2023). llama.cpp offers it as a grammar built from a JSON (JavaScript Object Notation) schema and MLX does not, so every model output is validated against the form's schema. <!-- src: docs/iterations/round_6.md (Setup, Runtimes); docs/failure_modes.md (F1, F19) -->

## 2.3 Hybrid retrieval

BM25 weights query terms that are frequent in a document and rare in the collection (Robertson and Zaragoza, 2009), but it matches words, not meaning. Dense retrieval compares separately encoded query and document vectors, made practical by Sentence-BERT (Reimers and Gurevych, 2019); the project uses bge-small-en-v1.5 (Xiao et al., 2023). <!-- src: docs/iterations/round_2.md:12; configs/retrieval.yaml:10 --> Reciprocal rank fusion (RRF) sums 1/(k + rank) across ranked lists and needs no training (Cormack et al., 2009); the project uses that paper's k = 60. <!-- src: configs/retrieval.yaml:16; docs/iterations/round_2.md:13 -->

## 2.4 Grounded explanations and abstention

Retrieval-augmented generation (RAG) conditions a generator on retrieved passages, so that its output can be checked against a source (Lewis et al., 2020), yet hallucination persists (Ji et al., 2023). Honesty is measured here in the manner of FActScore (Min et al., 2023): a judge splits each explanation into atomic factual claims and labels each against the evidence the writer had. <!-- src: docs/iterations/round_5.md:17-18; results/summary.md:57 --> Natural language inference (NLI) models, which test whether a premise entails a hypothesis, offer a cheaper check at request time; SummaC showed that they detect inconsistency well sentence by sentence (Laban et al., 2022). The small pipeline's verifier is such a cross-encoder, built on DeBERTaV3 (He et al., 2023). <!-- src: docs/iterations/round_5.md:53-54; configs/explain.yaml:16-17 --> A system that may decline to show model text trades coverage, the share of answers it gives in its own words, against risk, the error rate within them; Section 7.4 reports both. <!-- src: scripts/evaluation/risk_coverage.py (docstring) -->

## 2.5 LLM judges and pooled relevance judgments

NDCG (normalised discounted cumulative gain) rewards highly relevant items placed near the top of a list, using graded judgments (Järvelin and Kekäläinen, 2002). Assessors disagree, but comparisons between systems stay fairly stable across assessors (Voorhees, 2000), so the main claims here are paired differences on shared judgments. Unjudged items count as non-relevant, which distorts measures when judgments are incomplete (Buckley and Voorhees, 2004). Strong LLM judges can approach human agreement but show position, verbosity and self-enhancement biases (Zheng et al., 2023); a carefully prompted LLM can label search relevance about as accurately as human labellers (Thomas et al., 2024), and Faggioli et al. (2023) set out the arguments for and against fully automatic judging. Here Claude Opus 5.5 grades pooled (request, product) pairs and checks claim support. <!-- src: docs/judge_audit.md:3; README.md:76 -->

# 3 Data and evaluation sets

## 3.1 Source, processing and filters

The project uses Amazon Reviews'23, released for research by the McAuley Lab at the University of California San Diego (Hou et al., 2024); its Toys_and_Games category holds 16.3 million reviews on 890.7 thousand products. <!-- src: docs/project_definition/supporting/02_dataset_summary.md:4-5, 9 --> Six scripts (`scripts/data/01-06`) rebuild the dataset in about 20 minutes, with the seed (42) and every threshold in `configs/data.yaml`. <!-- src: data/README.md:64, 69-76; configs/data.yaml:13 -->

Starting from the official 5-core file, a product must have a title, some description or feature text, the main category Toys & Games, at least 10 Amazon ratings and a manufacturer recommended minimum age of at most 12 years. <!-- src: data/README.md:37-46; configs/data.yaml:16-21 --> A review must have 30-5,000 characters and date from 2015 or later, and only the latest review per user and product is kept; a product needs at least 15 such reviews, and its 20 most helpful are kept, so evidence depth is uniform. <!-- src: data/README.md:47-49; configs/data.yaml:24-27, 31-32 --> The largest cut is that only 34,621 of the 101,685 children's products have at least 15 qualifying reviews; a seeded, subcategory-stratified sample then removed 669 products to meet a 650,000-review budget. <!-- src: notebooks/01_eda.ipynb:416-417; data/README.md:49-53 --> The final dataset has 33,952 products, 648,752 reviews and 269,413 users. <!-- src: docs/data/data_card.md:13 -->

**Age-range parsing bug.** The first parser ignored the lower bound of ranges such as "4 - 8 years", so 3,659 products (11.5%) received the upper bound as their minimum age and no maximum. <!-- src: data/README.md:25-28 --> The fix, with unit tests, grew the subset from the 31,913 products and 609,590 reviews quoted in Milestone 1 to the present figures. <!-- src: docs/progress_log.md:14; tests/test_age_parsing.py:12-23; data/README.md:28-30; docs/milestones/m1_project_definition.pdf:p2 -->

## 3.2 Exploratory analysis and design implications

The exploratory data analysis (EDA) notebook, `notebooks/01_eda.ipynb`, has 15 figures; prices are converted at Rs 300 per US dollar (USD). <!-- src: docs/milestones/m2_checkpoint.md:13; notebooks/01_eda.ipynb:20; configs/retrieval.yaml:4 --> Table 2 lists the findings that shaped the design, and Figure 2 shows the one with the largest effect on the filters.

Table 2: Exploratory findings and the design decisions they led to.

| Finding | Evidence | Design decision |
|:-------------------|:--------------------------------------------|:----------------------------------|
| Preschool dominates | 11,574 products (34.1%), three times the next subcategory; early training data labelled every Preschool toy baby_toddler | the product-type taxonomy maps Preschool by leaf category |
| Age excludes well but targets poorly | every product has a minimum age, but 39.7% state exactly three years; 50.9% have no maximum (median range width 5 years) | age is a hard filter that is never relaxed; a missing maximum is taken as the minimum plus six years |
| A quarter of products have no price | 9,144 products (26.9%) unpriced; priced median Rs 6,597, tail to Rs 689,700 | unknown prices pass the budget filter; their share in the top 10 is measured (unpriced@10) |
| Five-star skew | 67.4% of reviews give five stars, 10.6% one or two; median product rating 4.6 | no ranking by rating; evidence puts four- and five-star sentences first (the planned low-star quote was not implemented) |
| Missing battery field | `batteries_required` missing for 99.8% of products | "no batteries" is checked against the product text |
| Uniform evidence, little collaborative signal | 15-20 reviews per product (71.7% exactly 20), median review 173 characters; 45.7% of users wrote one review | sentence-level evidence; ranking from the request and product content, not user histories |
| Partial store coverage | 14,025 of 33,952 products (41.3%) fall in a category Lamaa World sells | the systems search the full catalogue; the local-context dataset (Section 3.5) tests transfer |

<!-- src (by row): 1 notebooks/01_eda.ipynb:490-491; docs/iterations/round_3.md:56-60; configs/taxonomy.yaml:16 | 2 notebooks/01_eda.ipynb:730-734; src/toyrec/retrieval/filters.py:36-40; configs/retrieval.yaml:18-19; src/toyrec/catalog.py:19-23 | 3 notebooks/01_eda.ipynb:810-813; src/toyrec/retrieval/filters.py:44; docs/failure_modes.md:23 | 4 notebooks/01_eda.ipynb:1061-1063, 922-923; docs/architecture.md:22; src/toyrec/explain/evidence.py:37-39; docs/project_definition/supporting/06_risk_register.md:12; docs/code_review_findings.md:43 | 5 notebooks/01_eda.ipynb:993; docs/failure_modes.md:15 | 6 notebooks/01_eda.ipynb:1827-1828, 1128-1129, 1304-1305; docs/architecture.md:23 | 7 data/processed/lamaa_category_counts.json:11-13; notebooks/01_eda.ipynb:1796; src/toyrec/catalog.py:17-18; docs/data/evaluation_sets_card.md (Local-context dataset) -->

![Manufacturer minimum recommended age](../data/figures/eda_age_min.png){width=62%}

Figure 2: Manufacturer minimum recommended age, with months converted to years; 39.7% of products state exactly three years. <!-- src: notebooks/01_eda.ipynb:663-664; notebooks/01_eda.ipynb:730-731 -->

## 3.3 Training data for the reader

The reader is trained on chat-format pairs of a request and a filled form. <!-- src: README.md:58-60 --> Template requests composed from catalogue products and phrase templates, with gold forms known by construction, did not transfer to real phrasing (Section 6). <!-- src: scripts/training_data/make_extractor_data.py:2-5; docs/iterations/round_3.md:42-43, 77 --> Claude Sonnet 5.5 then wrote 1,997 parent messages, each seeded by a random catalogue product, and labelled them with the large-model reader's instructions. <!-- src: docs/iterations/round_3.md:73-77 --> After two leaks of evaluation phrasing were removed (Section 6), the final set (`data/extractor_distil_v3`) has 4,485 training rows, 2,699 template and 1,786 distilled, labelled with label guide v3, plus 498 validation rows; it cost $9.03 in model-call fees and was checked automatically for facts and leakage. <!-- src: docs/data/requests_vs_training.md:7; data/README.md:122; data/extractor_distil_v3/train.jsonl (4,485 lines), valid.jsonl (498 lines); docs/cost_and_dependencies.md:20; docs/milestones/m2_checkpoint.md:41 --> The development requests are shorter than the training rows (median 11 words against 19 for template and 28 for distilled rows). <!-- src: docs/data/requests_vs_training.md:12-13 -->

## 3.4 Evaluation sets and annotation protocol

The splits follow one rule: nothing used to choose a model or a rule is used to report its final quality (Table 3). <!-- src: docs/data/evaluation_sets_card.md (opening paragraph; Roles of the splits) -->

Table 3: Data splits and their roles.

| Split | Size | Role | Used for selection? |
|:------------------------|:----------------------------|:------------------------------------------|:------------|
| Reader training | 4,485 request-form pairs | fits the small reader (LoRA) | training |
| Reader validation | 498 pairs | screening of local models (Section 8.3) | yes |
| Development requests | 90 | every development round; pre-registered adoption test of Section 8.5 | yes |
| Held-out test requests | 120 | final comparison; each system run once | no |
| Lamaa-style requests | 90 (40 Singlish, 30 Sinhala script, 20 English) | reading in the customers' languages; local-context study | no |
| Local-context dataset | 598 products, 10,410 reviews | the same study in the Sri Lankan context | no |
| Reader training, local languages | 4,485 + 810 Sinhala and Singlish rows (validation 498 + 88) | retrains the reader for the customers' languages | training |

<!-- src: docs/data/evaluation_sets_card.md (Roles of the splits) -->

**Method.** The request sets, their gold forms, the local-context dataset and all relevance and claim labels were written or annotated by LLMs (Claude models) under written protocols; the paragraphs below give the protocol of each set, and Section 5.2 that of the judges. <!-- src: docs/data/evaluation_sets_card.md; eval/queries/ANNOTATION_GUIDELINES.md:3-4 -->

**Development requests (90).** Each request has a gold preference form and a difficulty label. The annotation guidelines ask for messages that a parent might send to a Sri Lankan online toy store by web chat or WhatsApp, including Sri Lankan English such as "duwa", "putha" and "5k" (Appendix C). <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:3-4, 7-8, 13-20, 35-38 --> The coding agent (Claude Code) drafted 80 requests and forms for round 1. Before round 4, separate review agents cross-checked them (three reviewers and one adjudicator per batch, plus a global critic), 63 changes to difficulty, interests and product type were accepted, and ten requests were added for gaps such as a missing age, a child over 12, code-mixing and siblings. <!-- src: README.md:118-122; docs/iterations/round_1.md:13; docs/iterations/round_4.md:9-15 --> Every change and its reason are logged in `eval/queries/review_log.jsonl`. <!-- src: README.md:120 --> Because every round of Section 6 and the adoption test of Section 8.5 used these requests, they are development data.

**Held-out test requests (120).** A seeded grid of 120 scenarios, stratified by sender, age band, budget phrasing, request shape, constraint and writing style, was fixed with no model output or development result entering the design. Claude Opus 5.5 wrote one request per scenario; automatic checks required 4-110 words, no content 4-gram shared with a reader-training row, no content 3-gram shared with a development request and no near-duplicate, which led to 21 rewrites. <!-- src: docs/data/evaluation_sets_card.md (Held-out test requests: Design, Writing); eval/queries/test_requests_write_log.json (rewrites) --> Two annotators on different models (Claude Opus 5.5 through the application programming interface (API), and a Claude Fable 5.2 agent without access to the first annotator's labels) each wrote the gold form from the guidelines and the text. A third, blinded adjudicator, shown the two forms unnamed and in random order, ruled on the 58 requests where they differed; Claude Sonnet 5.5, the comparison system, took no part. <!-- src: docs/data/evaluation_sets_card.md (Gold forms); results/test_set/annotation_agreement.json (annotator_A, annotator_B, adjudication) --> Before adjudication the annotators agreed on age and budget for 99.2% of requests each, on the avoid set for 93.3%, on product type for 85.8% (Cohen's kappa 0.78) and on all structured fields for 80.0%, with an interests F1 of 0.87. Scored the way a reader is scored, one annotator reaches a `form_score5` (Section 5.3) of 0.93 against the other, a practical ceiling for readers. <!-- src: results/test_set/annotation_agreement.json (agree_age, agree_budget, agree_avoid, agree_product_type, kappa_product_type, agree_exact_hard_fields, interests_f1, mean_form_score5_B_vs_A) --> The file was frozen by checksum (commit `8a9e570`) before any system was run on it. <!-- src: docs/data/evaluation_sets_card.md (Freeze); eval/queries/test_requests.sha256 --> The set is harder by design: 52 scenarios are hard, 57 medium and 11 easy, and 53 requests state an avoid constraint. <!-- src: docs/data/evaluation_sets_card.md (Composition) -->

**Lamaa-style requests (90).** A third set follows the register of the store's customers: 40 requests in Singlish, 30 in Sinhala script and 20 in Sri Lankan English, with content from a seeded grid over the store's catalogue categories. It follows the protocol of the held-out set, and the gold forms annotate the meaning, with interests as English topics. The two annotators agreed on every structured field, five interest lists went to the adjudicator, and the file was frozen by checksum (commit `619275e`) before any system was run on it. <!-- src: docs/data/evaluation_sets_card.md (Lamaa-style requests); results/local/requests_annotation_agreement.json (agree_exact_hard_fields, disagreements); eval/queries/lamaa_requests.sha256 -->

## 3.5 The local-context dataset

The local-context dataset asks what the same pipeline could achieve if the store had its own product, review and request data, as the Amazon dataset has. It has the tables and columns of the Amazon research dataset, so every script runs on it unchanged (`TOYREC_DATASET=local`). <!-- src: docs/data/evaluation_sets_card.md (Local-context dataset, Question it answers); src/toyrec/config.py:11-16 (main branch) -->

**What is real.** Two things: the store's catalogue export, with the names, categories and rupee prices of 118 products, and an aggregate language profile of the store's WhatsApp chats. The profile holds the shares of Latin-letter, Sinhala-script and mixed-script messages (87%, 7% and 3%), the message length (median 3 words) and the 123 words and 18 word pairs seen in at least five different conversations. No customer message is part of any dataset or experiment reported here, and no message text is in the repository. <!-- src: docs/data/evaluation_sets_card.md (What is real); data/local/style_profile.json (script_share, words_per_message, frequent_words, frequent_word_pairs); scripts/local_data/build_local_dataset.py (docstring) -->

**What is modelled.** Claude Opus 5.5 wrote the rest from seeded plans (seed 42): the attributes the export lacks (age range, categories, features, description, batteries, number of pieces); 480 further products typical of Sri Lankan toy retail, planned over 17 subcategories, five age bands and five price bands; and 10,410 customer reviews, 15-20 per product as in the Amazon subset. Star ratings follow that subset's shares (67.9% five-star) and review languages follow the profile: 54% Singlish, 35% English, 7% Sinhala script and 3% mixed. <!-- src: docs/data/evaluation_sets_card.md (What is modelled); data/local/processed/stats.json (products, by_source, subcategories, reviews, reviews_per_product, rating_share, review_language_share) -->

The dataset is therefore a model study. It shows how the method behaves with local-language requests and reviews on a catalogue of this size and shape; absolute quality numbers on it are an expectation under these assumptions, not a measurement of the live store. <!-- src: docs/data/evaluation_sets_card.md (What the study can and cannot show) -->

# 4 System design

This section describes the system of the final Milestone 2 comparison (`round_final`); Section 8 describes the local-model variants added later. <!-- src: results/round_final/run_meta.json:1-49 --> Language models read the request and phrase the explanations; rules and conventional retrieval apply the constraints, rank the toys and choose the evidence. <!-- src: docs/architecture.md:18-24 --> Every evaluated variant is a named `System` on one shared code path, with the tunable values in `configs/*.yaml` (Appendix B). <!-- src: src/toyrec/pipeline.py:1-5; src/toyrec/systems.py:1-19; README.md:102 -->

## 4.1 Architecture

A parent's message passes through four stages (Figure 3). The reader fills the preference form; retrieval and filters find candidate toys; rules select evidence for the top three; and the writer explains them, subject to checks that can replace its text with a template. <!-- src: docs/architecture.md:7-24; configs/explain.yaml:6 --> The reader and writer run with MLX on the machine of Section 1.1, and the embedding model and NLI verifier with PyTorch; the small-model pipeline makes no cloud call at request time. <!-- src: docs/cost_and_dependencies.md:32-35; docs/architecture.md:36; README.md:80 -->

**Deployment view.** The pipeline is meant to be hosted on a virtual machine and exposed through an API that a WhatsApp chatbot calls. This project delivers the data-science core: reading, retrieval, grounded explanation and evaluation. The API and the chatbot integration are the next step and were not built; a Streamlit demonstration (`app/streamlit_app.py`) shows each system's form, ranking, explanations and fallback reasons. <!-- src: app/streamlit_app.py:19-88; the deployment view is the author's statement of scope (no API or chatbot code exists in src/ or app/) -->

![System architecture: understand, find, select evidence, respond](../figures/architecture.png)

Figure 3: System architecture. Blue boxes are the project's own code, green boxes are small language models run locally, the orange box is the cloud LLM (comparison system, judge and offline label teacher), and grey boxes are data and artefacts. <!-- src: docs/architecture.md:3 (docs/figures/architecture.png) -->

## 4.2 Reading the request

The reader is Qwen2.5-0.5B-Instruct (4-bit) with a LoRA adapter of rank 16 on the attention and feed-forward projections of every layer, trained on the frozen 4-bit base for 1,000 iterations with the loss on the form tokens only (Appendix B). <!-- src: configs/extractor.yaml:2-5, 10-15; scripts/training/train_extractor.py:24-31; README.md:88 --> At inference it receives a one-line instruction, "Fill the toy preference form as JSON.", followed by the request: about 37 input tokens. <!-- src: src/toyrec/extract/slm.py:15, 34; results/summary.md:125 --> Decoding is greedy, with at most 160 new tokens and no grammar constraint, and output that fails the form's schema goes to the rule reader. <!-- src: configs/extractor.yaml:17-19; src/toyrec/extract/schema.py:43-52; src/toyrec/extract/slm.py:42-51 --> Range guards then check every model-read form: an implausible age or budget defers to the rule reading, and an interest that names small parts, batteries or screens moves to `avoid`. <!-- src: src/toyrec/pipeline.py:98-123 (budget: lines 111-115); docs/iterations/round_5.md:93-94 --> The rule reader, both the model-free reader and the fallback, uses regular expressions for ages, budgets (including "5k", ranges and dollars), product types, interests and negated constraints. <!-- src: src/toyrec/extract/rules.py:1, 19-104, 116-219 --> The large-model reader sends the request to Claude Sonnet 5.5 with label guide v3 as the system prompt. <!-- src: src/toyrec/extract/llm.py:41-75; results/round_final/run_meta.json:24 -->

## 4.3 Finding toys

BM25, with English stemming and stop-word removal, indexes the title, subcategory, leaf category, features and description of each product; the dense index embeds the same text, cut to 1,500 characters, with bge-small-en-v1.5 and searches it exactly by cosine similarity. <!-- src: configs/retrieval.yaml:5-12; src/toyrec/retrieval/bm25.py:17-22; src/toyrec/retrieval/dense.py:14-46 --> Each retriever passes up to 200 candidates to RRF (k = 60), and the form's interests and the subcategory names of its product type extend the query. <!-- src: configs/retrieval.yaml:8, 14-16; src/toyrec/pipeline.py:147-154 --> Hard filters then remove candidates that break the form's constraints. The child's age must lie within the product's recommended range. The price, converted at Rs 300 per USD, must not exceed the budget, but a product without a price passes. Avoid values are matched as whole words in the product's own text, ignoring negated mentions ("no small parts", "screen-free") and terms named in the interests. <!-- src: src/toyrec/retrieval/filters.py:20-48, 57-97; configs/retrieval.yaml:3-4, 17-19; configs/taxonomy.yaml:46-62 --> If fewer than ten candidates survive, avoid and then budget are relaxed, never age, and relaxed items rank below every compliant item; the top 10 by fused rank are returned. <!-- src: src/toyrec/pipeline.py:180-198; configs/retrieval.yaml:20 -->

## 4.4 Evidence, writers and gates

Evidence is chosen by rules. For each of the top three toys, the facts are the title, category, recommended age range, price in rupees (or "not listed") and average rating with its number of ratings; up to three review sentences of 40 to 220 characters are added and labelled [R1] to [R3], with sentences from four- and five-star reviews first, ranked by their overlap with the request. <!-- src: src/toyrec/explain/evidence.py:27-64; src/toyrec/explain/writer.py:163-167 --> The template fills a fixed sentence pattern with the facts and the first quote, so it is grounded by construction; the keyword baseline and rules + template use it, and every model writer falls back to it. <!-- src: src/toyrec/explain/template.py:1-11; src/toyrec/systems.py:7, 30-31; src/toyrec/explain/writer.py:361-362 --> The small-model writer is the base Qwen2.5-1.5B-Instruct (4-bit, no adapter), prompted with an instruction, one worked example, the request and the evidence block, and decoding greedily with at most 120 new tokens; the large-model writer sends the same instruction, request and evidence, without the example, to Claude Sonnet 5.5. <!-- src: configs/explain.yaml:5-10; src/toyrec/explain/writer.py:170-175, 286-302, 311-315 --> The instruction asks for two or three short sentences that use only the listed facts and quotes and cite reviews as [R1] (Appendix C). <!-- src: src/toyrec/explain/writer.py:22-24 --> Each model text then passes a sequence of gates; if any fails, the template is shown and the reasons are stored: <!-- src: src/toyrec/explain/writer.py:344-365 -->

- **G0 rule check:** every number appears in the evidence or is the child's age or the budget from the form; a money amount is the listed price, or the budget named as such; an age stated for the product lies in its range; at least one valid review citation; at least eight words.
- **G1 constraint-claim rule:** a claim that the toy has no small parts, needs no batteries, is quiet, screen-free, mess-free or safe must also appear in the evidence, which must not warn against it.
- **G2 NLI verifier:** the local cross-encoder `cross-encoder/nli-deberta-v3-small` (about 142 million parameters) must find every sentence, without citation tags, entailed by the evidence block with a probability of at least 0.5, a threshold fixed in advance.

<!-- src: src/toyrec/explain/writer.py:58-98, 104-142, 198-283; configs/explain.yaml:11-17; docs/iterations/round_5.md:53 -->

G1 exists because base small writers restated the parent's wishes as product facts, such as "has no small parts" or "safe for newborns". <!-- src: docs/iterations/round_5.md:44-47 --> The small-model pipeline uses G0-G2; the large-model version uses G0 and G1, because it met the trust-first rule of round 5b (Section 6) without the NLI gate. <!-- src: docs/iterations/round_5.md:81-84; src/toyrec/systems.py:32-38 --> When a component fails, the system falls back to a simpler answer instead of stopping (Appendix D). <!-- src: docs/failure_modes.md:7-25 -->

## 4.5 Worked example

Request q001 reads: "My son is 5 and loves cars. Something he can learn from, under Rs 5,000. Nothing with small parts please." <!-- src: eval/queries/parent_requests.jsonl:1 --> Table 4 compares the small reader's form with the gold form: it read age, budget and the avoid constraint correctly, missed the interest "learning" and assigned the product type "stem" where the gold form has none.

Table 4: Gold form and the small reader's form for request q001.

| Field | Gold form | Small reader (M_slm_final) |
|---|---|---|
| `child_age_years` | 5.0 | 5.0 |
| `budget_max_lkr` | 5000.0 | 5000.0 |
| `interests` | ["cars", "learning"] | ["cars"] |
| `product_type` | null | "stem" |
| `avoid` | ["small_parts"] | ["small_parts"] |

<!-- src: eval/queries/parent_requests.jsonl:1 (gold); results/round_final/per_query.csv:182 (column pred_form, system M_slm_final) -->

The top-ranked toy was a "Kids Toys Car Transform Toy" (Preschool, ages 3-7 years, no listed price). The small writer produced: <!-- src: results/round_final/runs.json (M_slm_final, q001: first item B08QRDSJFF); results/round_final/explanations.jsonl (M_slm_final, q001, B08QRDSJFF facts: category Preschool, age 3-7 years, price null); results/round_final/explanations_eval.csv:542-543 -->

> This car transform toy is perfect for a 5-year-old who loves cars and wants to learn something new. It costs under Rs 5,000 and is suitable for ages 3-7. One parent mentions they never figured out what to do with the front of one of the trucks [R1] [...]

The rule check rejected this text ("price not in evidence: Rs 5,000"): it presents the parent's budget as the toy's price. The claim judge later found 3 of its 7 claims unsupported. <!-- src: results/round_final/explanations_eval.csv:542 (column problems), 543 (n_claims 7, n_unsupported 3) --> The parent was shown the template instead (product title abridged): <!-- src: results/round_final/explanations_eval.csv:542 (variant shown, source template_fallback(slm)) -->

> Kids Toys Car Transform Toy: Toys for 5 Year Old Boys | [...] (Preschool) is recommended for ages 3-7 years. Rated 4.5/5 from 891 ratings. A parent wrote: "I never did figure out what to do with the front of one of the trucks when building the Transformer, but that's okay." [R1]



# 5 Evaluation methodology

The evaluation covers reading (RQ1), ranking (RQ2), honesty (RQ3) and cost (RQ4), as planned in Milestone 1, and applies the same measures to the local models (RQ5) and the local context (RQ6). <!-- src: docs/milestones/m1_project_definition.pdf:p3; docs/iterations/round_6.md (Pre-registered decisions) --> The Milestone 2 numbers come from `results/summary.md`, which a script generates from the final round's result files; the round-6 tables are generated from result files in the same way. <!-- src: results/summary.md:1-3; README.md:28-29; scripts/reports/make_summary.py:1-5; docs/iterations/round_6.md (header: Tables) -->

## 5.1 Systems compared

The four systems (Table 5) share the catalogue, indexes, evidence selection and template, and differ in reader, retrieval set-up and writer. <!-- src: src/toyrec/systems.py:7, 29-38 --> Rules + template shows what the form-driven pipeline achieves without a language model to read the request or write the explanations. <!-- src: src/toyrec/systems.py:30-31; configs/retrieval.yaml:9-10 -->

Table 5: The four systems of the final Milestone 2 comparison.

| System | Reader | Retrieval and filters | Explanations (top three toys) |
|:-----------------------|:-------------------|:-----------------------------|:-------------------------|
| Keyword baseline (B0_bm25) | rule reader, used for the age and budget filters | BM25 on the raw request; age and budget filters | template |
| Rules + template (M_rules_final) | rule reader | hybrid retrieval with the query from the form; age, budget and avoid filters; relaxation | template |
| Small-model pipeline (M_slm_final) | Qwen2.5-0.5B with LoRA | as for rules + template | Qwen2.5-1.5B base writer; gates G0, G1, G2; template fallback |
| Large-model version (L_llm_final) | Claude Sonnet 5.5, label guide v3 | as for rules + template | Claude Sonnet 5.5 writer; gates G0, G1; template fallback |

<!-- src: src/toyrec/systems.py:7, 30-38; configs/explain.yaml:7-10; results/round_final/run_meta.json:16-31 -->

The large-model version retrieves with its own form, so its explanations cover partly different products. <!-- src: results/summary.md:74; docs/code_review_findings.md:64 --> Six retrieval-only variants support the error analysis (Section 7.6), and the round-6 systems replace the reader, the writer or both with a newer local model (Section 8). <!-- src: src/toyrec/systems.py:51-60; results/summary.md:94-103; results/round_6/stage_c/summary.csv (system) -->

## 5.2 Relevance and claim judging

Claude Opus 5.5 grades relevance. <!-- src: configs/llm.yaml:2-3 --> In each round the top 10 products of every system for every request form the pool, and each pooled pair without a grade is graded once. <!-- src: src/toyrec/eval/judge.py:1-5, 65-78; scripts/evaluation/run_eval.py:157-158 --> Seeing the request and a product card, the judge grades 2 for a good fit (suitable age, within budget or unpriced, matching the request, breaking no constraint), 1 for a reasonable partial fit and 0 otherwise. <!-- src: src/toyrec/eval/judge.py:21-27, 39-44, 79-82 --> Grades are cached with the judge model, prompt version and a hash of the request text, so an edited request is judged afresh. <!-- src: src/toyrec/eval/judge.py:47-62, 67, 86-90 --> Earlier systems are re-scored whenever the pool grows, because pooled measures depend on the pool; in the final Milestone 2 round and in the final round-6 run every top-10 product had a grade. <!-- src: docs/iterations/round_1.md:50-51; results/round_final/summary.csv:2-11 (column unjudged@10); results/round_6/stage_c/summary.csv (unjudged@10) -->

For claim support, Claude Opus 5.5 receives each explanation with exactly the evidence block its writer saw, splits it into atomic factual claims, ignores pure opinion and labels each claim supported or unsupported. <!-- src: src/toyrec/eval/grounding.py:1-5, 21-27; scripts/evaluation/eval_explanations.py:68-69, 80-90 --> A skipped explanation is recorded as missing, never as grounded, and none was skipped in the final rounds. <!-- src: src/toyrec/eval/grounding.py:57-59, 81-90; results/round_final/explanations_summary.csv:2-7 (column n_unjudged); results/round_6/stage_c/explanations_summary.csv (n_unjudged) -->

## 5.3 Metrics

A product counts as relevant at grade 1 or above. <!-- src: src/toyrec/eval/metrics.py:20-39 --> RQ1 uses field accuracy, the mean correctness over age (within half a month), budget (within 1%), product type and avoid set (exact); the share of requests with all four hard fields exact; a soft interests F1; and `form_score5`, the mean of the four field scores and the interests F1, which is the reading measure of the round-6 rules. RQ2 uses NDCG@10 (gain 2^g - 1, log2 discount, normalised by the ideal ordering of all judged products), Recall@10, precision (P@10), violations@10 (the share of the top 10 breaking the gold age, budget or avoid constraint, a keyword proxy rather than a safety inspection) and unpriced@10 (the share without a listed price, on requests with a budget). RQ3 uses the unsupported-claim rate (per explanation and claim-weighted) on the writer's raw text and on what the parent is shown, the fallback rate, and its complement, coverage: the share of explanations shown as the model's own text. RQ4 uses cloud and local tokens, median (p50) and 95th-percentile (p95) latency and cloud cost per 1,000 requests. Helpfulness and fluency are not measured. <!-- src: src/toyrec/eval/metrics.py:9-109; scripts/evaluation/run_eval.py:43-49, 166-173, 196-197; results/summary.md:7, 16, 57, 116; docs/iterations/round_6.md (Pre-registered decisions: form_score5); scripts/evaluation/risk_coverage.py (docstring); docs/iterations/round_5.md:102 -->

## 5.4 Statistical analysis

The request is the unit of analysis. CIs are 95% percentile bootstrap intervals (Efron and Tibshirani, 1993) from 10,000 resamples of requests with seed 42; the three explanations of a request are resampled together (cluster bootstrap). <!-- src: src/toyrec/eval/stats.py:8-26; configs/explain.yaml:6; results/summary.md:68 --> Paired comparisons report the mean difference with a paired bootstrap CI and a two-sided Wilcoxon signed-rank test (Wilcoxon, 1945); per-field reading correctness is compared with an exact McNemar test (McNemar, 1947). <!-- src: src/toyrec/eval/stats.py:29-47; scripts/evaluation/run_eval.py:205-214; results/summary.md:40 --> The p-values of RQ1-RQ4 are unadjusted, so single values near 0.05 deserve caution. Round 6 fixed its decision rules before any screening run and applies Holm's correction (Holm, 1979) to its two confirmatory tests, the reader's gain in `form_score5` and the writer's gain in coverage. <!-- src: scripts/reports/make_summary.py:54-67, 83-91 (no correction applied); configs/local_models.yaml (decision: adopt, holm); results/round_6/stage_c/adoption.json (n_confirmatory_tests, holm_p) --> A difference whose CI includes zero is reported as no significant difference. This is not evidence of equivalence; only the round-6 reader rule sets a margin in advance (NDCG@10 not lower by more than 0.01). <!-- src: src/toyrec/eval/stats.py:29-38; configs/local_models.yaml (decision: reader: adopt: ndcg_noninferiority) -->

## 5.5 Validity checks

The evaluation was checked mostly by multi-agent Claude Code workflows, which test consistency and correctness. <!-- src: README.md:135-137; docs/code_review_findings.md:3-4; docs/judge_audit.md:36-37 -->

- **Blind judge audit.** A random sample of 120 judged pairs, stratified by grade (40 each, seed 42), was graded blind by two annotator agents, and a third settled the 5 pairs on which they disagreed. Against this consensus the judge reached a quadratic-weighted kappa (Cohen, 1968) of 0.862 and an exact agreement of 0.833; it was stricter on 14.2% of pairs and more lenient on 2.5%. <!-- src: docs/judge_audit.md:5-10, 17-18, 21, 31-33 -->
- **Claim-judge test-retest.** Of 487 texts judged twice, 93.4% received the same verdict on whether an unsupported claim was present. <!-- src: docs/iterations/round_5.md:74-76; results/judge_audit/grounding_test_retest.json:2-4 -->
- **Adversarial code reviews.** Finder agents proposed defects, and a finding stood only if two sceptic agents both confirmed it. The first review confirmed 33 findings before round 4; the final verification confirmed 11 code defects and 13 number errors in the documents; a later audit corrected 22 documentation errors. <!-- src: docs/code_review_findings.md:3-4, 9, 51, 67; docs/milestones/m2_checkpoint.md:59-62; docs/progress_log.md:20 -->
- **Leakage checks.** Every training-data script drops rows that share a content 4-gram with an evaluation request, the examples of label guide v3 share no 3- or 4-gram with any request, and the held-out and Lamaa-style requests were checked against the training rows and the development requests when written. <!-- src: src/toyrec/eval/leakage.py:1-7, 16-44; docs/iterations/round_4.md:96-102; docs/failure_modes.md:24; docs/data/evaluation_sets_card.md (Writing) -->
- **Frozen files and run records.** The two test files are fixed by checksum, and each run records its commit, models and prompt versions; rounds 1-4b have no such record, and the records of the final Milestone 2 round and the final round-6 run show uncommitted code changes at run time. <!-- src: eval/queries/test_requests.sha256; eval/queries/lamaa_requests.sha256; results/round_final/run_meta.json:2-3; results/round_6/stage_c/run_meta.json (uncommitted_code_changes) -->

## 5.6 Cost accounting

Every Claude API call made by the project code goes through one wrapper, `toyrec.llm.parse`, and is logged with its tokens, latency and cost before the output is validated, so billed calls that end in a refusal or invalid output are counted. <!-- src: docs/architecture.md:42-43; src/toyrec/llm.py:1-7, 94-107 --> Cost uses the list prices in `configs/llm.yaml`: per million tokens, $2.0 in and $10.0 out for Claude Sonnet 5.5, and $4.0 and $20.0 for Claude Opus 5.5. A warning appears once spend passes $20, and no hard cap is set. <!-- src: configs/llm.yaml:9-13 --> Over the whole study the logged spend was $91.01 for 5,867 calls; the largest items were judging claim support ($23.71) and writing the modelled reviews ($21.08). The coding agent's own usage is not included, because it ran under the developer's own subscription. <!-- src: results/llm_costs.jsonl (sum of usd over 5,867 lines; purposes judge_grounding, local_reviews); docs/cost_and_dependencies.md:3 --> Local computation and electricity are not priced. <!-- src: src/toyrec/extract/slm.py:35-39; src/toyrec/explain/writer.py:301-304; results/summary.md:116 --> Latency is timed per request after the models are loaded; the cloud writer's three explanations run in parallel and the local writer's in sequence, which favours the large-model version. <!-- src: src/toyrec/pipeline.py:126-127, 166-209; src/toyrec/explain/generate.py:18-22 -->

# 6 Iterative development

The system reached its Milestone 2 form through five evaluate-analyse-improve rounds with sub-rounds, in the stage order planned in Milestone 1, each documented in `docs/iterations/` (Table 6); round 6, the local-model study, is reported in Section 8. <!-- src: docs/milestones/m2_checkpoint.md:14; docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 61-72); docs/iterations/round_1.md:1-53; docs/iterations/round_5.md:1-104 --> The request set, judged pool and code changed between rounds, so scores from different rounds are not directly comparable. <!-- src: docs/iterations/round_2.md:32-33; docs/iterations/round_3.md:68-70; docs/iterations/round_4.md:5-7, 143-145 -->

Table 6: Summary of the development rounds (NDCG@10 with 95% CIs where the round report gives them).

| Round | Hypothesis | Change | Key result | Decision |
|:-----|:--------------------|:-----------------------|:------------------------------|:-----------------|
| 1 | A keyword baseline gives usable but noisy results | Keyword baseline; harness with 80 draft requests | NDCG@10 0.849 [0.810, 0.885], inflated because only one system was judged | Shared judged pool; add meaning-based retrieval |
| 2 | Embeddings match what the parent means | Shared pool; dense (B1_dense) and hybrid (B2_hybrid) retrieval | Hybrid minus keyword +0.103 [+0.067, +0.139]; hybrid minus dense +0.001 [-0.033, +0.035] | Keep hybrid; read the request into a form |
| 3a | A fine-tuned 0.5B reader matches the large model | Rule, small-model and large-model readers; template training data | Small model 0.690 [0.632, 0.746], below rules (-0.055, p = 0.009) | Fix the training data |
| 3b | Natural phrasing helps | Leaf-category phrases; fact-checked paraphrases | 0.709 [0.651, 0.765]; gap to rules p = 0.08 | Inspect the label conventions |
| 3c | Consistent labels help | Two label conventions aligned with the guidelines | 0.725 [0.670, 0.778]; gap to rules p = 0.28 | Test model size |
| 3d | A larger model helps | 1.5B model on the same data | 0.714 [0.657, 0.769]; no gain | Size is not the bottleneck |
| 3e | Realistic distilled data closes the gap | 1,997 messages written and labelled by the large model | Field accuracy, large minus small +0.006 [-0.022, +0.034]; NDCG@10 +0.051 [+0.023, +0.080] | Adopt the distilled reader |
| 4 | A visible score ranks better | 90 reviewed requests; code-review fixes; scorer | Scorer effect below 0.01 for every reader (p > 0.3) | Align the training labels with the guidelines |
| 4b | Aligned labels help the small model | Label guide v2 as prompt and for relabelling | Small model NDCG@10 +0.015 [-0.007, +0.039] (p = 0.72) | Drop the scorer |
| 5 | Evidence keeps explanations honest | Five writers; no-evidence ablation | Unsupported claims: large model 38.5% to 0.7%; 1.5B model 35.8% to 24.7% | Add stronger checks |
| 5b | A small local verifier makes small-model text trustworthy | Constraint-claim rule (G1); NLI verifier (G2, G3) | 1.5B writer with G1 and G2: 1.1% unsupported, own text in 7% of explanations | Final configuration |
| Final | Re-run after the final verification | Label guide v3 without evaluation phrases, relabelled data, retrained reader; gate fixes; widened budget guard | Small-model pipeline 0.745 [0.702, 0.786]; large-model version 0.805 [0.769, 0.839] | Reported in Section 7 |

<!-- src (by row): 1 docs/iterations/round_1.md:6-7,10-15,20,36-38,50-53 | 2 docs/iterations/round_2.md:6-7,10-13,25-26,35-37,45-48 | 3a docs/iterations/round_3.md:7-9,23,28,42-45 | 3b docs/iterations/round_3.md:48-52 | 3c docs/iterations/round_3.md:55-61 | 3d docs/iterations/round_3.md:63-66 | 3e docs/iterations/round_3.md:73-80,98-99,103-105,115 | 4 docs/iterations/round_4.md:6-7,9-15,35-36,73,89-92 | 4b docs/iterations/round_4.md:103-105,129-130,138-140 | 5 docs/iterations/round_5.md:7-17,28-29,49 | 5b docs/iterations/round_5.md:50-55,62,81-82 | Final docs/code_review_findings.md:55-65; docs/progress_log.md:19; docs/iterations/round_4.md:96-102; docs/iterations/round_5.md:65-67; results/summary.md:13-14 -->

**Judging the pool, not one system (rounds 1-2).** Round 1's keyword baseline scored 0.849 only because it alone had been judged; on the shared pool of round 2 it fell to 0.689. <!-- src: docs/iterations/round_1.md:20,36-38; docs/iterations/round_2.md:32-33 --> Hybrid retrieval was kept although it tied with dense retrieval, because BM25 helps with exact product words such as brands. <!-- src: docs/iterations/round_2.md:24-26,35-37 -->

**Data, not size (round 3).** The 0.5B reader trained on template data scored below the rule reader: it had memorised the templates and left interests empty for 57 of 80 requests. A 1.5B model on the same data gained nothing. Realistic messages written and labelled by the large model (3e) lifted product-type accuracy from 0.625 to 0.788 and field accuracy to 0.934 against the large model's 0.941, although interests remained the gap (F1 0.408 against 0.699). <!-- src: docs/iterations/round_3.md:23,28,42-43,63-66,86,88-89,98 -->

**Removing the scorer; two leaks (round 4).** A visible score combining fused rank, type match, interest match and rating changed NDCG@10 by less than 0.01 for every reader and amplified reading errors, so it was dropped. <!-- src: docs/iterations/round_4.md:35-36,73,130-131,138-140 --> Code reviews found two leaks of evaluation phrasing: a clause of request q066 quoted in the distillation prompt (14 training rows removed), and hard cases copied from evaluation requests into label guide v2. Label guide v3 uses generic examples only; the labels were regenerated, the reader retrained and the final round re-run. <!-- src: docs/iterations/round_3.md:73-76; docs/iterations/round_4.md:29-31,96-102; docs/code_review_findings.md:49,58 -->

**Honesty gates (round 5).** Evidence cut the large model's unsupported claims from 38.5% to 0.7%, but the 1.5B writer's only from 35.8% to 24.7%. <!-- src: docs/iterations/round_5.md:27-29,38-40 --> Round 5b added the constraint-claim rule (G1) and the NLI verifier (G2), which cut the 1.5B writer's shown unsupported claims from 12.8% to 1.1% but let its own text through in only 7% of explanations; keeping only entailed sentences (G3) showed its text in 42% but left 5.1% of claims unsupported. <!-- src: docs/iterations/round_5.md:61-62,70-72 --> A trust-first rule, set after these results had been seen, chose the final gates: at most 2% unsupported claims, then as much model text as possible. <!-- src: docs/iterations/round_5.md:79-83 -->

# 7 Results on the Amazon data (RQ1-RQ4)

Sections 7.1-7.6 report the final Milestone 2 comparison (`round_final`) of the four systems of Table 5 on the 90 development requests; Section 7.7 reports the held-out test set. <!-- src: results/summary.md:1-3; src/toyrec/systems.py:7,29-39 --> Square brackets give 95% bootstrap CIs over requests, and the p-values are unadjusted (Section 5.4). <!-- src: results/summary.md:3, 18, 40 -->

## 7.1 RQ1: Reading the request

Table 7: Reading accuracy on the 90 development requests. The keyword baseline and rules + template share the rule reader. <!-- src: results/summary.md:31 -->

| Reader (systems) | Field accuracy | All 4 hard fields exact | Age | Budget | Type | Avoid | Interests F1 |
|--------------------------|----------|----------|--------|---------|--------|---------|----------|
| Rule reader (keyword baseline; rules + template) | 0.900 | 0.656 | 0.933 | 1.000 | 0.722 | 0.944 | 0.386 |
| Small model (small-model pipeline) | 0.903 | 0.633 | 0.956 | 1.000 | 0.678 | 0.978 | 0.589 |
| Large model (large-model version) | 0.969 | 0.878 | 1.000 | 1.000 | 0.878 | 1.000 | 0.911 |

<!-- src: results/summary.md:35-38 -->

The small reader reached a field accuracy of 0.903, against 0.900 for the rule reader and 0.969 for the large model (Table 7). <!-- src: results/summary.md:36-38 --> Against the rule reader, no field differed significantly (exact McNemar p from 0.250 to 1.000). <!-- src: results/summary.md:44-47 --> Against the large model, product type is the clear gap: the large model alone was right on 19 requests and the small model alone on 1 (p < 0.001). <!-- src: results/summary.md:50 --> Interests show the widest spread (F1 0.386, 0.589 and 0.911), and the bootstrap intervals of the small and large models do not overlap ([0.501, 0.674] against [0.860, 0.954]). <!-- src: results/summary.md:36-38; results/round_final/summary.csv:4-5 (columns form_interests_f1_lo, form_interests_f1_hi) --> The gold interests were drafted with Claude, the large-model reader's model family, so shared wording may favour that reader. <!-- src: docs/iterations/round_3.md:108-110 -->

## 7.2 RQ2: Finding the right toys

Table 8: Recommendation quality on the 90 development requests. Recall@10 stays low because most requests have more than ten relevant products; unpriced@10 is computed on requests that state a budget. <!-- src: results/summary.md:7; results/summary.md:16; docs/code_review_findings.md:22 -->

| System | NDCG@10 | Recall@10 | P@10 | Violations@10 | age / budget / avoid | Unpriced@10 |
|--------------|-----------------|-----------|--------|----------------|---------------|-------------------|
| Keyword baseline | 0.619 [0.562, 0.676] | 0.334 | 0.766 | 0.070 [0.036, 0.110] | 0.018 / 0.000 / 0.052 | 0.549 [0.456, 0.644] |
| Rules + template | 0.735 [0.688, 0.780] | 0.396 | 0.898 | 0.036 [0.009, 0.069] | 0.017 / 0.000 / 0.019 | 0.518 [0.428, 0.608] |
| Small-model pipeline | 0.745 [0.702, 0.786] | 0.394 | 0.896 | 0.021 [0.003, 0.050] | 0.007 / 0.000 / 0.014 | 0.505 [0.415, 0.595] |
| Large-model version | 0.805 [0.769, 0.839] | 0.418 | 0.944 | 0.010 [0.000, 0.030] | 0.000 / 0.000 / 0.010 | 0.477 [0.387, 0.569] |

<!-- src: results/summary.md:9-14 -->

![NDCG@10 and constraint violations of the four final systems](../../results/figures/final_quality.png)

Figure 4: NDCG@10 with 95% CIs (left) and the share of top-10 products that break a stated constraint (right) for the four systems on the development requests. <!-- src: results/figures/final_quality.png; results/summary.md:11-14 -->

The small-model pipeline ranked far better than the keyword baseline (Table 8, Figure 4): NDCG@10 was 0.745 against 0.619, a paired gain of +0.126 [+0.082, +0.169] (p < 0.0001), and its top 10 broke fewer stated constraints (0.021 against 0.070; difference 0.049 [0.020, 0.080], p = 0.014). <!-- src: results/summary.md:11,13,22-23; README.md:48 --> Against rules + template there was no significant difference: NDCG@10 was higher by +0.009 [-0.018, +0.037] (p = 0.21), and the violation difference was also not significant (p = 0.680). <!-- src: README.md:49; results/summary.md:24-25 --> The large-model version ranked better, by +0.060 [+0.038, +0.084] (p < 0.0001). <!-- src: results/summary.md:13-14,26; README.md:50 --> Its lower violation share (0.010 against 0.021) is unresolved: the bootstrap interval only just excludes zero (-0.011 [-0.024, -0.001]), but the signed-rank test does not reject (p = 0.422). <!-- src: results/summary.md:13-14,27 --> All four systems share one weakness: on requests with a budget, about half of the top 10 has no listed price, because unknown prices pass the budget filter. <!-- src: results/summary.md:11-16; docs/failure_modes.md:23 -->

## 7.3 RQ3: Honest explanations

Table 9: Unsupported claims in the explanations (top three toys of each request, 270 per system), judged by Claude Opus 5.5. "Raw" is the writer's text before the checks; "shown" is what the parent sees, with the template used when a check fails. <!-- src: results/summary.md:57,61-68; configs/explain.yaml:6 -->

| System | Variant | Unsupported-claim rate (mean per explanation) | Claim weighted | Explanations with any unsupported claim | Fallback rate |
|--------------------|----------|----------------------|---------------|--------------------|-------------|
| Small-model pipeline | shown | 0.009 [0.004, 0.016] | 0.010 | 0.037 [0.019, 0.059] | 0.930 |
| Small-model pipeline | raw | 0.235 [0.207, 0.264] | 0.241 | 0.737 [0.674, 0.800] | 0.000 |
| Large-model version | shown | 0.009 [0.004, 0.015] | 0.010 | 0.052 [0.026, 0.081] | 0.141 |
| Large-model version | raw | 0.010 [0.005, 0.015] | 0.010 | 0.056 [0.030, 0.085] | 0.000 |

<!-- src: results/summary.md:59-66 -->

Pooled over all shown explanations, both pipelines left 0.010 of claims unsupported (Table 9): 13 of 1,243 claims for the small-model pipeline and 14 of 1,466 for the large-model version, with a per-request difference of -0.0008 [-0.0102, +0.0072] (p = 0.671). <!-- src: results/summary.md:63,65,70; docs/milestones/m2_checkpoint.md:31 --> This pooled parity does not mean that the two writers are equally honest. The small pipeline's own text was shown in only 7.0% of explanations, against 85.9% for the large model, and within that text 12.4% of claims were unsupported (13 of 105, in 19 texts), against 1.1% for the large model (14 of 1,300, in 232 texts). <!-- src: results/summary.md:70, 72; README.md:43 --> Before the checks, the small writer left 0.241 of its claims unsupported; the large writer's raw text was already at 0.010. <!-- src: results/summary.md:64,66 --> The template made no unsupported claims. <!-- src: results/summary.md:61-62 --> In the round-5 ablation, every writer left between 0.358 and 0.433 of its claims unsupported when given no evidence, so evidence is necessary for all writers but sufficient only for the large one. <!-- src: results/summary.md:76-81 -->

## 7.4 What the verifier buys: risk and coverage

The pooled rate of Table 9 mixes model text with template text. To measure what the NLI verifier contributes, the lowest sentence-level entailment probability it gives a text that passes the rule gates (G1) is taken as the text's confidence. Sweeping the acceptance threshold gives coverage, the share of explanations shown as model text, and risk, the share of unsupported claims within that text. The analysis reuses the judgments of the round-5 writer study (270 explanations per writer) and counts template text as free of unsupported claims, so its operating points differ slightly from the final run (for the 1.5B writer, 12 of 104 claims here against 13 of 105). <!-- src: scripts/evaluation/risk_coverage.py (docstring); results/analysis/risk_coverage.csv (M_slm_w15_v2, threshold 0.5); results/summary.md:72 -->

Table 10: Risk and coverage of three writers at two operating points (G1: rule gates only; G2: rule gates and the verifier at threshold 0.5). "Pooled" is the unsupported share over all shown claims. The last column is the Spearman rank correlation between verifier confidence and the presence of an unsupported claim, over texts that pass G1.

| Writer | G1 coverage | G1 risk in own text | G1 pooled | G2 coverage | G2 risk in own text | G2 pooled | Spearman |
|:------------------|--------:|--------:|--------:|--------:|--------:|--------:|--------:|
| Qwen2.5-0.5B | 71.9% | 31.1% | 23.3% | 4.1% | 18.6% | 0.9% | -0.195 |
| Qwen2.5-1.5B | 55.2% | 16.3% | 9.9% | 7.0% | 11.5% | 1.0% | -0.076 |
| Claude Sonnet 5.5 | 87.4% | 0.7% | 0.6% | 4.1% | 0.0% | 0.0% | -0.030 |

<!-- src: results/analysis/risk_coverage_summary.csv -->

![Risk-coverage curves of the three writers](../../results/figures/risk_coverage.png){width=85%}

Figure 5: Unsupported claims in the model's own text against the share of explanations shown as model text, as the verifier threshold is swept. <!-- src: results/figures/risk_coverage.png; results/analysis/risk_coverage.csv -->

The verifier buys honesty by reducing coverage, not by selecting the supported texts (Table 10, Figure 5). For the 1.5B writer it cuts coverage from 55.2% to 7.0%, while the risk within the text still shown falls only from 16.3% to 11.5%; the pooled rate falls from 9.9% to 1.0% because template text replaces model text. A stricter threshold does not help: at 0.95, coverage is 3.3% and the risk is 15.2% (7 of 46 claims). The rank correlation between verifier confidence and judged support is weak for every writer (-0.195, -0.076 and -0.030), so the confidence does not order texts by their support. The verifier is also conservative towards well-supported text: it passes only 11 of the 236 Claude texts that pass G1, although only 9 of the 1,346 claims in those texts are unsupported. <!-- src: results/analysis/risk_coverage_summary.csv; results/analysis/risk_coverage.csv (thresholds 0.0, 0.5, 0.95) --> A pooled unsupported-claim rate should therefore be reported with its coverage: two systems with the same pooled rate can differ by an order of magnitude in the honesty of their own text.

## 7.5 RQ4: Tokens, latency and cost

Table 11: Tokens, latency and cost per request (reading the request plus three explanations) on the development requests. Cloud cost uses the list prices in `configs/llm.yaml`; electricity for local models is not counted. <!-- src: results/summary.md:116; configs/llm.yaml:11-13 -->

| System | Cloud tokens in / out | Local SLM tokens in / out | Latency p50 / p95 (s) | Cloud cost per 1,000 requests |
|----------------------|------------------|------------------|------------------|------------------------|
| Keyword baseline | 0 / 0 | 0 / 0 | 0.01 / 0.01 | $0.00 |
| Rules + template | 0 / 0 | 0 / 0 | 0.02 / 0.05 | $0.00 |
| Small-model pipeline | 0 / 0 | 1,254 / 285 | 1.46 / 1.68 | $0.00 |
| Large-model version | 3,084 / 528 | 0 / 0 | 4.17 / 10.27 | $11.45 |

<!-- src: results/summary.md:118-123 -->

To read a request, the small model used 37 input tokens against 1,412 for the large model, 38 times fewer, because the large model reads its labelling instructions with every request; over the whole request, the small-model pipeline used 1,539 local tokens and the large-model version 3,612 cloud tokens, all of them paid. <!-- src: results/summary.md:125; docs/iterations/round_4.md:85-86,141-142 --> The small-model pipeline's median latency was 1.46 s, against 4.17 s (Table 11). Without the explanation step, reading and retrieval took 0.22 s with the small model and 1.52 s with the large model at the median, so most of the small pipeline's time goes to writing and checking explanations. <!-- src: results/summary.md:122-123; results/round_final/summary.csv:6-7 (column latency_p50_s; systems M_slm_ret, L_llm_ret) --> The large-model version costs $11.45 per 1,000 requests at list prices, $8.08 of it for writing and $3.37 for reading. <!-- src: results/summary.md:123; results/round_final/summary.csv:5 (columns llm_usd, expl_usd) -->

## 7.6 Error analysis and robustness

Only the form differs between the two readers' pipelines, so the ranking gap comes from reading. To locate it, retrieval was re-run with the gold form as an oracle reader and with the interests swapped between the two readers' forms (Table 12). <!-- src: src/toyrec/systems.py:33-38,51-60; results/summary.md:94 -->

Table 12: Error analysis (retrieval only; only the form or the ranking rule changes). The last column is the paired NDCG@10 difference against the named reference (Wilcoxon p). <!-- src: results/summary.md:94 -->

| Variant | NDCG@10 | Violations@10 | Unpriced@10 | Paired NDCG@10 difference [95% CI], p |
|-----------------------|-----------------|--------------|-------------|---------------------------------|
| Small-model reader | 0.745 [0.702, 0.786] | 0.021 | 0.505 | (reference) |
| Large-model reader | 0.805 [0.769, 0.839] | 0.010 | 0.477 | vs small: +0.060 [+0.038, +0.084], 0.000 |
| Gold form (oracle reader) | 0.792 [0.755, 0.828] | 0.000 | 0.487 | vs small: +0.048 [+0.024, +0.073], 0.000; vs large: -0.013 [-0.029, +0.003], 0.093 |
| Small-model form + large-model interests | 0.779 [0.737, 0.819] | 0.024 | 0.479 | vs small: +0.034 [+0.015, +0.056], 0.008 |
| Large-model form + small-model interests | 0.769 [0.728, 0.808] | 0.013 | 0.505 | vs large: -0.036 [-0.056, -0.018], 0.007 |
| Small-model reader, unpriced items ranked last | 0.737 [0.690, 0.781] | 0.020 | 0.095 | vs small: -0.008 [-0.028, +0.011], 0.503 |

<!-- src: results/summary.md:96-103 (variants); results/summary.md:107-112 (paired comparisons) -->

With the gold form, NDCG@10 rose from 0.745 to 0.792, with no significant difference from the large model's own form (p = 0.093). <!-- src: results/summary.md:98,100,110-111 --> Giving the small model's form the large model's interests raised NDCG@10 by +0.034 (p = 0.008), and the reverse swap lowered the large model's by -0.036 (p = 0.007); interests explain roughly 55-60% of the gap, and product type most of the rest (Section 7.1). <!-- src: results/summary.md:108-109; docs/milestones/m2_checkpoint.md:30; results/summary.md:48-51 --> Ranking unpriced products last cut the unpriced share on budgeted requests from 0.505 to 0.095 with no significant change in NDCG@10 (p = 0.503); this remedy is not part of the final systems. <!-- src: results/summary.md:98,103,112; docs/failure_modes.md:23 -->

On the development requests, no system returned an empty list, needed relaxation or a range guard, or fell back from a model reading to the rule reader. <!-- src: results/round_final/summary.csv:2-11 (columns empty_results, extract_fallbacks, relaxed, guarded) --> A stress test ran 13 adversarial or out-of-scope requests through three systems. All 39 runs completed without an exception; the large-model version met all 13 written expectations and the other two systems 11 each. <!-- src: scripts/evaluation/stress_test.py:2-6,19-41; results/round_final/stress.csv:2-40 (columns ok, expected); docs/iterations/round_5.md:96-99 --> A met expectation did not always mean a clean form: the small model put "system prompt" from the injection into its interests, which feed the search query, and only the large model read the toy cars in the Sinhala request. <!-- src: results/round_final/stress.csv:4,16-18,30 (column form); README.md:61-62 -->

## 7.7 Held-out test set

Three systems have been run once on the 120 held-out requests so far: the keyword baseline, rules + template and the large-model version. <!-- src: results/round_test/pre/run_meta.json (systems); results/round_test/pre/summary.csv --> Table 13 gives the reading scores of their two readers, with the development scores for reference.

Table 13: Reading scores and constraint violations on the development requests (n = 90) and the held-out test requests (n = 120). Violations@10 are those of rules + template (rule reader) and of the large-model version.

| Reader | Requests | form_score5 | Field accuracy [95% CI] | All 4 hard fields exact | Age | Budget | Type | Avoid | Interests F1 | Violations@10 |
|:-----------|:-----------|------:|:----------------|------:|------:|------:|------:|------:|------:|------:|
| Rule reader | development | 0.797 | 0.900 [0.869, 0.931] | 0.656 | 0.933 | 1.000 | 0.722 | 0.944 | 0.386 | 0.036 |
| Rule reader | held-out | 0.628 | 0.715 [0.669, 0.758] | 0.292 | 0.775 | 0.842 | 0.567 | 0.675 | 0.281 | 0.203 |
| Large model | development | 0.958 | 0.969 [0.953, 0.986] | 0.878 | 1.000 | 1.000 | 0.878 | 1.000 | 0.911 | 0.010 |
| Large model | held-out | 0.936 | 0.948 [0.929, 0.965] | 0.792 | 0.983 | 0.992 | 0.900 | 0.917 | 0.887 | 0.015 |

<!-- src: development rows: results/round_6/stage_c/summary.csv (M_rules_final, L_llm_final: form_score5, form_field_accuracy with _lo/_hi, form_exact_hard_fields, form_age, form_budget, form_product_type, form_avoid, form_interests_f1, violation@10); held-out rows: results/round_test/pre/summary.csv (same columns) -->

The rule reader does not hold its development accuracy. Its field accuracy falls from 0.900 to 0.715, the share of requests with all four hard fields correct from 0.656 to 0.292, and budget, read perfectly on the development requests, to 0.842. The large model moves from 0.969 to 0.948, and its `form_score5` of 0.936 is at the level one annotator reaches against the other (0.93, Section 3.4). <!-- src: results/round_test/pre/summary.csv; results/round_6/stage_c/summary.csv; results/test_set/annotation_agreement.json (mean_form_score5_B_vs_A) --> The held-out requests are harder by design and longer (median 36 words against 11), so some fall is expected for any reader; the size of the rule reader's fall indicates that its patterns had been fitted to the development phrasing. <!-- src: docs/data/evaluation_sets_card.md (Composition); eval/queries/test_requests.jsonl and eval/queries/parent_requests.jsonl (median words of the text field) -->

All eight systems of the round-6 comparison were then run once on the held-out requests and scored on one judged pool in which every top-10 product has a grade (Table 14). <!-- src: results/round_test/final/summary.csv (unjudged@10 = 0 for every system); scripts/local/stage_c.sh (SPLIT=test) -->

Table 14: Held-out test set (120 requests, each system run once; one judged pool). "Own text shown" is the share of explanations showing the model's own text; "unsupported, shown" is the claim-weighted rate over everything shown, "unsupported, own text" the rate within the model's own shown text.

| System | NDCG@10 [95% CI] | Violations@10 | form_score5 | Interests F1 | Own text shown | Unsupported, shown | Unsupported, own text | Median latency (s) |
|:--------------------------|:----------------|------:|------:|------:|------:|------:|:-----------|------:|
| Keyword baseline | 0.354 [0.302, 0.407] | 21.8% | 0.628 | 0.281 | - | - | - | 0.01 |
| Rules + template | 0.536 [0.485, 0.588] | 20.3% | 0.628 | 0.281 | - | - | - | 0.02 |
| Small-model pipeline | 0.656 [0.607, 0.704] | 8.7% | 0.795 | 0.631 | 1.9% | 0.3% | 13.2% (5/38) | 1.56 |
| Qwen3.5-4B reader, fine-tuned (retrieval only) | 0.689 [0.643, 0.734] | 4.6% | 0.862 | 0.744 | - | - | - | 0.79 |
| Qwen3.5-4B reader, prompted (retrieval only) | 0.692 [0.648, 0.737] | 0.8% | 0.856 | 0.779 | - | - | - | 0.64 |
| Qwen3.5-4B fine-tuned reader + small writer | 0.689 [0.643, 0.734] | 4.6% | 0.862 | 0.744 | 1.7% | 0.4% | 14.7% (5/34) | 2.08 |
| Small reader + Qwen3.5-2B writer | 0.656 [0.607, 0.704] | 8.7% | 0.795 | 0.631 | 5.8% | 1.0% | 17.2% (16/93) | 1.96 |
| Large-model version | 0.719 [0.678, 0.760] | 1.5% | 0.936 | 0.887 | 67.2% | 1.9% | 2.6% (35/1,354) | 4.46 |

<!-- src: results/round_test/final/summary.csv; results/round_test/final/explanations_summary.csv (variant shown); results/round_test/final/explanations_eval.csv (variant shown, fallback false: n_unsupported / n_claims) -->

Three results stand out. First, the small-model pipeline is clearly better than rules + template on unseen requests: NDCG@10 0.656 against 0.536, a paired difference of +0.119 [+0.079, +0.160], p < 0.0001. On the development requests the same comparison showed no significant difference (+0.009 [-0.018, +0.037], p = 0.21), because the rule reader had been fitted to those requests; the fine-tuned reader generalises and the rules do not. <!-- src: results/round_test/final/paired_tests.csv (ref M_rules_final, system M_slm_final); results/round_6/stage_c/paired_tests.csv (same pair) --> Second, the large-model version stays ahead of the small-model pipeline by about the same margin as on the development requests (+0.063 [+0.024, +0.103], p = 0.03; development +0.060 [+0.038, +0.084], p < 0.0001), so that gap is not an artefact of selection. <!-- src: results/round_test/final/paired_tests.csv; results/round_6/stage_c/paired_tests.csv (ref M_slm_final, system L_llm_final) --> Third, all systems score lower than on the development requests, the keyword baseline most (0.354 against 0.619), as expected for longer and harder requests. <!-- src: results/round_test/final/summary.csv; results/round_6/stage_c/summary.csv -->

The honesty pattern of Section 7.4 repeats and sharpens. The small-model pipeline shows its own text in only 1.9% of the 360 explanations (7 texts), and 5 of the 38 claims in them are unsupported; the large-model version shows its own text in 67.2% with 35 of 1,354 claims unsupported. Pooled over everything shown, the small pipeline therefore looks more honest (0.3% against 1.9%), but only because the template carries almost all of its explanations. <!-- src: results/round_test/final/explanations_summary.csv; results/round_test/final/explanations_eval.csv --> The round-6 rows of Table 14 are discussed in Section 8.5.

# 8 Local open-weight models (RQ5) and the local context (RQ6)

RQ5 asks whether a newer open-weight model of at most 4B parameters, quantised and run on the machine of Section 1.1, closes the gap to the cloud model as reader and writer, and whether a local model could replace the paid Claude judge. The study ran as round 6 in four stages: feasibility (Stage A), screening on development data only (Stage B), one run on the 90 development requests (Stage C) and a local-judge study (Stage D). Its decision rules were written into `configs/local_models.yaml` and committed (`9465d3a`) before any screening run. <!-- src: docs/iterations/round_6.md (Why this round; Pre-registered decisions); configs/local_models.yaml (decision:) --> Sections 8.1-8.6 report it, with the Milestone 2 (M2) reader and writer as baselines; Section 8.7 reports RQ6.

## 8.1 Models, runtimes and safety

The candidates were Qwen3.5 at 0.8B, 2B and 4B parameters, Granite 4.2 3B, LFM3 1.7B and NuExtract 2.0 2B, a model trained for structured extraction; Qwen3.5-9B was included as a reference ceiling that could never be adopted. <!-- src: docs/iterations/round_6.md (Setup, Models) --> Two runtimes served them: llama.cpp 1.1.0 with 4-bit files in its GGUF format (Q4_K_M), which can constrain decoding to a JSON schema, and MLX 0.32.5 with mlx-lm 0.32.2 (4-bit), which cannot but supports LoRA training. Every file was pinned to a repository revision and checked by SHA-256 before use; every server listened only on the machine's own address with one request at a time, temperature 0 and seed 42; and the models' "thinking" mode was switched off. <!-- src: docs/iterations/round_6.md (Setup, Runtimes, Models); configs/local_model_pins.yaml; configs/local_models.yaml (runtimes:, request:) -->

Exhausted GPU memory can freeze a machine, so a pre-flight check ran before every model start: mains power, no low-power mode or thermal warning, the GPU memory limit untouched, swap at most 4 GB (6 GB after a later relaxation), normal memory pressure, and enough free memory for the model's estimated footprint with 3 GB to spare. A monitor sampled power, temperature and memory every second and stopped a run on battery power, critical memory pressure, 16 GB of GPU-wired memory, 2 GB of new swap or sustained heat; models ran one at a time, with cool-downs between them. <!-- src: docs/iterations/round_6.md (Safety protocol); configs/local_models.yaml (safety:) --> The memory check was corrected once after the pre-registration commit, with the author's approval (its first version counted system memory twice); the decision rules were not changed. <!-- src: docs/iterations/round_6.md (Safety protocol, last sentence) -->

## 8.2 Feasibility (Stage A)

All six candidates of at most 4B parameters loaded and answered on the GPU with llama.cpp, and the four that MLX supports loaded with MLX. Peak GPU-wired memory stayed at or below 5.85 GB (Qwen3.5-4B on MLX), and the GPU stayed below 54 C. Generation speed fell with size, from 236 tokens per second for Qwen3.5-0.8B to 72 for Qwen3.5-4B, and a reading request with the few-shot prompt took 0.24 to 0.69 s on average. <!-- src: docs/iterations/round_6.md (Stage A, size-ladder table); results/round_6/stage_a/ladder.json (rungs: outcome, peak_wired_gb, monitor.max_gpu_temp_c, predicted_per_second_mean, latency_s.reader_mean) --> The 9B ceiling was never started: its estimated 6.4 GB failed the pre-flight memory check on GPU and CPU alike, so RQ5 has no 9B reference. <!-- src: results/round_6/stage_a/ladder.json (rungs q35_9b: outcome BUDGET); docs/iterations/round_6.md (Stage A, size-ladder table) --> The M2 reader gave identical output through the MLX server and in-process on 100 of 100 development rows, and two passes of Qwen3.5-2B were identical on 50 of 50 rows on each runtime, so the runs are repeatable. <!-- src: results/round_6/stage_a/parity.json; results/round_6/stage_a/determinism.json; docs/iterations/round_6.md (Stage A, checks table) -->

## 8.3 Readers: screening and fine-tuning (Stage B)

Each candidate read all 498 validation rows of the reader's training data (teacher labels; 198 distilled, 110 paraphrased and 190 template rows), with label guide v3 and four generic worked examples, with and without the JSON grammar; NuExtract used its own extraction template. <!-- src: scripts/evaluation/local_screen.py:1-20; configs/local_models.yaml (reader_conditions:); docs/iterations/round_6.md (Stage B, Readers, table by stratum) --> Table 15 gives each model's best eligible run.

Table 15: Readers on the 498 development rows (`form_score5` with 95% bootstrap CIs; p95 latency per request).

<!-- R6:reader_short -->
| Reader | Condition (best eligible) | JSON-valid | form_score5 [95% CI] | Distilled rows | Type | Interests F1 | p95 s | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-4B | LoRA (MLX) | 99.6% | 0.966 [0.959, 0.973] | 0.918 | 0.926 | 0.940 | 0.91 | chosen |
| M2 reader (Qwen2.5-0.5B + LoRA) | in-process (as deployed) | 98.0% | 0.953 [0.943, 0.962] | 0.886 | 0.904 | 0.922 | 0.25 | M2 baseline |
| Granite-4.2-3B | few-shot + JSON grammar | 99.8% | 0.867 [0.855, 0.879] | 0.832 | 0.618 | 0.851 | 0.64 | eligible |
| Qwen3.5-2B | few-shot + JSON grammar | 100.0% | 0.841 [0.829, 0.853] | 0.836 | 0.622 | 0.782 | 0.33 | eligible |
| NuExtract-2.0-2B | own template + grammar | 100.0% | 0.826 [0.812, 0.840] | 0.729 | 0.578 | 0.725 | 0.28 | eligible |
| LFM3-1.7B | few-shot + JSON grammar | 100.0% | 0.819 [0.805, 0.832] | 0.751 | 0.466 | 0.835 | 0.32 | eligible |
| Qwen3.5-0.8B | few-shot + JSON grammar | 100.0% | 0.734 [0.719, 0.748] | 0.684 | 0.428 | 0.756 | 0.21 | eligible |
<!-- /R6:reader_short -->

<!-- src: results/round_6/stage_b/reader_summary.csv; results/round_6/stage_b/reader_decision.csv (generated by ../llm-internals/generators/round6_tables.py) -->

**Prompted readers.** No prompted model reached the M2 reader on these rows: the best, Qwen3.5-4B with the grammar, scored 0.904 [0.894, 0.913] against 0.953. The rows come from the distribution the M2 reader was trained on, which favours it; on the distilled rows, the most realistic requests, Qwen3.5-4B came close (0.878 against 0.886). Product type was the weakest field of every prompted model. <!-- src: docs/iterations/round_6.md (Stage B, reader screen table, table by stratum and first two findings) --> The grammar mattered for validity, not accuracy: with it, 99.8 to 100% of outputs were valid forms, against 59.0 to 99.4% without it, where invalid outputs fall back to the rule reader. <!-- src: docs/iterations/round_6.md (Stage B, reader screen table: JSON-valid) -->

**Fine-tuning.** The rules gave LoRA training, with the M2 data and hyperparameters, to the two best eligible readers that MLX can load, Qwen3.5-4B and Granite-4.2-3B. Three incidents followed, and in each the safety monitor acted as designed. A first probe of Qwen3.5-4B at the M2 batch size of 8 raised GPU-wired memory by 17.0 GB in 11.5 s; the monitor stopped it at critical memory pressure. The settings were changed to micro-batches of one with eight accumulation steps and gradient checkpointing, which keeps the effective batch, learning rate, rank and number of optimiser steps. <!-- src: results/round_6/training/probe_extractor_lora_r6_q35_4b_batch8_aborted.json (memory.wired_growth_gb, wall_time_s, aborted); docs/iterations/round_6.md (LoRA on the new bases, first paragraph) --> The full run was then stopped twice because the machine lost mains power, after 49 minutes and again during the resumed run. The checkpoint at 800 of the 1,000 planned optimiser steps was accepted as the adapter, the validation loss having been flat at 0.069 over the last three evaluations, and the Granite adapter was not trained, for time. <!-- src: results/round_6/training/train_extractor_lora_r6_q35_4b_on_battery_aborted.json (aborted, wall_time_s); results/round_6/training/train_extractor_lora_r6_q35_4b.json (early_stop); docs/iterations/round_6.md (LoRA on the new bases) --> The fine-tuned reader is therefore the M2 recipe with one optimiser restart, stopped at 80% of the planned steps.

On the development rows the fine-tuned Qwen3.5-4B reader reached a `form_score5` of 0.966 [0.959, 0.973], above the M2 reader (0.953 [0.943, 0.962]) and the same model prompted (0.904), with 0.918 against 0.886 on the distilled rows. It produced valid JSON on 99.6% of the rows without a grammar at a p95 latency of 0.91 s, so the pre-registered rule chose it. <!-- src: results/round_6/stage_b/reader_decision.json (best, choice); docs/iterations/round_6.md (Result on the development rows) -->

## 8.4 Writers (Stage B)

Writers were screened on 60 distilled development requests that share no content 3-gram with an evaluation request, through all three gates. <!-- src: docs/iterations/round_6.md (Setup, Data) -->

Table 16: Writers on the 60 development requests (share of explanations shown as the model's own text after every gate, pass rates of the gates, latency for three explanations).

<!-- R6:writer_screen -->
| Writer | Requests | Explanations | Shown share [95% CI] | Rule check | Constraint rule | NLI | Citations | Words | p50 s (3 expl.) | p95 s | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-2B | 60 | 180 | 3.9% [1.7%, 6.7%] | 69.4% | 92.0% | 6.1% | 1.92 | 50.6 | 1.66 | 1.89 | chosen |
| M2 writer (Qwen2.5-1.5B, in-process) | 60 | 180 | 3.3% [1.1%, 6.1%] | 70.6% | 86.6% | 5.5% | 3.34 | 59.3 | 1.33 | 1.62 | baseline |
| LFM3-1.7B | 60 | 180 | 1.7% [0.0%, 3.9%] | 52.2% | 78.7% | 4.1% | 2.29 | 66.8 | 2.12 | 2.30 | eligible |
| Qwen3.5-0.8B | 60 | 180 | 1.7% [0.0%, 3.9%] | 77.2% | 96.4% | 2.2% | 1.94 | 44.7 | 0.92 | 1.04 | eligible |
<!-- /R6:writer_screen -->

<!-- src: results/round_6/stage_b/writer_summary.csv; results/round_6/stage_b/writer_decision.csv (generated by ../llm-internals/generators/round6_tables.py) -->

No local writer got much of its own text past the checks: 3.9% of explanations for Qwen3.5-2B, 3.3% for the M2 writer and 1.7% each for LFM3-1.7B and Qwen3.5-0.8B (Table 16). The rule check passed most texts, and the NLI verifier rejected almost all of what reached it. The pre-registered rule chose Qwen3.5-2B, the smallest eligible writer within 0.02 of the best. <!-- src: docs/iterations/round_6.md (Stage B, Writers); results/round_6/stage_b/writer_decision.json (best, choice) --> Qwen3.5-4B was not screened as a writer: the monitor stopped its run after 37 of 60 requests because swap had grown by 2.0 GB, and Granite-4.2-3B, in the same memory class, was not run. After this point the author relaxed the two rules that had interrupted runs: a run may continue on battery for up to 15 minutes while the battery is at or above 60%, and swap growth stops a run only under memory pressure or above 5 GB. <!-- src: docs/iterations/round_6.md (Stage B, Writers, bullets); configs/local_models.yaml (safety: battery_grace, abort) -->

## 8.5 Final run and decision (Stage C)

Each system was run once on the 90 development requests, with fresh model calls and one judged pool shared with the four systems of Milestone 2 (Table 17). <!-- src: docs/iterations/round_6.md (Stage C); scripts/local/stage_c.sh (header) -->

Table 17: Stage C on the 90 development requests: the four Milestone 2 systems, the two Qwen3.5-4B readers (retrieval only) and the two pipelines with one new component.

<!-- R6:stage_c -->
| System | NDCG@10 [95% CI] | form_score5 | Type | Interests F1 | Own text shown | Unsupported (shown) | Unsupported (own text) | p50 s | p95 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Keyword baseline | 0.619 [0.562, 0.676] | 0.797 | 0.722 | 0.386 | - | - | - | 0.01 | 0.01 |
| Rules + template | 0.735 [0.688, 0.780] | 0.797 | 0.722 | 0.386 | - | - | - | 0.02 | 0.05 |
| Small-model pipeline (M2) | 0.745 [0.702, 0.786] | 0.840 | 0.678 | 0.589 | 7.0% | 1.0% | 12.4% (13/105) | 1.46 | 1.68 |
| Large-model version | 0.805 [0.769, 0.839] | 0.958 | 0.878 | 0.911 | 85.9% | 1.0% | 1.1% (14/1300) | 4.17 | 10.27 |
| Qwen3.5-4B reader (LoRA (MLX)), retrieval only | 0.764 [0.718, 0.808] | 0.864 | 0.800 | 0.566 | - | - | - | 0.71 | 0.87 |
| Qwen3.5-4B reader (few-shot + JSON grammar), retrieval only | 0.783 [0.746, 0.819] | 0.926 | 0.800 | 0.873 | - | - | - | 0.57 | 0.65 |
| M2 reader + Qwen3.5-2B writer | 0.745 [0.702, 0.786] | 0.840 | 0.678 | 0.589 | 5.9% | 0.8% | 14.5% (10/69) | 1.79 | 2.04 |
| Qwen3.5-4B (LoRA (MLX)) + M2 writer | 0.764 [0.718, 0.808] | 0.864 | 0.800 | 0.566 | 8.1% | 1.2% | 12.7% (15/118) | 1.93 | 2.21 |
<!-- /R6:stage_c -->

<!-- src: results/round_6/stage_c/summary.csv; results/round_6/stage_c/explanations_summary.csv (generated by ../llm-internals/generators/round6_tables.py) -->

Table 18: Pre-registered adoption checks; the two confirmatory tests are Holm-corrected together.

<!-- R6:adoption -->
| Component | Check | Value | Rule | Result | Detail |
| --- | --- | ---: | --- | --- | --- |
| reader | form_score5 gain (Holm) | 0.0244 | CI excludes 0, gain | pass | Holm p 0.0127; CI at alpha 0.025: [0.0019, 0.0470] |
| reader | NDCG@10 non-inferior | 0.0194 | >= -0.01 | pass | 95% CI [-0.0014, 0.0408] |
| reader | stress expectations met | 11 | >= 11 | pass | of 13 |
| reader | reading p95 latency (s) | 0.848 | <= 2.0 | pass |  |
| writer | shown unsupported claims | 0.0082 | <= 0.02 | pass | own text: 10/69 claims |
| writer | shown share | 0.0593 | > 0.07 | **fail** |  |
| writer | shown-share gain (Holm) | -0.0111 | CI excludes 0, gain | **fail** | Holm p 0.8259; CI at alpha 0.050: [-0.0556, 0.0333] |
| pipeline | a component is adopted | True | reader or writer | pass |  |
| pipeline | end-to-end p95 latency (s) | 2.209 | <= 8.0 | pass |  |
| pipeline | all models (GB) | 5.99 | <= 10.0 | pass |  |
| pipeline | no stress regression | 11 | >= 11 (M_slm_final) | pass | of 13 |
<!-- /R6:adoption -->

<!-- src: results/round_6/stage_c/adoption.csv; results/round_6/stage_c/adoption.json (generated by ../llm-internals/generators/round6_tables.py) -->

**Reader: adopted.** The fine-tuned Qwen3.5-4B reader raised `form_score5` from 0.840 to 0.864, a paired gain of 0.024 (Holm-adjusted p = 0.013; interval at the Holm level [0.002, 0.047]; Table 18). Product type improved from 0.678 to 0.800, while interests F1 did not (0.566 against 0.589). NDCG@10 was 0.764 against 0.745, a difference of +0.019 [-0.001, +0.041]: no significant difference, and within the non-inferiority margin. The reader met 11 of 13 stress expectations and read a request in 0.85 s at p95. <!-- src: results/round_6/stage_c/adoption.json (reader); results/round_6/stage_c/summary.csv (M_slm_final, M6_q35_4b_lora_ret: form_score5, form_product_type, form_interests_f1, ndcg@10) -->

**Writer: not adopted.** Qwen3.5-2B showed its own text in 5.9% of explanations against 7.0% for the M2 writer (difference -0.011 [-0.056, +0.033], no significant difference), and 10 of the 69 claims in that text were unsupported (14.5%). <!-- src: results/round_6/stage_c/adoption.json (writer) -->

**Pipeline.** Under the rules, the new reader with the M2 writer replaces the M2 small-model pipeline: p95 latency 2.21 s, 5.99 GB of models and no stress regression. Its own text was shown in 8.1% of explanations, with 1.2% of shown claims and 12.7% of own-text claims (15 of 118) unsupported, so the honesty profile of Section 7.4 is unchanged. It stays 0.041 NDCG@10 below the large-model version ([-0.064, -0.019], p = 0.006). <!-- src: results/round_6/stage_c/adoption.json (pipeline); results/round_6/stage_c/explanations_summary.csv (M6_r); docs/iterations/round_6.md (Stage C table; Decision); results/round_6/stage_c/paired_tests.csv (ref L_llm_final, system M6_r, ndcg@10) --> The system with both new models was run but not scored: with two servers loaded the machine came under memory pressure and the monitor stopped the session. <!-- src: docs/iterations/round_6.md (Decision, last bullet) -->

**An exploratory finding.** The development screen chose the weaker of the two Qwen3.5-4B readers. On the 90 requests the same model, prompted with the label guide, four worked examples and the JSON grammar, reached a `form_score5` of 0.926 and NDCG@10 of 0.783, a gain of +0.038 [+0.016, +0.062] over the M2 pipeline (p = 0.001), against 0.864 and 0.764 for the fine-tuned version. The difference lies in the interests field (F1 0.873 against 0.566). Fine-tuning copies the teacher's labelling of interests, which is also the M2 reader's weak field, and the development rows carry the teacher's labels, so the screen rewarded exactly that. This comparison was not pre-registered and is reported as a finding, not as the decision. <!-- src: docs/iterations/round_6.md (Failures and surprises, first bullet); results/round_6/stage_c/paired_tests.csv (ref M_slm_final, system M6_q35_4b_fs_json_ret); results/round_6/stage_c/summary.csv (M6_q35_4b_fs_json_ret, M6_q35_4b_lora_ret) -->

**Held-out confirmation.** The adopted reader keeps its advantage on the 120 held-out requests (Table 14): its `form_score5` is 0.862 against 0.795 for the small reader (+0.068 [+0.040, +0.097], p < 0.0001), and with it the pipeline's NDCG@10 rises from 0.656 to 0.689 (+0.033 [-0.003, +0.070], p = 0.34, no significant difference). Against the large-model version the pipeline with the new reader shows no significant difference in NDCG@10 (-0.030 [-0.062, +0.000], p = 0.43), although its reading is still less accurate (-0.074 [-0.098, -0.049], p < 0.0001). The exploratory lead of the prompted reader does not repeat: on the held-out requests the prompted and the fine-tuned Qwen3.5-4B read equally well (`form_score5` 0.856 and 0.862; interests F1 0.779 and 0.744; product type 0.650 and 0.742). <!-- src: results/round_test/final/summary.csv; results/round_test/final/paired_tests.csv (refs M_slm_final and L_llm_final) -->

## 8.6 Local judge (Stage D)

Stage D tests whether a local 4B model is fit to screen systems in place of the Claude judge. The pre-registered rule asks for a weighted kappa of at least 0.70 against the Claude relevance grades and against the audit consensus, the same ranking of the four final systems, and a claim-support agreement of at least 0.85. Local grades are kept apart from the official judgments. <!-- src: configs/local_models.yaml (decision: judge_fit_for_screening); docs/iterations/round_6.md (Hypotheses, H4; Pre-registered decisions); docs/failure_modes.md (F22) -->

Table 19: Agreement of the local judge with the Claude judge and with the audit consensus.

<!-- R6:judge -->
<!-- /R6:judge -->

<!-- PENDING: the local-judge study (agreement table, and two or three sentences stating whether the local judge is fit for screening under the pre-registered rule); results/round_6/stage_d/summary.csv -->

*The local-judge study has not been completed; its agreement figures will be reported here.*

## 8.7 The local context (RQ6)

RQ6 asks whether the approach carries over to requests and reviews in Sinhala, Singlish and Sri Lankan English on a local catalogue, and what it takes to adapt the reader. The study runs the systems unchanged on the local-context dataset of Section 3.5 with the 90 Lamaa-style requests. <!-- src: scripts/local_data/run_local_study.sh (header); docs/data/evaluation_sets_card.md (Local-context dataset) --> So far the keyword baseline, rules + template and the large-model version have been run; Table 20 gives the reading scores of their two readers by language.

Table 20: Reading scores on the 90 Lamaa-style requests by request language (CIs for the full set only).

| Reader | Language (n) | form_score5 | Field accuracy | All 4 hard fields exact | Age | Budget | Type | Avoid | Interests F1 |
|:-----------|:----------------|:----------------|:----------------|------:|------:|------:|------:|------:|------:|
| Rule reader | English (20) | 0.768 | 0.788 | 0.250 | 0.950 | 0.600 | 0.600 | 1.000 | 0.692 |
| Rule reader | Singlish (40) | 0.529 | 0.563 | 0.075 | 0.175 | 0.725 | 0.525 | 0.825 | 0.396 |
| Rule reader | Sinhala script (30) | 0.400 | 0.475 | 0.000 | 0.067 | 0.533 | 0.500 | 0.800 | 0.100 |
| Rule reader | all (90) | 0.539 [0.494, 0.586] | 0.583 [0.536, 0.631] | 0.089 | 0.311 | 0.633 | 0.533 | 0.856 | 0.363 |
| Large model | English (20) | 0.924 | 0.925 | 0.700 | 1.000 | 1.000 | 0.700 | 1.000 | 0.918 |
| Large model | Singlish (40) | 0.920 | 0.913 | 0.650 | 0.975 | 1.000 | 0.675 | 1.000 | 0.950 |
| Large model | Sinhala script (30) | 0.963 | 0.958 | 0.833 | 1.000 | 1.000 | 0.833 | 1.000 | 0.984 |
| Large model | all (90) | 0.935 [0.915, 0.954] | 0.931 [0.906, 0.953] | 0.722 | 0.989 | 1.000 | 0.733 | 1.000 | 0.954 |

<!-- src: by language: results/round_local/parts/cloud/per_query.csv (systems M_rules_final and L_llm_final, means of the form_* columns grouped by difficulty, which holds the request language); all: results/round_local/parts/cloud/summary.csv (form_* columns with _lo/_hi) -->

The rule reader, written for English, collapses with the language. Its `form_score5` falls from 0.768 on the English requests to 0.529 on Singlish and 0.400 on Sinhala script, and it reads the child's age correctly in 19 of the 20 English requests but in 7 of the 40 Singlish and 2 of the 30 Sinhala-script requests. The large model reads the three languages about equally well (0.920 to 0.963), and its overall 0.935 matches its score on the held-out requests (0.936). <!-- src: results/round_local/parts/cloud/per_query.csv (form_score5 and form_age by difficulty); results/round_local/parts/cloud/summary.csv; results/round_test/pre/summary.csv (L_llm_final, form_score5) --> The errors reach the ranked lists: with the rule reader's forms, 0.546 [0.473, 0.618] of top-10 products break a gold constraint, against 0.011 [0.000, 0.033] with the large model's forms, and the keyword baseline returns no product at all for 26 of the 90 requests, 24 of them in Sinhala script. <!-- src: results/round_local/parts/cloud/summary.csv (violation@10 with _lo/_hi; empty_results); results/round_local/parts/cloud/per_query.csv (B0_bm25, n_results = 0 by difficulty) --> A model-free reader therefore does not carry over to the customers' languages, whereas a reader that understands them does.

**Adapting the reader.** To adapt the small reader, Claude Sonnet 5.5 rewrote 450 training rows in Sinhala script and 450 in Singlish, with the labels unchanged. Each rewrite was fact-checked for age and budget and checked for shared wording with every evaluation request; 445 Sinhala and 365 Singlish rewrites were kept, 83 Singlish rewrites being dropped by the wording check. With 88 validation rows built the same way, the training set grows from 4,485 to 5,295 rows and the validation set from 498 to 586, and the reader is retrained on it with the M2 recipe. <!-- src: data/extractor_distil_v4_si/translate_report.json (train_sinhala, train_singlish, train_rows, valid_rows); docs/data/evaluation_sets_card.md (Requests) -->

**Results on the local-context dataset.** All systems were run once on the 90 Lamaa-style requests against the modelled catalogue and scored on one judged pool (Table 21).

Table 21: Local-context dataset (90 requests in Sinhala script, Singlish and Sri Lankan English; 598 products). Each system run once; one judged pool. The dataset is modelled, so the numbers are expectations under its assumptions.

| System | NDCG@10 [95% CI] | Violations@10 | form_score5 | form_score5: English / Singlish / Sinhala | Own text shown | Unsupported, own text | Median latency (s) |
|:-----------------------|:---------------|------:|------:|:----------------|------:|:-----------|------:|
| Keyword baseline | 0.282 [0.217, 0.351] | 33.7% | 0.539 | 0.768 / 0.529 / 0.400 | - | - | 0.00 |
| Rules + template | 0.336 [0.272, 0.402] | 54.6% | 0.539 | 0.768 / 0.529 / 0.400 | - | - | 0.01 |
| Small-model pipeline as built | 0.447 [0.372, 0.522] | 36.8% | 0.574 | 0.805 / 0.530 / 0.480 | 18.1% | 18.5% (54/292) | 1.37 |
| Small-model pipeline, reader retrained with Sinhala and Singlish rows | 0.491 [0.417, 0.568] | 17.0% | 0.691 | 0.757 / 0.682 / 0.660 | 18.1% | 15.6% (46/294) | 1.42 |
| Qwen3.5-4B fine-tuned reader + small writer | 0.556 [0.480, 0.628] | 13.8% | 0.665 | 0.819 / 0.607 / 0.640 | 14.8% | 20.0% (47/235) | 1.89 |
| Qwen3.5-4B reader, prompted (retrieval only) | 0.586 [0.515, 0.654] | 24.0% | 0.771 | 0.869 / 0.684 / 0.822 | - | - | 0.55 |
| Large-model version | 0.805 [0.761, 0.846] | 1.1% | 0.935 | 0.924 / 0.920 / 0.963 | 68.1% | 1.9% (20/1,052) | 5.79 |

<!-- src: results/round_local/final/summary.csv; results/round_local/final/per_query.csv (form_score5 by difficulty = request language); results/round_local/final/paired_tests.csv; results/round_local/final/explanations_summary.csv; results/round_local/final/explanations_eval.csv -->

The small-model pipeline as built on the English data reads the local-language requests poorly: its `form_score5` is 0.574 overall, 0.805 on the English requests but 0.530 on Singlish and 0.480 on Sinhala script, and it reads the child's age correctly in 51% of the requests. It still ranks better than rules + template (NDCG@10 0.447 against 0.336), because dense retrieval partly bridges the languages.

Retraining the reader with the 810 Sinhala and Singlish rows raises `form_score5` to 0.691 (+0.117 [+0.073, +0.160], p < 0.0001), with age read correctly in 81% of the requests and constraint violations falling from 36.8% to 17.0% of the top-10 products. The gain in NDCG@10, from 0.447 to 0.491, is not significant (+0.044 [-0.034, +0.123], p = 0.16): the interests, which drive the query, remain the weak field (F1 0.424), since the reader must turn Sinhala words into English topics. On the English requests of this set the retrained reader scores 0.757 against 0.805 for the original.

The newer 4B reader helps more. Fine-tuned (on English data only), it brings the pipeline to NDCG@10 0.556 (+0.109 [+0.029, +0.188], p = 0.005); prompted, it reaches 0.586 with the best interests among the local readers (F1 0.778), reading Sinhala script well (`form_score5` 0.822) but Singlish less well (0.684).

The large-model version is far ahead in this setting: NDCG@10 0.805, +0.358 [+0.275, +0.440], p < 0.0001 over the small pipeline as built, a much wider gap than on the English requests, at a cloud cost of $13.46 per 1,000 requests and a median latency of 5.79 s against 1.37 s.

The claim checks transfer less well than the reader. With reviews in Singlish, English and Sinhala as evidence, the small writer's own text is shown in 18.1% of the explanations, and 54 of its 292 claims are unsupported (18.5%); over everything shown the rate is 4.1%, about four times the rate on the English data. The verifier is an English entailment model, so evidence in Singlish or Sinhala no longer constrains what passes. The large model's own text is shown in 68.1% of the explanations with 20 of 1,052 claims unsupported. <!-- src: results/round_local/final/summary.csv; results/round_local/final/per_query.csv (form_score5 by difficulty = request language); results/round_local/final/paired_tests.csv; results/round_local/final/explanations_summary.csv; results/round_local/final/explanations_eval.csv -->

# 9 Discussion

## 9.1 Answers to the research questions

Table 22 summarises the answers; the paragraphs below interpret them.

Table 22: Short answers to the research questions. <!-- src: results/summary.md:11-14, 24, 36-38, 63, 65, 70, 72, 118, 122-125; results/analysis/risk_coverage_summary.csv; results/round_test/pre/summary.csv; results/round_6/stage_c/adoption.json; results/round_6/stage_c/summary.csv; results/round_local/parts/cloud/summary.csv and per_query.csv -->

| RQ | Short answer | Main evidence |
|:---------------|:-------------------------------------|:---------------------------------------------|
| RQ1 Reading the request | No. On the development requests the 0.5B reader shows no significant difference from the rule reader on the four hard fields and is below the large model. | Field accuracy 0.903 (small), 0.900 (rules), 0.969 (large); product type 0.678 against 0.878; interests F1 0.589 against 0.911 |
| RQ2 Finding the right toys | Better than keyword search; no significant difference from rules + template on development requests; below the large-model version. Held-out comparison pending. | NDCG@10 0.745 against 0.619 (keyword), 0.735 (rules) and 0.805 (large); difference from rules +0.009 [-0.018, +0.037] |
| RQ3 Honest explanations | Evidence is enough for the large writer but not for the small one. The checks keep what parents see honest by abstaining, not by selecting supported text. | 0.010 of shown claims unsupported in both pipelines; model text shown in 7.0% against 85.9% of explanations; within it, 12.4% against 1.1% unsupported; verifier confidence and support: rank correlation -0.076 |
| RQ4 Tokens, latency and cost | Far fewer tokens, lower latency and no cloud cost. | Reading 37 against 1,412 input tokens; median latency 1.46 s against 4.17 s; $0.00 against $11.45 per 1,000 requests |
| RQ5 Local open-weight models | Partly. A fine-tuned 4B reader was adopted and narrows the gap; no local writer was adopted. The judge part is pending. | `form_score5` 0.864 against 0.840 (Holm-adjusted p = 0.013); NDCG@10 0.764 against 0.745 and 0.805; writer's own text shown in 5.9% against 7.0% |
| RQ6 Local context | For reading, so far: hand-written rules do not carry over to Sinhala and Singlish; the large model does. The small readers are pending. | Rule reader `form_score5` 0.768 (English), 0.529 (Singlish), 0.400 (Sinhala script); large model 0.935 overall |

**RQ1.** The gap lies in interests and product type. Distilled, realistic training data, not a larger model of the same generation, moved the 0.5B reader (round 3e). <!-- src: docs/iterations/round_3.md:63-66,89,98,103-105 --> The apparent parity with the rule reader is weaker than it looked: on held-out requests the rule reader fell from 0.900 to 0.715 field accuracy, and the small reader has yet to be run there. <!-- src: results/round_test/pre/summary.csv (M_rules_final, form_field_accuracy) -->

**RQ2.** Most of the gain over keyword search comes from parts that rules + template shares. <!-- src: docs/iterations/round_2.md:34; docs/iterations/round_3.md:26 --> The remaining gap to the large model lies in reading: with the gold form, the same retrieval shows no significant difference from the large-model reader (p = 0.093). <!-- src: results/summary.md:111 -->

**RQ3.** The routes to honesty differ. The large writer is honest on its own; the small writer is not, and the small pipeline's pooled rate comes from checking and fallback. The NLI verifier works as a coarse brake: it removes most model text, supported or not, and its confidence does not rank texts by their support (Section 7.4). <!-- src: results/summary.md:64-70, 72; results/analysis/risk_coverage_summary.csv --> The most serious errors concerned safety, such as restating "no small parts" as a product fact, and the constraint-claim rule targets that class. <!-- src: docs/iterations/round_5.md:44-47, 51-52 -->

**RQ5.** A newer 4B model fine-tuned with the same data and recipe reads better than the 0.5B reader, mainly on product type, at 0.85 s per request at p95, but it inherits the teacher's weak labelling of interests. Prompted instead, the same model read the development requests better still, which suggests that for a model of this size the instructions carry more than the teacher's labels do; this is exploratory and needs the held-out set. No local writer of up to 2B parameters passed the checks more often than the M2 writer, so the writing gap to the cloud model is unchanged. <!-- src: results/round_6/stage_c/adoption.json; docs/iterations/round_6.md (Decision; Failures and surprises) -->

**RQ6.** On reading, the answer so far is that the pipeline's structure carries over but a model-free reader does not: the rule reader reads the age in 7 of 40 Singlish requests, while the cloud reader holds its English accuracy in all three languages. Whether a small reader retrained with 810 Sinhala and Singlish rows closes that gap is the pending result that matters most for the store. <!-- src: results/round_local/parts/cloud/per_query.csv (form_age by difficulty); data/extractor_distil_v4_si/translate_report.json (train_rows.added) -->

**The main question.** Can a small model trained for one narrow task support useful and honest toy recommendations with far fewer tokens than a large model? <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext line 24-25) --> The answer is a qualified yes. The savings in tokens and cost are large, and the recommendations clearly beat keyword search and trail the large model. What parents see is honest, but through verification and abstention: for explanations in its own words, a small local writer is not yet a substitute for the large model. <!-- src: results/summary.md:22-27, 63-70, 72, 118-125 -->

## 9.2 Trade-offs for a small business

**Cost per 1,000 requests.** The large-model version costs $11.45 at list prices, $3.37 for reading and $8.08 for writing; every local system costs nothing in fees. The one-off $9.03 for the reader's training data equals the fees for about 789 requests. Electricity and the machine itself are not priced. <!-- src: results/summary.md:123; results/round_final/summary.csv:5 (columns llm_usd, expl_usd); docs/cost_and_dependencies.md:20,26 -->

**Latency.** Rules + template answers in 0.02 s, the M2 pipeline in 1.46 s and the pipeline with the adopted 4B reader in 1.93 s at the median (2.21 s at p95), against 4.17 s (10.27 s at p95) for the large-model version. Most local time goes into writing and checking explanations, which change only the few explanations shown as model text. <!-- src: results/summary.md:121-123; results/round_6/stage_c/adoption.json (pipeline: total_p50_s, total_p95_s); results/round_final/summary.csv (columns extract_s, explain_s, row M_slm_final) -->

**Memory.** The adopted pipeline's models take 5.99 GB of the machine's 24 GB. The limits were met elsewhere: a 4B reader and a 2B writer served together brought the machine under memory pressure, fine-tuning the 4B model needed micro-batching, and a 9B model did not pass the memory check. A model of about 4B parameters is the practical ceiling on this class of machine when a reserve is kept for other work. <!-- src: results/round_6/stage_c/adoption.json (pipeline: models_gb); docs/iterations/round_6.md (LoRA on the new bases; Decision; Stage A table) -->

**What to run locally.** Reading the request, retrieval, the constraint filters, evidence selection and the template explanation can all run locally: this is where the measured quality is closest to the cloud version and where the token savings are largest. A prompted 4B reader needs no training data at all; it reads 943 input tokens per request instead of 41, which costs time (0.57 s at the median) but no fees. <!-- src: results/round_6/stage_c/summary.csv (M6_q35_4b_fs_json_ret, M6_q35_4b_lora_ret: slm_tokens_in, latency_p50_s) -->

**What to leave to a cloud model.** Explanations in the model's own words are where the cloud model is worth its price: its text was shown in 85.9% of explanations with 1.1% of claims unsupported, and no local writer came close. A business that wants more than the evidence template could pay for the writing step alone; such a hybrid was not evaluated here, and what the plainer template costs parents is unknown, as helpfulness was not measured. Until the retrained reader is measured, reading Sinhala and Singlish is the second such case. <!-- src: results/summary.md:70, 72; docs/iterations/round_6.md (Decision); docs/iterations/round_5.md:102; results/round_local/parts/cloud/summary.csv -->

**Maintainability.** The rule reader depends on hand-written patterns that did not survive unseen phrasing, the small readers on teacher-labelled data and on model files pinned by revision, and the large-model version on a provider that sets its price, models and availability. <!-- src: results/round_test/pre/summary.csv; docs/iterations/round_4.md:96-105; configs/local_model_pins.yaml; docs/cost_and_dependencies.md:43 -->

## 9.3 Limitations and threats to validity

**Labels and model family.** No label in this study is human-annotated. The request sets, gold forms, relevance grades, claim judgments and the judge audit were produced by LLMs under written protocols, and the writers, annotators, judge and comparison system all come from one model family (Claude). <!-- src: docs/data/evaluation_sets_card.md; README.md:73-78; docs/judge_audit.md:5-8,36-37 --> Double annotation on different models and blinded adjudication limit the influence of a single model, but a bias shared by the family would reach every number, and LLM judges can favour text from their own family (Zheng et al., 2023). The agreement figures therefore measure consistency under the rubric, not agreement with independent people. Assessor disagreement moves absolute scores more than system rankings (Voorhees, 2000), so the paired comparisons deserve more trust than the absolute numbers.

**Selection on the development requests.** Every design decision of rounds 2-5b, including the 2% rule that chose the final gates, was taken after seeing results on the development requests, and Stage C of round 6 used them again. <!-- src: docs/iterations/round_4.md:143-145; docs/iterations/round_5.md:79-80; docs/iterations/round_6.md (Stage C) --> The held-out set removes this bias only for the systems run on it so far; until the pending runs are in, the comparison of the small pipelines with rules + template rests on development data.

**Modelled local data.** The local-context reviews and product attributes are modelled, so results on them are expectations under stated assumptions, and the requests and reviews were written by a model of the same family as the large-model reader, which may favour it. <!-- src: docs/data/evaluation_sets_card.md (What is modelled; What the study can and cannot show) -->

**The local-model study.** The adopted adapter was trained with one optimiser restart and stopped at 80% of the planned steps; the Granite adapter, the 4B writer and the 9B reference were not run; all measurements come from one machine; and the monitor recorded power for every run, but energy per request was not analysed, so that part of RQ5 is open. <!-- src: docs/iterations/round_6.md (LoRA on the new bases; Stage B, Writers; Failures and surprises); results/round_6/stage_a/ladder.json (rungs: monitor.mean_sys_w, monitor.energy_j) --> The risk-coverage analysis reuses the judgments of the round-5 writer study. <!-- src: scripts/evaluation/risk_coverage.py (docstring) -->

**Catalogue and prices.** The main results come from one public US catalogue with prices converted at a fixed Rs 300 per USD. <!-- src: docs/data/data_card.md:3; configs/retrieval.yaml:4 --> Unknown prices pass the budget filter and the judge's rubric accepts them, so neither budget violations nor NDCG registers the unpriced half of the top 10 on budgeted requests. <!-- src: results/summary.md:11-16; src/toyrec/retrieval/filters.py:43-48,105-117; src/toyrec/eval/judge.py:23 -->

**Statistics.** Ninety requests cannot resolve small differences: the +0.009 NDCG@10 over rules + template has a 95% interval of [-0.018, +0.037]. <!-- src: README.md:33,49 --> The p-values of RQ1-RQ4 are unadjusted over many tests, and the ideal ranking behind NDCG depends on the pooled judgments, so the held-out NDCG values will change when the pool is completed. <!-- src: results/summary.md:7, 20-27; src/toyrec/eval/metrics.py:13-26; results/round_test/pre/run_meta.json (systems) -->

## 9.4 Reflection

**What worked.** Building the whole loop and its evaluation first exposed the inflated round-1 NDCG at once, and changing one main component per round, with paired tests, made ties and negative results visible. <!-- src: docs/iterations/round_1.md:36-38; docs/iterations/round_2.md:14,26,32-33; docs/iterations/round_4.md:73-77 --> Adversarial code reviews found defects that changed reported numbers. <!-- src: docs/milestones/m2_checkpoint.md:59-61 --> Pre-registering the round-6 rules kept an attractive exploratory result, the prompted 4B reader, apart from the decision. The safety monitor stopped every run that it should have stopped, at the price of two interrupted training runs. <!-- src: docs/iterations/round_6.md (Failures and surprises) --> Logging every API call kept spending visible: $91.01 in total, against about USD 40 expected in Milestone 1 before the study was extended. <!-- src: results/llm_costs.jsonl (sum of usd); docs/milestones/m1_project_definition.pdf (pdftotext line 105-106) -->

**What did not work.** The Milestone 1 writer almost never cited a review, a larger reader of the same generation bought nothing, the transparent scorer never helped, and no newer small writer passed the checks more often. <!-- src: docs/iterations/round_5.md:41-43; docs/iterations/round_3.md:64; docs/milestones/m2_checkpoint.md:38; results/round_6/stage_c/adoption.json (writer) --> Screening readers on rows that carry the teacher's labels selected the candidate that imitates the teacher best, not the one that reads real requests best. <!-- src: docs/iterations/round_6.md (Failures and surprises, first bullet) -->

**What would be done differently.** The held-out test set would be written and frozen before development, not after it, and the decision rules, including the 2% honesty rule, would be fixed in advance from the start. A human-labelled sample would be collected early, and the screening rows would include requests labelled independently of the teacher. Finally, the work would be spread over the semester, as planned in Milestone 1: the progress log records no project work between 26 September and 28 November 2026, which left the extensions of 30 November with results still pending. <!-- src: docs/iterations/round_5.md:79-80; docs/project_definition/supporting/05_work_plan.md:8-16; docs/progress_log.md:12-18 -->

# 10 Ethics, AI use and responsible deployment

**Children's safety.** A false safety claim is the most harmful error a toy recommender can make. The age filter is never relaxed, and no explanation may claim "no small parts" or "safe" unless the evidence says so. <!-- src: README.md:61-62,65-67 --> These rules reduce the risk but do not remove it: in the small-model pipeline, a share of 0.007 of top-10 items still breaks the gold age and 0.014 an avoid constraint, and avoid constraints are checked against product text, as the battery field is almost always missing. <!-- src: results/summary.md:13; docs/failure_modes.md:13,15 --> An explanation is therefore not a safety assessment, and a deployment should show the manufacturer's age label beside every recommendation.

**One-sided evidence.** Sentences from four- and five-star reviews are chosen first, and most reviews are five-star, so explanations make the case for a toy rather than weigh it; parents should be told that the quotes are selected. <!-- src: src/toyrec/explain/evidence.py:37-39,54; docs/data/data_card.md:31; docs/project_definition/supporting/06_risk_register.md:12 -->

**Privacy and data.** The Amazon catalogue and reviews form a public research dataset, released for research use, so a commercial deployment would need to check its terms before showing review text. <!-- src: docs/data/data_card.md:3; docs/cost_and_dependencies.md:46 --> The store's customer chats are personal data. The exports stay outside the repository; the language profile is computed from them by a local script and holds only counts, with words and word pairs kept only when they occur in at least five different conversations, which removes names and addresses; and no customer message is part of any dataset or experiment reported here. <!-- src: scripts/local_data/build_local_dataset.py (docstring; profile function); data/local/style_profile.json (source); configs/lamaa.yaml (header comment) --> At request time the small-model pipeline keeps a parent's message on the machine, whereas the large-model version sends every message to a provider abroad. <!-- src: README.md:80; docs/milestones/m1_project_definition.pdf (pdftotext line 15-16) -->

**Fairness and inclusion.** No bias analysis was carried out. <!-- src: no fairness, gender or demographic analysis in docs/, README.md or results/summary.md --> The form has no gender field, but the request text is part of the search query, so words such as "son" or "daughter" can still shape results. <!-- src: src/toyrec/extract/schema.py:16-22; src/toyrec/pipeline.py:147-154 --> Language is the clearest inclusion risk: a reader built for English misreads most requests written in Sinhala or Singlish (Section 8.7), and no Tamil request was tested. <!-- src: results/round_local/parts/cloud/per_query.csv (form_exact_hard_fields by difficulty); eval/queries/lamaa_requests.jsonl (difficulty values) -->

**AI use.** AI tools were used extensively, which the Student Guide allows if the author understands and justifies all decisions. <!-- src: ../Capstone Project – Student Guide.pdf (pdftotext line 142-146) --> Beyond the code and documents, Claude models wrote the request sets and the local-context dataset and produced all labels and judgments, at a logged API cost of $91.01 in total; Section 9.3 states what this means for validity, and Appendix F gives the full statement. <!-- src: docs/data/evaluation_sets_card.md; results/llm_costs.jsonl (sum of usd) -->

**Author's role.** [AUTHOR TO WRITE: 3-5 sentences on your own decisions - e.g. the Lamaa World framing, the research questions and scope, the go/no-go decisions at each round, and what you personally verified.]

**Responsible deployment at Lamaa World.** Deployment should wait for the pending held-out and local-context results, a human-labelled sample and a test on live store data. A deployed system should run the reader and retrieval locally, keep the trust-first gates and the template fallback, show its evidence, mark unknown prices and keep staff available. Inputs must be treated as untrusted: in the stress test the small reader copied "system prompt" from a prompt-injection message into its interests, and so into the search query (Section 7.6). <!-- src: results/round_final/stress.csv (row M_slm_final, case prompt_injection, column form); README.md:61 --> Monitoring should cover the fallback rate, latency, the violation rate and a sample of explanations. <!-- src: docs/project_definition/supporting/14_end_to_end_feasibility.md:69-71 -->

# 11 Conclusion and future work

**Conclusion.** This project asked whether a small business can keep most of the work of an LLM assistant on hardware it already has. For toy recommendation the answer is yes for reading and finding, and not yet for writing. On 90 development requests, a pipeline around a fine-tuned 0.5B reader ranks clearly better than keyword search (NDCG@10 0.745 against 0.619), shows no significant difference from a rule reader and trails the large-model version (0.805), with no cloud call and a median latency of 1.46 s against 4.17 s. <!-- src: results/summary.md:11-14, 24, 122-123; README.md:80 --> A newer 4B reader, adopted under pre-registered rules, narrows the reading gap (NDCG@10 0.764). <!-- src: results/round_6/stage_c/adoption.json (decision); results/round_6/stage_c/summary.csv (M6_r) --> What parents see is honest, but by abstention: the checks replace most small-model text with the evidence template, and the text that is shown contains 12.4% unsupported claims, against 1.1% for the large model; no newer local writer changed this. <!-- src: results/summary.md:63, 70, 72; results/round_6/stage_c/adoption.json (writer) --> Hand-written rules, which looked adequate on the development requests, lost accuracy on held-out requests (field accuracy 0.900 to 0.715) and more in Singlish and Sinhala script (0.563 and 0.475), while the cloud reader held. <!-- src: results/round_test/pre/summary.csv (form_field_accuracy); results/round_local/parts/cloud/per_query.csv (form_field_accuracy by difficulty) --> A small business can therefore cut its LLM and token costs by running a small, specialised reader and conventional retrieval locally, and keep a large cloud model for the one step where it is worth its price today, explanations in the model's own words. The small-pipeline results on the held-out and local-context requests, which will show how far this holds beyond the development data, are pending.

**Future work**, in order of priority:

1. Complete the pending runs: the small pipelines on the held-out and local-context requests, with one judged pool each, and the local-judge study. <!-- src: scripts/local_data/run_local_study.sh (header); configs/local_models.yaml (decision: judge_fit_for_screening) -->
2. Build the deployment layer: host the pipeline on a virtual machine behind an API and connect the store's WhatsApp chatbot to it; neither was built in this project. <!-- src: the author's statement of scope (Section 4.1) -->
3. Collect a human-labelled sample of gold forms, relevance grades and claim judgments, to measure the LLM labels against people. <!-- src: docs/milestones/m2_checkpoint.md:48 -->
4. Test on live store data: the store's real catalogue with its own attributes and, with consent and anonymisation, real requests. <!-- src: docs/data/evaluation_sets_card.md (What the study can and cannot show) -->
5. Test the prompted 4B reader on held-out data, and evaluate a hybrid of a local reader with a cloud writer. <!-- src: docs/iterations/round_6.md (Failures and surprises, first bullet) -->
6. Rank unpriced items last, which cut their share from 0.505 to 0.095 without a significant change in NDCG@10; improve the reader's interests with training labels that are independent of the teacher; and measure helpfulness and energy per request. <!-- src: results/summary.md:98,103,112; docs/iterations/round_5.md:102 -->

# References

<!-- All entries are from the verified reference list supplied for this report; each is cited in Sections 1-11 or the appendices. -->

Buckley, C. and Voorhees, E. M. (2004) 'Retrieval evaluation with incomplete information', in *Proceedings of the 27th Annual International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR)*.

Cohen, J. (1968) 'Weighted kappa: nominal scale agreement with provision for scaled disagreement or partial credit', *Psychological Bulletin*, 70(4).

Cormack, G. V., Clarke, C. L. A. and Buettcher, S. (2009) 'Reciprocal rank fusion outperforms Condorcet and individual rank learning methods', in *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR)*.

Dettmers, T., Pagnoni, A., Holtzman, A. and Zettlemoyer, L. (2023) 'QLoRA: efficient finetuning of quantized LLMs', in *Advances in Neural Information Processing Systems (NeurIPS)*.

Efron, B. and Tibshirani, R. J. (1993) *An Introduction to the Bootstrap*. New York: Chapman & Hall.

Faggioli, G. et al. (2023) 'Perspectives on large language models for relevance judgment', in *Proceedings of the ACM SIGIR International Conference on Theory of Information Retrieval (ICTIR)*.

He, P., Gao, J. and Chen, W. (2023) 'DeBERTaV3: improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing', in *International Conference on Learning Representations (ICLR)*.

Hinton, G., Vinyals, O. and Dean, J. (2015) 'Distilling the knowledge in a neural network', arXiv:1503.02531.

Holm, S. (1979) 'A simple sequentially rejective multiple test procedure', *Scandinavian Journal of Statistics*, 6(2).

Hou, Y. et al. (2024) 'Bridging language and items for retrieval and recommendation', arXiv:2403.03952 (Amazon Reviews'23).

Hu, E. J. et al. (2022) 'LoRA: low-rank adaptation of large language models', in *International Conference on Learning Representations (ICLR)*.

Järvelin, K. and Kekäläinen, J. (2002) 'Cumulated gain-based evaluation of IR techniques', *ACM Transactions on Information Systems*, 20(4).

Ji, Z. et al. (2023) 'Survey of hallucination in natural language generation', *ACM Computing Surveys*, 55(12).

Kwon, W. et al. (2023) 'Efficient memory management for large language model serving with PagedAttention', in *Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP)*.

Laban, P. et al. (2022) 'SummaC: re-visiting NLI-based models for inconsistency detection in summarization', *Transactions of the Association for Computational Linguistics*, 10.

Lewis, P. et al. (2020) 'Retrieval-augmented generation for knowledge-intensive NLP tasks', in *Advances in Neural Information Processing Systems (NeurIPS)*.

McNemar, Q. (1947) 'Note on the sampling error of the difference between correlated proportions or percentages', *Psychometrika*, 12(2).

Min, S. et al. (2023) 'FActScore: fine-grained atomic evaluation of factual precision in long form text generation', in *Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP)*.

Qwen Team (2024) 'Qwen2.5 technical report', arXiv:2412.15115.

Reimers, N. and Gurevych, I. (2019) 'Sentence-BERT: sentence embeddings using Siamese BERT-networks', in *Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP)*.

Robertson, S. and Zaragoza, H. (2009) 'The probabilistic relevance framework: BM25 and beyond', *Foundations and Trends in Information Retrieval*, 3(4).

Thomas, P., Spielman, S., Craswell, N. and Mitra, B. (2024) 'Large language models can accurately predict searcher preferences', in *Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR)*.

Voorhees, E. M. (2000) 'Variations in relevance judgments and the measurement of retrieval effectiveness', *Information Processing & Management*, 36(5).

Wilcoxon, F. (1945) 'Individual comparisons by ranking methods', *Biometrics Bulletin*, 1(6).

Willard, B. T. and Louf, R. (2023) 'Efficient guided generation for large language models', arXiv:2307.09702.

Xiao, S. et al. (2023) 'C-Pack: packaged resources to advance general Chinese embedding', arXiv:2309.07597 (BGE models).

Zheng, L. et al. (2023) 'Judging LLM-as-a-judge with MT-Bench and Chatbot Arena', in *Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track*.

**Software and model cards**

Apple ml-explore (n.d.) *MLX*. GitHub. Available at: https://github.com/ml-explore/mlx (accessed 29 November 2026).

Apple ml-explore (n.d.) *mlx-lm*. GitHub. Available at: https://github.com/ml-explore/mlx-lm (accessed 29 November 2026).

ggml-org (n.d.) *llama.cpp*. GitHub. Available at: https://github.com/ggml-org/llama.cpp (accessed 29 November 2026).

Hugging Face model cards (accessed 29 November 2026): `Qwen/Qwen2.5-0.5B-Instruct` (https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct); `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit); `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit); `cross-encoder/nli-deberta-v3-small` (https://huggingface.co/cross-encoder/nli-deberta-v3-small); `BAAI/bge-small-en-v1.5` (https://huggingface.co/BAAI/bge-small-en-v1.5). <!-- src: configs/extractor.yaml:3-4; configs/explain.yaml:8,16; configs/retrieval.yaml:10 -->

<!-- APPENDICES START (the appendices are counted separately from the main body) -->

# Appendix A Reproducibility checklist

Each item of the Student Guide's reproducibility checklist is answered below; Appendix B lists the full configuration. <!-- src: ../Capstone Project – Student Guide.pdf (pdftotext line 161-194) -->

- **Dependencies listed - yes.** `requirements.txt` lists the packages and `requirements-lock.txt` pins the versions used (for example torch 2.15.0, mlx 0.32.5, mlx-lm 0.32.2, transformers 5.24.1, sentence-transformers 6.3.0, bm25s 0.3.17, anthropic 2.14.0); Python 3.11 or later (`pyproject.toml`). The GGUF models of round 6 need llama.cpp 1.1.0 (Homebrew build 12774), and each local run records its runtime versions. The only secret is an API key for the comparison system, the judges and the data writers (`.env.example`).
- **Hardware specified - yes.** One machine with an Apple M5 Pro chip (6 performance and 12 efficiency CPU cores, 20-core GPU) and 24 GB of unified memory, macOS 26.7.1, on mains power; small models on MLX or llama.cpp, NLI verifier on PyTorch. Training the 0.5B reader's adapter takes about 5 minutes; a full run of the 4B adapter takes about 2.8 hours.
- **Random seeds - yes.** Seed 42 in the data, reader and retrieval configurations, LoRA training, the scenario grids of the request sets, the local-context dataset, bootstrap intervals (10,000 resamples) and paired tests; local models decode at temperature 0 with seed 42. Cloud outputs cannot be seeded, so all judgments and cloud reader outputs are cached and the tables can be recomputed without new calls.
- **Data availability - public, with one exception.** Amazon Reviews'23, Toys & Games (Hou et al., 2024), from the McAuley Lab mirror on Hugging Face; `scripts/data/run_all.sh` rebuilds `data/processed/` in about 20 minutes. The repository holds the three request files with their gold forms, the review log, the annotation records, cached judgments and reader outputs, the reader's training data and the local-context dataset (`data/local/processed/`, built by `scripts/local_data/build_local_dataset.py`). The exception is the store's catalogue export and chat exports, which stay outside the repository, so the `profile` and `catalogue` steps of that builder cannot be re-run by others. Setting `TOYREC_DATASET=local` switches every script to the local-context dataset.
- **Splits defined - yes.** Table 3. Reader: 4,485 training and 498 validation rows (`data/extractor_distil_v3`); with local-language rows 5,295 and 586 (`data/extractor_distil_v4_si`). Requests: `eval/queries/parent_requests.jsonl` (90, development), `test_requests.jsonl` (120, held-out) and `lamaa_requests.jsonl` (90, Lamaa-style); the two test files are fixed by `test_requests.sha256` and `lamaa_requests.sha256`, and changes to the development file are logged in `review_log.jsonl`. The research dataset's leave-last-out split is not used by the request-based evaluation.
- **Preprocessing - yes.** 5-core start; children's scope (minimum age known and at most 12); product quality (title and text, Toys & Games, at least 10 ratings); review quality (30-5,000 characters, 2015 or later, one per user and item); the 20 most helpful of at least 15 reviews per product; seeded stratified sample to 650,000 reviews; age-range parsing fix; Rs 300 per USD; HyperText Markup Language (HTML) entities and line breaks cleaned in quotes (`data/README.md`, `configs/data.yaml`, `docs/data/data_card.md`).
- **Hyperparameters - yes.** Reader LoRA: rank 16, alpha 32, dropout 0.05, learning rate 2.0e-4, batch size 8, 1,000 iterations (about 1.8 epochs), maximum sequence 512 tokens; inference at most 160 tokens at temperature 0 (`configs/extractor.yaml`; Appendix B). The 4B adapter uses the same values with micro-batches of one and eight accumulation steps; its accepted checkpoint stands for 800 of the 1,000 planned optimiser steps (`results/round_6/training/`).
- **Architecture - cited.** Reader: Qwen2.5-0.5B-Instruct (Qwen Team, 2024), 4-bit, with LoRA (Hu et al., 2022) on the attention and feed-forward projections of every layer, trained on the quantised base as in QLoRA (Dettmers et al., 2023). Writer: Qwen2.5-1.5B-Instruct, 4-bit. Verifier: nli-deberta-v3-small (He et al., 2023). Embeddings: bge-small-en-v1.5, 384 dimensions (Xiao et al., 2023). The local language models of round 6 are pinned in `configs/local_model_pins.yaml`: repository, revision and SHA-256 of every file, GGUF or safetensors only, no remote code.
- **Scripts and decision rules - yes.** `reproduce.sh` lists the ordered commands behind the Milestone 2 results; `scripts/local/stage_c.sh` runs the final round-6 comparison and `scripts/local_data/` builds the local-context dataset and runs its study; the round-6 decision rules are in `configs/local_models.yaml` as committed at `9465d3a`, before any screening run.

<!-- src (by item): 1 requirements.txt:1-29; requirements-lock.txt:4,11,55-56,102,115,119; pyproject.toml:9; .env.example:1-2; docs/iterations/round_6.md (Setup, Runtimes); results/round_6/stage_c/resources.jsonl (runtime_version) | 2 docs/iterations/round_6.md (Setup, Machine; LoRA on the new bases); README.md:88 | 3 configs/data.yaml:13; configs/extractor.yaml:2,19; configs/retrieval.yaml:2; src/toyrec/eval/stats.py:8-38; configs/local_models.yaml (request:); docs/data/evaluation_sets_card.md | 4 data/README.md:61-65,81-83,110-122; README.md:87,92-94; docs/data/evaluation_sets_card.md (Local-context dataset); configs/lamaa.yaml (header comment); src/toyrec/config.py:11-16 (main branch) | 5 docs/data/evaluation_sets_card.md (Roles of the splits); data/extractor_distil_v4_si/translate_report.json; eval/queries/test_requests.sha256; eval/queries/lamaa_requests.sha256; docs/data/data_card.md:15 | 6 data/README.md:25-59; configs/data.yaml:15-36; docs/data/data_card.md:33-46; configs/retrieval.yaml:4; src/toyrec/explain/evidence.py:17-24 | 7 configs/extractor.yaml:7-19; results/round_6/training/train_extractor_lora_r6_q35_4b.json (config, early_stop) | 8 configs/extractor.yaml:3-4; scripts/training/train_extractor.py:24-31; configs/explain.yaml:7-10,16; docs/iterations/round_2.md:12; configs/local_model_pins.yaml | 9 reproduce.sh:2-5; scripts/local/stage_c.sh (header); scripts/local_data/run_local_study.sh (header); docs/iterations/round_6.md (Pre-registered decisions) -->

Known gaps: the development file has no checksum of its own; <!-- src: eval/queries/ (only test_requests.sha256 and lamaa_requests.sha256 exist) --> rounds 1-4b have no `run_meta.json`, and the records of the final Milestone 2 round and of Stage C show uncommitted code changes at run time; <!-- src: results/round_final/run_meta.json:2-3; results/round_6/stage_c/run_meta.json (uncommitted_code_changes) --> the revisions of the embedding model and the NLI verifier are not pinned, and the adapters are not in the repository but are rebuilt by `scripts/training/train_extractor.py`; <!-- src: configs/local_model_pins.yaml (language models only); .gitignore:23-24 --> the 4B adapter cannot be rebuilt exactly, because its training was resumed once and stopped early; <!-- src: results/round_6/training/train_extractor_lora_r6_q35_4b.json (early_stop) --> uncached cloud calls need an API key and do not reproduce exactly (claim-judge test-retest agreement 0.934); <!-- src: README.md:92-94; results/summary.md:92 --> continuous integration runs `ruff` and the tests not marked slow, without models or network. <!-- src: .github/workflows/ci.yml:11-16 -->

# Appendix B Configuration and hyperparameters

Table 23 lists the values behind the results. Most are read from `configs/*.yaml`; the statistics defaults and the evidence-selection weights are set in code. <!-- src: configs/data.yaml:2; configs/retrieval.yaml:1; src/toyrec/eval/stats.py:8; src/toyrec/explain/evidence.py:36,49,52 -->

Table 23: Configuration of the systems and their evaluation (files in `configs/` unless a code path is given).

| Component | Setting | Value | File |
|:---------|:------------|:------------------------------------------------|:-------------------|
| Data | seed; filters | 42; title and text, Toys & Games, at least 10 ratings, minimum age at most 12; reviews of 30-5,000 characters from 2015, latest per user and item | data.yaml |
| Data | evidence depth and budget | 15-20 reviews per product; 650,000 reviews | data.yaml |
| Data | dataset switch | `TOYREC_DATASET` = amazon (default) or local | src/toyrec/config.py |
| Retrieval | BM25; dense | k1 1.5, b 0.75; `BAAI/bge-small-en-v1.5`, documents cut at 1,500 characters; 200 candidates each | retrieval.yaml |
| Retrieval | fusion; output | RRF, k = 60; top 10 | retrieval.yaml |
| Retrieval | filters | Rs 300 per USD; age slack 0 years; missing maximum age = minimum + 6 years; word-bounded avoid patterns with a negation window of 3 words | retrieval.yaml, taxonomy.yaml |
| Reader (M2) | model and adapter | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` + `extractor_lora_distil_v3`, trained on `data/extractor_distil_v3` | extractor.yaml |
| Reader (M2) | LoRA and training | rank 16, alpha 32, dropout 0.05, all layers, prompt tokens masked; learning rate 2.0e-4, batch size 8, 1,000 iterations (about 1.8 epochs), maximum sequence 512 | extractor.yaml, train_extractor.py |
| Reader | inference | at most 160 tokens, temperature 0 | extractor.yaml |
| Writer (M2) | final small writer | `mlx-community/Qwen2.5-1.5B-Instruct-4bit`, prompt v2 (one worked example), at most 120 tokens, top three toys | explain.yaml |
| Checks | rule check; NLI verifier | parent's numbers may be repeated, at least one citation, constraint-claim rule on; `cross-encoder/nli-deberta-v3-small`, reject below entailment probability 0.5 | explain.yaml |
| Local models (round 6) | runtimes and serving | llama.cpp (`llama-server`, GGUF Q4_K_M, optional JSON-schema grammar) and `mlx_lm.server` (4-bit); address 127.0.0.1, one slot, temperature 0, seed 42, thinking off; pinned files | local_models.yaml, local_model_pins.yaml |
| Local models (round 6) | safety | mains power required; 3 GB of memory left after load; budgets of 5 GB per server and 10 GB for all servers; stop at 16 GB wired memory, critical memory pressure, swap growth or sustained 105 C; 120 s cool-down between models | local_models.yaml (`safety:`) |
| Local models (round 6) | decision rules | reader eligible at JSON-valid 0.99, p95 2 s, 5 GB; choice within 0.02 of the best; adoption by Holm-corrected paired gains, NDCG@10 margin -0.01, stress 11 of 13; writer adoption at shown unsupported 0.02 and coverage above 0.070; pipeline p95 8 s and 10 GB | local_models.yaml (`decision:`) |
| Cloud | models and calls | comparison `claude-sonnet-5-5` (label guide v3), judge `claude-opus-5-5`, effort low; timeout 60 s, at most 2 retries | llm.yaml, extract/llm.py |
| Cloud | spend guard; prices | warning at $20, no hard cap; USD per million tokens in / out: Sonnet 2.0 / 10.0, Opus 4.0 / 20.0 | llm.yaml |
| Statistics | intervals and tests | percentile bootstrap, 10,000 resamples, seed 42 (cluster bootstrap over requests for explanations); Wilcoxon signed-rank (zero differences split); exact McNemar; Holm correction for the two confirmatory tests of round 6 | eval/stats.py, local_models.yaml |

<!-- src (by row): 1 configs/data.yaml:13-27 | 2 configs/data.yaml:30-32 | 3 src/toyrec/config.py:11-16 (main branch) | 4 configs/retrieval.yaml:5-14 | 5 configs/retrieval.yaml:15-20 | 6 configs/retrieval.yaml:4,17-19; configs/taxonomy.yaml:46-62 | 7 configs/extractor.yaml:3-6 | 8 configs/extractor.yaml:10-16; scripts/training/train_extractor.py:24-31 | 9 configs/extractor.yaml:17-19 | 10 configs/explain.yaml:5-10 | 11 configs/explain.yaml:11-17 | 12 configs/local_models.yaml (runtimes:, request:); docs/iterations/round_6.md (Setup) | 13 configs/local_models.yaml (safety:) | 14 configs/local_models.yaml (decision:) | 15 configs/llm.yaml:2-8; src/toyrec/extract/llm.py:60 | 16 configs/llm.yaml:9-13 | 17 src/toyrec/eval/stats.py:8-47; configs/local_models.yaml (decision: holm) -->

# Appendix C Prompts and labelling conventions (summary)

Table 24 summarises the prompts. They are versioned in the code, and the label-guide version is part of the extraction-cache key, so forms made under an older guide are never reused. <!-- src: docs/iterations/round_4.md:91-92 -->

Table 24: Prompts of the systems and the evaluation (code paths under `src/toyrec/`).

| Prompt | Used by | Summary | Code |
|:-----------|:-------------|:-----------------------------------------------|:---------------|
| Reader instruction | fine-tuned readers | One line, "Fill the toy preference form as JSON.", followed by the request | extract/slm.py |
| Label guide v3 | large-model reader; relabelling of the small reader's training data | Field rules for age, budget, interests, product type and avoid, illustrated only by generic examples that share no 3- or 4-gram with any evaluation request | extract/llm.py |
| Few-shot reader prompt | prompted local readers (round 6) | Label guide v3 with four generic worked examples; on llama.cpp the output can be constrained to the form's JSON schema | configs/local_models.yaml (`reader_conditions`) |
| Writer instructions | small and large writers | "Write 2-3 short sentences telling the parent why this toy fits their request. Use ONLY the facts and review quotes below. Do not add features, ages, prices or claims that are not listed. Cite the review you use like [R1]." | explain/writer.py |
| Worked example (prompt v2) | final small writer | One generic request, evidence block and answer about a wooden train set, given as a prior turn | explain/writer.py |
| Evidence block | writers, NLI verifier, claim judge | Title, category, recommended age, price or "not listed", rating, and up to three review sentences labelled [R1]-[R3] | explain/writer.py, explain/evidence.py |
| Template | fallback | Title, category, recommended age, price if listed, rating and the first review quote | explain/template.py |
| Relevance judge | evaluation | 2 = suitable age, within budget (unknown price acceptable), matches the request, breaks no constraint; 1 = partial fit; 0 = not a fit | eval/judge.py |
| Claim judge | evaluation | Splits each explanation into atomic factual claims and labels each supported or unsupported against exactly the evidence the writer had | eval/grounding.py |

<!-- src (by row): 1 src/toyrec/extract/slm.py:15 | 2 src/toyrec/extract/llm.py:41-60; docs/iterations/round_4.md:96-102 | 3 configs/local_models.yaml (reader_conditions: fs_json, fs_free); docs/iterations/round_6.md (Hypotheses, H1; Setup, Runtimes) | 4 src/toyrec/explain/writer.py:22-24 | 5 src/toyrec/explain/writer.py:170-175,299 | 6 src/toyrec/explain/writer.py:163-167; src/toyrec/explain/evidence.py:36-64 | 7 src/toyrec/explain/template.py:5-11 | 8 src/toyrec/eval/judge.py:21-27 | 9 src/toyrec/eval/grounding.py:21-27 -->

The gold forms follow written annotation guidelines (Table 25). Each request carries a status: the 90 development requests are `ai_reviewed`, and the held-out and Lamaa-style requests are `ai_annotated`. <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:40-44; eval/queries/parent_requests.jsonl, test_requests.jsonl, lamaa_requests.jsonl (field status) -->

Table 25: Labelling conventions for the gold forms (summary). <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:16-20,22-33; src/toyrec/extract/schema.py:9-22 -->

| Field | Convention |
|:---------------------|:-----------------------------------------------------------------------------|
| Age (`child_age_years`) | Years, with months divided by 12; for several children the youngest; word ages only when no number is given (newborn 0.25, baby 0.75, toddler 2); null if no age |
| Budget (`budget_max_lkr`) | Maximum spend in rupees ("5k" = 5000; "around X" = X; a range gives its upper end); null without a number |
| Interests | One to four lower-case topics the child likes or the parent asks for, including the kind of toy requested, in the parent's own words; English topics for Sinhala and Singlish requests |
| Product type | One of building, vehicles, dolls, plush, arts_crafts, puzzles, games, stem, pretend_play, outdoor, baby_toddler, figures, electronics, set only if the request clearly asks for that kind of toy; otherwise null |
| Avoid | Only stated or directly implied constraints: small_parts, batteries, noise, screens, mess |
| Sinhala, Singlish and code-mixed text | Annotated by meaning |

# Appendix D Failure modes and handling

Table 26 condenses the project's failure-mode catalogue; most failures were seen during the rounds, the reviews, the stress test or the exploratory analysis, and F16-F23 were added for the locally served models of round 6. <!-- src: docs/failure_modes.md:3-5; docs/failure_modes.md (Round 6 - local open-weight models) -->

Table 26: Failure modes, their handling in code and how they are measured. <!-- src: docs/failure_modes.md:9-25; docs/failure_modes.md (Round 6 table, F16-F23); configs/llm.yaml:7-10; docs/iterations/round_5.md:51-55 -->

| ID | Failure | Handling | Measured as |
|:------|:----------------------------|:-------------------------------------------|:-------------------|
| F1 | Small reader returns invalid JSON or values outside the schema | The rule reader fills the form | `extract_fallbacks` |
| F2, F3 | Cloud call times out (60 s, two retries), is refused, cut off or invalid; spend grows unnoticed | The call is logged with its billed usage first; the reader falls back to rules and the writer to the template; warning past $20, optional hard cap | fallback flags; `results/llm_costs.jsonl` |
| F4, F5 | Keyword search matches incidental words; negated constraints are ignored | Dense and hybrid retrieval; query built from the form; constraints read into `avoid` | NDCG@10, violation@10 |
| F5b, F6 | The avoid filter misfires on substrings, negated mentions and requested objects; the battery field is missing for 99.8% of products | Word-bounded, negation-aware patterns; requested terms not applied; "no batteries" checked against product text | violation@10 |
| F7, F7b | Filters empty the list; impossible ages or budgets | Relax avoid, then budget (age never); range guards replace implausible ages and budgets with the rule reading | `empty_results`, `relaxed`, `guarded` |
| F8 | Explanation states a number, age, price or feature not in the evidence | Rule check, constraint-claim rule and NLI verifier; otherwise the template | unsupported-claim rate, fallback rate |
| F9 | Reader learns training conventions instead of parent language | Training-data fixes, label alignment, distilled realistic requests | accuracy per field |
| F10, F11 | A shallow judged pool inflates NDCG; judge errors | Pooled judging, re-scoring on the grown pool; fixed rubric, cached grades, blind audit (kappa 0.86) | `unjudged@10`; weighted kappa |
| F12, F15 | Evaluation phrases leak into training data or prompts | Phrase-level (content 4-gram) check in every data script; label guide v3 with generic examples only | rows removed, n-gram overlap |
| F13 | Harness bugs change reported numbers | Adversarial code reviews; fixes with regression tests | - |
| F14 | Unknown prices pass the budget filter | Measured; ranking unpriced items last recommended | `unpriced@10` |
| F16 | A local model server is down, crashes, times out or answers with an error | The reader falls back to rules and the writer to the template; the error is recorded and never cached; evaluation runs stop on the first such error | `extract_errors`, `expl_errors` |
| F17 | GPU-wired memory runs out and the machine freezes | Pre-flight memory estimate with a 3 GB reserve; size ladder; monitor that stops a run; one model at a time | Stage A outcome and peak wired memory |
| F18 | Reasoning ("thinking") text leaks into the form or the explanation | Thinking switched off in the chat template; leaks flagged per row; above 1% a reader is ineligible | `thinking_leak` |
| F19 | MLX has no constrained decoding, so output may not be a valid form | Every output validated; invalid output goes to the rule reader; below 99% valid a reader is ineligible | `json_valid` |
| F20 | The server runs a different model than the one recorded | Pinned revisions and SHA-256 checks; every call checks the served identity; requests never name a model; downloads off during runs | identity mismatches stop the run |
| F21 | 4-bit quantisation loses reading accuracy | Rule: 4-bit accepted only within 0.01 of 8-bit, otherwise reported | `form_score5` difference |
| F22 | A local judge disagrees with the Claude judge | Local grades kept apart from the official judgments; "fit for screening" only under the pre-registered agreement rule | weighted kappa, Kendall tau |
| F23 | A mistyped reader or writer name silently becomes an empty form or a paid cloud writer | `System` validates its components; unknown names raise an error | routing tests |

The stress test (Section 7.6) ran 13 cases through three systems; all 39 runs completed without an exception. <!-- src: docs/iterations/round_5.md:86,96-97 -->

# Appendix E Changes since Milestone 1

Table 27 compares the delivered project with the approved Milestone 1 scope. <!-- src: docs/milestones/m2_checkpoint.md:34-44 -->

Table 27: Changes since Milestone 1. <!-- src: rows 1-3, 5, 7: docs/milestones/m2_checkpoint.md:36-44; row 4: docs/data/evaluation_sets_card.md, the course's permission as relayed by the author; row 6: docs/judge_audit.md:5-10, results/test_set/annotation_agreement.json; row 8: docs/milestones/m1_project_definition.pdf (pdftotext line 94, 130-131), docs/data/evaluation_sets_card.md (Local-context dataset); row 9: docs/milestones/m1_project_definition.pdf (pdftotext line 72, 75, 91), src/toyrec/systems.py:30-31; row 10: docs/milestones/m1_project_definition.pdf (pdftotext line 43-44), data/README.md:25-33; row 11: docs/milestones/m1_project_definition.pdf (pdftotext line 105-106), configs/llm.yaml:9-10, results/llm_costs.jsonl (sum of usd); row 12: docs/milestones/m1_project_definition.pdf (pdftotext line 78-79), results/summary.md:7-9, docs/iterations/round_4.md:21-22; row 13: docs/iterations/round_6.md (Pre-registered decisions; Decision); row 14: docs/data/evaluation_sets_card.md (Roles of the splits), results/round_local/parts/cloud/summary.csv; row 15: docs/data/evaluation_sets_card.md (Held-out test requests) -->

| Milestone 1 commitment | What exists now | Why (evidence) |
|:-------------------|:----------------------------|:------------------------------------|
| One small model (0.5-3B) fine-tuned to fill the form; the same model writes explanations without extra training | 0.5B reader + LoRA; 1.5B base writer behind a rule check, a constraint-claim rule and an NLI verifier | The base 0.5B writer with instructions only almost never cited a review (template shown 96.7% of the time), and the base 0.5B writers left about 34% of their claims unsupported (rounds 5, 5b) |
| A simple, visible score | Fused retrieval rank; score components shown only in the demo | The scorer never helped and amplified reading errors (rounds 4, 4b) |
| Large model only as comparison and judge | Also the teacher for the reader's training labels and the writer and annotator of the request sets and the local-context dataset | Distillation closed the synthetic-to-real gap on the structured fields (rounds 3b-3e); protocol-driven LLM writing made a held-out set and a local-context study possible |
| 60-100 requests written and checked by hand | 300 requests in three sets (90 development, 120 held-out, 90 Lamaa-style), written and annotated by LLMs under written protocols, the two test sets with double annotation and blinded adjudication | LLM-written requests under a written protocol are allowed by the course (Section 3.4) |
| Training examples checked by hand | Automatic fact and leakage checks only | Volume (4,485 rows) |
| Human check of relevance and honesty | LLM judges, audited by blind LLM annotators (kappa 0.862); a human-labelled sample is future work | Section 9.3 |
| Training and test splits | Leave-last-out splits exist but are not used; request-level splits follow Table 3 | The research questions concern requests, not purchase histories |
| Small Lamaa World catalogue test | Replaced by the local-context study: a modelled dataset of 598 products and 10,410 reviews built on the store's catalogue, with 90 requests in Sinhala, Singlish and English | The catalogue export has no reviews or age labels; a model study shows what the method could achieve with such data (RQ6) |
| Three systems compared (keyword baseline, large-model version, small-model pipeline) | Four: the model-free rules + template reference was added | Separates the effect of the form-driven retrieval from that of the language models |
| Subset of 31,913 toys and 609,590 reviews, about 42% in store categories | 33,952 products and 648,752 reviews, 41% in store categories | An age-range parsing bug affecting 11.5% of products was fixed and the subset rebuilt |
| Spend about USD 40, hard cap USD 100 | $91.01 logged; warning at $20, no hard cap | The study was extended on 30 November 2026 (request sets, local-context dataset, round 6); spend stayed below the Milestone 1 cap |
| Recall@10 and NDCG@10 | Also P@10, violations@10, unpriced@10, `form_score5`, and coverage with own-text risk | Code review 1 found the reported Recall@10 was capped recall; the risk-coverage analysis showed that a pooled rate hides abstention |
| Four research questions | RQ5 (local open-weight models): a pre-registered round 6 with a hardware safety protocol; a fine-tuned 4B reader adopted, no writer adopted, judge study pending | Extension beyond the Milestone 1 scope (Section 8) |
| (not in Milestone 1) | RQ6 (local context): reading by language measured for the rule reader and the large model; small-pipeline results pending | Extension beyond the Milestone 1 scope (Section 8.7) |
| (not in Milestone 1) | A held-out test set of 120 requests, frozen before any run | Every development round had used the same requests (Section 9.3) |

# Appendix F AI-use statement

This statement agrees with the README sections "Where AI models were used" and "Honesty notes". <!-- src: README.md:69-81,112-144 -->

**In the systems and the evaluation.** The small-model pipelines use only local models (reader, writer, NLI verifier and embeddings) and make no cloud call. <!-- src: README.md:73,80; docs/cost_and_dependencies.md:30-35 --> Claude Sonnet 5.5 is the comparison system and, offline, was the teacher for the reader's training labels, including the Sinhala and Singlish rows; Claude Opus 5.5 judges relevance and claim support. <!-- src: README.md:74-76; data/extractor_distil_v4_si/translate_report.json (teacher) -->

**In the data and labels.** AI wrote the request sets, the local-context dataset and the labels. The coding agent drafted the 90 development requests and their gold forms, and Claude review agents cross-checked them. Claude Opus 5.5 wrote the 120 held-out and 90 Lamaa-style requests from seeded scenario grids; their gold forms come from two annotators on different Claude models and a blinded adjudicator. Claude Opus 5.5 also wrote the modelled product attributes, products and reviews of the local-context dataset (Section 3.4). <!-- src: README.md:118-122; docs/data/evaluation_sets_card.md; results/test_set/annotation_agreement.json (annotator_A, annotator_B, adjudication); data/local/processed/stats.json (generator) -->

**Customer chats.** The store's WhatsApp chats are personal data. They stay outside the repository; a local script computes from them an aggregate language profile that holds only counts (script shares, message length, and words and word pairs seen in at least five conversations); and no customer message is part of any dataset or experiment reported here. <!-- src: scripts/local_data/build_local_dataset.py (docstring; profile function); data/local/style_profile.json; configs/lamaa.yaml (header comment); .gitignore (data/lamaa/) --> One earlier step is disclosed for completeness. On 30 November, before the author decided that the chats should serve only as a language profile, an exploratory study labelled customer messages with the Claude API. The messages were anonymised locally first (phone numbers, dates and long digit runs masked, order details replaced by a placeholder), and 288 API calls were made for this. That study, its labels and its results were removed and are not used anywhere in this report. In the same period, eight anonymised messages were shown to the model that wrote the 90 Lamaa-style requests, as examples of style; they were stored nowhere and are not part of that set. <!-- src: results/llm_costs.jsonl (purposes lamaa_annotator, lamaa_intent_cloud); docs/data/evaluation_sets_card.md (Lamaa-style requests); git history of 2026-11-30 -->

**Cost.** Every API call made by the project code is logged with its tokens and cost: $91.01 for 5,867 calls in total. The three largest items are judging claim support ($23.71), writing the modelled reviews ($21.08) and judging relevance ($11.47 under the purpose `judge_relevance`); the `purpose` field of the log itemises the rest. The coding agent's own usage is not in the cost log. <!-- src: results/llm_costs.jsonl (sum of usd; purposes judge_grounding, local_reviews, judge_relevance); README.md:80-81; docs/cost_and_dependencies.md:3 -->

**In development.** Claude Code, an AI coding agent, was used for the 26 September 2026 work: the data pipeline, the Milestone 1 report, and its design notes and figures. <!-- src: README.md:132-133 --> That work was imported into the repository on 28 November 2026 in six "Import" commits whose author date is the time of one of their files; README "Honesty notes" and `docs/progress_log.md` give the details. <!-- src: README.md:113-117; docs/progress_log.md:3-5,12-13 --> From 28 November 2026 the coding agent wrote most of the code, documents and figures, and the EDA notebook, under the author's direction, and made every commit after the first, each with a `Co-Authored-By` trailer. <!-- src: README.md:133-135 --> Multi-agent Claude workflows also ran the judge audit, two code reviews, and the documentation and reorganisation audits. <!-- src: README.md:135-137 --> Claude Code's configuration, the orchestration scripts of the multi-agent reviews and the helper scripts that only write deliverables (the notebook builder, the evaluation-set builders and review tooling, the README results writer, the round-6 table generator, and the diagram and report builders) are kept outside the repository (README "Tools" note). <!-- src: README.md:140-143; docs/progress_log.md:21 --> Claude Code also wrote this report from the repository's documents and result files, under the author's direction.

**Responsibility.** The author is responsible for every decision in the project and in this report, and must be able to explain each one. <!-- src: README.md:144; ../Capstone Project – Student Guide.pdf (pdftotext line 142-146) -->
