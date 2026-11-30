# Small Models, Big Trust: Building Evidence-Grounded Toy Recommendations with Small Language Models
<!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 1-2) -->
<!-- Source comments ("src") give paths relative to the repository root with line numbers. Files under src/ and scripts/ are cited as in commit 7aebb1f (the code of the final comparison before the round-6 changes; check with "git show 7aebb1f:<path>") unless a comment names commit 9465d3a; all other repository files are cited as in commit 5f74228. PDF line numbers refer to pdftotext -layout output; the Student Guide lies outside the repository (../Capstone Project – Student Guide.pdf). -->

**CS5998 Capstone - Final Report (draft)**

Student 268446T · Master of Data Science & Artificial Intelligence (MDSAI) · 29 November 2026
<!-- src: ../Capstone Project – Student Guide.pdf (pdftotext -layout, line 2) -->

Repository (public): <https://github.com/ahsancse/mdsai-project-268446T>; this draft was written at commit 5f74228 of the main branch. <!-- src: .git/config:9 (remote origin); git rev-parse origin/main = 5f74228 (checked 30 November 2026) -->

*Use of artificial intelligence (AI) tools.* Claude Code was used for the 26 September 2026 work (data pipeline, Milestone 1 report) and, from 28 November 2026, wrote most of the code, documents and figures and the exploratory data analysis notebook under the author's direction. <!-- src: README.md:132-135; README.md:78 --> This draft was also prepared with Claude Code (Section 10, Appendix F). <!-- src: git commit 5f74228 (Co-Authored-By trailer) -->

# Abstract

Parents describe what they want in ordinary sentences, yet web stores offer only categories and price filters, and general chatbots do not check their claims. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 12-16) --> This project builds a pipeline for Lamaa World, a Sri Lankan online toy store, in which a fine-tuned small language model reads the request into a preference form, hybrid retrieval finds toys, and explanations use only product facts and customer reviews, with no cloud call. <!-- src: README.md:5-10; README.md:58-67; README.md:80 --> Developed on 33,952 children's products and 648,752 reviews from the public Amazon Reviews'23 data, it was compared on 90 parent requests with a keyword baseline, a rules + template system that uses no language model to read or write, and a large cloud-model version. <!-- src: data/README.md:12-13; results/summary.md:3; results/summary.md:9-14 --> It raised ranking quality (NDCG@10) over keyword search from 0.619 to 0.745, showed no significant difference from rules + template (+0.009 [-0.018, +0.037], p = 0.21) and stayed below the large-model version (0.805). <!-- src: results/summary.md:11-14; README.md:48-50 --> The small model read requests less accurately than the large model (field accuracy 0.903 against 0.969). <!-- src: results/summary.md:37-38 --> Behind rule checks and a local verifier, 1.0% of the claims in the explanations shown by either pipeline were unsupported, but the small pipeline reached this mainly by falling back to an evidence template: only 7.0% of its shown explanations were its own text, and 12.4% of the claims in those were unsupported, against 1.1% for the large model. <!-- src: README.md:41; results/summary.md:63,65,70; results/summary.md:72 --> The pipeline used no paid tokens, with a median latency of 1.46 s against 4.17 s. <!-- src: results/summary.md:122-123 --> The requests were AI-generated and await the author's review, a large model judged quality, and every development round used the same requests, so the comparison carries some selection bias. <!-- src: README.md:118-131 --> Results for newer local models (research question 5) are pending. <!-- src: configs/local_models.yaml:1, 127-140 (committed in 9465d3a); no round-6 results are committed or reported yet (results/round_6/stage_a/ held only uncommitted size-ladder files on 30 November 2026) -->

# Contents

- Abstract
- 1 Introduction
- 2 Background and related work
- 3 Data
- 4 System design
- 5 Evaluation methodology
- 6 Iterative development
- 7 Results
- 8 Local open-weight models (RQ5)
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

In this project a small language model (SLM) of 0.5 billion parameters (0.5B), fine-tuned for this one job, reads the request into a preference form; conventional retrieval finds matching toys; and each choice is explained only from product facts and customer reviews. <!-- src: README.md:7-9; README.md:58-60 --> A cloud LLM is the comparison system, the judge and the offline teacher for training labels, but never part of the deployed loop, in line with the Student Guide's rule that LLM calls "must not be the project". <!-- src: README.md:80; docs/architecture.md:35-40; ../Capstone Project – Student Guide.pdf (pdftotext -layout, line 384) --> The store's catalogue, about 36 products without reviews or age labels when checked on 26 September 2026, could not support the research, so the method was developed on the public Amazon Reviews'23 Toys & Games data (Hou et al., 2024); the planned test on the store's catalogue has not been run. <!-- src: docs/project_definition/supporting/11_lamaa_world_integration.md:3,7,10-17; data/README.md:3-6; docs/milestones/m2_checkpoint.md:44; docs/progress_log.md:28 --> The main question, fixed in Milestone 1, is whether a small model trained for one narrow task can support useful and honest toy recommendations while using far fewer tokens than a large model. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 23-25) -->

## 1.2 Research questions (RQ1-RQ5)

Five research questions (RQs) break this down (Table 1): RQ1-RQ4 keep their Milestone 1 wording, and RQ5 was added in the final phase. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 26-29); git commit 7aebb1f (2026-11-29, "Round 6, step 1"); RQ5 wording: round-6 plan (kept outside the repository); RQ5 design: configs/local_models.yaml:1, 47-79 -->

RQ1-RQ4 compare four systems: the keyword baseline (B0_bm25), standing in for the store's search today; rules + template (M_rules_final), the same retrieval as the proposed system with a rule-based reader and template explanations; the small-model pipeline (M_slm_final); and the large-model version (L_llm_final), in which Claude Sonnet 5.5 reads the request and writes the explanations. <!-- src: README.md:35; src/toyrec/systems.py:7,30-38; docs/architecture.md:37; results/summary.md:9-14 --> Throughout, the *reader* turns a request into the preference form (age, maximum budget in Sri Lankan rupees (Rs), interests, product type, things to avoid), and the *writer* produces the explanation. <!-- src: docs/architecture.md:20; src/toyrec/extract/schema.py:19 -->

Table 1: Research questions, main measures and where each is answered.

| RQ | Question | Main measures | Section |
|:----|:----------------------------------------------|:-------------------------------------|:---------|
| RQ1 | Does the small model read a parent's request (age, interest, budget) as accurately as a large model? | Accuracy of each form field; interests F1 | 7.1 |
| RQ2 | Does the new pipeline find the right toys at least as well as keyword search and the large-model version? | NDCG@10, Recall@10, share of top-10 items breaking a stated constraint | 7.2 |
| RQ3 | Does writing only from real evidence reduce untrue claims? | Share of unsupported claims in raw and shown explanations | 7.3 |
| RQ4 | How much smaller are the token use, waiting time and cost? | Cloud and local tokens; median and 95th-percentile latency; cloud cost per 1,000 requests | 7.4 |
| RQ5 | Can a newer open-weight model of at most 4B parameters, quantised and run locally with llama.cpp or MLX, close the gap to the cloud model as reader and writer, and can a local model stand in for the cloud judge - at what latency, memory and energy cost? | Reader and writer quality against the cloud model; agreement with the cloud judge; latency, memory and energy | 8 (pending) |

<!-- src: RQ1-RQ4 wording: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 26-29); measures: results/summary.md:9; results/summary.md:33; results/summary.md:57; results/summary.md:118; RQ5 wording: round-6 plan (kept outside the repository); RQ5 design: configs/local_models.yaml:1, 47-79, 122-124, 127-140; scripts/README.md:26-36, 51-52 -->

## 1.3 Contributions and limitations

The project makes five contributions:

1. **A documented research dataset** of 33,952 children's products and 648,752 reviews from a seeded script pipeline, with an age-parsing bug affecting 3,659 products (11.5%) fixed (Section 3). <!-- src: data/README.md:12-13; data/README.md:25-30; configs/data.yaml:13 -->
2. **A local small-model pipeline**: a 0.5B reader fine-tuned with low-rank adaptation (LoRA) on 4,485 request-form pairs, form-driven hybrid retrieval, rule-based evidence selection and a 1.5B writer behind three checks, with a template as fallback (Section 4). <!-- src: README.md:58-67; docs/milestones/m2_checkpoint.md:41; data/extractor_distil_v3/train.jsonl (4,485 lines) -->
3. **A controlled comparison** of four systems on 90 parent requests, with pooled relevance judging, 95% bootstrap confidence intervals (CIs), paired tests and an error analysis (Sections 5 and 7). <!-- src: results/summary.md:3; results/summary.md:18; results/summary.md:40; results/summary.md:94 -->
4. **A record of iterative development and its negative results** (Section 6): tripling the reader's size bought nothing, a transparent re-scoring stage never helped, and small writers given the evidence still left about a quarter to a third of their claims unsupported. <!-- src: docs/milestones/m2_checkpoint.md:14; docs/iterations/round_3.md:63-66; docs/milestones/m2_checkpoint.md:29; README.md:63; docs/iterations/round_5.md:38-40 -->
5. **Checks on the evaluation itself**: a blind judge audit, a claim-judge test-retest, two adversarial code reviews and leakage checks (Section 5.5). <!-- src: docs/judge_audit.md:5-10; docs/milestones/m2_checkpoint.md:54; docs/milestones/m2_checkpoint.md:59; docs/failure_modes.md:21; docs/failure_modes.md:24 -->

Four limitations apply throughout (Section 9.3). The 90 evaluation requests and their gold forms were generated by the AI coding agent and cross-checked only by AI review agents, and the author's review is pending. <!-- src: README.md:118-126 --> Relevance and claim support were judged by Claude Opus 5.5, and the blind-audit annotators were of the same model family. <!-- src: README.md:127-128; docs/judge_audit.md:36-38 --> Every development round used the same requests (80 in rounds 1-3e, 90 from round 4), so the final comparison carries some selection bias. <!-- src: README.md:129-131; docs/iterations/round_1.md:13; docs/iterations/round_4.md:14-15, 143-145 --> The human check of relevance and honesty promised in Milestone 1 has not been done. <!-- src: docs/milestones/m2_checkpoint.md:42; docs/progress_log.md:26 -->

## 1.4 Structure

Sections 2-6 cover related work, data, system design, evaluation method and the development rounds; Sections 7-8 report the results for RQ1-RQ5; Sections 9-11 discuss them, cover ethics and AI use, and conclude. Appendix A is the reproducibility checklist required by the Student Guide. <!-- src: ../Capstone Project – Student Guide.pdf (pdftotext -layout, lines 98-103 and 161-168) -->

# 2 Background and related work

## 2.1 Small language models on one laptop

The open-weight Qwen2.5 family (Qwen Team, 2024) includes instruction-tuned models from 0.5B parameters, and the 0.5B and 1.5B models used here carry an Apache 2.0 licence; a Milestone 1 design note listed the family among four candidates for its strong JavaScript Object Notation (JSON) following. <!-- src: docs/project_definition/supporting/12_slm_design_and_training.md:11-18 (Qwen 2.5 at line 14); configs/local_model_pins.yaml:12,62 (license: apache-2.0; committed in 9465d3a) --> The reader is built on Qwen2.5-0.5B-Instruct and the writer is Qwen2.5-1.5B-Instruct without further training, both 4-bit builds run through MLX and mlx-lm (Apple ml-explore) on a MacBook Pro with an Apple M5 Pro chip and 24 GB of memory. <!-- src: docs/cost_and_dependencies.md:32-33; configs/extractor.yaml:3-4; configs/explain.yaml:8; README.md:97 --> Fine-tuning also saves tokens: a prompted large model reads its instructions with every request, whereas a fine-tuned model holds them in its weights, so the reader needs only a one-line instruction (Section 7.4). <!-- src: src/toyrec/extract/slm.py:3,15; results/summary.md:125 --> Batched-serving techniques such as PagedAttention (Kwon et al., 2023) matter little at the store's estimated load of tens to low hundreds of chats per day. <!-- src: docs/project_definition/supporting/14_end_to_end_feasibility.md:52 --> What matters here is single-request latency (RQ4) and memory and energy use on one laptop (RQ5), for which llama.cpp (ggml-org) is a second runtime. <!-- src: docs/cost_and_dependencies.md:32-34, 45; configs/local_models.yaml:1, 9-21 -->

## 2.2 Knowledge distillation and parameter-efficient fine-tuning

Knowledge distillation trains a small student to imitate a larger teacher, originally by matching its softened output probabilities (Hinton et al., 2015). This project uses a looser, data-level form: as an offline teacher, Claude Sonnet 5.5 paraphrased template requests, wrote and labelled 1,997 realistic parent messages, and relabelled the 1,984 that remained after a leakage check whenever the label guide changed, for a one-off cost of $9.03; the student learns from the teacher's text and labels, not from its probabilities. <!-- src: README.md:75; docs/iterations/round_3.md:47-50, 72-77; docs/iterations/round_4.md:96-105 (1,984 at line 104); docs/cost_and_dependencies.md:20 --> LoRA freezes the pretrained weights and trains small low-rank update matrices (Hu et al., 2022), and QLoRA keeps the frozen base in 4-bit precision (Dettmers et al., 2023); the reader's adapter applies this combination at small scale. <!-- src: configs/extractor.yaml:4, 10-12; scripts/training/train_extractor.py:25-31 --> Guided generation enforces an output format during decoding with a finite-state machine (Willard and Louf, 2023); the reader instead decodes greedily, validates its output against the form's schema and falls back to a rule reader on invalid output. <!-- src: configs/extractor.yaml:19; README.md:59-60; docs/failure_modes.md:9 -->

## 2.3 Hybrid retrieval

BM25 weights query terms that are frequent in a document and rare in the collection (Robertson and Zaragoza, 2009), but it matches words, not meaning. Dense retrieval compares separately encoded query and document vectors, an approach made practical by Sentence-BERT (Reimers and Gurevych, 2019); the project uses bge-small-en-v1.5 from the BGE family (Xiao et al., 2023). <!-- src: docs/iterations/round_2.md:12; configs/retrieval.yaml:10 --> Reciprocal rank fusion (RRF) sums 1/(k + rank) across ranked lists and, without training, outperformed Condorcet fusion and individual learning-to-rank methods (Cormack et al., 2009); the project uses that paper's k = 60. <!-- src: configs/retrieval.yaml:16; docs/iterations/round_2.md:13 -->

## 2.4 Grounded explanations and hallucination checking

Retrieval-augmented generation (RAG) conditions a generator on retrieved passages, so that its output can be checked against a source (Lewis et al., 2020), yet hallucination persists; Ji et al. (2023) separate intrinsic hallucinations, which contradict the source, from extrinsic ones, which it cannot verify. Both matter to a parent: calling a toy whose box says 8+ suitable for a five-year-old contradicts the evidence (Figure 1), while "has no small parts" stated without evidence, an error the 0.5B writer made in round 5, cannot be verified. <!-- src: docs/project_definition/supporting/figures/problem.png (chatbot: "perfect for 5-year-olds"; box: 8+); docs/iterations/round_5.md:44-47 --> Honesty is measured in the manner of FActScore (Min et al., 2023): a judge splits each explanation into atomic factual claims and labels each against the evidence the writer had. <!-- src: docs/iterations/round_5.md:17-18; results/summary.md:57 --> Natural language inference (NLI) models, which test whether a premise entails a hypothesis, offer a cheaper check at request time; SummaC showed that they detect inconsistency well when applied sentence by sentence (Laban et al., 2022). The small pipeline's verifier is such a cross-encoder, built on DeBERTaV3 (He et al., 2023). <!-- src: docs/iterations/round_5.md:53-54; configs/explain.yaml:16-17 -->

## 2.5 LLM judges and pooled relevance judgments

NDCG rewards highly relevant items placed near the top of a list, using graded judgments (Järvelin and Kekäläinen, 2002). Assessors disagree, but comparisons between systems stay fairly stable across assessors (Voorhees, 2000), so the main claims here are paired differences on shared judgments. Unjudged items count as non-relevant, which distorts measures when judgments are incomplete (Buckley and Voorhees, 2004). Strong LLM judges can approach human inter-rater agreement but show position, verbosity and self-enhancement biases (Zheng et al., 2023); a carefully prompted LLM can label search relevance about as accurately as human labellers (Thomas et al., 2024), and Faggioli et al. (2023) set out the arguments for and against fully automatic judging. Here Claude Opus 5.5 grades pooled (request, product) pairs 0, 1 or 2 and checks claim support; it shares a model family with the large-model version, so self-enhancement and shared blind spots cannot be ruled out. <!-- src: docs/judge_audit.md:3, 36-38; README.md:76; docs/milestones/m2_checkpoint.md:68 -->

# 3 Data

## 3.1 Source, processing and filters

The project uses Amazon Reviews'23, released for research by the McAuley Lab at the University of California San Diego (Hou et al., 2024); its Toys_and_Games category holds 16.3 million reviews from 8.1 million users on 890.7 thousand products. <!-- src: docs/project_definition/supporting/02_dataset_summary.md:4-5, 9 --> The 5-core rating file and product metadata were downloaded from the lab's Hugging Face mirror, and the 7.3 GB review file was streamed rather than stored. <!-- src: data/README.md:71-73; data/README.md:81-83; data/README.md:4-6 --> Products and prices come from the United States marketplace, and the reviews are mostly English but not language-filtered. <!-- src: docs/project_definition/supporting/02_dataset_summary.md:55-56; docs/data/data_card.md:70 --> Six scripts (`scripts/data/01-06`), built with Claude Code on 26 September 2026, rebuild the dataset in about 20 minutes, with the seed (42) and every threshold in `configs/data.yaml`; only summary statistics, category counts and two 1,000-row samples are committed. <!-- src: data/README.md:64, 69-76; docs/progress_log.md:12; configs/data.yaml:13; .gitignore:12-18; data/README.md:15 -->

Starting from the official 5-core file, a product must have a title, some description or feature text, the main category Toys & Games, at least 10 Amazon ratings and a manufacturer recommended minimum age of at most 12 years. <!-- src: data/README.md:37-46; configs/data.yaml:16-21 --> A review must have 30-5,000 characters and date from 2015 or later, and only the latest review per user and product is kept; a product needs at least 15 such reviews, and its 20 most helpful are kept, so evidence depth is uniform. <!-- src: data/README.md:47-49; configs/data.yaml:24-27, 31-32 --> Of 3,906,002 streamed reviews, 648,752 (16.6%) reach the subset. <!-- src: notebooks/01_eda.ipynb:416 --> The largest cut is that only 34,621 of the 101,685 children's products have at least 15 qualifying reviews; a seeded, subcategory-stratified sample then removed 669 products to meet a 650,000-review budget. <!-- src: notebooks/01_eda.ipynb:416-417; data/README.md:49-53 --> The final dataset has 33,952 products, 648,752 reviews and 269,413 users. <!-- src: docs/data/data_card.md:13 --> A leave-last-out split per user also exists, but the request-based evaluation does not use it (Appendix A). <!-- src: docs/data/data_card.md:14-15; docs/milestones/m2_checkpoint.md:43 -->

**Age-range parsing bug.** The first parser ignored the lower bound of ranges such as "4 - 8 years", so 3,659 products (11.5%) received the upper bound as their minimum age and no maximum. <!-- src: data/README.md:25-28 --> The bug was fixed on 28 November 2026, with unit tests, and the rebuild grew the subset from 31,913 products and 609,590 reviews, the figures quoted in Milestone 1, to 33,952 and 648,752. <!-- src: docs/progress_log.md:14; tests/test_age_parsing.py:12-23; data/README.md:28-30; docs/milestones/m1_project_definition.pdf:p2 -->

## 3.2 Exploratory analysis and design implications

The exploratory data analysis (EDA) notebook, `notebooks/01_eda.ipynb`, has 15 figures and was written by the coding agent under the author's direction; prices are converted at Rs 300 per US dollar (USD). <!-- src: docs/milestones/m2_checkpoint.md:13; README.md:78; notebooks/01_eda.ipynb:20; configs/retrieval.yaml:4 --> Table 2 lists the findings that shaped the design, and Figures 2 and 3 show the two with the largest effect on the results.

Table 2: Exploratory findings and the design decisions they led to.

| Finding | Evidence | Design decision |
|:-------------------|:--------------------------------------------|:----------------------------------|
| Preschool dominates | 11,574 products (34.1%), three times the next subcategory; early training data labelled every Preschool toy baby_toddler | the product-type taxonomy maps Preschool by leaf category |
| Age excludes well but targets poorly | every product has a minimum age, but 39.7% state exactly three years; 50.9% have no maximum (median range width 5 years) | age is a hard filter that is never relaxed; a missing maximum is taken as the minimum plus six years |
| A quarter of products have no price | 9,144 products (26.9%) unpriced; priced median Rs 6,597, tail to Rs 689,700 | unknown prices pass the budget filter; their share in the top 10 is measured (unpriced@10) |
| Five-star skew | 67.4% of reviews give five stars, 10.6% one or two; median product rating 4.6 | no ranking by rating; evidence puts four- and five-star sentences first (the planned low-star quote was not implemented) |
| Missing battery field | `batteries_required` missing for 99.8% of products | "no batteries" is checked against the product text |
| Uniform evidence, little collaborative signal | 15-20 reviews per product (71.7% exactly 20), median review 173 characters; 45.7% of users wrote one review | sentence-level evidence; ranking from the request and product content, not user histories |
| Partial store coverage | 14,025 of 33,952 products (41.3%) fall in a category Lamaa World sells | the evaluated systems search the full catalogue; transfer to the store is untested |

<!-- src (by row): 1 notebooks/01_eda.ipynb:490-491; docs/iterations/round_3.md:56-60; configs/taxonomy.yaml:16 | 2 notebooks/01_eda.ipynb:730-734; src/toyrec/retrieval/filters.py:36-40; configs/retrieval.yaml:18-19; src/toyrec/catalog.py:19-23 | 3 notebooks/01_eda.ipynb:810-813; src/toyrec/retrieval/filters.py:44; docs/failure_modes.md:23 | 4 notebooks/01_eda.ipynb:1061-1063, 922-923; docs/architecture.md:22; src/toyrec/explain/evidence.py:37-39; docs/project_definition/supporting/06_risk_register.md:12; docs/code_review_findings.md:43 | 5 notebooks/01_eda.ipynb:993; docs/failure_modes.md:15 | 6 notebooks/01_eda.ipynb:1827-1828, 1128-1129, 1304-1305; docs/architecture.md:23 | 7 data/processed/lamaa_category_counts.json:11-13; notebooks/01_eda.ipynb:1796; src/toyrec/catalog.py:17-18 -->

![Manufacturer minimum recommended age](../data/figures/eda_age_min.png){width=62%}

Figure 2: Manufacturer minimum recommended age, with months converted to years; 39.7% of products state exactly three years. <!-- src: notebooks/01_eda.ipynb:663-664; notebooks/01_eda.ipynb:730-731 -->

![Price distribution in rupees](../data/figures/eda_price_lkr.png){width=62%}

Figure 3: Price in rupees (log scale) for the 24,808 priced products. <!-- src: docs/data/data_card.md:18; notebooks/01_eda.ipynb:798-799 -->

## 3.3 Training data for the reader

The reader is trained on chat-format pairs of a request and a filled form, and every training-data script runs the phrase-level leakage check of Section 5.5. <!-- src: README.md:58-60; data/README.md:111; scripts/README.md:24 --> Three template versions, each with 2,700 training requests composed from catalogue products and phrase templates so that gold forms are known by construction, did not transfer to real phrasing; the model memorised the first (validation loss 0.001; Section 6). <!-- src: configs/extractor.yaml:14; scripts/training_data/make_extractor_data.py:2-5; docs/iterations/round_3.md:42-43, 77 --> The large model (Claude Sonnet 5.5) then wrote 1,997 parent messages, each seeded by a random catalogue product, and labelled them with the large-model reader's instructions. <!-- src: docs/iterations/round_3.md:73-77 --> After two leaks of evaluation phrasing were removed (Section 6), the final set (`data/extractor_distil_v3`) has 4,485 training rows, 2,699 template and 1,786 distilled, labelled with label guide v3, plus 498 validation rows. <!-- src: docs/data/requests_vs_training.md:7; data/README.md:122; data/extractor_distil_v3/train.jsonl (4,485 lines), valid.jsonl (498 lines) --> The rows were checked automatically but not by hand, although Milestone 1 planned hand checks, and building them cost $9.03 in model-call fees. <!-- src: docs/milestones/m2_checkpoint.md:41; docs/milestones/m1_project_definition.pdf:p3; docs/cost_and_dependencies.md:20 --> The evaluation requests are shorter than the training rows (median 11 words against 19 for template and 28 for distilled rows), and the distilled rows name about twice as many interests (2.8 against 1.4 per request), which may teach the reader to over-generate them. <!-- src: docs/data/requests_vs_training.md:12-13, 19 -->

## 3.4 Evaluation requests and gold forms

The evaluation set has 90 parent requests, each with a gold preference form, a difficulty label and a provenance status. <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:3-4, 35-38; README.md:106 --> The annotation guidelines ask for messages that a parent or relative might send to a Sri Lankan online toy store by web chat or WhatsApp, including Sri Lankan English such as "duwa", "putha", "5k" and "/-"; Appendix C summarises the labelling conventions. <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:7-8, 13-20 --> All 90 requests and gold forms were generated by the coding agent (Claude Code), which also wrote the guidelines; the first 80 were drafted for round 1. <!-- src: README.md:118-119; docs/iterations/round_1.md:13 --> Before round 4, separate AI review agents (Claude models launched by the coding agent) cross-checked them: three reviewers and one adjudicator per batch, plus a global critic. <!-- src: docs/iterations/round_4.md:9-10; README.md:77 --> The review accepted 63 changes to difficulty, interests and product type, with no text edits; adjudicator agents decided 50 of them and the coding agent that had drafted the requests the other 13. <!-- src: docs/iterations/round_4.md:10-13; README.md:121-122 --> Ten requests (q081-q090) were added for gaps such as a missing age, a child over 12, Sinhala-English code-mixing and siblings. <!-- src: docs/iterations/round_4.md:14-15 --> Every change and its reason are logged in `eval/queries/review_log.jsonl`, and all 90 requests have the status ai_reviewed. <!-- src: README.md:120; results/summary.md:3 --> The author has not yet read or corrected them, so the Milestone 1 commitment to requests "written and checked by hand" is not met (Section 9.3). <!-- src: README.md:122-123; docs/milestones/m1_project_definition.pdf:p2 -->

# 4 System design

This section describes the system as run in the final comparison round (`round_final`). <!-- src: results/round_final/run_meta.json:1-49 --> Language models read the request and phrase the explanations; rules and conventional retrieval apply the constraints, rank the toys and choose the evidence. <!-- src: docs/architecture.md:18-24 --> Every evaluated variant is a named `System` on one shared code path, with the tunable values in `configs/*.yaml` (Appendix B). <!-- src: src/toyrec/pipeline.py:1-5; src/toyrec/systems.py:1-19; README.md:102 -->

## 4.1 Architecture

A parent's message passes through four stages (Figure 4). The reader fills the preference form; retrieval and filters find candidate toys; rules select evidence for the top three; and the writer explains them, subject to checks that can replace its text with a template. <!-- src: docs/architecture.md:7-24; configs/explain.yaml:6 --> The reader and writer run with MLX on the laptop of Section 2.1, and the embedding model and NLI verifier with PyTorch; the small-model pipeline makes no cloud call at request time. <!-- src: docs/cost_and_dependencies.md:32-35; docs/architecture.md:36; README.md:80 -->

![System architecture: understand, find, select evidence, respond](../figures/architecture.png)

Figure 4: System architecture. Blue boxes are the project's own code, green boxes are small language models run locally, the orange box is the cloud LLM (comparison system, judge and offline label teacher), and grey boxes are data and artefacts. <!-- src: docs/architecture.md:3 (docs/figures/architecture.png) -->

## 4.2 Reading the request

The reader is Qwen2.5-0.5B-Instruct (4-bit) with a LoRA adapter of rank 16, alpha 32 and dropout 0.05 on the attention and feed-forward projections of every layer, trained on the frozen 4-bit base for 1,000 iterations at batch size 8 and learning rate 2.0e-4, with the loss on the form tokens only and seed 42; training takes about five minutes (Appendix B). <!-- src: configs/extractor.yaml:2-5, 10-15; scripts/training/train_extractor.py:24-31; README.md:88 --> At inference it receives a one-line instruction, "Fill the toy preference form as JSON.", followed by the request: about 37 input tokens. <!-- src: src/toyrec/extract/slm.py:15, 34; results/summary.md:125 --> Decoding is greedy, with at most 160 new tokens and no grammar constraint, and output that fails the form's schema goes to the rule reader. <!-- src: configs/extractor.yaml:17-19; src/toyrec/extract/schema.py:43-52; src/toyrec/extract/slm.py:42-51 --> Range guards then check every model-read form: an age outside 0-16 years or a budget below Rs 100 defers to the rule reading, as does the budget of a request that mentions dollars when the rule reader finds one, and an interest that names small parts, batteries or screens moves to `avoid`. <!-- src: src/toyrec/pipeline.py:98-123 (budget: lines 111-115); docs/iterations/round_5.md:93-94 --> Forms are cached by reader, model identifier and exact request text. <!-- src: src/toyrec/extract/cache.py:1-4, 18-19 --> The rule reader, both the model-free reader and the fallback, uses regular expressions for ages, budgets (including "5k", ranges and dollars), product types, interests and negated constraints. <!-- src: src/toyrec/extract/rules.py:1, 19-104, 116-219 --> The large-model reader sends the request to Claude Sonnet 5.5 with label guide v3 as the system prompt. <!-- src: src/toyrec/extract/llm.py:41-75; results/round_final/run_meta.json:24 -->

## 4.3 Finding toys

BM25 (k1 = 1.5, b = 0.75, English stemming and stop-word removal) indexes the title, subcategory, leaf category, features and description of each product; the dense index embeds the same text, cut to 1,500 characters, with bge-small-en-v1.5 and searches it exactly by cosine similarity. <!-- src: configs/retrieval.yaml:5-12; src/toyrec/retrieval/bm25.py:17-22; src/toyrec/retrieval/dense.py:14-46 --> Each retriever passes up to 200 candidates to RRF (k = 60), and the form's interests and the subcategory names of its product type extend the query. <!-- src: configs/retrieval.yaml:8, 14-16; src/toyrec/pipeline.py:147-154 --> Hard filters then remove candidates that break the form's constraints. The child's age must lie within the product's recommended range. The price, converted at Rs 300 per USD, must not exceed the budget, but a product without a price passes. Avoid values are matched as whole words in the product's own text, ignoring negated mentions ("no small parts", "screen-free") and terms named in the interests. <!-- src: src/toyrec/retrieval/filters.py:20-48, 57-97; configs/retrieval.yaml:3-4, 17-19; configs/taxonomy.yaml:46-62 --> If fewer than ten candidates survive, avoid and then budget are relaxed, never age, and relaxed items rank below every compliant item. <!-- src: src/toyrec/pipeline.py:180-198 --> The top 10 by fused rank are returned; a transparent re-scoring stage tested in round 4 was dropped (Section 6). <!-- src: configs/retrieval.yaml:20; docs/architecture.md:22 -->

## 4.4 Evidence, writers and gates

Evidence is chosen by rules. For each of the top three toys, the facts are the title, category, recommended age range, price in rupees (or "not listed") and average rating with its number of ratings; up to three review sentences of 40 to 220 characters are added and labelled [R1] to [R3], with sentences from four- and five-star reviews first, ranked by their overlap with the request. <!-- src: src/toyrec/explain/evidence.py:27-64; src/toyrec/explain/writer.py:163-167 --> The template fills a fixed sentence pattern with the facts and the first quote, so it is grounded by construction; the keyword baseline and rules + template use it, and every model writer falls back to it. <!-- src: src/toyrec/explain/template.py:1-11; src/toyrec/systems.py:7, 30-31; src/toyrec/explain/writer.py:361-362 --> The small-model writer is the base Qwen2.5-1.5B-Instruct (4-bit, no adapter), prompted with an instruction, one worked example, the request and the evidence block, and decoding greedily with at most 120 new tokens; the large-model writer sends the same instruction, request and evidence, without the example, to Claude Sonnet 5.5. <!-- src: configs/explain.yaml:5-10; src/toyrec/explain/writer.py:170-175, 286-302, 311-315 --> The instruction asks for two or three short sentences that use only the listed facts and quotes and cite reviews as [R1] (Appendix C). <!-- src: src/toyrec/explain/writer.py:22-24 --> Each model text then passes a sequence of gates; if any fails, the template is shown and the reasons are stored: <!-- src: src/toyrec/explain/writer.py:344-365 -->

- **G0 rule check:** every number appears in the evidence or is the child's age or the budget from the form; a money amount is the listed price, or the budget named as such; an age stated for the product lies in its range; at least one valid review citation; at least eight words.
- **G1 constraint-claim rule:** a claim that the toy has no small parts, needs no batteries, is quiet, screen-free, mess-free or safe must also appear in the evidence, which must not warn against it.
- **G2 NLI verifier:** the local cross-encoder `cross-encoder/nli-deberta-v3-small` (about 142 million parameters) must find every sentence, without citation tags, entailed by the evidence block with a probability of at least 0.5, a threshold fixed in advance.

<!-- src: src/toyrec/explain/writer.py:58-98, 104-142, 198-283; configs/explain.yaml:11-17; docs/iterations/round_5.md:53 -->

G1 exists because base small writers restated the parent's wishes as product facts, such as "has no small parts" or "safe for newborns". <!-- src: docs/iterations/round_5.md:44-47 --> The small-model pipeline uses G0-G2. The large-model version uses G0 and G1, because it met the trust-first rule of round 5b (Section 6) without the NLI gate. <!-- src: docs/iterations/round_5.md:81-84; src/toyrec/systems.py:32-38 --> When a component fails, the system falls back to a simpler answer instead of stopping (Appendix D); the one deliberate exception is a missing LoRA adapter, which stops the reader rather than silently running the base model. <!-- src: docs/failure_modes.md:7-25; src/toyrec/extract/slm.py:23-25 --> A Streamlit demonstration (`app/streamlit_app.py`) shows each system's form, ranking, explanations and fallback reasons. <!-- src: app/streamlit_app.py:19-88 -->

## 4.5 Worked example

Request q001 reads: "My son is 5 and loves cars. Something he can learn from, under Rs 5,000. Nothing with small parts please." <!-- src: eval/queries/parent_requests.jsonl:1 --> Table 3 compares the small reader's form with the gold form: it read age, budget and the avoid constraint correctly, missed the interest "learning" and assigned the product type "stem" where the gold form has none.

Table 3: Gold form and the small reader's form for request q001.

| Field | Gold form | Small reader (M_slm_final) |
|---|---|---|
| `child_age_years` | 5.0 | 5.0 |
| `budget_max_lkr` | 5000.0 | 5000.0 |
| `interests` | ["cars", "learning"] | ["cars"] |
| `product_type` | null | "stem" |
| `avoid` | ["small_parts"] | ["small_parts"] |

<!-- src: eval/queries/parent_requests.jsonl:1 (gold); results/round_final/per_query.csv:182 (column pred_form, system M_slm_final) -->

The top-ranked toy was a "Kids Toys Car Transform Toy" (Preschool, ages 3-7 years, no listed price). The small writer produced: <!-- src: results/round_final/runs.json (M_slm_final, q001: first item B08QRDSJFF); results/round_final/explanations.jsonl (M_slm_final, q001, B08QRDSJFF facts: category Preschool, age 3-7 years, price null); results/round_final/explanations_eval.csv:542-543 -->

> This car transform toy is perfect for a 5-year-old who loves cars and wants to learn something new. It costs under Rs 5,000 and is suitable for ages 3-7. One parent mentions they never figured out what to do with the front of one of the trucks [R1], and another notes that the fully-assembled Transformer looks cool on a shelf but not much can be done with it [R2]. [R3] recommends it as a solid buy for younger children but not for older ones due to the Transformer's complexity.

The rule check rejected this text ("price not in evidence: Rs 5,000"): it presents the parent's budget as the toy's price. The claim judge later found 3 of its 7 claims unsupported. <!-- src: results/round_final/explanations_eval.csv:542 (column problems), 543 (n_claims 7, n_unsupported 3) --> The parent was shown the template instead (product title abridged): <!-- src: results/round_final/explanations_eval.csv:542 (variant shown, source template_fallback(slm)) -->

> Kids Toys Car Transform Toy: Toys for 5 Year Old Boys | [...] (Preschool) is recommended for ages 3-7 years. Rated 4.5/5 from 891 ratings. A parent wrote: "I never did figure out what to do with the front of one of the trucks when building the Transformer, but that's okay." [R1]

All three explanations for q001 fell back to the template. <!-- src: results/round_final/per_query.csv:182 (expl_fallbacks = 3.0) --> One of the 19 model-written texts that passed every check, for request q076 ("marble run for a 6 year old"), begins: "This marble run set is perfect for a 6-year-old and costs Rs 10,497. One parent says their 6-year-old daughter was excited to have the Marble Run Track Toy Set at home [R1] [...]"; the judge found all five of its claims supported. <!-- src: eval/queries/parent_requests.jsonl (q076); results/round_final/explanations_eval.csv:992 (M_slm_final, q076, rank 1, variant shown, source slm, n_claims 5, n_unsupported 0); results/summary.md:72 (19 texts) -->

# 5 Evaluation methodology

The evaluation covers reading (RQ1), ranking (RQ2), honesty (RQ3) and cost (RQ4), as promised in Milestone 1 apart from the human check. <!-- src: docs/milestones/m1_project_definition.pdf:p3 --> The final numbers come from `results/summary.md`, which a script generates from the final round's result files; no number in it is typed by hand. <!-- src: results/summary.md:1-3; README.md:28-29; scripts/reports/make_summary.py:1-5 -->

## 5.1 Systems compared

The four systems (Table 4) share the catalogue, indexes, evidence selection and template, and differ in reader, retrieval set-up and writer. <!-- src: src/toyrec/systems.py:7, 29-38 --> Rules + template shows what the form-driven pipeline achieves without a language model to read the request or write the explanations; its dense retrieval still uses the embedding model. <!-- src: src/toyrec/systems.py:30-31; configs/retrieval.yaml:9-10 -->

Table 4: The four systems of the final comparison.

| System | Reader | Retrieval and filters | Explanations (top three toys) |
|:-----------------------|:-------------------|:-----------------------------|:-------------------------|
| Keyword baseline (B0_bm25) | rule reader, used for the age and budget filters | BM25 on the raw request; age and budget filters | template |
| Rules + template (M_rules_final) | rule reader | hybrid retrieval with the query from the form; age, budget and avoid filters; relaxation | template |
| Small-model pipeline (M_slm_final) | Qwen2.5-0.5B with LoRA | as for rules + template | Qwen2.5-1.5B base writer; gates G0, G1, G2; template fallback |
| Large-model version (L_llm_final) | Claude Sonnet 5.5, label guide v3 | as for rules + template | Claude Sonnet 5.5 writer; gates G0, G1; template fallback |

<!-- src: src/toyrec/systems.py:7, 30-38; configs/explain.yaml:7-10; results/round_final/run_meta.json:16-31 -->

The large-model version retrieves with its own form, so its explanations cover partly different products. <!-- src: results/summary.md:74; docs/code_review_findings.md:64 --> Six retrieval-only variants support the error analysis (Section 7.5): the small-model, large-model and gold forms (the last as an oracle reader), each model's form with the other model's interests, and the small-model form with unpriced toys ranked last. <!-- src: src/toyrec/systems.py:51-60; src/toyrec/pipeline.py:195-197; results/summary.md:94-103 --> The round-5 writer study (Section 6) compared small and large writers on 270 explanations each, with a no-evidence ablation, using the earlier reader and label guide v2. <!-- src: docs/iterations/round_5.md:11-18; results/summary.md:74; results/round_5/run_meta.json:4-5 -->

## 5.2 Relevance and claim judging

No human relevance labels exist for these requests, so Claude Opus 5.5 grades relevance. <!-- src: docs/milestones/m2_checkpoint.md:42, 48; configs/llm.yaml:2-3 --> In each round the top 10 products of every system for every request form the pool, and each pooled pair without a grade is graded once. <!-- src: src/toyrec/eval/judge.py:1-5, 65-78; scripts/evaluation/run_eval.py:157-158 --> Seeing the request and a product card, the judge grades 2 for a good fit (suitable age, within budget or unpriced, matching the request, breaking no constraint), 1 for a reasonable partial fit and 0 otherwise. <!-- src: src/toyrec/eval/judge.py:21-27, 39-44, 79-82 --> Grades are cached with the judge model, prompt version and a hash of the request text, so an edited request is judged afresh. <!-- src: src/toyrec/eval/judge.py:47-62, 67, 86-90 --> Earlier systems are re-scored whenever the pool grows, and in the final round every top-10 product of all ten systems had a grade. <!-- src: docs/iterations/round_1.md:50-51; docs/iterations/round_3.md:15-16; results/round_final/summary.csv:2-11 (column unjudged@10) -->

For claim support, Claude Opus 5.5 receives each explanation with exactly the evidence block its writer saw, splits it into atomic factual claims, ignores pure opinion and labels each claim supported or unsupported. <!-- src: src/toyrec/eval/grounding.py:1-5, 21-27; scripts/evaluation/eval_explanations.py:68-69, 80-90 --> A skipped explanation is recorded as missing, never as grounded, and none was skipped in the final round; all tables use one snapshot of the judgment cache. <!-- src: src/toyrec/eval/grounding.py:57-59, 81-90; results/round_final/explanations_summary.csv:2-7 (column n_unjudged); scripts/evaluation/rescore_grounding.py:1-4 -->

## 5.3 Metrics

A product counts as relevant at grade 1 or above. <!-- src: src/toyrec/eval/metrics.py:20-39 --> RQ1 uses field accuracy, the mean correctness over age (within half a month), budget (within 1%), product type and avoid set (exact); the share of requests with all four hard fields exact; and a soft interests F1 (topics match when they share a content-word stem). RQ2 uses NDCG@10 (gain 2^g - 1, log2 discount, normalised by the ideal ordering of all judged products), Recall@10, capped recall (R-cap@10), precision (P@10), violations@10 (the share of the top 10 breaking the gold age, budget or avoid constraint, a keyword proxy rather than a safety inspection) and unpriced@10 (the share without a listed price, on requests with a budget). RQ3 uses the unsupported-claim rate (per explanation and claim-weighted), the share of explanations with any unsupported claim and the fallback rate, on the writer's raw text and on what the parent is shown. RQ4 uses cloud and local tokens, median (p50) and 95th-percentile (p95) latency and cloud cost per 1,000 requests. Helpfulness and fluency are not measured. <!-- src: src/toyrec/eval/metrics.py:9-109; scripts/evaluation/run_eval.py:43-49, 166-173, 196-197; results/summary.md:7, 16, 57, 116; scripts/evaluation/eval_explanations.py:101-116; src/toyrec/retrieval/filters.py:105-111; docs/iterations/round_5.md:102 -->

## 5.4 Statistical analysis

The request is the unit of analysis. CIs are 95% percentile bootstrap intervals (Efron and Tibshirani, 1993) from 10,000 resamples of requests with seed 42; the three explanations of a request are resampled together (cluster bootstrap). <!-- src: src/toyrec/eval/stats.py:8-26; configs/explain.yaml:6; results/summary.md:68 --> Paired comparisons report the mean difference with a paired bootstrap CI and a two-sided Wilcoxon signed-rank test (Wilcoxon, 1945); per-field reading correctness is compared with an exact McNemar test (McNemar, 1947). <!-- src: src/toyrec/eval/stats.py:29-47; scripts/evaluation/run_eval.py:205-214; results/summary.md:40 --> The p-values are unadjusted: no family-wise correction such as Holm's (Holm, 1979) is applied, so single p-values near 0.05 deserve caution. <!-- src: scripts/reports/make_summary.py:54-67, 83-91 (no correction applied) --> A difference whose CI includes zero is reported as no significant difference. This is not evidence of equivalence, because no equivalence margin was set in advance. <!-- src: src/toyrec/eval/stats.py:29-38 -->

## 5.5 Validity checks

The evaluation was checked mostly by multi-agent Claude Code workflows, which test consistency and correctness, not agreement with independent humans. <!-- src: README.md:135-137; docs/code_review_findings.md:3-4; docs/judge_audit.md:36-37 -->

- **Blind judge audit.** A random sample of 120 judged pairs, stratified by grade (40 each, from 62 requests, seed 42), was graded blind by two annotator agents, and a third settled the 5 pairs on which they disagreed. <!-- src: docs/judge_audit.md:5-10 --> Against this consensus the judge reached a quadratic-weighted kappa (Cohen, 1968) of 0.862 and an exact agreement of 0.833. <!-- src: docs/judge_audit.md:17-18 --> It was stricter on 14.2% of pairs and more lenient on 2.5%, which would, if anything, understate NDCG for all systems; the audit did not test whether the effect differs by system. <!-- src: docs/judge_audit.md:21, 31-33 -->
- **Claim-judge test-retest.** Of 487 texts judged twice, 93.4% received the same verdict on whether an unsupported claim was present. <!-- src: docs/iterations/round_5.md:74-76; results/judge_audit/grounding_test_retest.json:2-4 -->
- **Adversarial code reviews.** Finder agents proposed defects, and a finding stood only if two sceptic agents both confirmed it. The first review (86 agents) confirmed 33 findings before round 4; the second, a final verification (54 agents), confirmed 11 code defects and 13 number errors in the documents; a later documentation audit corrected 22 documentation errors. Fixes came with regression tests (268 tests in total). <!-- src: docs/code_review_findings.md:3-4, 9, 51, 67; docs/milestones/m2_checkpoint.md:59-62; docs/progress_log.md:20 -->
- **Leakage checks.** Every training-data script drops rows that share a content 4-gram with an evaluation request, and the examples of label guide v3 share no 3- or 4-gram with any request. <!-- src: src/toyrec/eval/leakage.py:1-7, 16-44; scripts/README.md:24; docs/iterations/round_4.md:96-102; docs/failure_modes.md:24 -->
- **Run records.** Each run's commit, models and prompt versions are recorded, but rounds 1-4b have no record, and the final round's record shows uncommitted code changes at run time. <!-- src: scripts/evaluation/run_eval.py:6-8, 81-104; directory listings of results/round_1 to results/round_4b (no run_meta.json); results/round_final/run_meta.json:2-3 -->

These checks do not remove the four limitations of Section 1.3, which Section 9.3 discusses.

## 5.6 Cost accounting

Every Claude application programming interface (API) call made by the project code goes through one wrapper, `toyrec.llm.parse`, and is logged with its tokens, latency and cost before the output is validated, so billed calls that end in a refusal or invalid output are counted. <!-- src: docs/architecture.md:42-43; src/toyrec/llm.py:1-7, 94-107 --> Cost uses the list prices in `configs/llm.yaml`: per million tokens, $2.0 in and $10.0 out for Claude Sonnet 5.5, and $4.0 and $20.0 for Claude Opus 5.5. A warning appears once spend passes $20; the optional hard cap was left unset, although Milestone 1 named a hard cap of USD 100. <!-- src: configs/llm.yaml:9-13; docs/milestones/m1_project_definition.pdf:p3 --> Over all rounds the logged spend was $40.52 for 3,214 calls, of which judging claim support was the largest item ($22.11); the coding agent's own usage is not included, because it ran under the developer's own subscription. <!-- src: docs/cost_and_dependencies.md:3, 9, 18 --> Local tokens are counted with each model's tokeniser; local computation and electricity are not priced. <!-- src: src/toyrec/extract/slm.py:35-39; src/toyrec/explain/writer.py:301-304; results/summary.md:116 --> Latency is timed per request after the models are loaded; the cloud writer's three explanations run in parallel and the local writer's in sequence, which favours the large-model version. <!-- src: src/toyrec/pipeline.py:126-127, 166-209; src/toyrec/explain/generate.py:18-22 -->

# 6 Iterative development

The system reached its final form through five evaluate-analyse-improve rounds with sub-rounds, in the stage order planned in Milestone 1, each documented in `docs/iterations/` (Table 5). <!-- src: docs/milestones/m2_checkpoint.md:14; docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 61-72); docs/iterations/round_1.md:1-53; docs/iterations/round_5.md:1-104 --> All rounds were run on 28 November 2026 with the Claude Code coding agent. <!-- src: docs/iterations/round_1.md:3; docs/iterations/round_5.md:3; docs/progress_log.md:15-18 --> The evaluation set, judged pool and code changed between rounds, so scores from different rounds are not directly comparable, and every round used the same requests (Section 9.3). <!-- src: docs/iterations/round_2.md:32-33; docs/iterations/round_3.md:68-70; docs/iterations/round_4.md:5-7, 143-145 -->

Table 5: Summary of the development rounds (NDCG@10 with 95% CIs where the round report gives them).

| Round | Hypothesis | Change | Key result | Decision |
|:-----|:--------------------|:-----------------------|:------------------------------|:-----------------|
| 1 | A keyword baseline gives usable but noisy results | Keyword baseline; harness with 80 draft requests | NDCG@10 0.849 [0.810, 0.885], inflated because only one system was judged | Shared judged pool; add meaning-based retrieval |
| 2 | Embeddings match what the parent means | Shared pool; dense (B1_dense) and hybrid (B2_hybrid) retrieval | Hybrid minus keyword +0.103 [+0.067, +0.139]; hybrid minus dense +0.001 [-0.033, +0.035] | Keep hybrid; read the request into a form |
| 3a | A fine-tuned 0.5B reader matches the large model | Rule, small-model and large-model readers; template training data | Small model 0.690 [0.632, 0.746], below rules (-0.055, p = 0.009) | Fix the training data |
| 3b | Natural phrasing helps | Leaf-category phrases; fact-checked paraphrases | 0.709 [0.651, 0.765]; gap to rules p = 0.08 | Inspect the label conventions |
| 3c | Consistent labels help | Two label conventions aligned with the guidelines | 0.725 [0.670, 0.778]; gap to rules p = 0.28 | Test model size |
| 3d | A larger model helps | 1.5B model on the same data | 0.714 [0.657, 0.769]; no gain | Size is not the bottleneck |
| 3e | Realistic distilled data closes the gap | 1,997 messages written and labelled by the large model | Field accuracy, large minus small +0.006 [-0.022, +0.034]; NDCG@10 +0.051 [+0.023, +0.080] | Adopt the distilled reader |
| 4 | A visible score ranks better | 90 AI-reviewed requests; code-review fixes; scorer | Scorer effect below 0.01 for every reader (p > 0.3) | Align the training labels with the guidelines |
| 4b | Aligned labels help the small model | Label guide v2 as prompt and for relabelling | Small model NDCG@10 +0.015 [-0.007, +0.039] (p = 0.72) | Drop the scorer |
| 5 | Evidence keeps explanations honest | Five writers; no-evidence ablation | Unsupported claims: large model 38.5% to 0.7%; 1.5B model 35.8% to 24.7% | Add stronger checks |
| 5b | A small local verifier makes small-model text trustworthy | Constraint-claim rule (G1); NLI verifier (G2, G3) | 1.5B writer with G1 and G2: 1.1% unsupported, own text in 7% of explanations | Final configuration |
| Final | Re-run after the final verification | Label guide v3 without evaluation phrases (K4), relabelled data, retrained reader; gate fixes (K1-K3, K5, K7, K9); widened budget guard (K6) | Small-model pipeline 0.745 [0.702, 0.786]; large-model version 0.805 [0.769, 0.839] | Reported in Section 7 |

<!-- src (by row): 1 docs/iterations/round_1.md:6-7,10-15,20,36-38,50-53 | 2 docs/iterations/round_2.md:6-7,10-13,25-26,35-37,45-48 | 3a docs/iterations/round_3.md:7-9,23,28,42-45 | 3b docs/iterations/round_3.md:48-52 | 3c docs/iterations/round_3.md:55-61 | 3d docs/iterations/round_3.md:63-66 | 3e docs/iterations/round_3.md:73-80,98-99,103-105,115 | 4 docs/iterations/round_4.md:6-7,9-15,35-36,73,89-92 | 4b docs/iterations/round_4.md:103-105,129-130,138-140 | 5 docs/iterations/round_5.md:7-17,28-29,49 | 5b docs/iterations/round_5.md:50-55,62,81-82 | Final docs/code_review_findings.md:55-65; docs/progress_log.md:19; docs/iterations/round_4.md:96-102; docs/iterations/round_5.md:65-67; results/summary.md:13-14 -->

**Judging the pool, not one system (rounds 1-2).** Round 1's keyword baseline scored 0.849 only because it alone had been judged, so the ideal ranking was its own list re-sorted; on the shared pool of round 2 it fell to 0.689. <!-- src: docs/iterations/round_1.md:20,36-38; docs/iterations/round_2.md:32-33 --> Keyword search had matched incidental words, returning a tarot deck for the five-year-old who loves cars. <!-- src: docs/iterations/round_1.md:39-43 --> Hybrid retrieval was kept although it tied with dense retrieval, because its CI for the gain over the baseline was narrower and BM25 helps with exact product words such as brands and "marble run". <!-- src: docs/iterations/round_2.md:24-26,35-37 -->

**Data, not size (round 3).** The 0.5B reader trained on template data scored below the rule reader; it had memorised the templates and left interests empty for 57 of 80 requests. <!-- src: docs/iterations/round_3.md:23,28,42-43 --> Paraphrases and aligned labelling conventions helped a little, but the 1.5B model on the same data gained nothing: validation loss reached 0.000 while accuracy on real phrasing stayed flat, a synthetic-to-real distribution shift (Figure 5). <!-- src: docs/iterations/round_3.md:48-66 --> Realistic messages written and labelled by the large model (3e) lifted product-type accuracy from 0.625 to 0.788 and field accuracy to 0.934 against the large model's 0.941 (p = 0.73), but interests remained the gap (F1 0.408 against 0.699). <!-- src: docs/iterations/round_3.md:86,88-89,98 --> Distillation, not model size, closed the gap on the structured fields.

![Small-model reader accuracy in sub-rounds 3a-3e](../../results/figures/slm_iterations.png)

Figure 5: Small-model reader accuracy in sub-rounds 3a-3e on the 80 draft requests: product type (left) and all four hard fields exact (right); dashed lines mark the rule reader and the large model in round 3e. Scores are as recorded in round 3, before the evaluation-set review and the code-review fixes. <!-- src: scripts/reports/make_figures.py:57-58,64-65,68,76-78,89-90 -->

**Removing the scorer (round 4).** A visible score combining the fused rank, type match, interest match and rating changed NDCG@10 by less than 0.01 for every reader (p > 0.3). <!-- src: docs/iterations/round_4.md:35-36,73 --> In 4b it cost the small model -0.024 [-0.048, -0.002] (p = 0.068) while giving the large model +0.012 (p = 0.29): its bonuses amplify reading errors, so it was dropped. <!-- src: docs/iterations/round_4.md:130-131,138-140 --> The review of the evaluation set also tightened the product-type convention; the small reader's product-type accuracy fell from 0.788 to 0.689, while the large model, which reads its instructions at inference time, rose to 0.856. <!-- src: docs/iterations/round_4.md:81-86 -->

**Two leaks and the K4 fix.** The first code review found that the 3e writing prompt had quoted a clause from evaluation request q066; 14 training rows that reused evaluation phrases were removed and the reader retrained. <!-- src: docs/iterations/round_3.md:73-76; docs/iterations/round_4.md:29-31; docs/code_review_findings.md:49 --> The final verification found a larger leak (K4): label guide v2, both the large-model reader's prompt and the instructions used to relabel the small model's training data, illustrated its rules with hard cases copied from evaluation requests, such as "turns 3 next week". <!-- src: docs/iterations/round_4.md:96-99; docs/code_review_findings.md:58 --> Label guide v3 uses generic examples only; the labels were regenerated (100 calls, $1.94), the reader was retrained, the final round was re-run, and the 4b and round-5 results are not used in the final comparison. <!-- src: docs/iterations/round_4.md:98-102; docs/cost_and_dependencies.md:12 --> The same verification fixed six gate defects and widened a budget guard, and the first review's fixes had already made the rule reader a stronger baseline and removed inflated violation counts: its avoid filter had removed 32% of the catalogue for "screens". <!-- src: docs/code_review_findings.md:55-65; docs/iterations/round_4.md:18-25; docs/milestones/m2_checkpoint.md:59-61 -->

**Honesty gates (round 5).** Evidence cut the large model's unsupported claims from 38.5% to 0.7%, but the small writers' only from 43.3% to 34.0% (0.5B with a worked example) and from 35.8% to 24.7% (1.5B). <!-- src: docs/iterations/round_5.md:27-29,38-40 --> The writer specified in Milestone 1 (0.5B, instructions only) looked honest only because it almost never cited a review, so the template was shown 96.7% of the time. <!-- src: docs/iterations/round_5.md:41-43 --> Round 5b added the constraint-claim rule (G1) and the NLI verifier (G2), which cut the 1.5B writer's shown unsupported claims from 12.8% to 1.1% but let its own text through in only 7% of explanations; keeping only entailed sentences (G3) showed its text in 42% but left 5.1% of claims unsupported. <!-- src: docs/iterations/round_5.md:61-62,70-72 --> A trust-first rule, set after the results had been seen, chose the final gates: at most 2% unsupported claims, then as much model text as possible. <!-- src: docs/iterations/round_5.md:79-83 --> A stress test of 13 adversarial cases then led to three output guards on model-read forms (Section 7.6). <!-- src: docs/iterations/round_5.md:86-94; git commit 4249e84 (commit message) -->

# 7 Results

This section reports the final comparison (`round_final`) of the four systems of Table 4 on the 90 evaluation requests. <!-- src: results/summary.md:1-3; src/toyrec/systems.py:7,29-39 --> Square brackets give 95% bootstrap CIs over requests; paired differences use the Wilcoxon signed-rank test and per-field reading correctness the exact McNemar test, with unadjusted p-values. <!-- src: results/summary.md:3, 18, 40; scripts/reports/make_summary.py:61-67 --> The limitations of Section 1.3 apply throughout.

## 7.1 RQ1: Reading the request

Table 6: Reading accuracy on the 90 requests. The keyword baseline and rules + template share the rule reader, so they share one row. <!-- src: results/summary.md:31 -->

| Reader (systems) | Field accuracy | All 4 hard fields exact | Age | Budget | Type | Avoid | Interests F1 |
|--------------------------|----------|----------|--------|---------|--------|---------|----------|
| Rule reader (keyword baseline; rules + template) | 0.900 | 0.656 | 0.933 | 1.000 | 0.722 | 0.944 | 0.386 |
| Small model (small-model pipeline) | 0.903 | 0.633 | 0.956 | 1.000 | 0.678 | 0.978 | 0.589 |
| Large model (large-model version) | 0.969 | 0.878 | 1.000 | 1.000 | 0.878 | 1.000 | 0.911 |

<!-- src: results/summary.md:35-38 -->

The small reader reached a field accuracy of 0.903, against 0.900 for the rule reader and 0.969 for the large model, and read all four hard fields correctly on 0.633 of requests (Table 6). <!-- src: results/summary.md:36-38 --> Against the rule reader, no field differed significantly (exact McNemar p from 0.250 to 1.000; product type 9 against 13 requests, p = 0.523). <!-- src: results/summary.md:44-47 --> Against the large model, the small model was never the only correct reader on age, budget or avoid, though these differences are not significant (age 0 against 4 requests, p = 0.125). <!-- src: results/summary.md:48-51 --> Product type is the clear gap: the large model alone was right on 19 requests and the small model alone on 1 (p < 0.001). <!-- src: results/summary.md:50 --> It is the weakest hard field for every reader; always answering "no type" would score 0.389. <!-- src: results/summary.md:53 --> Interests show the widest spread (F1 0.386, 0.589 and 0.911), and the bootstrap intervals of the small and large models do not overlap (0.501481 to 0.674444 against 0.86 to 0.953704). <!-- src: results/summary.md:36-38; results/round_final/summary.csv:4-5 (columns form_interests_f1_lo, form_interests_f1_hi) --> The gold interests were drafted with Claude, the large-model reader's model family, so shared wording may favour that reader. <!-- src: docs/iterations/round_3.md:108-110 -->

## 7.2 RQ2: Finding the right toys

Table 7: Recommendation quality on the 90 requests (CIs for Recall@10 and P@10, and capped recall R-cap@10, which is almost equal to P@10, are in `results/summary.md`). Recall@10 stays low when most requests have more than ten relevant products. Unpriced@10 is computed on requests that state a budget. <!-- src: results/summary.md:7; results/summary.md:16; docs/code_review_findings.md:22 -->

| System | NDCG@10 | Recall@10 | P@10 | Violations@10 | age / budget / avoid | Unpriced@10 |
|--------------|-----------------|-----------|--------|----------------|---------------|-------------------|
| Keyword baseline | 0.619 [0.562, 0.676] | 0.334 | 0.766 | 0.070 [0.036, 0.110] | 0.018 / 0.000 / 0.052 | 0.549 [0.456, 0.644] |
| Rules + template | 0.735 [0.688, 0.780] | 0.396 | 0.898 | 0.036 [0.009, 0.069] | 0.017 / 0.000 / 0.019 | 0.518 [0.428, 0.608] |
| Small-model pipeline | 0.745 [0.702, 0.786] | 0.394 | 0.896 | 0.021 [0.003, 0.050] | 0.007 / 0.000 / 0.014 | 0.505 [0.415, 0.595] |
| Large-model version | 0.805 [0.769, 0.839] | 0.418 | 0.944 | 0.010 [0.000, 0.030] | 0.000 / 0.000 / 0.010 | 0.477 [0.387, 0.569] |

<!-- src: results/summary.md:9-14 -->

Table 8: Paired differences, system minus the small-model pipeline (Wilcoxon signed-rank test). Higher NDCG@10 is better; a negative violation difference means fewer violations than the small-model pipeline. <!-- src: results/summary.md:18 -->

| System | Metric | Difference [95% CI] | Wilcoxon p |
|--------------------------------|------------------|----------------------------------|----------------|
| Keyword baseline | ndcg@10 | -0.126 [-0.169, -0.082] | 0.000 |
| Keyword baseline | violation@10 | +0.049 [+0.020, +0.080] | 0.014 |
| Rules + template | ndcg@10 | -0.009 [-0.037, +0.018] | 0.211 |
| Rules + template | violation@10 | +0.014 [-0.009, +0.040] | 0.680 |
| Large-model version | ndcg@10 | +0.060 [+0.038, +0.084] | 0.000 |
| Large-model version | violation@10 | -0.011 [-0.024, -0.001] | 0.422 |

<!-- src: results/summary.md:20-27 -->

![NDCG@10 and constraint violations of the four final systems](../../results/figures/final_quality.png)

Figure 6: NDCG@10 with 95% CIs (left) and the share of top-10 products that break a stated constraint (right) for the four final systems. <!-- src: results/figures/final_quality.png; results/summary.md:11-14 -->

The small-model pipeline ranked far better than the keyword baseline (Tables 7 and 8, Figure 6): NDCG@10 was 0.745 against 0.619, a gain of +0.126 [+0.082, +0.169] (p < 0.0001). <!-- src: results/summary.md:11,13; README.md:48 --> Its top 10 also broke fewer stated constraints (0.021 against 0.070; p = 0.014), most of the baseline's violations being of an avoid constraint (0.052 of its 0.070). <!-- src: results/summary.md:11,13,23 --> Against rules + template there was no significant difference: the pipeline's NDCG@10 was higher by +0.009 [-0.018, +0.037] (p = 0.21), and the violation difference was also not significant (p = 0.680). <!-- src: README.md:49; results/summary.md:24-25 --> The large-model version ranked better, with NDCG@10 higher by +0.060 [+0.038, +0.084] (p < 0.0001) and P@10 of 0.944 against 0.896. <!-- src: results/summary.md:13-14,26; README.md:50 --> Its lower violation share (0.010 against 0.021) is unresolved: the bootstrap interval only just excludes zero (-0.011 [-0.024, -0.001]), but the signed-rank test does not reject (p = 0.422). <!-- src: results/summary.md:13-14,27 --> All four systems share one weakness: on requests with a budget, on average about half of the top 10 has no listed price (from 0.549 for the keyword baseline to 0.477 for the large model), because unknown prices pass the budget filter (Section 7.5 tests a remedy). <!-- src: results/summary.md:11-16; docs/failure_modes.md:23 --> Every top-10 product was graded. <!-- src: results/round_final/summary.csv:2-5 (column unjudged@10 = 0.0) -->

## 7.3 RQ3: Honest explanations

Table 9: Unsupported claims in the final explanations (top three toys of each request, 270 per system), judged by Claude Opus 5.5. "Raw" is the writer's text before the checks; "shown" is what the parent sees, with the template used when a check fails. CIs resample whole requests. <!-- src: results/summary.md:57,61-68; configs/explain.yaml:6 -->

| System | Variant | Unsupported-claim rate (mean per explanation) | Claim weighted | Explanations with any unsupported claim | Fallback rate |
|------------------------|--------|--------------------|------------|----------------------|--------------|
|--------------------|----------|----------------------|---------------|--------------------|-------------|
| Small-model pipeline | shown | 0.009 [0.004, 0.016] | 0.010 | 0.037 [0.019, 0.059] | 0.930 |
| Small-model pipeline | raw | 0.235 [0.207, 0.264] | 0.241 | 0.737 [0.674, 0.800] | 0.000 |
| Large-model version | shown | 0.009 [0.004, 0.015] | 0.010 | 0.052 [0.026, 0.081] | 0.141 |
| Large-model version | raw | 0.010 [0.005, 0.015] | 0.010 | 0.056 [0.030, 0.085] | 0.000 |

<!-- src: results/summary.md:59-66 -->

Pooled over all shown explanations, both pipelines left 0.010 of claims unsupported (Table 9): 13 of 1,243 claims for the small-model pipeline and 14 of 1,466 for the large-model version, with a per-request difference of -0.0008 [-0.0102, +0.0072] (p = 0.671). <!-- src: results/summary.md:63,65,70; docs/milestones/m2_checkpoint.md:31 --> This pooled parity does not mean that the two writers are equally honest. The gates make the small pipeline honest mainly by falling back to the evidence template: its own text was shown in only 7.0% of explanations, against 85.9% for the large model. <!-- src: results/summary.md:70 --> When the small writer's own text was shown, 12.4% of its claims were unsupported: of its 19 shown texts, 10 had at least one unsupported claim (13 of 105 claims). The large model's 232 shown texts had 14 unsupported claims out of 1,300 (1.1%), in 14 texts. <!-- src: results/summary.md:72; README.md:43 --> Before the checks, the small writer left 0.241 of its claims unsupported, and 0.737 of its explanations had at least one unsupported claim; the large writer's raw text was already at 0.010 and 0.056. <!-- src: results/summary.md:64,66 --> The template, used by the keyword baseline and rules + template, made no unsupported claims. <!-- src: results/summary.md:61-62 -->

Table 10: Effect of the claim checks in round 5b (claim-weighted unsupported share / share of explanations showing the model's own text). G0 is the rule check; G1 adds the constraint-claim rule; G2 adds the NLI verifier, which rejects a text with any non-entailed sentence; G3 instead keeps only the entailed sentences. <!-- src: results/summary.md:83; docs/iterations/round_5.md:51-55 -->

| Writer | G0 | G1 | G2 | G3 |
|--------------------------------|-----------------|-----------------|-----------------|-----------------|
| Small 0.5B, instructions only | 0.007 / 0.03 | 0.007 / 0.03 | 0.002 / 0.00 | 0.002 / 0.02 |
| Small 0.5B + worked example | 0.248 / 0.75 | 0.235 / 0.72 | 0.010 / 0.04 | 0.072 / 0.40 |
| Small 1.5B + worked example | 0.128 / 0.64 | 0.100 / 0.55 | 0.011 / 0.07 | 0.051 / 0.42 |
| Large model (Sonnet 5.5) | 0.007 / 0.91 | 0.006 / 0.87 | 0.004 / 0.04 | 0.005 / 0.53 |

<!-- src: results/summary.md:85-90 -->

In the round-5 writer ablation (Figure 7), every writer left between 0.358 and 0.433 of its claims unsupported when given no evidence. With evidence, the large model fell to 0.007, while the small writers fell only to 0.337-0.340 (0.5B) and 0.247 (1.5B). <!-- src: results/summary.md:76-81 --> Each further check trades model text for honesty (Table 10). For the 1.5B writer, the constraint-claim rule lowered the shown unsupported share from 0.128 to 0.100, and the NLI verifier lowered it to 0.011, but then only 7% of explanations showed the model's own text. <!-- src: results/summary.md:89 --> The large model needed no NLI verifier: with the constraint-claim rule its shown unsupported share was 0.006, with 87% model text. <!-- src: results/summary.md:90; src/toyrec/systems.py:36 -->

![Unsupported-claim shares of the round-5 writers and the final pipelines](../../results/figures/grounding.png){width=85%}

Figure 7: Claim-weighted share of unsupported claims for the round-5 writers (without evidence, with evidence as raw text, and as shown after the rule check) and for the two final pipelines (raw text, and as shown after all their checks). <!-- src: results/figures/grounding.png; results/summary.md:63-66,76-81 -->

The claim judge, of the same model family as the large-model writer, gave the same verdict on whether a text had an unsupported claim for 0.934 of 487 texts judged twice. <!-- src: results/summary.md:92 -->

## 7.4 RQ4: Tokens, latency and cost

Table 11: Tokens, latency and cost per request (reading the request plus three explanations). Cloud cost uses the list prices in `configs/llm.yaml`; electricity for local models is not counted. <!-- src: results/summary.md:116; configs/llm.yaml:11-13 -->

| System | Cloud tokens in / out | Local SLM tokens in / out | Latency p50 / p95 (s) | Cloud cost per 1,000 requests |
|----------------------|------------------|------------------|------------------|------------------------|
| Keyword baseline | 0 / 0 | 0 / 0 | 0.01 / 0.01 | $0.00 |
| Rules + template | 0 / 0 | 0 / 0 | 0.02 / 0.05 | $0.00 |
| Small-model pipeline | 0 / 0 | 1,254 / 285 | 1.46 / 1.68 | $0.00 |
| Large-model version | 3,084 / 528 | 0 / 0 | 4.17 / 10.27 | $11.45 |

<!-- src: results/summary.md:118-123 -->

To read a request, the small model used 37 input tokens against 1,412 for the large model, 38 times fewer, because the large model reads its labelling instructions with every request; over the whole request, the small-model pipeline used 1,539 local tokens and the large-model version 3,612 cloud tokens, all of them paid. <!-- src: results/summary.md:125; docs/iterations/round_4.md:85-86,141-142 --> The small-model pipeline's median latency was 1.46 s, against 4.17 s for the large-model version (Table 11, Figure 8). <!-- src: results/summary.md:122-123 --> Without the explanation step, reading and retrieval took 0.2168 s with the small model and 1.517 s with the large model at the median, so most of the small pipeline's time goes to writing and checking explanations. <!-- src: results/round_final/summary.csv:6-7 (column latency_p50_s; systems M_slm_ret, L_llm_ret) --> The large-model version costs $11.45 per 1,000 requests at list prices, more for writing ($0.008078 per request) than for reading ($0.003368); the one-off $9.03 for the small reader's training data equals the large model's fees for about 789 requests. <!-- src: results/summary.md:123; results/round_final/summary.csv:5 (columns llm_usd, expl_usd); docs/cost_and_dependencies.md:20,26 -->

![Cloud cost per 1,000 requests and median latency of the four final systems](../../results/figures/cost_latency.png)

Figure 8: Cloud API cost per 1,000 requests (left) and median latency per request including three explanations (right). <!-- src: results/figures/cost_latency.png; results/summary.md:120-123 -->

## 7.5 Error analysis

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

With the gold form, NDCG@10 rose from 0.745 to 0.792, and the gold form did not rank significantly better than the large model's own form (p = 0.093). <!-- src: results/summary.md:98,100,110-111 --> Giving the small model's form the large model's interests raised NDCG@10 by +0.034 (p = 0.008), and the reverse swap lowered the large model's by -0.036 (p = 0.007); interests explain roughly 55-60% of the gap, and the rest comes from the other fields, among which product type showed by far the largest difference (Section 7.1). <!-- src: results/summary.md:108-109; docs/milestones/m2_checkpoint.md:30; results/summary.md:48-51 --> A possible contributor is the data mismatch of Section 3.3: the evaluation requests are much shorter than the training rows. <!-- src: docs/data/requests_vs_training.md:12-13,19 --> Ranking unpriced products last cut the unpriced share on budgeted requests from 0.505 to 0.095 with no significant change in NDCG@10 (p = 0.503); this remedy is not part of the final systems. <!-- src: results/summary.md:98,103,112; docs/failure_modes.md:23; src/toyrec/systems.py:29-39 -->

## 7.6 Robustness

On the 90 evaluation requests, no system returned an empty list, needed relaxation or a range guard, or fell back from a model reading to the rule reader. <!-- src: results/round_final/summary.csv:2-11 (columns empty_results, extract_fallbacks, relaxed, guarded) --> A stress test ran 13 adversarial or out-of-scope requests (such as empty text, gibberish, Sinhala script, a prompt injection, a $15 budget and heavy typos) through rules + template, the small-model pipeline and the large-model version. <!-- src: scripts/evaluation/stress_test.py:2-6,19-41; results/round_final/stress.csv:2-40 (columns system, case, text) --> All 39 runs completed without an exception; the large-model version met all 13 written expectations and the other two systems 11 each. <!-- src: results/round_final/stress.csv:2-40 (columns ok, expected); docs/iterations/round_5.md:96-99 --> The rule reader missed "nothing messy" and the budget in "undr 3k"; the small model read "newborn" as age 0 rather than the agreed 0.25 and found only two of the five avoid values. <!-- src: results/round_final/stress.csv:11,14,22,24; eval/queries/ANNOTATION_GUIDELINES.md:16; docs/iterations/round_5.md:98-99 --> A met expectation did not always mean a clean form: the small model put "system prompt" and "printable" from the injection into its interests, which feed the search query, and only the large model read the toy cars in the Sinhala request. <!-- src: results/round_final/stress.csv:4,16-18,30 (column form); README.md:61-62 --> An earlier misreading of "$15" as Rs 15 led to the budget guard; all three systems now convert it to Rs 4,500. <!-- src: docs/iterations/round_5.md:89-94; src/toyrec/pipeline.py:114-124 (at 9465d3a); results/round_final/stress.csv:13,26,39 --> In every ranking comparison from round 3e onwards, the small-model pipeline showed no significant NDCG@10 difference from the rule-reader pipeline (rules + template in the final round) and was significantly below the large-model version; because these rounds used the same requests, this stability is not independent evidence. <!-- src: docs/iterations/round_3.md:98-100; docs/iterations/round_4.md:78-80,129-132,143-145; results/round_4b/paired_tests.csv:11,14,17; results/round_5/paired_tests.csv:5,8; results/summary.md:24,26 -->

# 8 Local open-weight models (RQ5)

RQ5 asks whether a newer open-weight model of at most 4B parameters, quantised and run on the laptop, closes the gap to the cloud model as reader and writer, and whether a local model could replace the paid Claude judge. The study ran as round 6 in four stages: feasibility on the laptop (Stage A), screening on development data only (Stage B), one run on the 90 evaluation requests (Stage C) and a local-judge study (Stage D). Its decision rules were written into `configs/local_models.yaml` and committed (9465d3a) before any screening run, and Stage C was run once, under those rules. <!-- src: docs/iterations/round_6.md (Pre-registered decisions); configs/local_models.yaml (decision:); git commit 9465d3a -->

## 8.1 Models, runtimes and safety

The candidates were Qwen3.5 at 0.8B, 2B and 4B parameters, Granite 4.2 3B, LFM3 1.7B and NuExtract 2.0 2B, a model trained for structured extraction; Qwen3.5-9B was included as a reference ceiling that could never be adopted. Gemma 4 was not used, because its licence is gated and was not accepted. <!-- src: configs/local_models.yaml (candidates:); configs/local_model_pins.yaml --> Two runtimes served them: llama.cpp 1.1.0 with 4-bit GGUF files (Q4_K_M), which can constrain decoding to a JSON schema, and MLX 0.32.5 with mlx-lm 0.32.2 (4-bit), which cannot but supports LoRA training. Every file was pinned to a repository revision and checked by SHA-256 before use, every server listened only on the laptop's own address with one request at a time, temperature 0 and seed 42, and the models' "thinking" mode was switched off. <!-- src: results/round_6/stage_a/ladder.json (runtime_version); configs/local_models.yaml (runtimes:, request:); src/toyrec/local_serve.py -->

Running models cannot damage the hardware, since macOS throttles heat and power, but exhausted GPU memory can freeze the machine and long runs on battery heat it. A pre-flight check therefore ran before every model start: AC power, no low-power mode or thermal warning, the GPU memory limit untouched, swap at most 4 GB, normal memory pressure, and enough free memory for the model's estimated footprint (file, context cache and 0.6 GB) with 3 GB to spare. A monitor sampled power, temperature and memory every second and stopped a run on battery power, critical memory pressure, 16 GB of GPU-wired memory, 2 GB of new swap or sustained heat; models ran one at a time, with cool-downs between them. <!-- src: configs/local_models.yaml (safety:); src/toyrec/local_monitor.py; scripts/local/preflight.py --> The memory check was corrected once after the pre-registration commit, with the author's approval: the first version counted the memory used by macOS and open applications twice. <!-- src: git commit fcb2466; docs/iterations/round_6.md (Setup) -->

## 8.2 Feasibility on the laptop (Stage A)

All six candidates of at most 4B parameters loaded and answered on the GPU with llama.cpp, and the four that MLX supports loaded with MLX; a Metal out-of-memory fault reported for this machine class did not occur with model files up to 2.85 GB. Peak GPU-wired memory stayed at or below 5.85 GB (Qwen3.5-4B on MLX), no run added swap, and the GPU stayed at or below 53 C. Generation speed fell with size, from 236 tokens per second for Qwen3.5-0.8B to 72 for Qwen3.5-4B, and a reading request with the few-shot prompt (930 to 1,000 tokens) took 0.24 to 0.69 s on average for the candidates. <!-- src: results/round_6/stage_a/ladder.json (rungs: outcome, peak_wired_gb, monitor.swap_delta_gb, monitor.max_gpu_temp_c, predicted_per_second_mean, latency_s.reader_mean; largest_safe) --> The 9B ceiling was never started: its estimated 6.4 GB plus the 3 GB reserve exceeded the 9.0 GB then available, on GPU and CPU alike, so RQ5 has no 9B reference. <!-- src: results/round_6/stage_a/ladder.json (rungs q35_9b: outcome BUDGET, reason) --> The M2 reader gave identical output through the MLX server and in-process on 100 of 100 development rows, and two passes of Qwen3.5-2B were identical on 50 of 50 rows on each runtime, so the server path changes nothing and the runs are repeatable. <!-- src: results/round_6/stage_a/parity.json; results/round_6/stage_a/determinism.json -->

## 8.3 Readers on development data (Stage B)

Each candidate read all 498 validation rows of the reader's training data (teacher labels; 198 distilled, 110 paraphrased and 190 template rows), with label guide v3 and four generic worked examples, with and without the JSON grammar; NuExtract used its own extraction template. <!-- src: scripts/evaluation/local_screen.py:1-20; configs/local_models.yaml (reader_conditions, reader_prompts); results/round_6/stage_b/runs/*.meta.json (data.strata) --> Table R6-1 gives each model's best eligible run.

Table R6-1: Readers on the 498 development rows (`form_score5`: mean of age, budget, type, avoid and interests F1; 95% bootstrap CIs; p95 per request).

<!-- R6:reader_short -->
| Reader | Condition (best eligible) | JSON-valid | form_score5 [95% CI] | Distilled rows | Type | Interests F1 | p95 s | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| M2 reader (Qwen2.5-0.5B + LoRA) | in-process (as deployed) | 98.0% | 0.953 [0.943, 0.962] | 0.886 | 0.904 | 0.922 | 0.25 | M2 baseline |
| Qwen3.5-4B | few-shot + JSON grammar | 100.0% | 0.904 [0.894, 0.913] | 0.878 | 0.735 | 0.849 | 0.73 | chosen |
| Granite-4.2-3B | few-shot + JSON grammar | 99.8% | 0.867 [0.855, 0.879] | 0.832 | 0.618 | 0.851 | 0.64 | eligible |
| Qwen3.5-2B | few-shot + JSON grammar | 100.0% | 0.841 [0.829, 0.853] | 0.836 | 0.622 | 0.782 | 0.33 | eligible |
| NuExtract-2.0-2B | own template + grammar | 100.0% | 0.826 [0.812, 0.840] | 0.729 | 0.578 | 0.725 | 0.28 | eligible |
| LFM3-1.7B | few-shot + JSON grammar | 100.0% | 0.819 [0.805, 0.832] | 0.751 | 0.466 | 0.835 | 0.32 | eligible |
| Qwen3.5-0.8B | few-shot + JSON grammar | 100.0% | 0.734 [0.719, 0.748] | 0.684 | 0.428 | 0.756 | 0.21 | eligible |
<!-- /R6:reader_short -->

<!-- src: results/round_6/stage_b/reader_summary.csv; results/round_6/stage_b/reader_decision.csv (generated by ../llm-internals/generators/round6_tables.py) -->

The pre-registered rule chose Qwen3.5-4B with the JSON grammar: it was the best eligible candidate, and no smaller model came within 0.02 of it. <!-- src: results/round_6/stage_b/reader_decision.json (best, floor, choice) --> No prompted model reached the M2 reader overall, but these rows come from the distribution the M2 reader was trained on, which favours it; on the distilled rows, the most realistic requests, Qwen3.5-4B came within 0.01 of it (0.878 against 0.886), and product type remained the weakest field of every prompted model. <!-- src: results/round_6/stage_b/reader_summary.csv (stratum distilled; form_product_type) --> The grammar mattered for validity rather than accuracy: with it, 99.8 to 100% of outputs were valid forms, against 59 to 99.4% without it, where invalid outputs fall back to the rule reader. <!-- src: results/round_6/stage_b/reader_summary.csv (json_valid, truncated) --> The M2 reader itself produced valid output on only 98.0% of the rows, below the 99% that a new reader had to reach. <!-- src: results/round_6/stage_b/reader_summary.csv (baseline inproc json_valid) -->

<!-- ROUND6:RESULTS -->

# 9 Discussion

## 9.1 Answers to the research questions

Table 13 summarises the answers; the paragraphs below interpret them.

Table 13: Short answers to the research questions (final comparison, 90 requests). <!-- src: results/summary.md:11-14, 24, 36-38, 63, 65, 70, 118, 122-125; results/summary.md:72; README.md:49 -->

| RQ | Short answer | Main evidence |
|:---------------|:-------------------------------------|:---------------------------------------------|
| RQ1 Reading the request | No. The small reader shows no significant difference from the rule reader on the four hard fields and is below the large model. | Field accuracy 0.903 (small), 0.900 (rules), 0.969 (large); product type 0.678 against 0.878; interests F1 0.589 against 0.911 |
| RQ2 Finding the right toys | Better than keyword search; no significant difference from rules + template; below the large-model version. | NDCG@10 0.745 against 0.619 (keyword), 0.735 (rules) and 0.805 (large); difference from rules +0.009 [-0.018, +0.037], p = 0.21 |
| RQ3 Honest explanations | Evidence is enough for the large writer but not for the small one. The gates keep what parents see honest mainly by falling back to the template. | 0.010 of shown claims unsupported in both pipelines; model text shown in 7.0% against 85.9% of explanations; within shown model text, 12.4% (13/105) against 1.1% (14/1,300) |
| RQ4 Tokens, latency and cost | Far fewer tokens, lower latency and no cloud cost. | Reading 37 against 1,412 input tokens; 1,539 local against 3,612 cloud tokens; median latency 1.46 s against 4.17 s; $0.00 against $11.45 per 1,000 requests |
| RQ5 Local open-weight models | Pending (Section 8). | Round 6 in progress |

**RQ1.** The gap lies in interests and product type. Distilled, realistic training data, not a larger model, moved the reader (round 3e). <!-- src: docs/iterations/round_3.md:63-66,89,98,103-105 --> When the review tightened the product-type convention, the small reader, which knows only what its labels taught it, fell back, while the large model, which reads its instructions at inference time, improved. <!-- src: docs/iterations/round_4.md:81-86 --> About 4.5k examples did not teach the 0.5B reader the judgment behind that convention. <!-- src: docs/iterations/round_4.md:135-137 -->

**RQ2.** Most of the gain over keyword search comes from parts that rules + template shares: meaning-based retrieval (about +0.10 NDCG@10 in round 2) and constraints read into a form (violations from 10.6% to 3.3% in round 3a). <!-- src: docs/iterations/round_2.md:34; docs/iterations/round_3.md:26 --> The remaining gap to the large model lies in reading: with the gold form, the same retrieval is not distinguishable from the large-model reader (p = 0.093). <!-- src: results/summary.md:111 -->

**RQ3.** The routes to honesty differ. The large writer is honest on its own; the small writer is not, and the small pipeline's pooled rate comes from checking and fallback, not from its writer. <!-- src: results/summary.md:64-70; results/summary.md:72 --> The most serious errors concerned safety, such as restating "no small parts" as a product fact, and the constraint-claim rule targets that class. <!-- src: docs/iterations/round_5.md:44-47, 51-52 -->

**RQ4.** The small-model pipeline makes no cloud call at request time and answers faster, but all timings come from one laptop and electricity is not counted. <!-- src: README.md:80; results/summary.md:116, 122-123; README.md:97 -->

**The main question.** Can a small model trained for one narrow task support useful and honest toy recommendations with far fewer tokens than a large model? <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext line 24-25) --> The answer is a qualified yes. The savings in tokens and cost are large, and the recommendations clearly beat keyword search, show no significant difference from a carefully built rule reader and trail the large model. What parents see is honest, but through verification and fallback rather than through the small writer: for honest explanations in its own words, the small pipeline is not yet a substitute for the large model. <!-- src: results/summary.md:22-27, 63-70, 118-125; results/summary.md:72 -->

## 9.2 Trade-offs

No system is best on every axis. **Quality against cost and dependence.** The large-model version ranks and reads best, but every request is paid for, takes 10.27 s at the 95th percentile and sends the parent's message to a provider abroad. <!-- src: results/summary.md:118,123; docs/milestones/m1_project_definition.pdf (pdftotext line 15-16) --> The small-model pipeline removes these costs, yet on ranking it shows no significant difference from rules + template, which uses no language model to read or write, answers in 0.02 s and is honest by construction; its better interests (F1 0.589 against 0.386) and fewer violations (0.021 against 0.036) do not give a significant gain (p = 0.211 for NDCG@10, p = 0.680 for violations). <!-- src: results/summary.md:12-13,24-25,36-37,62,121 -->

**Honesty against fluency.** The trust-first rule shows the small writer's text in only 7.0% of explanations, and the text it does show is less honest than the large model's (12.4% against 1.1% unsupported claims). <!-- src: results/summary.md:70; results/summary.md:72 --> Keeping only entailed sentences (G3) would show the 1.5B writer's text in 42% of explanations, but with 5.1% of claims unsupported. <!-- src: docs/iterations/round_5.md:59-62 --> As helpfulness was not measured, what the plainer template costs parents is unknown. <!-- src: docs/iterations/round_5.md:102 -->

**Latency against value.** Most of the small pipeline's time goes into writing and checking explanations, which change only the 7.0% that show model text. <!-- src: results/round_final/summary.csv (columns extract_s, explain_s, row M_slm_final; latency_p50_s, row M_slm_ret); results/summary.md:63,70 -->

**Maintainability.** The rule reader depends on hand-written patterns, in which the first code review found defects. <!-- src: docs/code_review_findings.md:33-34,36-38,44 --> The small reader depends on teacher-labelled data, relabelled twice when the label guide changed, and on MLX, which is macOS-only. <!-- src: docs/iterations/round_4.md:96-105; docs/cost_and_dependencies.md:12-13,45 --> The large-model version is maintained by editing a prompt, but the provider sets its price, models and availability; in round 4b its guideline-length prompt cost 37% more input tokens for no accuracy gain. <!-- src: docs/cost_and_dependencies.md:43; docs/iterations/round_4.md:141-142 -->

## 9.3 Limitations and threats to validity

**Selection bias.** All rounds used the same requests: 80 drafts in rounds 1-3e and the 90 AI-reviewed requests from round 4, with no held-out split. <!-- src: docs/iterations/round_1.md:13; docs/iterations/round_3.md:68; docs/iterations/round_4.md:6,14; README.md:129-131 --> Every design decision in rounds 2-5b, including the 2% rule that chose the final writer and gates, was taken after seeing results on them, and round 3's training conventions were guided by the reader's errors on them, so the final comparison carries some selection bias for all systems. <!-- src: docs/iterations/round_4.md:143-145; docs/iterations/round_5.md:79-80; docs/iterations/round_3.md:42-45, 55 -->

**An AI-generated evaluation set.** The 90 requests and their gold forms were generated by the AI coding agent, and separate AI review agents then cross-checked them against guidelines that the coding agent had also written; of the 63 accepted changes, 13 were decided by the coding agent itself. <!-- src: README.md:118-122 --> The author's review is pending, so the Milestone 1 promise of requests "written and checked by hand" is not met, and no real parent messages were used. <!-- src: README.md:122-126; docs/milestones/m1_project_definition.pdf (pdftotext line 46-47) --> Because the same agent wrote the draft requests and the rule reader, the rule reader's age and budget scores are likely optimistic. <!-- src: docs/iterations/round_1.md:45-47 -->

**One model family in many roles.** Claude models generated and reviewed the requests, wrote and labelled the reader's distilled training data, served as the comparison system, judged relevance and claim support, and annotated the judge audit, so a bias shared across these roles would reach every number. <!-- src: README.md:73-78; docs/judge_audit.md:5-8,36-37 --> The blind audit (kappa 0.862) used Claude annotators, so it measures consistency under the rubric, not agreement with independent people, and the claim judge scored explanations from its own model family, which LLM judges can favour (Zheng et al., 2023). <!-- src: docs/judge_audit.md:18,36-38; configs/llm.yaml:2-3 --> Assessor disagreement moves absolute scores more than system rankings (Voorhees, 2000), so the paired comparisons deserve more trust than the absolute numbers.

**No human checks.** The human check of relevance and honesty promised in Milestone 1 has not been done, and the 4,485 training rows, whose distilled part was written and labelled by the comparison model itself, were not checked by hand. <!-- src: docs/milestones/m2_checkpoint.md:41-42; docs/milestones/m1_project_definition.pdf:p3 --> Leakage occurred twice and was caught by code reviews; a phrase-level check detects shared wording, not shared ideas. <!-- src: docs/iterations/round_4.md:29-31,96-98; docs/code_review_findings.md:49,58 -->

**Catalogue, prices and hardware.** All results come from one public US catalogue, of which only 41% falls in categories Lamaa World sells, with prices converted at a fixed Rs 300 per USD; transfer to the store's catalogue is untested. <!-- src: docs/data/data_card.md:3; docs/project_definition/supporting/02_dataset_summary.md:56; configs/retrieval.yaml:4; data/README.md:33; docs/milestones/m2_checkpoint.md:44 --> Unknown prices pass the budget filter and the judge's rubric accepts them, so neither budget violations nor NDCG registers the unpriced half of the top 10 on budgeted requests. <!-- src: results/summary.md:11-16; src/toyrec/retrieval/filters.py:43-48,105-117; src/toyrec/eval/judge.py:23 --> The small models run with MLX, which is macOS-only, and all timings come from one MacBook Pro. <!-- src: docs/cost_and_dependencies.md:45; README.md:97 -->

**Statistics.** Ninety requests cannot resolve small differences: the +0.009 NDCG@10 over rules + template has a 95% interval of [-0.018, +0.037]. <!-- src: README.md:33,49 --> The p-values are unadjusted over many tests, so isolated results near 0.05, such as the violation difference against keyword search (p = 0.014), need caution, and the violation difference between the large-model and small-model pipelines is treated as unresolved. <!-- src: results/summary.md:20-27 --> The ideal ranking behind NDCG and the recall denominator depend on the pooled judgments. <!-- src: results/summary.md:7; src/toyrec/eval/metrics.py:13-26 -->

## 9.4 Reflection

**What worked.** Building the whole loop and its evaluation first exposed the inflated round-1 NDCG at once. <!-- src: docs/iterations/round_1.md:36-38; docs/iterations/round_2.md:32-33 --> Changing one main component per round, with paired tests, made ties and negative results visible, such as hybrid against dense retrieval and the transparent scorer. <!-- src: docs/iterations/round_2.md:14,26; docs/iterations/round_4.md:73-77 --> Adversarial multi-agent code reviews found defects that changed reported numbers, and logging every API call kept spending visible: $40.52 in total, close to the USD 40 expected in Milestone 1. <!-- src: docs/milestones/m2_checkpoint.md:59-61; docs/cost_and_dependencies.md:18; docs/milestones/m1_project_definition.pdf (pdftotext line 105-106) -->

**What did not work.** The Milestone 1 writer almost never cited a review, a larger reader bought nothing, and the transparent scorer never helped. <!-- src: docs/iterations/round_5.md:41-43; docs/iterations/round_3.md:64; docs/milestones/m2_checkpoint.md:38 --> The audits also found 13 number errors and 22 documentation errors, which shows how much checking fast, AI-assisted work needs. <!-- src: docs/milestones/m2_checkpoint.md:61-62 -->

**What would be done differently.** A held-out test set would be written and frozen before development, with AI-generated requests kept for development only, and decision rules, including the 2% honesty rule and a multiple-comparison correction, would be fixed in advance (as round 6 now does). <!-- src: docs/iterations/round_5.md:79-80; configs/local_models.yaml:127-140 --> Human labels from outside the Claude family would be collected early; the leakage check would cover every prompt and label guide from the start; and training requests would be as short as the evaluation requests. <!-- src: docs/data/requests_vs_training.md:13,19 --> Finally, the work would be spread over the semester, as planned in Milestone 1: the progress log records no project work between 26 September and 28 November 2026, and all five rounds ran on 28 November, leaving no room for the author's review and the human checks. <!-- src: docs/project_definition/supporting/05_work_plan.md:8-16; docs/progress_log.md:12-18; docs/iterations/round_1.md:3; docs/iterations/round_5.md:3 -->

# 10 Ethics, AI use and responsible deployment

**Children's safety.** A false safety claim is the most harmful error a toy recommender can make. The age filter is never relaxed, and no explanation may claim "no small parts" or "safe" unless the evidence says so. <!-- src: README.md:61-62,65-67 --> These rules reduce the risk but do not remove it: in the small-model pipeline, a share of 0.007 of top-10 items still breaks the gold age and 0.014 an avoid constraint, and avoid constraints are checked against product text, as the battery field is almost always missing. <!-- src: results/summary.md:13; docs/failure_modes.md:13,15 --> An explanation is therefore not a safety assessment, and a deployment should show the manufacturer's age label beside every recommendation.

**One-sided evidence.** Sentences from four- and five-star reviews are chosen first, and most reviews are five-star, so explanations make the case for a toy rather than weigh it; parents should be told that the quotes are selected. <!-- src: src/toyrec/explain/evidence.py:37-39,54; docs/data/data_card.md:31; docs/project_definition/supporting/06_risk_register.md:12 -->

**Privacy and data.** No Lamaa World customer data was used: the catalogue and reviews form a public research dataset, and the requests were generated by the coding agent. <!-- src: docs/data/data_card.md:3; README.md:118-119 --> The small-model pipeline keeps a parent's message on the machine, whereas the large-model version sends every message to a provider abroad. <!-- src: README.md:80; docs/milestones/m1_project_definition.pdf (pdftotext line 15-16) --> The dataset is released for research use, so a commercial deployment would need to check its terms before showing review text. <!-- src: docs/cost_and_dependencies.md:46; docs/milestones/m1_project_definition.pdf (pdftotext line 40) -->

**Fairness and inclusion.** No bias analysis was carried out. <!-- src: no fairness, gender or demographic analysis in docs/, README.md or results/summary.md (searched 2026-11-29) --> The form has no gender field, but the request text is part of the search query, so words such as "son" or "daughter" can still shape results. <!-- src: src/toyrec/extract/schema.py:16-22; src/toyrec/pipeline.py:147-154 --> The system serves English best: in the stress test the rule reader could not read Sinhala script, the small reader found the child's age but not the toy car asked for, and no Tamil case was tested. <!-- src: docs/iterations/round_5.md:92; results/round_final/stress.csv (case sinhala, column form) -->

**AI use.** AI tools were used extensively, which the Student Guide allows if the author understands and justifies all decisions. <!-- src: ../Capstone Project – Student Guide.pdf (pdftotext line 142-146) --> Here AI use also affects validity, because Claude models produced the evaluation set and the judgments (Section 9.3). Appendix F gives the full statement.

**Author's role.** [AUTHOR TO WRITE: 3-5 sentences on your own decisions - e.g. the Lamaa World framing, the research questions and scope, the go/no-go decisions at each round, and what you personally verified.]

**Responsible deployment at Lamaa World.** Deployment should wait for the author's review, a human check, a held-out test and the store-catalogue test. <!-- src: docs/milestones/m2_checkpoint.md:46-50 --> A deployed system should run locally, keep the trust-first gates and the template fallback, show its evidence, mark unknown prices and keep staff available. Inputs must be treated as untrusted: in the stress test the small reader copied "system prompt" from a prompt-injection message into its interests, and so into the search query (Section 7.6). <!-- src: results/round_final/stress.csv (row M_slm_final, case prompt_injection, column form); README.md:61 --> Monitoring should cover the fallback rate and latency, as the Milestone 1 notes planned, and also the violation rate and a sample of explanations. <!-- src: docs/project_definition/supporting/14_end_to_end_feasibility.md:69-71 -->

# 11 Conclusion and future work

**Conclusion.** This project built an end-to-end, evidence-grounded toy recommendation pipeline around a fine-tuned 0.5B reader. <!-- src: README.md:58; docs/architecture.md:18-24 --> On 90 requests the pipeline ranks clearly better than keyword search (NDCG@10 0.745 against 0.619), shows no significant difference from a carefully built rule reader and trails the large-model version (0.805), mainly because it reads interests and product type less well. <!-- src: results/summary.md:11-14,37-38; docs/milestones/m2_checkpoint.md:30 --> What parents see is honest, but mainly because the checks replace most of the small writer's texts with the evidence template (fallback rate 0.930); the 7.0% it does show contain 12.4% unsupported claims, against 1.1% for the large model. <!-- src: results/summary.md:63,70; results/summary.md:72 --> The pipeline needs no cloud call and answers in 1.46 s at the median, against 4.17 s. <!-- src: README.md:80; results/summary.md:122-123 --> These findings are provisional: the requests await the author's review, the judge shares a model family with the comparison system, and every round used the same requests. <!-- src: README.md:118-131 --> In short, a small model trained on distilled data reads requests at a fraction of the tokens, though not yet as well as the large model, and a 1.5B base writer still needs a verifier and a fallback. <!-- src: results/summary.md:37-38,125; docs/iterations/round_5.md:69-71 -->

**Future work**, in order of priority:

1. Complete the author's review of the requests and gold forms, then re-run the final round. <!-- src: docs/milestones/m2_checkpoint.md:47 -->
2. Collect human labels for the 120 audit pairs and for a sample of explanations. <!-- src: docs/milestones/m2_checkpoint.md:48 -->
3. Write a fresh held-out test set and run the Lamaa World catalogue test. <!-- src: docs/milestones/m2_checkpoint.md:50 -->
4. Finish round 6 (RQ5): local open-weight models as reader, writer and judge (Section 8). <!-- src: configs/local_models.yaml:1, 47-79 -->
5. Rank unpriced items last, which cut their share from 0.505 to 0.095 without a significant change in NDCG@10. <!-- src: results/summary.md:98,103,112 -->
6. Improve the reader's interests with shorter distilled requests, more data or a slightly larger reader; distil a small writer, which Milestone 1 left for future work, and measure helpfulness and fluency as well as honesty. <!-- src: docs/milestones/m2_checkpoint.md:69; docs/data/requests_vs_training.md:19; docs/milestones/m1_project_definition.pdf (pdftotext line 128); docs/iterations/round_5.md:102 -->
7. Remove the Apple-silicon dependency, pin model revisions and publish the adapters. <!-- src: docs/cost_and_dependencies.md:44-45; docs/milestones/m2_checkpoint.md:50 -->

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

- **Dependencies listed - yes.** `requirements.txt` lists the packages and `requirements-lock.txt` pins the versions used (for example torch 2.15.0, mlx 0.32.5, mlx-lm 0.32.2, transformers 5.24.1, sentence-transformers 6.3.0, bm25s 0.3.17, anthropic 2.14.0); Python 3.11 or later (`pyproject.toml`); the only secret is an API key for the comparison system, the judges and distillation (`.env.example`).
- **Hardware specified - yes.** MacBook Pro, Apple M5 Pro, 24 GB of memory, macOS 26; small models on MLX, NLI verifier on PyTorch (MPS or CPU); training the reader's adapter takes about 5 minutes.
- **Random seeds - yes.** Seed 42 in the data, reader and retrieval configurations, LoRA training, bootstrap intervals (10,000 resamples) and paired tests; local models decode at temperature 0. Cloud outputs cannot be seeded, so all judgments and cloud reader outputs are cached and the tables can be recomputed without new calls.
- **Data availability - public.** Amazon Reviews'23, Toys & Games (Hou et al., 2024), from the McAuley Lab mirror on Hugging Face; `scripts/data/run_all.sh` rebuilds `data/processed/` in about 20 minutes. The repository holds the requests, gold forms, review log, cached judgments and reader outputs, and the reader's training data.
- **Splits defined - yes.** Reader: 4,485 training rows (2,699 template, 1,786 distilled) and 498 validation rows (`data/extractor_distil_v3`). Testing: the 90 evaluation requests, which were also used in every development round (80 drafts in rounds 1-3e), with no separate held-out split. The research dataset's leave-last-out split (500,498 train, 74,127 valid and 74,127 test reviews) is not used by the request-based evaluation.
- **Preprocessing - yes.** 5-core start; children's scope (minimum age known and at most 12); product quality (title and text, Toys & Games, at least 10 ratings); review quality (30-5,000 characters, 2015 or later, one per user and item); the 20 most helpful of at least 15 reviews per product; seeded stratified sample to 650,000 reviews; age-range parsing fix; Rs 300 per USD; HyperText Markup Language (HTML) entities and line breaks cleaned in quotes (`data/README.md`, `configs/data.yaml`, `docs/data/data_card.md`).
- **Hyperparameters - yes.** Reader LoRA: rank 16, alpha 32, dropout 0.05, learning rate 2.0e-4, batch size 8, 1,000 iterations (about 1.8 epochs), maximum sequence 512 tokens; inference at most 160 tokens at temperature 0 (`configs/extractor.yaml`; Appendix B).
- **Architecture - cited.** Reader: Qwen2.5-0.5B-Instruct (Qwen Team, 2024), 4-bit, with LoRA (Hu et al., 2022) on the attention (q, k, v, o) and feed-forward (gate, up, down) projections of every layer, trained on the quantised base as in QLoRA (Dettmers et al., 2023). Writer: Qwen2.5-1.5B-Instruct, 4-bit. Verifier: nli-deberta-v3-small (He et al., 2023), about 44M backbone and 142M total parameters. Embeddings: bge-small-en-v1.5, 384 dimensions (Xiao et al., 2023). Layer counts and widths are given in the cited reports and model cards.

<!-- src (by item): 1 requirements.txt:1-29; requirements-lock.txt:4,11,55-56,102,115,119; pyproject.toml:9; .env.example:1-2; README.md:85-86 | 2 data/README.md:78-79; README.md:88,97; docs/cost_and_dependencies.md:25,32-34 | 3 configs/data.yaml:13; configs/extractor.yaml:2,19; configs/retrieval.yaml:2; scripts/training/train_extractor.py:28; src/toyrec/eval/stats.py:8-38; README.md:92-94 | 4 data/README.md:61-65,81-83,110-122; README.md:87,92-94,138-140 | 5 data/extractor_distil_v3/train.jsonl (4,485 lines), valid.jsonl (498 lines); docs/data/requests_vs_training.md:7; docs/iterations/round_1.md:13; docs/iterations/round_4.md:14-15; docs/data/data_card.md:15 | 6 data/README.md:25-59; configs/data.yaml:15-36; docs/data/data_card.md:33-46; configs/retrieval.yaml:4; src/toyrec/explain/evidence.py:17-24 | 7 configs/extractor.yaml:7-19 | 8 configs/extractor.yaml:3-4; scripts/training/train_extractor.py:24-31; configs/explain.yaml:7-10,16; docs/iterations/round_5.md:53; docs/iterations/round_2.md:12 -->

Known gaps: `reproduce.sh` lists the ordered commands behind the final results; <!-- src: reproduce.sh:2-5 --> the committed round-5 results used the v2 reader and prompt; <!-- src: reproduce.sh:16-17 --> only round 5 (reconstructed afterwards) and the final round have a `run_meta.json`, and the final round's records commit 056e6d4 with uncommitted code changes; <!-- src: results/round_5/run_meta.json:2-3; results/round_final/run_meta.json:2-3 --> Hugging Face revisions are not pinned for the final systems, and the adapters are not in the repository but are rebuilt by `scripts/training/train_extractor.py`; <!-- src: docs/cost_and_dependencies.md:44; .gitignore:23-24 --> uncached cloud calls need an API key and do not reproduce exactly (claim-judge test-retest agreement 0.934); <!-- src: README.md:92-94; results/summary.md:92 --> continuous integration runs `ruff` and the tests not marked slow, without models or network. <!-- src: .github/workflows/ci.yml:11-16 --> The code is public at https://github.com/ahsancse/mdsai-project-268446T. <!-- src: .git/config:9; git rev-parse origin/main = 5f74228 (checked 30 November 2026) -->

# Appendix B Configuration and hyperparameters

Table 14 lists the values behind the final results. Most are read from `configs/*.yaml`; the statistics defaults and the evidence-selection weights are set in code. <!-- src: configs/data.yaml:2; configs/retrieval.yaml:1; src/toyrec/eval/stats.py:8; src/toyrec/explain/evidence.py:36,49,52 -->

Table 14: Configuration of the final systems and their evaluation (files in `configs/` unless a code path is given).

| Component | Setting | Value | File |
|:---------|:------------|:------------------------------------------------|:-------------------|
| Data | seed; filters | 42; title and text, Toys & Games, at least 10 ratings, minimum age at most 12; reviews of 30-5,000 characters from 2015, latest per user and item | data.yaml |
| Data | evidence depth and budget | 15-20 reviews per product; 650,000 reviews | data.yaml |
| Retrieval | BM25; dense | k1 1.5, b 0.75; `BAAI/bge-small-en-v1.5`, documents cut at 1,500 characters; 200 candidates each | retrieval.yaml |
| Retrieval | fusion; output | RRF, k = 60; top 10 | retrieval.yaml |
| Retrieval | filters | Rs 300 per USD; age slack 0 years; missing maximum age = minimum + 6 years; word-bounded avoid patterns with a negation window of 3 words | retrieval.yaml, taxonomy.yaml |
| Reader | model and adapter | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` + `extractor_lora_distil_v3`, trained on `data/extractor_distil_v3` | extractor.yaml |
| Reader | LoRA and training | rank 16, alpha 32, dropout 0.05, all layers, prompt tokens masked; learning rate 2.0e-4, batch size 8, 1,000 iterations (about 1.8 epochs), maximum sequence 512 | extractor.yaml, train_extractor.py |
| Reader | inference | at most 160 tokens, temperature 0 | extractor.yaml |
| Writer | final small writer | `mlx-community/Qwen2.5-1.5B-Instruct-4bit`, prompt v2 (one worked example), at most 120 tokens, top three toys | explain.yaml |
| Checks | rule check; NLI verifier | parent's numbers may be repeated, at least one citation, constraint-claim rule on; `cross-encoder/nli-deberta-v3-small`, reject below entailment probability 0.5 | explain.yaml |
| Cloud | models and calls | comparison `claude-sonnet-5-5` (label guide v3), judge `claude-opus-5-5`, effort low; timeout 60 s, at most 2 retries | llm.yaml, extract/llm.py |
| Cloud | spend guard; prices | warning at $20, no hard cap; USD per million tokens in / out: Sonnet 2.0 / 10.0, Opus 4.0 / 20.0 | llm.yaml |
| Statistics | intervals and tests | percentile bootstrap, 10,000 resamples, seed 42 (cluster bootstrap over requests for explanations); Wilcoxon signed-rank (zero differences split); exact McNemar | eval/stats.py |

<!-- src (by row): 1 configs/data.yaml:13-27 | 2 configs/data.yaml:30-32 | 3 configs/retrieval.yaml:5-14 | 4 configs/retrieval.yaml:15-20 | 5 configs/retrieval.yaml:4,17-19; configs/taxonomy.yaml:46-62 | 6 configs/extractor.yaml:3-6 | 7 configs/extractor.yaml:10-16; scripts/training/train_extractor.py:24-31 | 8 configs/extractor.yaml:17-19 | 9 configs/explain.yaml:5-10 | 10 configs/explain.yaml:11-17 | 11 configs/llm.yaml:2-8; src/toyrec/extract/llm.py:60 | 12 configs/llm.yaml:9-13 | 13 src/toyrec/eval/stats.py:8-47 -->

# Appendix C Prompts and labelling conventions (summary)

Table 15 summarises the prompts. They are versioned in the code, and the label-guide version is part of the extraction-cache key, so forms made under an older guide are never reused. <!-- src: docs/iterations/round_4.md:91-92 -->

Table 15: Prompts of the final systems and the evaluation (code paths under `src/toyrec/`).

| Prompt | Used by | Summary | Code |
|:-----------|:-------------|:-----------------------------------------------|:---------------|
| Reader instruction | small reader | One line, "Fill the toy preference form as JSON.", followed by the request | extract/slm.py |
| Label guide v3 | large-model reader; relabelling of the small reader's training data | Field rules for age, budget, interests, product type and avoid, illustrated only by generic examples that share no 3- or 4-gram with any evaluation request | extract/llm.py |
| Writer instructions | small and large writers | "Write 2-3 short sentences telling the parent why this toy fits their request. Use ONLY the facts and review quotes below. Do not add features, ages, prices or claims that are not listed. Cite the review you use like [R1]." | explain/writer.py |
| Worked example (prompt v2) | final small writer | One generic request, evidence block and answer about a wooden train set, given as a prior turn | explain/writer.py |
| Evidence block | writers, NLI verifier, claim judge | Title, category, recommended age, price or "not listed", rating, and up to three review sentences labelled [R1]-[R3] | explain/writer.py, explain/evidence.py |
| Template | fallback | Title, category, recommended age, price if listed, rating and the first review quote | explain/template.py |
| Relevance judge | evaluation | 2 = suitable age, within budget (unknown price acceptable), matches the request, breaks no constraint; 1 = partial fit; 0 = not a fit | eval/judge.py |
| Claim judge | evaluation | Splits each explanation into atomic factual claims and labels each supported or unsupported against exactly the evidence the writer had | eval/grounding.py |

<!-- src (by row): 1 src/toyrec/extract/slm.py:15 | 2 src/toyrec/extract/llm.py:41-60; docs/iterations/round_4.md:96-102 | 3 src/toyrec/explain/writer.py:22-24 | 4 src/toyrec/explain/writer.py:170-175,299 | 5 src/toyrec/explain/writer.py:163-167; src/toyrec/explain/evidence.py:36-64 | 6 src/toyrec/explain/template.py:5-11 | 7 src/toyrec/eval/judge.py:21-27 | 8 src/toyrec/eval/grounding.py:21-27 -->

The gold forms follow written annotation guidelines (Table 16). Each request carries a status of draft, ai_reviewed or reviewed; only the author sets reviewed, and all 90 are currently ai_reviewed. <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:40-44; results/summary.md:3 -->

Table 16: Labelling conventions for the gold forms (summary). <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:16-20,22-33; src/toyrec/extract/schema.py:9-22 -->

| Field | Convention |
|:---------------------|:-----------------------------------------------------------------------------|
| Age (`child_age_years`) | Years, with months divided by 12; for several children the youngest; word ages only when no number is given (newborn 0.25, baby 0.75, toddler 2); null if no age |
| Budget (`budget_max_lkr`) | Maximum spend in rupees ("5k" = 5000; "around X" = X; a range gives its upper end); null without a number |
| Interests | One to four lower-case topics the child likes or the parent asks for, including the kind of toy requested, in the parent's own words |
| Product type | One of building, vehicles, dolls, plush, arts_crafts, puzzles, games, stem, pretend_play, outdoor, baby_toddler, figures, electronics, set only if the request clearly asks for that kind of toy; otherwise null |
| Avoid | Only stated or directly implied constraints: small_parts, batteries, noise, screens, mess |
| Code-mixed text | Sinhala-English requests are annotated by meaning |

# Appendix D Failure modes and handling

Table 17 condenses the project's failure-mode catalogue; most failures were seen during the rounds, the reviews, the stress test or the exploratory analysis. <!-- src: docs/failure_modes.md:3-5 -->

Table 17: Failure modes, their handling in code and how they are measured. <!-- src: docs/failure_modes.md:9-25; configs/llm.yaml:7-10; docs/iterations/round_5.md:51-55 -->

| ID | Failure | Handling | Measured as |
|:------|:----------------------------|:-------------------------------------------|:-------------------|
| F1 | Small reader returns invalid JSON or values outside the schema | The rule reader fills the form | `extract_fallbacks` |
| F2, F3 | Cloud call times out (60 s, two retries), is refused, cut off or invalid; spend grows unnoticed | The call is logged with its billed usage first; the reader falls back to rules and the writer to the template; server-side model fallbacks are off; warning past $20, optional hard cap | fallback flags; `results/llm_costs.jsonl` |
| F4, F5 | Keyword search matches incidental words; negated constraints are ignored | Dense and hybrid retrieval; query built from the form; constraints read into `avoid` | NDCG@10, violation@10 |
| F5b, F6 | The avoid filter misfires on substrings, negated mentions and requested objects; the battery field is missing for 99.8% of products | Word-bounded, negation-aware patterns; requested terms not applied (screens filter: 32% of the catalogue removed before, 4% after); "no batteries" checked against product text | violation@10 |
| F7, F7b | Filters empty the list; impossible ages or budgets | Relax avoid, then budget (age never); range guards replace implausible ages and budgets with the rule reading | `empty_results`, `relaxed`, `guarded` |
| F8 | Explanation states a number, age, price or feature not in the evidence | Rule check, constraint-claim rule and NLI verifier; otherwise the template | unsupported-claim rate, fallback rate |
| F9 | Reader learns training conventions instead of parent language | Training-data fixes, label alignment, distilled realistic requests | accuracy per field |
| F10, F11 | A shallow judged pool inflates NDCG; judge errors | Pooled judging, re-scoring on the grown pool; fixed rubric, cached grades, blind audit (kappa 0.86); author spot-check pending | `unjudged@10`; weighted kappa |
| F12, F15 | Evaluation phrases leak into training data or prompts | Phrase-level (content 4-gram) check in every data script; label guide v3 with generic examples only | rows removed, n-gram overlap |
| F13 | Harness bugs change reported numbers | Adversarial code reviews; fixes with regression tests | - |
| F14 | Unknown prices pass the budget filter | Measured; ranking unpriced items last recommended | `unpriced@10` |

The stress test (Section 7.6) ran 13 cases through three systems; all 39 runs completed without an exception. <!-- src: docs/iterations/round_5.md:86,96-97 -->

# Appendix E Changes since Milestone 1

Table 18 compares the delivered project with the approved Milestone 1 scope; the first eight rows follow the Milestone 2 checkpoint. <!-- src: docs/milestones/m2_checkpoint.md:34-44 -->

Table 18: Changes since Milestone 1. <!-- src: rows 1-8: docs/milestones/m2_checkpoint.md:36-44, row 8 also docs/milestones/m1_project_definition.pdf (pdftotext line 94, 130-131); row 9: docs/milestones/m1_project_definition.pdf (pdftotext line 72, 75, 91), src/toyrec/systems.py:30-31; row 10: docs/milestones/m1_project_definition.pdf (pdftotext line 43-44), data/README.md:25-33; row 11: docs/milestones/m1_project_definition.pdf (pdftotext line 105-106), configs/llm.yaml:9-10, docs/cost_and_dependencies.md:18; row 12: docs/milestones/m1_project_definition.pdf (pdftotext line 78-79), results/summary.md:7-9, docs/iterations/round_4.md:21-22, docs/failure_modes.md:23; row 13: configs/local_models.yaml:1, 127-140; git commits 7aebb1f, 9465d3a -->

| Milestone 1 commitment | What exists now | Why (evidence) |
|:-------------------|:----------------------------|:------------------------------------|
| One small model (0.5-3B) fine-tuned to fill the form; the same model writes explanations without extra training | 0.5B reader + LoRA; 1.5B base writer behind a rule check, a constraint-claim rule and an NLI verifier | The base 0.5B writer with instructions only almost never cited a review (template shown 96.7% of the time), and the base 0.5B writers left about 34% of their claims unsupported (rounds 5, 5b) |
| A simple, visible score | Fused retrieval rank; score components shown only in the demo | The scorer never helped and amplified reading errors (rounds 4, 4b) |
| Large model only as comparison and judge | Also the teacher for the reader's training labels | Distillation closed the synthetic-to-real gap on the structured fields (rounds 3b-3e, 4b, final) |
| 60-100 requests written and checked by hand | 90 requests generated by the AI coding agent and reviewed by AI agents | Time; the author's review is pending |
| Training examples checked by hand | Automatic fact and leakage checks only | Volume (4,485 rows) |
| Human check of relevance and honesty | Not yet; the LLM judges were audited by AI agents | Planned with the author's review |
| Training and test splits | Leave-last-out splits exist but are not used | The research questions concern requests, not purchase histories |
| Small Lamaa World catalogue test | Not run | Optional in Milestone 1 ("only if it causes no delay"); future work |
| Three systems compared (keyword baseline, large-model version, small-model pipeline) | Four: the model-free rules + template reference was added | Separates the effect of the form-driven retrieval from that of the language models |
| Subset of 31,913 toys and 609,590 reviews, about 42% in store categories | 33,952 products and 648,752 reviews, 41% in store categories | An age-range parsing bug affecting 11.5% of products was fixed and the subset rebuilt |
| Spend about USD 40, hard cap USD 100 | $40.52 logged; warning at $20, no hard cap | Reason for not setting the cap not recorded; spend stayed below it |
| Recall@10 and NDCG@10 | Also R-cap@10, P@10, violations@10 and unpriced@10 | Code review 1 found the reported Recall@10 was capped recall; unpriced items were found in the final verification |
| Four research questions | RQ5 (local open-weight models) added, an extension beyond the frozen Milestone 1 scope | Round 6 in progress (Section 8) |

# Appendix F AI-use statement

This statement agrees with the README sections "Where AI models were used" and "Honesty notes". <!-- src: README.md:69-81,112-144 -->

**In the systems and the evaluation.** The small-model pipeline uses only local models (reader, writer, NLI verifier and embeddings) and makes no cloud call. <!-- src: README.md:73,80; docs/cost_and_dependencies.md:30-35 --> Claude Sonnet 5.5 is the comparison system and, offline, was the teacher for the reader's training labels; Claude Opus 5.5 judges relevance and claim support. <!-- src: README.md:74-76 --> Every call made by the project code is logged with its tokens and cost, $40.52 in total. <!-- src: README.md:80-81; docs/cost_and_dependencies.md:18 -->

**In development.** Claude Code, an AI coding agent, was used for the 26 September 2026 work: the data pipeline, the Milestone 1 report, and its design notes and figures. <!-- src: README.md:132-133 --> That work was imported into the repository on 28 November 2026 in six "Import" commits whose author date is the time of one of their files; README "Honesty notes" and `docs/progress_log.md` give the details. <!-- src: README.md:113-117; docs/progress_log.md:3-5,12-13; git log (six commits "Import ...", author date 2026-09-26) --> From 28 November 2026 the coding agent wrote most of the code, documents and figures, and the EDA notebook, under the author's direction, and made every commit after the first, each with a `Co-Authored-By` trailer. <!-- src: README.md:133-135 --> It also generated the 90 evaluation requests and gold forms, which Claude review agents cross-checked against guidelines the coding agent also wrote; of the 63 accepted changes, 13 were ruled on by the coding agent itself, and the author's review is pending. <!-- src: README.md:118-126 --> Multi-agent Claude workflows also ran the judge audit, two code reviews, and the documentation and reorganisation audits. <!-- src: README.md:135-137 --> Claude Code's configuration, the orchestration scripts of the multi-agent reviews, the helper scripts used to write some deliverables (the notebook builder, the evaluation-set builder and review tooling, the README results writer, and the diagram and Milestone 1 report builders) and the coding agent's notes for the demo video are kept outside the repository (README "Tools" note). <!-- src: README.md:140-143; docs/progress_log.md:21 --> Claude Code also wrote this draft report from the repository's documents and result files, under the author's direction. The coding agent's own usage is not in the cost log. <!-- src: git commit 5f74228 (Co-Authored-By trailer); README.md:80-81; docs/cost_and_dependencies.md:3 -->

**Responsibility.** The author is responsible for every decision in the project and in this report, and must be able to explain each one. <!-- src: README.md:144; ../Capstone Project – Student Guide.pdf (pdftotext line 142-146) -->
