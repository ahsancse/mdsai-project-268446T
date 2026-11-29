# Small Models, Big Trust: Building Evidence-Grounded Toy Recommendations with Small Language Models
<!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 1-2) -->
<!-- Editor's note (assembled on 29 November 2026 from the checked section drafts): source comments ("src") give paths relative to the repository root (mdsai-project-268446T) with line numbers; PDF line numbers refer to `pdftotext -layout` output; the Student Guide lies outside the repository (../Capstone Project – Student Guide.pdf). Files under src/ and scripts/ are cited as committed in 7aebb1f (HEAD on 2026-11-29; check with "git show 7aebb1f:<path>"), because the working tree held uncommitted round-6 changes. Exception: in Section 7, the citations of src/toyrec/pipeline.py and src/toyrec/extract/slm.py use the line numbers of that working tree (29 November 2026). Files marked "untracked" belong to round 6, which is in progress. Section 8 (RQ5) is pending. -->

**CS5998 Capstone - Final Report (draft)**

Student 268446T · Master of Data Science & Artificial Intelligence (MDSAI) · 29 November 2026
<!-- src: ../Capstone Project – Student Guide.pdf (pdftotext -layout, line 2) -->

Repository: <https://github.com/ahsancse/mdsai-project-268446T> <!-- src: .git/config:9 (remote origin) -->

*Use of artificial intelligence (AI) tools.* Claude Code was used for the 26 September 2026 work (data pipeline, Milestone 1 report) and, from 28 November 2026, wrote most of the code, documents and figures and the exploratory data analysis notebook under the author's direction. <!-- src: README.md:130-133; README.md:77 --> This draft was also prepared with Claude Code (Section 10, Appendix F). <!-- src: drafting process of this report (Claude Code workflow); no repository record yet - author to confirm wording -->

# Abstract

Parents describe what they want in ordinary sentences, yet web stores offer only categories and price filters, and general chatbots do not check their claims. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 12-16) --> This project builds a pipeline for Lamaa World, a Sri Lankan online toy store, in which a fine-tuned small language model reads the request into a preference form, hybrid retrieval finds toys, and explanations use only product facts and customer reviews, with no cloud call. <!-- src: README.md:5-10; README.md:57-66; README.md:79 --> Developed on 33,952 children's products and 648,752 reviews from the public Amazon Reviews'23 data, it was compared on 90 parent requests with a keyword baseline, a rules-and-template system and a large cloud-model version. <!-- src: data/README.md:12-13; results/summary.md:3; results/summary.md:9-14 --> It raised ranking quality (NDCG@10) over keyword search from 0.619 to 0.745, was level with the rules system and stayed below the large-model version (0.805). <!-- src: results/summary.md:11-14; README.md:47-49 --> The small model read requests less accurately than the large model (field accuracy 0.903 against 0.969). <!-- src: results/summary.md:37-38 --> Behind rule checks and a local verifier, the pipeline's shown explanations were as honest as the large model's (1.0% unsupported claims), but only 7.0% of them were the model's own text. <!-- src: README.md:41; README.md:64-66; results/summary.md:63,65 (claim-weighted 0.010 for both); results/summary.md:70 (difference -0.0008, p = 0.671; 7.0%) --> The pipeline used no paid tokens, with a median latency of 1.46 s against 4.17 s. <!-- src: results/summary.md:120-121 --> The requests were AI-generated and await the author's review, and a large model judged quality. <!-- src: README.md:117-127 --> Results for newer local models (research question 5) are pending. <!-- src: configs/local_models.yaml:1 (untracked, round 6 in progress); no results/round_6/ or docs/iterations/round_6.md exists yet -->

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
- Appendix A Reproducibility checklist
- Appendix B Configuration and hyperparameters
- Appendix C Prompts and labelling conventions (summary)
- Appendix D Failure modes and handling
- Appendix E Changes since Milestone 1
- Appendix F AI-use statement

# 1 Introduction

## 1.1 Problem and context: Lamaa World

Lamaa World is the author's own online toy store in Sri Lanka (https://lamaaworld.lk). <!-- src: data/README.md:33; docs/milestones/m1_project_definition.pdf (pdftotext -layout, line 3) --> Parents message the store to ask what to buy, and staff answer by hand. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 3-4) --> An example message reads: "my son is 5 and loves cars, something he can learn from, under Rs 5,000, nothing with small parts". <!-- src: README.md:5-6 -->

Neither usual tool serves such a request well (Figure 1). A web store understands only categories and a price slider, so most of the meaning is lost. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 12-14) --> Chat assistants built on large language models (LLMs) keep the meaning, but nothing checks their answers, which may state an untrue age or feature, and every message goes to a paid service abroad. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 14-16) -->

![The two problems seen at Lamaa World](../project_definition/supporting/figures/problem.png)

Figure 1: Store filters lose the meaning of a parent's request; a general chatbot keeps it, but nothing checks the answer (Milestone 1 report). <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 21-22); docs/project_definition/README.md:32 -->

In this project a small language model (SLM) of 0.5 billion parameters (0.5B), fine-tuned for this one job, reads the request into a preference form; conventional retrieval finds matching toys; and each choice is explained only from product facts and customer reviews. <!-- src: README.md:7-9; README.md:57-59 --> A cloud LLM is used as the comparison system, the judge and the offline teacher for training labels, but never in the deployed loop, in line with the Student Guide's rule that LLM calls "must not be the project". <!-- src: README.md:79; docs/architecture.md:35-40; ../Capstone Project – Student Guide.pdf (pdftotext -layout, line 384) -->

The store's catalogue, about 36 products without reviews or age labels when checked on 26 September 2026, could not support the research. <!-- src: docs/project_definition/supporting/11_lamaa_world_integration.md:3; docs/project_definition/supporting/11_lamaa_world_integration.md:7; docs/project_definition/supporting/11_lamaa_world_integration.md:10-17 --> The method was therefore developed on the public Amazon Reviews'23 Toys & Games data (Hou et al., 2024): 33,952 children's products and 648,752 reviews, of which 14,025 products (41%) fall in categories the store sells today (Section 3). <!-- src: data/README.md:3-6; data/README.md:12-13; data/README.md:33 --> The planned test on the store's catalogue has not been run. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 94-95 and 130-131); docs/milestones/m2_checkpoint.md:44; docs/progress_log.md:28 -->

The main question, fixed in Milestone 1, is whether a small model trained for one narrow task can support useful and honest toy recommendations while using far fewer tokens than a large model. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 23-25) -->

## 1.2 Research questions (RQ1-RQ5)

Five research questions (RQs) break this down (Table 1): RQ1-RQ4 keep their Milestone 1 wording, and RQ5 was added in the final phase. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 26-29); git commit 7aebb1f (2026-11-29, "Round 6, step 1"); RQ5 wording from the final-phase brief, not yet in a repository document --> RQ1-RQ4 compare four systems: the keyword baseline (B0_bm25), standing in for the store's search today; rules + template (M_rules_final), the same retrieval as the proposed system with a rule-based reader and template explanations; the small-model pipeline (M_slm_final); and the large-model version (L_llm_final), in which Claude Sonnet 5.5 reads the request and writes the explanations. <!-- src: README.md:35; src/toyrec/systems.py:7,30-38 (as committed in 7aebb1f); docs/architecture.md:37; results/summary.md:9-14 --> The reader turns a request into the preference form (age, maximum budget in Sri Lankan rupees (Rs), interests, product type, things to avoid); the writer produces the explanation. <!-- src: docs/architecture.md:20; src/toyrec/extract/schema.py:19 (budget_max_lkr, "Maximum price in Sri Lankan rupees"; as committed in 7aebb1f) --> Ranking quality is measured mainly by normalised discounted cumulative gain over the top 10 results (NDCG@10). <!-- src: results/summary.md:5-9 -->

Table 1: Research questions, main measures and where each is answered.

| RQ | Question | Main measures | Section |
|---|---|---|---|
| RQ1 | Does the small model read a parent's request (age, interest, budget) as accurately as a large model? | Accuracy of each form field (age, budget, product type, avoid); interests F1 | 7.1 |
| RQ2 | Does the new pipeline find the right toys at least as well as keyword search and the large-model version? | NDCG@10, Recall@10, share of top-10 items breaking a stated constraint | 7.2 |
| RQ3 | Does writing only from real evidence reduce untrue claims? | Share of unsupported claims in raw and shown explanations | 7.3 |
| RQ4 | How much smaller are the token use, waiting time and cost? | Cloud and local tokens; median and 95th-percentile latency; cloud cost per 1,000 requests | 7.4 |
| RQ5 | Can a newer open-weight model of at most 4B parameters, quantised and run locally on the same laptop with llama.cpp or MLX, close the gap to the cloud model as reader and writer, and can a local model stand in for the cloud judge - at what latency, memory and energy cost? | Reader and writer quality against the cloud model; agreement with the cloud judge; latency, memory and energy | 8 (pending) |

<!-- src: RQ1-RQ4 wording: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 26-29); measures: results/summary.md:9; results/summary.md:33; results/summary.md:57; results/summary.md:116; RQ5 wording: final-phase brief (no repository document yet); RQ5 runtimes: configs/local_models.yaml:1 (untracked, round 6 in progress) -->

## 1.3 Contributions

The project makes five contributions:

1. **A documented research dataset** of 33,952 children's products and 648,752 reviews, built by a seeded script pipeline; an age-parsing bug affecting 3,659 products (11.5%) was found and fixed (Section 3). <!-- src: data/README.md:12-13; data/README.md:25-30; configs/data.yaml:13 -->
2. **A local small-model pipeline**: a 0.5B reader fine-tuned with low-rank adaptation (LoRA) on 4,485 request-form pairs, form-driven hybrid retrieval, rule-based evidence selection and a 1.5B writer behind three checks, with a template as fallback (Section 4). <!-- src: README.md:57-66; docs/milestones/m2_checkpoint.md:41; data/extractor_distil_v3/train.jsonl (4,485 lines; 498 in valid.jsonl) -->
3. **A controlled comparison** of the four systems on 90 parent requests, with pooled relevance judging, 95% bootstrap confidence intervals (CIs), paired tests and an error analysis (Sections 5 and 7). <!-- src: results/summary.md:3; results/summary.md:18; results/summary.md:40; results/summary.md:92 -->
4. **A record of iterative development and its negative results** (Section 6): tripling the reader's size bought nothing, a transparent re-scoring stage never helped, and small writers given the evidence still invented about a quarter to a third of their claims. <!-- src: docs/milestones/m2_checkpoint.md:14; docs/iterations/round_3.md:63-66; docs/milestones/m2_checkpoint.md:29; README.md:62; docs/iterations/round_5.md:37-39 -->
5. **Checks on the evaluation itself**: a blind audit of the relevance judge, a test-retest of the claim judge, two adversarial code reviews and leakage checks against the training data (Sections 5.5 and 6.2). <!-- src: docs/judge_audit.md:5-10; docs/milestones/m2_checkpoint.md:54; docs/milestones/m2_checkpoint.md:59; docs/failure_modes.md:21; docs/failure_modes.md:24 -->

In brief, the small-model pipeline beat keyword search (NDCG@10 +0.126, p < 0.0001) and was level with rules + template (+0.009, p = 0.21), while the large-model version led it by +0.060 (p < 0.0001). <!-- src: README.md:47-49 -->

Four limits apply throughout. The 90 evaluation requests and their gold forms were generated by the AI coding agent and cross-checked by AI review agents; 13 of the 63 accepted changes were ruled on by the coding agent itself, and the author's review is pending. <!-- src: README.md:117-125; docs/architecture.md:41 --> Relevance and claim support were judged by Claude Opus 5.5, and the blind-audit annotators were of the same model family. <!-- src: README.md:126-127; docs/judge_audit.md:36-38 --> Every round used the same requests (80, later 90), so the final comparison carries some selection bias; a fresh held-out test set is future work. <!-- src: docs/iterations/round_1.md:13; docs/iterations/round_4.md:14-15; README.md:128-129; docs/iterations/round_4.md:143-145 --> The human check of relevance and honesty promised in Milestone 1 has not been done. <!-- src: docs/milestones/m2_checkpoint.md:42; docs/progress_log.md:26 -->

## 1.4 Structure

Sections 2 to 7 cover related work, the data, the system design, the evaluation method, the development rounds and the results for RQ1-RQ4; Section 8 (RQ5) will follow round 6. Section 9 answers the research questions and discusses trade-offs and limitations, with a reflection; Section 10 covers ethics and AI use; Section 11 concludes. Appendices A to F hold the reproducibility checklist required by the Student Guide, configuration, prompts and labelling conventions, failure modes, changes since Milestone 1 and the AI-use statement. <!-- src: ../Capstone Project – Student Guide.pdf (pdftotext -layout, lines 98-103 and 161-168) -->

# 2 Background and related work

## 2.1 Small language models and on-device inference

The open-weight Qwen2.5 family (Qwen Team, 2024) includes instruction-tuned models from 0.5B parameters. A Milestone 1 design note listed it among four candidate base-model families for its strong JavaScript Object Notation (JSON) following at small size; the 0.5B and 1.5B models used here carry an Apache 2.0 licence. <!-- src: docs/project_definition/supporting/12_slm_design_and_training.md:11-18 (candidate table; Qwen 2.5 at line 14); configs/local_model_pins.yaml:12,62 (license: apache-2.0; untracked, round 6 in progress). The Milestone 1 report itself names no model family: docs/milestones/m1_project_definition.pdf (pdftotext -layout, line 66) --> The project uses Qwen2.5-0.5B-Instruct as the reader's base and Qwen2.5-1.5B-Instruct, without further training, as the writer, both as 4-bit builds run through MLX and mlx-lm (Apple ml-explore, GitHub) on a MacBook Pro with an Apple M5 Pro chip and 24 GB of memory. <!-- src: docs/cost_and_dependencies.md:32-33; configs/extractor.yaml:3-4; configs/explain.yaml:8; README.md:96 -->

Fine-tuning also saves tokens: a prompted large model reads its instructions with every request, whereas a fine-tuned model holds them in its weights. The reader therefore needs only a one-line instruction, and Section 7.4 compares the input tokens of the two readers. <!-- src: src/toyrec/extract/slm.py:3,15 (as committed in 7aebb1f); results/summary.md:123 --> PagedAttention (Kwon et al., 2023) raises the throughput of batched serving on graphics processing units (GPUs) by managing the key-value cache in blocks, but the store's load, estimated in a Milestone 1 design note at tens to low hundreds of chats per day, is far smaller. <!-- src: docs/project_definition/supporting/14_end_to_end_feasibility.md:52 --> What matters here is single-request latency (RQ4) and memory and energy use on one laptop (RQ5). The deployed reader and writer run on MLX, whose runtime is macOS-only (the verifier runs on PyTorch); llama.cpp (ggml-org, GitHub) is planned as a second runtime for RQ5. <!-- src: docs/cost_and_dependencies.md:32-34; docs/cost_and_dependencies.md:45; configs/local_models.yaml:1 (untracked, round 6 in progress) -->

## 2.2 Knowledge distillation and parameter-efficient fine-tuning

Knowledge distillation trains a small student to imitate a larger teacher, originally by matching the teacher's softened output probabilities (Hinton et al., 2015). This project uses a looser, data-level form. As an offline teacher, Claude Sonnet 5.5 paraphrased template requests, wrote and labelled 1,997 realistic parent messages, and relabelled the 1,984 that remained after a leakage check whenever the label guide changed, for a one-off cost of $9.03. <!-- src: README.md:74; docs/iterations/round_3.md:47-50; docs/iterations/round_3.md:72-77; docs/iterations/round_4.md:96-105 (1,984 at line 104); docs/cost_and_dependencies.md:12-16; docs/cost_and_dependencies.md:20; data/extractor_distil_v3/{train,valid}.jsonl (1,786 + 198 rows with distilled = true) --> The student learns from the teacher's text and labels, not from its probabilities, and Section 6.1 shows that this data, not a larger model, improved the reader. <!-- src: docs/milestones/m2_checkpoint.md:29; docs/iterations/round_3.md:63-66; docs/iterations/round_3.md:102-105 -->

LoRA freezes the pretrained weights and trains small low-rank update matrices (Hu et al., 2022). QLoRA (quantised LoRA) keeps the frozen base in 4-bit precision, making very large models trainable on a single GPU (Dettmers et al., 2023). The reader's adapter applies this combination at small scale, on a 4-bit copy of Qwen2.5-0.5B-Instruct (Section 4.2; Appendix B). <!-- src: configs/extractor.yaml:4; configs/extractor.yaml:10-12; scripts/training/train_extractor.py:25-31 (as committed in 7aebb1f: num_layers -1, q/k/v/o and gate/up/down projections; the working-tree copy, modified for round 6, keeps the same keys as LEGACY_KEYS at lines 46-47); README.md:87 -->

Guided generation enforces an output format during decoding with a finite-state machine (Willard and Louf, 2023). The reader instead decodes greedily, validates its output against the form's schema and falls back to the rule reader on invalid output. <!-- src: configs/extractor.yaml:19; README.md:58-59; docs/failure_modes.md:9 --> No request needed the fallback in the final round (Section 7.6). <!-- src: results/round_final/summary.csv:4 (column extract_fallbacks, row M_slm_final) -->

## 2.3 Hybrid retrieval

BM25 weights query terms that are frequent in a document and rare in the collection, with saturation and length normalisation set by k1 and b (Robertson and Zaragoza, 2009). The keyword baseline applies it, with age and budget filters (Sections 4.3 and 5.1). <!-- src: docs/iterations/round_1.md:10-12; configs/retrieval.yaml:6-7 --> Because it matches words rather than meaning, it failed on some parent requests in round 1 (Section 6.1). <!-- src: docs/iterations/round_1.md:39-43 -->

Dense retrieval encodes queries and documents separately and compares the vectors by cosine similarity, an approach made practical by Sentence-BERT (Reimers and Gurevych, 2019). The project uses bge-small-en-v1.5 from the BGE family (Xiao et al., 2023), with 384-dimensional vectors. <!-- src: docs/iterations/round_2.md:12; configs/retrieval.yaml:10 --> Reciprocal rank fusion (RRF) sums 1/(k + rank) across ranked lists and, without training, outperformed Condorcet fusion and individual learning-to-rank methods (Cormack et al., 2009); the project uses that paper's k = 60. <!-- src: configs/retrieval.yaml:16; docs/iterations/round_2.md:13 --> In round 2, dense and hybrid retrieval each raised NDCG@10 by about +0.10 over BM25, but the hybrid did not beat dense retrieval alone (p = 0.89; Section 6.1). <!-- src: docs/iterations/round_2.md:24-26; docs/iterations/round_2.md:34 -->

Here the preference form drives retrieval: its interests and product type extend the query, and its constraints become filters (Section 4.3). <!-- src: README.md:60-61 -->

## 2.4 Grounded explanations and hallucination checking

Retrieval-augmented generation (RAG) conditions a generator on retrieved passages, so that its output can be checked against a source (Lewis et al., 2020). Hallucination, content unfaithful to the source, persists even then; Ji et al. (2023) separate intrinsic hallucinations, which contradict the source, from extrinsic ones, which it cannot verify. Both matter to a parent: calling a toy whose box says 8+ suitable for a five-year-old contradicts the evidence (Figure 1), while "has no small parts" stated without any evidence, an error the 0.5B writer made in round 5, cannot be verified. <!-- src: docs/project_definition/supporting/figures/problem.png (chatbot: "perfect for 5-year-olds"; box: 8+); docs/iterations/round_5.md:37-39; docs/iterations/round_5.md:43-46 --> The writer therefore sees only product facts and up to three rule-selected review sentences; it is told to cite the reviews it uses, and text without a valid review citation fails the rule check. <!-- src: docs/architecture.md:23-24; src/toyrec/explain/evidence.py:36 (n = 3); src/toyrec/explain/writer.py:22-24 and 262 (as committed in 7aebb1f); configs/explain.yaml:13 -->

Honesty is measured in the manner of FActScore (Min et al., 2023): the judge splits each explanation into factual claims and labels each against exactly the evidence the writer had; the unsupported-claim rate is the share of claims not supported. <!-- src: docs/iterations/round_5.md:17-18; results/summary.md:57 -->

Natural language inference (NLI) models, which test whether a premise entails a hypothesis, offer a cheaper check at request time; SummaC showed that they detect inconsistency well when applied sentence by sentence (Laban et al., 2022). The small-model pipeline's verifier, a cross-encoder of about 142 million parameters built on DeBERTaV3 (He et al., 2023; model card: https://huggingface.co/cross-encoder/nli-deberta-v3-small), must find every sentence entailed by the evidence with a probability of at least 0.5, fixed in advance; otherwise the template is shown. <!-- src: docs/iterations/round_5.md:52-53; configs/explain.yaml:16-17 --> A rule check and a constraint-claim rule run first (Section 4.5). <!-- src: README.md:64-66; docs/iterations/round_5.md:50-51 -->

## 2.5 LLM judges and pooled relevance judgments

NDCG rewards highly relevant items placed near the top of a list, using graded judgments (Järvelin and Kekäläinen, 2002). Assessors disagree about relevance, but comparisons between systems stay fairly stable across assessors (Voorhees, 2000), so the main claims here are paired differences on shared judgments. Incomplete judgments also distort measures, since unjudged items count as non-relevant (Buckley and Voorhees, 2004). Section 6.1 shows the effect on the keyword baseline, which was judged alone in round 1; earlier systems have since been re-scored whenever the pool grew. <!-- src: results/summary.md:18-27 (paired differences); docs/iterations/round_1.md:20; docs/iterations/round_1.md:36-38; docs/iterations/round_2.md:10-11; docs/iterations/round_2.md:32-33; docs/failure_modes.md:20 -->

Strong LLM judges can approach human inter-rater agreement but show position, verbosity and self-enhancement biases (Zheng et al., 2023). A carefully prompted LLM can label search relevance about as accurately as human labellers (Thomas et al., 2024), and Faggioli et al. (2023) set out the arguments for and against fully automatic judging. This project judges automatically: Claude Opus 5.5 grades pooled (request, product) pairs 0, 1 or 2 and checks claim support. <!-- src: docs/judge_audit.md:3; README.md:75 --> Section 5.5 reports a blind audit of the relevance judge and a test-retest of the claim judge. <!-- src: docs/judge_audit.md:5-10; docs/judge_audit.md:18; docs/judge_audit.md:21; results/summary.md:90; docs/iterations/round_5.md:73-74; docs/milestones/m2_checkpoint.md:54 --> The judge and the audit annotators share a model family with the large-model version, so self-enhancement and shared blind spots cannot be ruled out; RQ5 tests a local judge (Section 8). <!-- src: docs/milestones/m2_checkpoint.md:68; docs/judge_audit.md:36-38 -->

# 3 Data

This section covers the dataset, its processing, the exploratory findings, the reader's training data and the 90 evaluation requests. <!-- src: README.md:105 -->

## 3.1 Source and licence

The project uses Amazon Reviews'23, released for research by the McAuley Lab at the University of California San Diego (Hou et al., 2024). <!-- src: docs/project_definition/supporting/02_dataset_summary.md:4-5; docs/milestones/m1_project_definition.pdf:p2 --> Its Toys_and_Games category holds 16.3 million reviews from 8.1 million users on 890.7 thousand products. <!-- src: docs/project_definition/supporting/02_dataset_summary.md:9 --> The 5-core rating file and product metadata were downloaded from the lab's Hugging Face mirror; the 7.3 GB review file was streamed rather than stored, and only its 5-core rows were kept. <!-- src: data/README.md:71-73; data/README.md:81-83; data/README.md:4-6; data/README.md:40 --> The corpus is publicly available under a research licence. <!-- src: docs/project_definition/supporting/02_dataset_summary.md:5; docs/project_definition/supporting/06_risk_register.md:23; docs/cost_and_dependencies.md:46 --> Of the processed tables, only summary statistics, category counts and two 1,000-row samples are committed; one script rebuilds the rest. <!-- src: .gitignore:12-18; data/README.md:15; data/README.md:63-64 -->

As Section 1.1 explains, the store's own catalogue could not supply the data the method needs, so the method is developed and evaluated on the public data. <!-- src: docs/project_definition/supporting/11_lamaa_world_integration.md:3; docs/project_definition/supporting/11_lamaa_world_integration.md:7; docs/project_definition/supporting/11_lamaa_world_integration.md:17 --> The Amazon products and prices are from the United States marketplace, and the reviews are mostly English but not language-filtered. <!-- src: docs/project_definition/supporting/02_dataset_summary.md:55-56; docs/data/data_card.md:70 -->

## 3.2 Processing pipeline and filters

Six scripts (`scripts/data/01-06`) build the dataset. <!-- src: data/README.md:69-76 --> They were built on 26 September 2026 with Claude Code; after the age fix, the dataset was rebuilt on 28 November 2026 without repeating the download and streaming steps (01 and 03). <!-- src: docs/progress_log.md:12; docs/progress_log.md:14; README.md:112-113; data/README.md:78 --> A full rebuild with `scripts/data/run_all.sh` takes about 20 minutes on a MacBook; the seed (42) and every threshold are set in `configs/data.yaml`. <!-- src: data/README.md:64; configs/data.yaml:1-2; configs/data.yaml:13 -->

The subset starts from the official 5-core file (every user and item has at least five interactions), the standard filtering in recommender research. <!-- src: data/README.md:37-39 --> A product must have a title, some description or feature text, the main category Toys & Games, at least 10 Amazon ratings and a manufacturer recommended minimum age of at most 12 years. <!-- src: data/README.md:41-46; configs/data.yaml:16-21 --> The age rule excludes adult and teen games, collectibles and unlabelled items. <!-- src: data/README.md:43-44 --> A review must have 30-5,000 characters and date from 2015 or later, and only the latest review per user and product is kept. <!-- src: data/README.md:47; configs/data.yaml:24-27 --> A product needs at least 15 such reviews; its 20 most helpful are kept, so evidence depth is uniform. <!-- src: data/README.md:48-49; configs/data.yaml:31-32 --> No k-core filter is re-applied after selection: an earlier attempt collapsed 498K reviews to 151K, because sampling products destroys user histories. <!-- src: data/README.md:54-56 -->

Table 2: Filtering funnel from the streamed 5-core reviews to the research subset. Rows are reviews unless the stage counts products or users. <!-- src: docs/data/data_card.md:33-46 -->

| Stage | Rows | Notes |
|---|---|---|
| streamed reviews (user & item in 5-core) | 3,906,002 |  |
| exact 5-core pairs, deduped | 3,861,886 | users=432,264, items=162,035 |
| review text 30-5000 chars & year>=2015 | 2,829,886 |  |
| products: title+text, Toys & Games, rating_number>=10 | 133,912 |  |
| products: children's scope (min age known & <= 12y) | 101,685 |  |
| reviews on quality products | 1,974,665 |  |
| products with >=15 reviews (cap 20) | 34,621 | capped_reviews=661,541 |
| stratified product sample to budget 650,000 | 33,952 | reviews=648,752, keep_frac=0.983 |
| reviews after product selection + cap | 648,752 |  |
| users with >=3 interactions (leave-last-out eval) | 74,127 | their_reviews=381,382, min_reviews_per_item=15 |

Of 3,906,002 streamed reviews, 648,752 (16.6%) reach the subset (Table 2). <!-- src: notebooks/01_eda.ipynb:416 --> The largest cut is that only 34,621 of the 101,685 children's products have at least 15 qualifying reviews. <!-- src: notebooks/01_eda.ipynb:416-417 --> Their 661,541 capped reviews exceed the 650,000-review budget, so a seeded, subcategory-stratified sample removed 669 products. <!-- src: data/README.md:49-53 --> The final dataset has 33,952 products, 648,752 reviews and 269,413 users. <!-- src: docs/data/data_card.md:13 --> A leave-last-out split also exists: for each of the 74,127 users with at least three interactions, the last interaction is a test row and the second-last a validation row (74,127 each), and the other 500,498 rows are training rows. <!-- src: docs/data/data_card.md:14-15; data/README.md:20-21 --> The request-based evaluation does not use it: the research questions concern requests, not purchase histories. <!-- src: docs/milestones/m2_checkpoint.md:43 -->

**Age-range parsing bug.** The first parser ignored the lower bound of ranges such as "4 - 8 years", where the unit follows only the second number. <!-- src: data/README.md:25-27 --> As a result, 3,659 products (11.5%) received the upper bound as their minimum age and no maximum. <!-- src: data/README.md:27-28 --> The bug was fixed on 28 November 2026: the parser now reads both numbers as one range, and unit tests cover such cases. <!-- src: docs/progress_log.md:14; data/README.md:28; tests/test_age_parsing.py:12-23 --> The rebuild grew the subset from 31,913 products and 609,590 reviews to 33,952 and 648,752, because ranges such as "8 - 14 years" now pass the age rule. <!-- src: data/README.md:28-30 --> The Milestone 1 report had quoted the old figures (Appendix E). <!-- src: docs/milestones/m1_project_definition.pdf:p2 --> The notebook confirms the fix: all 321 products labelled "4 - 8 years" are stored with minimum 4 and maximum 8. <!-- src: notebooks/01_eda.ipynb:621-622 -->

## 3.3 Exploratory analysis and design implications

The exploratory data analysis (EDA) notebook, `notebooks/01_eda.ipynb`, has 15 figures and was written by the coding agent under the author's direction. <!-- src: docs/milestones/m2_checkpoint.md:13; README.md:77 --> Prices are Amazon list prices converted at Rs 300 per US dollar (USD). <!-- src: notebooks/01_eda.ipynb:20; configs/retrieval.yaml:4 -->

**Preschool dominates.** Preschool holds 11,574 products (34.1%), three times the next subcategory (Figure 2). <!-- src: notebooks/01_eda.ipynb:490-491 --> Early training data labelled every Preschool toy baby_toddler, even a train set for a three-year-old. <!-- src: docs/iterations/round_3.md:56-57 --> The product-type taxonomy now maps Preschool by leaf category. <!-- src: configs/taxonomy.yaml:16; docs/iterations/round_3.md:58-60 -->

![Top 20 subcategories by number of products](../data/figures/eda_subcategories_top20.png)

Figure 2: Top 20 subcategories by number of products; Preschool holds 34.1%. <!-- src: notebooks/01_eda.ipynb:476; notebooks/01_eda.ipynb:490 -->

**Age excludes well but targets poorly.** Every product has a minimum age, but 39.7% state exactly three years, which is largely a safety label (Figure 3). <!-- src: notebooks/01_eda.ipynb:730-732 --> Half the catalogue (50.9%) has no maximum age; existing ranges have a median width of 5 years. <!-- src: notebooks/01_eda.ipynb:733-734 --> Retrieval uses the age range as a hard filter that is never relaxed: the child must be at least the minimum age and at most the maximum (Section 4.3). <!-- src: src/toyrec/retrieval/filters.py:36-40; configs/retrieval.yaml:18; docs/architecture.md:11 --> A missing maximum is taken as the minimum plus six years, which is stricter than the notebook's suggestion of no upper limit. <!-- src: configs/retrieval.yaml:19; src/toyrec/catalog.py:19-23; notebooks/01_eda.ipynb:1824-1825 -->

![Manufacturer minimum recommended age](../data/figures/eda_age_min.png)

Figure 3: Manufacturer minimum recommended age, with months converted to years; 39.7% of products state exactly three years. <!-- src: notebooks/01_eda.ipynb:663-664; notebooks/01_eda.ipynb:730-731 -->

**A quarter of products have no price.** Of all products, 9,144 (26.9%) have no price. <!-- src: notebooks/01_eda.ipynb:810 --> Priced products have a median of Rs 6,597 and a long tail up to Rs 689,700 (Figure 4). <!-- src: notebooks/01_eda.ipynb:811-813 --> A hard budget filter would silently drop the unpriced products, so unknown prices pass. <!-- src: notebooks/01_eda.ipynb:1811-1812; src/toyrec/retrieval/filters.py:44 --> Section 7.2 measures the cost: on budgeted requests, on average about half of the top 10 has no listed price. <!-- src: docs/failure_modes.md:23 --> The Milestone 1 risk register planned to rank unpriced products lower when a budget is given; the final pipelines do not, although ranking them last in a variant of the small-model pipeline cut their share to 9.5% with no statistically significant loss in ranking quality (Section 7.5). <!-- src: docs/project_definition/supporting/06_risk_register.md:11; docs/project_definition/README.md:11-12; src/toyrec/systems.py:29-39; docs/failure_modes.md:23; results/summary.md:101; results/summary.md:110 -->

![Price distribution in rupees](../data/figures/eda_price_lkr.png)

Figure 4: Price in rupees (log scale) for the 24,808 priced products. <!-- src: docs/data/data_card.md:18; notebooks/01_eda.ipynb:798-799 -->

**Five-star skew.** Of all reviews, 67.4% give five stars and only 10.6% give one or two. <!-- src: notebooks/01_eda.ipynb:1061 --> A typical product therefore has about two negative reviews. <!-- src: notebooks/01_eda.ipynb:1062-1063 --> Average ratings separate products little: the median is 4.6 stars. <!-- src: notebooks/01_eda.ipynb:922-923 --> The final pipelines do not rank by rating. <!-- src: docs/architecture.md:22 --> The Milestone 1 risk register planned to include at least one review of three stars or fewer in the evidence when available. <!-- src: docs/project_definition/supporting/06_risk_register.md:12 --> This was not implemented: the evidence selector puts sentences from four- and five-star reviews first (Section 4.4). <!-- src: src/toyrec/explain/evidence.py:37-39; docs/code_review_findings.md:43 -->

**Missing battery field.** The `batteries_required` field is missing for 99.8% of products, so a "no batteries" request is checked against the product text. <!-- src: notebooks/01_eda.ipynb:993; docs/failure_modes.md:15 -->

**Uniform evidence, little collaborative signal.** Every product has 15-20 reviews (71.7% exactly 20), and the median review has 173 characters. <!-- src: notebooks/01_eda.ipynb:1827-1828 --> Short reviews suit sentence-level evidence (Section 4.4). <!-- src: notebooks/01_eda.ipynb:1128-1129; docs/architecture.md:23 --> As 45.7% of users wrote only one review in the subset, the system relies on the request and product content, not on user histories. <!-- src: notebooks/01_eda.ipynb:1304-1305 -->

## 3.4 Lamaa World category mapping

The children's-scope rule mirrors the customer base of Lamaa World, the author's own toy store. <!-- src: data/README.md:33 --> Step 06 assigns each product to a store category with title-keyword and category-path rules, where the first match wins, or to "other toy types". <!-- src: scripts/data/06_map_lamaa_categories.py:2-3; scripts/data/06_map_lamaa_categories.py:10-18 --> One store category, Tolo cars, has no rule. <!-- src: data/processed/lamaa_category_counts.json:14; scripts/data/06_map_lamaa_categories.py:10-17 --> In total, 14,025 of 33,952 products (41.3%) fall in a category the store sells today (Figure 5). <!-- src: data/processed/lamaa_category_counts.json:11-13; notebooks/01_eda.ipynb:1796 --> Coverage is uneven: Toys & Playtime and Kids Learning Products make up 83% of matched products, and the remaining categories are thin. <!-- src: notebooks/01_eda.ipynb:1797-1799 --> The Milestone 1 figure of about 42% predates the age fix. <!-- src: docs/milestones/m1_project_definition.pdf:p2; docs/project_definition/supporting/02_dataset_summary.md:49; data/README.md:28-30 --> The evaluated systems search the full catalogue and do not use the mapping. <!-- src: src/toyrec/catalog.py:17-18 --> The Lamaa World catalogue test planned in Milestone 1, to be included only if it caused no delay, had not been run at the time of writing (Section 11). <!-- src: docs/milestones/m1_project_definition.pdf:p3; docs/milestones/m2_checkpoint.md:44; docs/progress_log.md:28 -->

![Research products per Lamaa World category](../data/figures/eda_lamaa_categories.png)

Figure 5: Research products per Lamaa World category; 41.3% fall in a category the store sells today. <!-- src: notebooks/01_eda.ipynb:1796 -->

## 3.5 Training data for the reader

The reader is a small model fine-tuned to fill the preference form (Section 4.2), trained on chat-format pairs of a request and a filled form. <!-- src: README.md:57-59; data/README.md:111 --> Every training-data script runs the phrase-level leakage check described in Section 5.5. <!-- src: scripts/README.md:24; src/toyrec/eval/leakage.py:1-6 --> Old versions are kept for earlier rounds (Table 3). <!-- src: data/README.md:111-112 -->

Table 3: Training-data versions for the reader, as listed in the dataset README. <!-- src: data/README.md:114-122 -->

| Folder | Built by | Contents | Used in |
|---|---|---|---|
| `extractor/` | `make_extractor_data.py --style v1` | template requests only | round 3a |
| `extractor_v2/` | `make_extractor_data.py --style v2` + `paraphrase_extractor_data.py` | catalogue-noun phrasing, 40% paraphrased | round 3b |
| `extractor_v3/` | `make_extractor_data.py --style v3` + paraphrasing | + Preschool type split, requested toy as an interest | rounds 3c-3d |
| `extractor_distil/` | `distill_extractor_data.py` | v3 templates + 1,997 LLM-written, LLM-labelled requests | round 3e (first run) |
| `extractor_distil_clean/` | phrase-level leakage filter | 14 rows reusing evaluation phrases removed | round 3e (retrained) |
| `extractor_distil_v2/` | `relabel_distilled.py` | distilled rows relabelled with label guide v2 | rounds 4b-5 |
| `extractor_distil_v3/` | `relabel_distilled.py` | distilled rows relabelled with label guide v3 (generic examples) | **final** |

The template versions each have 2,700 training requests, composed from catalogue products and phrase templates, so gold forms are known by construction. <!-- src: configs/extractor.yaml:14; scripts/training_data/make_extractor_data.py:2-5; docs/iterations/round_3.md:77 --> The model memorised the version 1 templates (validation loss 0.001) and left interests empty for 57 of 80 evaluation requests. <!-- src: docs/iterations/round_3.md:42-43 --> Version 2 added phrases from catalogue leaf categories and had the large model (Claude Sonnet 5.5) paraphrase 40% of requests. <!-- src: docs/iterations/round_3.md:48-50; README.md:74 --> A paraphrase was kept only if the rule reader still found the same age, budget and avoid values (1,102 of 1,200 kept). <!-- src: docs/iterations/round_3.md:49-50 --> Version 3 aligned two conventions with the annotation guidelines: the requested toy counts as an interest, and Preschool is split by leaf category. <!-- src: docs/iterations/round_3.md:55-60 --> These changes were guided by the reader's errors on the evaluation requests, adding to the selection bias noted in Section 3.6. <!-- src: docs/iterations/round_3.md:42-45; docs/iterations/round_3.md:55; docs/iterations/round_4.md:143-145 -->

Distilled, realistic training data, not model size, moved the reader most (Section 6.1). <!-- src: docs/milestones/m2_checkpoint.md:29; docs/iterations/round_3.md:103-105 --> The large model wrote 1,997 parent messages, each seeded by a random catalogue product, and labelled them with the large-model reader's instructions. <!-- src: docs/iterations/round_3.md:73-77 --> Of these, 1,798 joined the 2,700 template rows, giving 4,498 training rows. <!-- src: docs/iterations/round_3.md:77-78 --> Two leaks were then corrected (Section 6.2). <!-- src: docs/iterations/round_4.md:29-31; docs/iterations/round_4.md:96-102 --> A clause from one evaluation request had been quoted in the distillation prompt, so 14 rows that reused evaluation phrases were removed. <!-- src: docs/iterations/round_3.md:73-76; data/README.md:120 --> Label guide v2, used by the large-model reader and to relabel the distilled rows, contained phrases copied from evaluation requests. <!-- src: docs/iterations/round_4.md:96-100; docs/code_review_findings.md:58 --> Guide v3 uses generic examples only, and the final labels come from it. <!-- src: docs/iterations/round_4.md:100-102; data/README.md:122 -->

The final set has 2,699 template rows and 1,786 distilled rows. <!-- src: docs/data/requests_vs_training.md:7 --> They were checked automatically but not by hand, although Milestone 1 planned hand checks. <!-- src: docs/milestones/m2_checkpoint.md:41; docs/milestones/m1_project_definition.pdf:p3 --> Building the training data cost $9.03 in model-call fees. <!-- src: docs/cost_and_dependencies.md:20 --> The evaluation requests are shorter than the training rows (median 11 words against 19 and 28; Table 4). <!-- src: docs/data/requests_vs_training.md:19 --> The distilled rows name about twice as many interests, which may teach the reader to over-generate them. <!-- src: docs/data/requests_vs_training.md:19 -->

Table 4: Evaluation requests compared with the final training data of the reader (`data/extractor_distil_v3`). Training labels come from label guide v3; evaluation labels are the AI-reviewed gold forms. <!-- src: docs/data/requests_vs_training.md:3-17 -->

| | Evaluation requests | Training: template rows | Training: distilled rows |
|---|---|---|---|
| rows | 90 | 2,699 | 1,786 |
| age stated | 98% | 90% | 94% |
| budget stated | 43% | 55% | 40% |
| any avoid constraint | 21% | 24% | 23% |
| product type null | 39% | 33% | 30% |
| interests per request (mean) | 1.4 | 1.4 | 2.8 |
| words per request (median) | 11.0 | 19.0 | 28.0 |
| words per request (90th pct) | 16.0 | 25.0 | 33.0 |
| age given in months | 7% | 3% | 3% |
| Sinhala-English words | 6% | 10% | 2% |
| all lower-case | 41% | 28% | 7% |

## 3.6 Evaluation requests and gold forms

The evaluation set has 90 parent requests, each with a gold preference form, a difficulty label (easy, medium or hard) and a provenance status. <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:3-4; eval/queries/ANNOTATION_GUIDELINES.md:35-38; README.md:105 --> The annotation guidelines ask for messages that a parent or relative might send to a Sri Lankan online toy store by web chat or WhatsApp, and welcome Sri Lankan English such as "duwa", "putha", "5k" and "/-". <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:7-8 --> Table 5 summarises the gold-form fields, which are the fields of the preference form; Appendix C gives the full labelling conventions. <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:13-20 --> <!-- src: src/toyrec/extract/schema.py:9-22; eval/queries/ANNOTATION_GUIDELINES.md:16-20 -->

Table 5: Fields of the preference form with the gold-form rules, summarised from the annotation guidelines, and the gold form of request q001: "My son is 5 and loves cars. Something he can learn from, under Rs 5,000. Nothing with small parts please." <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:13-20; eval/queries/ANNOTATION_GUIDELINES.md:33; eval/queries/parent_requests.jsonl:1 -->

| Field | Rule (summary) | Gold value for q001 |
|---|---|---|
| `child_age_years` | Age in years (months divided by 12); the youngest child if several; null if no age | 5.0 |
| `budget_max_lkr` | Maximum spend in rupees ("5k" -> 5000; a range -> its maximum); null without a number | 5000.0 |
| `interests` | 1-4 short topics the child likes or the parent asks for, including the kind of toy requested | ["cars", "learning"] |
| `product_type` | One of building, vehicles, dolls, plush, arts_crafts, puzzles, games, stem, pretend_play, outdoor, baby_toddler, figures, electronics, only if the request clearly asks for that kind of toy; otherwise null | null |
| `avoid` | Only constraints the parent states or directly implies: small_parts, batteries, noise, screens, mess | ["small_parts"] |

**How the set was made.** All 90 requests and their gold forms were generated by the coding agent (Claude Code), which also wrote the annotation guidelines; the first 80 were drafted for round 1. <!-- src: README.md:117-118; docs/iterations/round_1.md:13 --> Before round 4, independent AI review agents, also Claude models, cross-checked them: three reviewers and one adjudicator per batch, plus a global critic. <!-- src: docs/iterations/round_4.md:9-10; README.md:117-118; README.md:76 --> The review accepted 63 changes to difficulty, interests and product type, with no text edits. <!-- src: docs/iterations/round_4.md:10-11 --> Adjudicator agents decided 50 of them. <!-- src: docs/iterations/round_4.md:11-12; README.md:120-121 --> The coding agent that had drafted the requests decided the other 13, ruling on the critic's proposals. <!-- src: docs/iterations/round_4.md:11-13; README.md:120-121 --> Ten requests (q081-q090) were added for gaps the critic found, such as a missing age, a child over 12, Sinhala-English code-mixing and siblings. <!-- src: docs/iterations/round_4.md:14-15 --> Every change and its reason are logged in `eval/queries/review_log.jsonl`. <!-- src: README.md:119 --> All 90 requests have the status ai_reviewed. <!-- src: docs/iterations/round_4.md:15; results/summary.md:3 --> After the review tightened the product-type convention, 35 of the 90 gold forms (39%) have no type. <!-- src: docs/iterations/round_4.md:82-83 -->

**Limitations of the set.** The author has not yet read or corrected the requests or their gold forms. <!-- src: README.md:121-122 --> The Milestone 1 commitment to requests "written and checked by hand" is therefore not met. <!-- src: docs/milestones/m1_project_definition.pdf:p2; README.md:122; docs/milestones/m2_checkpoint.md:40 --> The author's review is pending, and the final evaluation will be re-run after it. <!-- src: README.md:123-125 --> Three further caveats apply. First, the same coding agent wrote the rule reader and the draft requests, so the rule reader's age and budget scores are optimistic. <!-- src: docs/iterations/round_1.md:46-47 --> Second, the gold interests were drafted with Claude, so the large-model version, from the same model family, may share their wording. <!-- src: docs/iterations/round_3.md:107-109 --> Third, all rounds were evaluated on the same requests, with no held-out split, so the final comparison carries some selection bias; a fresh test set is future work (Section 11). <!-- src: README.md:128-129; docs/iterations/round_4.md:143-145 --> A judge model, Claude Opus 5.5, grades relevance for these requests (Section 5.2). <!-- src: README.md:126 -->

# 4 System design

This section describes the system as run in the final comparison round (`round_final`). <!-- src: results/round_final/run_meta.json:1-49 --> Language models read the request and phrase the explanations; rules and conventional retrieval apply the constraints, rank the toys and choose the evidence. <!-- src: docs/architecture.md:18-24 --> The small-model pipeline makes no cloud call at request time. <!-- src: docs/architecture.md:36; README.md:79 --> Every evaluated variant is a named `System` on one shared code path, with the main tunable values in `configs/*.yaml` (Appendix B); a few thresholds, such as the evidence sentence lengths and the range-guard limits, are fixed in the code. <!-- src: src/toyrec/pipeline.py:1-5, 109-114; src/toyrec/systems.py:1-19; README.md:101; src/toyrec/explain/evidence.py:36, 49 --> The pipeline code was written from 28 November 2026, mostly by the Claude Code coding agent under the author's direction; the data pipeline dates from 26 September 2026 and was also built with Claude Code (Appendix F). <!-- src: README.md:112-113, 130-133; docs/progress_log.md:12, 15 -->

## 4.1 Architecture

A parent's message passes through four stages (Figure 6, Table 6). The reader fills a preference form; retrieval and filters find candidate toys; rules select evidence for the top three; and the writer explains them, subject to checks that can replace its text with a template. <!-- src: docs/architecture.md:7-24; configs/explain.yaml:6 -->

![System architecture: understand, find, select evidence, respond](../figures/architecture.png)

Figure 6: System architecture. Blue boxes are the project's own code, green boxes are small language models run locally, the orange box is the cloud LLM (comparison system, judge and offline label teacher), and grey boxes are data and artefacts. <!-- src: docs/architecture.md:3 (docs/figures/architecture.png) -->

Table 6: Components of the small-model pipeline.

| Stage | Module (in `src/toyrec/`) | Function | Model and runtime |
|---|---|---|---|
| 1 Understand (reader) | `extract/slm.py`; fallback `extract/rules.py` | fills the preference form | Qwen2.5-0.5B-Instruct, 4-bit, with a LoRA adapter; local (MLX) |
| 2 Find | `retrieval/bm25.py`, `dense.py`, `hybrid.py`, `filters.py` | BM25 and dense retrieval fused by RRF; age, budget and avoid filters; relaxation | bge-small-en-v1.5 embeddings; local |
| 3 Select evidence | `explain/evidence.py` | product facts and up to three review sentences | none |
| 4 Respond (writer) | `explain/writer.py`, `explain/template.py` | two or three sentences from the evidence; rule check, constraint-claim rule, NLI verifier; template fallback | Qwen2.5-1.5B-Instruct, 4-bit, base model; NLI cross-encoder; local |

<!-- src: docs/architecture.md:18-24; docs/cost_and_dependencies.md:30-35; configs/extractor.yaml:4-5; configs/explain.yaml:7-10, 15-16 -->

The preference form, whose fields Table 5 lists (Section 3.6), is the interface between the reader and the rest of the system. A field stays null or empty when the request does not state it. <!-- src: src/toyrec/extract/schema.py:16-22 --> <!-- src: src/toyrec/extract/schema.py:9-22; eval/queries/ANNOTATION_GUIDELINES.md:16-20 --> Each product type maps to one or more catalogue subcategories (Section 3.3). <!-- src: configs/taxonomy.yaml:2-45; src/toyrec/catalog.py:30-48 -->

All local models run on the laptop described in Section 2.1. <!-- src: README.md:96 --> The reader and the writer use MLX and mlx-lm, and the embedding model and the NLI verifier use PyTorch. <!-- src: docs/cost_and_dependencies.md:32-35; src/toyrec/retrieval/dense.py:14-19; src/toyrec/explain/writer.py:124-128 --> Claude Sonnet 5.5 reads and writes in the large-model version and, offline, paraphrased, wrote and labelled part of the reader's training data; Claude Opus 5.5 is the judge. <!-- src: docs/architecture.md:35-40; configs/llm.yaml:2-3; scripts/README.md:20-23 --> Every call that the project code makes to these models passes through one wrapper, `toyrec.llm.parse`. It constrains the output to a JSON schema, runs every call with the effort parameter set to low, and records tokens, latency and cost (Section 5.6). <!-- src: docs/architecture.md:42-43; src/toyrec/llm.py:69-107; configs/llm.yaml:4-6 -->

## 4.2 Understanding the request

The reader is Qwen2.5-0.5B-Instruct (Qwen Team, 2024), a 4-bit MLX build with a LoRA adapter (Hu et al., 2022) of rank 16, alpha 32 and dropout 0.05 on the attention and feed-forward projections of every layer, trained QLoRA-style on the frozen 4-bit base (Dettmers et al., 2023). <!-- src: configs/extractor.yaml:3-5, 10; scripts/training/train_extractor.py:24-31 --> <!-- src: configs/extractor.yaml:10-12; scripts/training/train_extractor.py:25-31 (as committed in 7aebb1f: num_layers -1, q/k/v/o and gate/up/down projections) --> Training ran for 1,000 iterations at batch size 8 and learning rate 2.0e-4, with the loss on the form tokens only and seed 42, and took about five minutes (Appendix B). <!-- src: configs/extractor.yaml:2, 13-15; scripts/training/train_extractor.py:27 --> <!-- src: README.md:87 --> The 4,485 training pairs combine template requests, labelled by construction (some reworded by the cloud LLM), with requests written by the cloud LLM and labelled with label guide v3, the instructions of the large-model reader (Sections 2.2 and 3.5). <!-- src: docs/milestones/m2_checkpoint.md:41; scripts/README.md:20-23; data/README.md:117-118, 122; scripts/training_data/relabel_distilled.py:4; docs/iterations/round_4.md:100-102 -->

At inference the reader receives a one-line instruction, "Fill the toy preference form as JSON.", followed by the request: about 37 input tokens in all. <!-- src: src/toyrec/extract/slm.py:15, 34; results/summary.md:123 --> Decoding is greedy, with at most 160 new tokens and no grammar constraint. <!-- src: configs/extractor.yaml:17-19; src/toyrec/extract/slm.py:30-39 --> The output is validated against the form's schema, and invalid output goes to the rule reader. <!-- src: src/toyrec/extract/schema.py:43-52; src/toyrec/extract/slm.py:42-51 --> Range guards then check every model-read form. An age outside 0-16 years or a budget below Rs 100 defers to the rule reading, as does the budget of a request that mentions dollars when the rule reader finds one. An interest that names small parts, batteries or screens moves to `avoid`. <!-- src: src/toyrec/pipeline.py:98-123 (budget: lines 111-115; moved interests: lines 98-99, 116-119); docs/iterations/round_5.md:92-93 --> Forms are cached by reader, model identifier and exact request text, so re-runs give identical forms. <!-- src: src/toyrec/extract/cache.py:1-4, 18-19; src/toyrec/pipeline.py:59-66, 93-94 -->

The rule reader is both the model-free baseline reader and the fallback. <!-- src: src/toyrec/extract/rules.py:1 --> It uses regular expressions for ages, budgets (including "5k", ranges and dollars at Rs 300 per USD), product types, interests and negated constraints. <!-- src: src/toyrec/extract/rules.py:19-104, 116-219; configs/retrieval.yaml:4 --> The large-model reader sends the request to Claude Sonnet 5.5 with label guide v3 as the system prompt and also falls back to the rule reader on failure. <!-- src: src/toyrec/extract/llm.py:41-75; results/round_final/run_meta.json:24 -->

## 4.3 Finding toys

BM25 (Robertson and Zaragoza, 2009) indexes the title, subcategory, leaf category, features and description of each of the 33,952 products from Amazon Reviews'23 (Hou et al., 2024), with k1 = 1.5, b = 0.75, English stemming and stop-word removal. <!-- src: data/README.md:12; configs/data.yaml:4-6; src/toyrec/catalog.py:25-26; configs/retrieval.yaml:5-7; src/toyrec/retrieval/bm25.py:17-22 --> The dense index embeds the same text, without the leaf category and cut to 1,500 characters, with bge-small-en-v1.5 (Xiao et al., 2023), and searches it exactly by cosine similarity. <!-- src: src/toyrec/retrieval/dense.py:14-46; configs/retrieval.yaml:9-12 --> Each retriever passes up to 200 candidates to RRF (Cormack et al., 2009) with k = 60. <!-- src: configs/retrieval.yaml:8, 14-16; src/toyrec/retrieval/hybrid.py:9-18 -->

The form's interests and the subcategory names of its product type extend the query, so they change the ranking but are never used as filters. <!-- src: src/toyrec/pipeline.py:147-154; src/toyrec/retrieval/filters.py:100-102 --> Hard filters then remove candidates that break the form's constraints:

- **Age.** The child's age must lie within the product's recommended range; a range without an upper bound is taken to span six years. <!-- src: src/toyrec/retrieval/filters.py:36-40; configs/retrieval.yaml:17-19; src/toyrec/catalog.py:19-23 -->
- **Budget.** The price, converted at Rs 300 per USD, must not exceed the budget. A product without a price passes, because 27% of the catalogue has none. <!-- src: src/toyrec/retrieval/filters.py:43-48; configs/retrieval.yaml:3-4; results/summary.md:16 -->
- **Avoid.** Each avoid value has a term list, matched as whole words in the product's own text, not its category labels. Negated mentions ("no small parts", "screen-free") and terms named in the interests do not count. <!-- src: configs/taxonomy.yaml:46-62; src/toyrec/retrieval/filters.py:20-33, 57-97 --> A filled `batteries_required` field overrides the text, but it is missing for 99.8% of products. <!-- src: src/toyrec/retrieval/filters.py:82-95; docs/iterations/round_2.md:41-42 -->

If fewer than ten candidates survive, the filters are relaxed in turn: first avoid, then budget, never age. <!-- src: src/toyrec/pipeline.py:180-191 --> Relaxed items rank below every compliant item, and the result is flagged. <!-- src: src/toyrec/pipeline.py:186-198; docs/failure_modes.md:16 --> The top 10 by fused rank are returned. <!-- src: configs/retrieval.yaml:20; src/toyrec/pipeline.py:198-201 --> A transparent re-scoring stage tested in round 4 was dropped, because it never improved ranking significantly and amplified the small reader's errors (Section 6.1). <!-- src: docs/architecture.md:22; docs/iterations/round_4.md:50-51, 73, 130-131, 138-140 -->

## 4.4 Selecting evidence

Evidence is chosen by rules, without a model. <!-- src: src/toyrec/explain/evidence.py:1 --> For each of the top three toys, the facts are the title, category, recommended age range, price in rupees (or "not listed") and average rating with its number of ratings. <!-- src: src/toyrec/explain/evidence.py:27-33; src/toyrec/explain/writer.py:163-167; configs/explain.yaml:6 --> Up to three review sentences of 40 to 220 characters are added from the product's 15 to 20 stored reviews and labelled [R1] to [R3] for citation. <!-- src: src/toyrec/explain/evidence.py:36-64; data/README.md:13 --> Sentences from four- and five-star reviews come first, ranked by their overlap with the request and interests, with small bonuses for helpful votes, a high rating and a verified purchase. <!-- src: src/toyrec/explain/evidence.py:43-54 --> Facts and quotes form one evidence block. The writer may state only what this block supports, and the claim judge checks each text against the same block (Section 5.2). <!-- src: src/toyrec/explain/writer.py:22-24, 163-167; src/toyrec/eval/grounding.py:1-3 -->

## 4.5 Writing explanations and checking claims

There are three writers. The template fills a fixed sentence pattern with the facts and the first quote, so it is grounded by construction. <!-- src: src/toyrec/explain/template.py:1-11 --> The keyword baseline and rules + template use it, and every model writer falls back to it. <!-- src: src/toyrec/systems.py:7, 30-31; src/toyrec/explain/writer.py:361-362 --> The small-model writer is the base Qwen2.5-1.5B-Instruct model, a 4-bit MLX build with no adapter and no extra training. <!-- src: configs/explain.yaml:7-10; src/toyrec/explain/writer.py:286-289 --> Its prompt holds the instruction, one worked example, the parent's request and the evidence block, and decoding is greedy with at most 120 new tokens. <!-- src: src/toyrec/explain/writer.py:170-175, 292-302; configs/explain.yaml:5 --> The instruction asks for two or three short sentences that use only the listed facts and quotes and cite reviews as [R1] (Appendix C). <!-- src: src/toyrec/explain/writer.py:22-24 --> The large-model writer sends the same instruction, request and evidence, without the example, to Claude Sonnet 5.5. <!-- src: src/toyrec/explain/writer.py:311-315 -->

Because writers still state facts that the evidence does not support (Sections 2.4 and 7.3), each model text passes a sequence of gates (Table 7). <!-- src: docs/iterations/round_5.md:37-39 --> If any gate fails, the template is shown and the reasons are stored. <!-- src: src/toyrec/explain/writer.py:344-365 -->

Table 7: Gates applied to model-written explanations.

| Gate | Check | Small-model pipeline | Large-model version |
|---|---|---|---|
| G0 rule check | every number appears in the evidence or is the child's age or the budget from the form; a money amount is the listed price, or the budget named as such; an age stated for the product lies in its recommended range; at least one valid review citation; at least eight words | yes | yes |
| G1 constraint-claim rule | a claim that the toy has no small parts, needs no batteries, is quiet, screen-free, mess-free or safe must also appear in the evidence, which must not warn against it; sentences that only report missing information are exempt | yes | yes |
| G2 NLI verifier (reject) | every sentence is entailed by the evidence block with probability at least 0.5 | yes | no |

<!-- src: src/toyrec/explain/writer.py:58-98, 133-160, 198-283; configs/explain.yaml:7-18; src/toyrec/systems.py:32-38 -->

G1 exists because the base small writers restated the parent's wishes as product facts, such as "has no small parts" or "safe for newborns". <!-- src: docs/iterations/round_5.md:43-46 --> G2, the local cross-encoder `cross-encoder/nli-deberta-v3-small` (Section 2.4), treats the evidence block as the premise and each sentence, without citation tags, as a hypothesis; its threshold of 0.5 was set a priori. <!-- src: configs/explain.yaml:15-17; src/toyrec/explain/writer.py:104-121, 133-142 -->

The gates were chosen in round 5b by a trust-first rule with a limit of 2% unsupported claims, set after results on the same requests had been seen (Sections 6.1 and 9.3). <!-- src: docs/iterations/round_5.md:77-79 --> The rule selected the 1.5B writer with G0-G2 for the small-model pipeline. The constraint-claim rule (G1) applies to every writer as a safety rule, so the large-model version uses G0 and G1; it met the limit without the NLI gate. <!-- src: docs/iterations/round_5.md:80-83; src/toyrec/systems.py:32-38; results/summary.md:88 (large model: G0 0.007 / 0.91, G1 0.006 / 0.87) -->

## 4.6 Fallbacks and failure handling

When a component fails, the system falls back to a simpler answer instead of stopping; the one deliberate exception is a missing LoRA adapter (Table 8; full register in Appendix D). <!-- src: docs/failure_modes.md:7-25; src/toyrec/extract/slm.py:23-25 -->

Table 8: Failures and their handling.

| Failure | Handling |
|---|---|
| Reader output is not valid JSON or breaks the schema | the rule reader fills the form |
| Cloud call times out (60 s, two retries), is rate-limited, refused, cut off or invalid | a billed call is logged first and the error carries its usage; the rule reader or the template takes over |
| Implausible age or budget, or an avoid value read as an interest | range guards (Section 4.2) |
| Fewer than ten toys pass the filters | avoid, then budget, relaxed (never age); relaxed items ranked last; result flagged |
| Explanation fails a gate | template shown; reasons stored |
| LoRA adapter file missing | the reader stops with an error instead of silently running the base model |
| Cloud spend grows unnoticed | every billed call logged; a warning above $20; an optional hard cap |

<!-- src: docs/failure_modes.md:9-18; configs/llm.yaml:7-10; src/toyrec/llm.py:94-119; src/toyrec/extract/slm.py:23-25 -->

Server-side model fallbacks are switched off, so the compared cloud model cannot change silently during a run. <!-- src: docs/failure_modes.md:10 --> Section 7.6 reports how often the reader fallback, the range guards and relaxation were needed in the final round, and a stress test with adversarial inputs. <!-- src: results/round_final/summary.csv:2-11 (columns empty_results, extract_fallbacks, relaxed, guarded) --> <!-- src: docs/iterations/round_5.md:85 --> The explanation template replaced most of the small-model pipeline's explanations (Section 7.3). <!-- src: results/summary.md:63 -->

## 4.7 Demo application

A Streamlit application (`app/streamlit_app.py`) runs any of the four final systems on a typed or example request. <!-- src: app/streamlit_app.py:19-42 --> It shows the preference form with its reading time and input tokens, and notes any reader fallback or relaxation. <!-- src: app/streamlit_app.py:46-55 --> The ranked list adds type and interest match scores, displayed for transparency but not used for ranking. <!-- src: app/streamlit_app.py:57-73 --> For the top three toys it shows the explanation, its source, the reasons for any template fallback and the quoted reviews. <!-- src: app/streamlit_app.py:75-88 --> The application runs on the Amazon research catalogue; the planned Lamaa World catalogue test has not been done. <!-- src: src/toyrec/catalog.py:16-18; docs/milestones/m2_checkpoint.md:44 -->

# 5 Evaluation methodology

The evaluation measures how well each system reads requests (RQ1), finds suitable toys (RQ2) and explains them honestly (RQ3), and what it costs in tokens, time and money (RQ4). These are the measures promised in Milestone 1, apart from the human check, which has not yet been done (Section 5.5). <!-- src: docs/milestones/m1_project_definition.pdf:p3 --> The final comparison in Section 7 comes from `results/summary.md`, which a script generates from the final round's result files; no number in it is typed by hand. <!-- src: results/summary.md:1-3; README.md:28-29; scripts/reports/make_summary.py:1-5 --> The writer ablation and the gate comparison come from round 5. <!-- src: results/summary.md:72, 81; reproduce.sh:31 --> The test set is the 90 parent requests of Section 3.6, generated by the AI coding agent, cross-checked by AI review agents and not yet reviewed by the author. <!-- src: results/summary.md:3; README.md:117-125 -->

## 5.1 Systems compared

The four systems (Table 9) share the catalogue, indexes, evidence selection and template code, and differ in the reader, the retrieval set-up and the writer. <!-- src: src/toyrec/systems.py:7, 29-38 --> The keyword baseline stands for what a store can do today. <!-- src: src/toyrec/systems.py:6-7 --> Rules + template shows what the form-driven pipeline achieves without a language model to read the request or write the explanations; its dense retrieval still uses the embedding model. <!-- src: src/toyrec/systems.py:30-31; configs/retrieval.yaml:9-10 --> The large-model version replaces the reader and writer of the small-model pipeline with Claude Sonnet 5.5, drops the NLI gate and keeps everything else. <!-- src: src/toyrec/systems.py:32-38 -->

Table 9: The four systems of the final comparison.

| System | Reader | Retrieval and filters | Explanations (top three toys) |
|---|---|---|---|
| Keyword baseline (B0_bm25) | rule reader, used for the age and budget filters | BM25 on the raw request; age and budget filters | template |
| Rules + template (M_rules_final) | rule reader | hybrid retrieval with the query from the form; age, budget and avoid filters; relaxation | template |
| Small-model pipeline (M_slm_final) | Qwen2.5-0.5B with LoRA | as for rules + template | Qwen2.5-1.5B base writer; gates G0, G1, G2; template fallback |
| Large-model version (L_llm_final) | Claude Sonnet 5.5, label guide v3 | as for rules + template | Claude Sonnet 5.5 writer; gates G0, G1; template fallback |

<!-- src: src/toyrec/systems.py:7, 30-38; configs/explain.yaml:7-10; results/round_final/run_meta.json:16-31 -->

The keyword baseline and rules + template share the rule reader, so their reading scores are identical. <!-- src: results/summary.md:31 --> The large-model version retrieves with its own form, so its explanations cover partly different products. <!-- src: results/summary.md:72; docs/code_review_findings.md:64 -->

Six retrieval-only variants support the error analysis (Section 7.5). They use the small-model, large-model and gold forms, the last as an oracle reader; each model's form with the other model's interests; and the small-model form with unpriced toys ranked last when the form has a budget. <!-- src: src/toyrec/systems.py:51-60; src/toyrec/pipeline.py:195-197; results/summary.md:92-101 --> The round-5 writer study (Section 6.1) compared 0.5B and 1.5B small writers on the same products and the large-model writer on its own retrieval, with 270 explanations each and a title-only, no-evidence ablation. <!-- src: docs/iterations/round_5.md:11-18; src/toyrec/systems.py:41-48; results/summary.md:72 --> That round used the earlier reader and label guide v2. <!-- src: results/round_5/run_meta.json:4-5 --> Section 8 adds local open-weight models (RQ5).

## 5.2 Relevance judging

No human relevance labels exist for these requests, so Claude Opus 5.5, a different model from the comparison system, grades relevance. <!-- src: docs/milestones/m2_checkpoint.md:42, 48; configs/llm.yaml:2-3 --> Section 5.5 audits it.

Judging uses pooling. In each round, the top 10 products of every system for every request form the pool, and each pooled pair without a grade is graded once. <!-- src: src/toyrec/eval/judge.py:1-5, 65-78; scripts/evaluation/run_eval.py:157-158 --> The judge sees the request and, for up to 15 products per call, a card with the title, category, recommended age, price in rupees (or "unknown") and up to 350 characters of the product's features or, failing those, its description. <!-- src: src/toyrec/eval/judge.py:39-44, 65, 79-82 --> It grades 2 for a good fit (suitable age, within budget or unpriced, matching the request, breaking no constraint), 1 for a reasonable partial fit and 0 otherwise. <!-- src: src/toyrec/eval/judge.py:21-27 -->

Grades are cached and reused across rounds. Each grade records the judge model, the prompt version and a hash of the request text. It counts only while that text is unchanged, so an edited request is judged afresh. <!-- src: src/toyrec/eval/judge.py:47-62, 67, 86-90; docs/code_review_findings.md:47 --> Unjudged products would count as not relevant, a known distortion of incomplete judgments (Buckley and Voorhees, 2004), but in the final round every top-10 product of all ten systems had a grade. <!-- src: src/toyrec/eval/judge.py:4; results/round_final/summary.csv:2-11 (column unjudged@10) --> Because pooled metrics depend on the pool, earlier systems are re-scored whenever it grows (Section 2.5). <!-- src: docs/iterations/round_1.md:50-51; docs/iterations/round_3.md:15-16 --> In round 3, pool growth moved the NDCG@10 of unchanged systems by at most 0.0013 per sub-round and by 0.003-0.004 in total from 3a to 3e. <!-- src: docs/iterations/round_3.md:68-70 -->

Claim support is judged in the manner of FActScore (Min et al., 2023). Claude Opus 5.5 receives each explanation with exactly the evidence block its writer saw; a text from the no-evidence ablation is checked against the block the writer would otherwise have seen. It splits the text into atomic factual claims, ignores pure opinion, and labels each claim supported or unsupported. <!-- src: src/toyrec/eval/grounding.py:1-5, 21-27; scripts/evaluation/eval_explanations.py:68-69, 80-90 --> Judgments are cached under a hash of the prompt version, text and evidence. <!-- src: src/toyrec/eval/grounding.py:44-45, 60-63 --> A skipped explanation is recorded as missing, never as grounded, and none was skipped in the final round. <!-- src: src/toyrec/eval/grounding.py:57-59, 81-90; results/round_final/explanations_summary.csv:2-7 (column n_unjudged) --> All tables use one snapshot of this cache, in which a text's first judgment counts. <!-- src: scripts/evaluation/rescore_grounding.py:1-4; docs/iterations/round_5.md:73-75 -->

## 5.3 Metrics

Table 10 defines the metrics. A product counts as relevant at grade 1 or above. <!-- src: src/toyrec/eval/metrics.py:20-39 -->

Table 10: Metrics by research question.

| RQ | Metric | Definition |
|---|---|---|
| RQ1 | Field accuracy | mean correctness over age, budget, product type and avoid; age within half a month, budget within 1%, type and the avoid set exact; a null prediction is correct only if the gold value is null |
| RQ1 | All four hard fields exact | share of requests with all four fields correct |
| RQ1 | Interests F1 | soft set F1 over topics; two topics match when they share a content-word stem |
| RQ2 | NDCG@10 | gain 2^g - 1 for grade g with a log2 rank discount, normalised by the ideal ordering of all judged products for the request |
| RQ2 | Recall@10 | relevant products in the top 10 / all judged-relevant products |
| RQ2 | R-cap@10 (capped recall) | relevant products in the top 10 / min(10, number judged relevant) |
| RQ2 | P@10 (precision at 10) | share of the top 10 that is relevant |
| RQ2 | Violations@10 | share of the top 10 breaking the gold age, budget or avoid constraint; also reported per constraint |
| RQ2 | Unpriced@10 | on requests with a gold budget, share of the top 10 without a listed price |
| RQ3 | Unsupported-claim rate | share of an explanation's factual claims that the evidence does not support; mean per explanation and claim-weighted |
| RQ3 | Any unsupported | share of explanations with at least one unsupported claim |
| RQ3 | Fallback rate; own-text share | share of shown explanations replaced by the template; one minus the fallback rate |
| RQ4 | Tokens | cloud and local tokens in and out per request, for reading plus three explanations |
| RQ4 | Latency | median and 95th percentile of the time per request |
| RQ4 | Cloud cost | US dollars per 1,000 requests at list prices |

<!-- src: src/toyrec/eval/metrics.py:9-109; scripts/evaluation/run_eval.py:43-49, 166-173, 196-197; results/summary.md:7, 16, 57, 114; scripts/evaluation/eval_explanations.py:101-116; scripts/reports/make_summary.py:124 -->

NDCG@10 follows Järvelin and Kekäläinen (2002). Three choices need explanation. First, both standard and capped recall are reported, because the "Recall@10" of rounds 1-3 had been capped recall, which equals P@10 for almost every request. <!-- src: docs/iterations/round_4.md:21-22; src/toyrec/eval/metrics.py:29-31 --> Standard recall, for its part, cannot reach 1 when more than ten products are relevant. <!-- src: results/summary.md:7 --> Second, violations are checked by applying the filters' own checks, including the avoid matcher, with the gold form. The measure is therefore a keyword proxy, not a safety inspection, and a system that filters with a correct form scores zero by construction. <!-- src: results/summary.md:7; src/toyrec/retrieval/filters.py:105-111 --> Third, unpriced@10 exists because unknown prices pass the budget filter. <!-- src: results/summary.md:16; docs/failure_modes.md:23 --> Explanations are scored as the writer's raw text, as shown to the parent, and in the no-evidence ablation. <!-- src: results/summary.md:57 --> The mean rate per explanation excludes texts without factual claims. <!-- src: scripts/evaluation/eval_explanations.py:105-115 --> Honesty is measured, but helpfulness and fluency are not. <!-- src: docs/iterations/round_5.md:101 -->

## 5.4 Statistical analysis

The request is the unit of analysis: ranking and reading metrics are averaged over the 90 requests, and unpriced@10 over the requests that state a budget. <!-- src: scripts/evaluation/run_eval.py:160-195 (unpriced@10: lines 170-172, 193); results/summary.md:3 --> CIs are 95% percentile bootstrap intervals (Efron and Tibshirani, 1993) from 10,000 resamples of requests with seed 42; a Milestone 1 design note had planned 1,000. <!-- src: src/toyrec/eval/stats.py:8-12; docs/project_definition/supporting/04_evaluation_plan.md:3-5 --> Paired comparisons match systems by request. They report the mean difference with a paired bootstrap CI and a two-sided Wilcoxon signed-rank test (Wilcoxon, 1945), with zero differences split between the signs. <!-- src: src/toyrec/eval/stats.py:29-38; scripts/evaluation/run_eval.py:205-214 --> Per-field reading accuracy is binary, so readers are compared with an exact McNemar test (McNemar, 1947) on the requests that only one of them read correctly. <!-- src: src/toyrec/eval/stats.py:41-47; results/summary.md:40 --> The three explanations of a request are correlated, so their CIs come from a cluster bootstrap over requests. <!-- src: configs/explain.yaml:6; src/toyrec/eval/stats.py:15-26; results/summary.md:68 --> The shown explanations of two systems are compared through each request's unsupported share, again with the Wilcoxon test. <!-- src: scripts/reports/make_summary.py:116-123; results/summary.md:70 -->

The final tables report unadjusted p-values. <!-- src: scripts/reports/make_summary.py:54-67 --> Round 4 checked one ablation against a Bonferroni threshold, but no family-wise correction such as Holm's (Holm, 1979) is applied to the final comparison. Single p-values near 0.05 therefore deserve caution. <!-- src: docs/iterations/round_4.md:73-76; scripts/reports/make_summary.py:54-67, 83-91 (no correction applied) --> A difference whose CI includes zero is called not significant. This is not evidence of equivalence, because no equivalence margin was set in advance. <!-- src: src/toyrec/eval/stats.py:29-38 -->

## 5.5 Validity checks

Because the evaluation rests on AI-generated requests and AI judges, it was checked in several ways, mostly by multi-agent Claude Code workflows. Their agents test consistency and correctness, not agreement with independent humans. <!-- src: README.md:133-135; docs/code_review_findings.md:3-4; docs/judge_audit.md:36-37 -->

**Blind judge audit.** A random sample of 120 judged pairs, stratified by grade (40 each, from 62 requests, seed 42), was graded blind by two annotator agents. They saw the judge's card and rubric but not its grade, and a third agent graded the 5 pairs on which they disagreed, to settle the consensus. <!-- src: docs/judge_audit.md:5-10 --> Against this consensus, the judge reached a quadratic-weighted kappa (Cohen, 1968) of 0.862 and an exact agreement of 0.833. <!-- src: docs/judge_audit.md:17-18 --> The annotators agreed with each other at 0.958 exact and kappa 0.971. <!-- src: docs/judge_audit.md:16 --> The judge was stricter on 14.2% of pairs and more lenient on 2.5%, which would, if anything, understate NDCG for all systems. <!-- src: docs/judge_audit.md:21, 31-33 --> Agreement on a stratified sample is not a population estimate. <!-- src: docs/judge_audit.md:37-38 -->

**Claim-judge test-retest.** Parallel shards judged 487 identical texts twice. The two judgments agreed for 93.4% of texts on whether an unsupported claim was present, and the unsupported rate differed by 0.071 per text on average. <!-- src: docs/iterations/round_5.md:73-75; results/judge_audit/grounding_test_retest.json:2-4 -->

**Adversarial code reviews.** In two reviews, finder agents proposed defects, and a finding stood only if two sceptic agents, told to refute by default, both confirmed it. <!-- src: docs/code_review_findings.md:3-4 --> The first review (86 agents) confirmed 33 findings before round 4. The second, a final verification (54 agents), confirmed 11 code defects and 13 number errors in the documents. <!-- src: docs/code_review_findings.md:9, 51, 67; docs/iterations/round_4.md:16-17; docs/milestones/m2_checkpoint.md:59-61 --> Some fixes changed reported numbers (Section 6.2). The code defects were fixed with regression tests, 268 tests in total, and the number errors were corrected. <!-- src: docs/milestones/m2_checkpoint.md:59-61; docs/code_review_findings.md:67 -->

**Documentation audit.** A final multi-agent audit of the documents confirmed and corrected 22 errors. <!-- src: docs/progress_log.md:20; docs/milestones/m2_checkpoint.md:62 -->

**Leakage checks.** A phrase-level check compares distinctive content-word n-grams of training data and prompts with those of the evaluation requests. <!-- src: src/toyrec/eval/leakage.py:1-7, 16-44 --> Every training-data script drops rows that share a content 4-gram with a request. <!-- src: scripts/README.md:24; scripts/training_data/make_extractor_data.py:208; scripts/training_data/distill_extractor_data.py:90; scripts/training_data/paraphrase_extractor_data.py:75; scripts/training_data/relabel_distilled.py:72 --> The examples of label guide v3 share no 3- or 4-gram with any request (Section 3.5). <!-- src: docs/iterations/round_4.md:96-102; docs/failure_modes.md:24 -->

**Run records.** The evaluation script now records each run's git commit, models and prompt versions, and stored runs are reused only for unchanged request texts. <!-- src: scripts/evaluation/run_eval.py:6-8, 81-104 --> This record was added late: rounds 1-4b have none, and round 5's was reconstructed afterwards from the configurations. <!-- src: directory listings of results/round_1 to results/round_4b (no run_meta.json in any of them); results/round_5/run_meta.json:2 --> The final round's record shows uncommitted code changes at run time, so its commit hash alone does not pin the code. <!-- src: results/round_final/run_meta.json:2-3 -->

**Remaining threats.** These checks do not remove the four limits stated in Section 1.3: requests and gold forms generated and cross-checked by AI agents (13 of the 63 accepted changes ruled on by the coding agent itself) and not yet reviewed by the author; a judge and audit annotators from the model family of the large-model version; the same requests in every round; and no human check of relevance and honesty. <!-- src: README.md:117-125; docs/iterations/round_4.md:9-15 --> <!-- src: docs/iterations/round_5.md:102-103; docs/judge_audit.md:36-37 --> <!-- src: README.md:128-129; docs/iterations/round_1.md:13; docs/iterations/round_3.md:68; docs/iterations/round_4.md:14-15, 143-146; results/summary.md:3 --> <!-- src: docs/milestones/m2_checkpoint.md:42; docs/milestones/m1_project_definition.pdf:p3 --> Section 9.3 discusses them.

## 5.6 Cost accounting

For every Claude application programming interface (API) call made by the project code that receives a response, the wrapper `toyrec.llm.parse` (Section 4.1) appends the model, purpose, tokens, latency, cost and stop reason to `results/llm_costs.jsonl`. <!-- src: docs/architecture.md:42-43; src/toyrec/llm.py:4, 94-107 --> The line is written before the output is validated, so billed calls that end in a refusal, a cut-off or invalid output are counted. <!-- src: src/toyrec/llm.py:1-7 --> Cost is tokens times the list prices in `configs/llm.yaml`: per million tokens, $2.0 in and $10.0 out for Claude Sonnet 5.5, and $4.0 and $20.0 for Claude Opus 5.5. <!-- src: configs/llm.yaml:11-13; src/toyrec/llm.py:58-60 --> A warning appears once spend passes $20. The optional hard cap was left unset, although Milestone 1 named a hard cap of USD 100. <!-- src: configs/llm.yaml:9-10; docs/milestones/m1_project_definition.pdf:p3 -->

Per-request cost covers the reading step and the three explanations. <!-- src: results/summary.md:114 --> Cloud tokens come from the API's usage report, and a cached form reports the usage of its original call. <!-- src: src/toyrec/llm.py:101-104; src/toyrec/extract/cache.py:3-4 --> Local tokens of the reader and the writer are counted with each model's tokeniser over prompt and output (the embedding model and the NLI verifier are not counted); local computation is not priced, and electricity is not counted. <!-- src: src/toyrec/extract/slm.py:35-39; src/toyrec/explain/writer.py:301-304; scripts/evaluation/run_eval.py:62-75; results/summary.md:114, 116 --> Latency is the time per request for reading, retrieval and explanation, reported as the median (p50) and the 95th percentile (p95). <!-- src: src/toyrec/pipeline.py:166-209; scripts/evaluation/run_eval.py:196-197 --> Models and indexes are loaded before timing, and model readers report their own generation time, also on cache hits. <!-- src: src/toyrec/pipeline.py:126-127, 173-174 --> The cloud writer's three explanations run in parallel and the local writer's in sequence, which favours the large-model version. <!-- src: src/toyrec/explain/generate.py:18-22 -->

Table 11: Claude API spend logged by the project code, by role (all rounds; list prices).

| Role | Model | Calls | Input tokens | Output tokens | USD |
|---|---|---|---|---|---|
| judge: claim support | `claude-opus-5-5` | 702 | 2,200,380 | 665,200 | $22.11 |
| judge: relevance grades | `claude-opus-5-5` | 464 | 1,018,097 | 61,287 | $5.30 |
| comparison system: writing explanations | `claude-sonnet-5-5` | 1,232 | 633,081 | 188,551 | $3.15 |
| teacher: relabel with guide v3 (final) | `claude-sonnet-5-5` | 100 | 276,189 | 138,535 | $1.94 |
| teacher: relabel with guide v2 (4b) | `claude-sonnet-5-5` | 100 | 277,689 | 136,951 | $1.92 |
| teacher: label distilled requests (3e) | `claude-sonnet-5-5` | 100 | 240,006 | 136,350 | $1.84 |
| teacher: write distilled requests (3e) | `claude-sonnet-5-5` | 100 | 241,611 | 127,459 | $1.76 |
| teacher: paraphrase training requests (3b/3c) | `claude-sonnet-5-5` | 120 | 164,573 | 123,521 | $1.56 |
| comparison system: reading requests | `claude-sonnet-5-5` | 296 | 386,232 | 15,916 | $0.93 |
| **Total** | | 3,214 | 5,437,858 | 1,593,770 | **$40.52** |

<!-- src: docs/cost_and_dependencies.md:7-18 -->

The logged spend was $40.52 over 3,214 calls, and judging claim support was the largest item (Table 11). <!-- src: docs/cost_and_dependencies.md:9, 18 --> The Claude Code coding agent's usage is not included, because it ran under the developer's own subscription. <!-- src: docs/cost_and_dependencies.md:3 --> The main dependency risks are price or model changes and outages of the cloud API, unpinned Hugging Face model files and an MLX runtime limited to macOS. <!-- src: docs/cost_and_dependencies.md:43-45 --> In mitigation, the cloud model is kept off the deployed path, judgments are cached, and the rule reader and template are portable fallbacks. <!-- src: docs/cost_and_dependencies.md:43-45 --> Per-request results are in Section 7.4.

# 6 Iterative development

The system reached its final form through five evaluate-analyse-improve rounds, with sub-rounds 3a-3e, 4b and 5b. <!-- src: docs/milestones/m2_checkpoint.md:14; docs/iterations/round_3.md:18,47,54,63,72; docs/iterations/round_4.md:94; docs/iterations/round_5.md:48 --> The rounds followed the stage order planned in Milestone 1: keyword search, meaning-based search, reading the request, a visible score and explanations. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext -layout, lines 61-72) --> Each round is documented in `docs/iterations/`. <!-- src: docs/iterations/round_1.md:1-53; docs/iterations/round_5.md:1-103 --> All rounds were run on 28 November 2026 with the Claude Code coding agent, which from that date wrote most of the code, documents and figures under the author's direction (Appendix F). <!-- src: docs/iterations/round_1.md:3; docs/iterations/round_5.md:3; docs/progress_log.md:15-18; git commit 056e6d4 (final round re-run, dated 2026-11-28); README.md:77 -->

Two cautions apply. The evaluation set, the judged pool and parts of the code changed between rounds, so scores from different rounds are not directly comparable (Section 6.2). <!-- src: docs/iterations/round_2.md:32-33; docs/iterations/round_3.md:68-70; docs/iterations/round_4.md:5-7 --> Every round was also evaluated on the same requests (the 80 drafts in rounds 1-3; from round 4, the 90 AI-reviewed requests, which include them) with no held-out split, so the final comparison carries some selection bias for all systems (Section 9.3). <!-- src: docs/iterations/round_1.md:13; docs/iterations/round_2.md:16; docs/iterations/round_3.md:68; docs/iterations/round_4.md:14-15,143-145; docs/iterations/round_5.md:79; README.md:128-129 -->

## 6.1 Rounds 1-5

Table 12 summarises the rounds. Ranking quality is NDCG@10 (Section 5.3) with 95% bootstrap CIs; differences are paired and tested with the Wilcoxon signed-rank test (Section 5.4). <!-- src: docs/iterations/round_1.md:14-15; docs/iterations/round_2.md:16,23; results/summary.md:3,18 -->

Table 12: Summary of the development rounds. CIs are given where the round report gives them; scores from different rounds are not directly comparable. <!-- src: docs/iterations/round_2.md:32-33; docs/iterations/round_4.md:5-7 -->

| Round | Hypothesis | Change | Key result | Decision |
|---|---|---|---|---|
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
| Final | Re-run after the K4 fix (Section 6.2) | Label guide v3; relabelled data; retrained reader | Small-model pipeline 0.745 [0.702, 0.786]; large-model version 0.805 [0.769, 0.839] | Reported in Section 7 |

<!-- src (by row): 1 docs/iterations/round_1.md:6-7,10-15,20,36-38,50-53 | 2 docs/iterations/round_2.md:6-7,10-13,25-26,35-37,45-48 | 3a docs/iterations/round_3.md:7-9,23,28,42-45 | 3b docs/iterations/round_3.md:48-52 | 3c docs/iterations/round_3.md:55-61 | 3d docs/iterations/round_3.md:63-66 | 3e docs/iterations/round_3.md:73-80,98-99,103-105,115 | 4 docs/iterations/round_4.md:6-7,9-15,35-36,73,89-92 | 4b docs/iterations/round_4.md:103-105,129-130,138-140 | 5 docs/iterations/round_5.md:7-17,27-28,48 | 5b docs/iterations/round_5.md:49-54,61,80-81 | Final docs/iterations/round_4.md:96-102; results/summary.md:13-14 -->

### Round 1: keyword baseline and evaluation harness

Round 1 expected a store-style baseline to give usable but noisy results and built the evaluation harness. <!-- src: docs/iterations/round_1.md:6-7 --> The keyword baseline ranks products by BM25 over title, category and description, with age and budget filters from the rule reader. <!-- src: docs/iterations/round_1.md:10-12 --> The harness used 80 draft requests and pooled relevance grades (0, 1 or 2) from the judge, Claude Opus 5.5. <!-- src: docs/iterations/round_1.md:13-15 --> The baseline's NDCG@10 of 0.849 [0.810, 0.885] was inflated: only one system had been judged, so the ideal ranking was its own list re-sorted. <!-- src: docs/iterations/round_1.md:20,36-38 --> Keyword search matched incidental words, returning a tarot deck for the five-year-old who loves cars, and ignored negation, returning only liquid-crystal display (LCD) tablets for a drawing tablet that is "not electronic, no batteries". <!-- src: docs/iterations/round_1.md:39-43 --> The rule reader read age and budget nearly perfectly but product type (0.625) and interests (soft F1 0.400) poorly; as the coding agent wrote both the rules and the requests, the age and budget scores are optimistic. <!-- src: docs/iterations/round_1.md:26-30,44-47 --> The decision was to judge the union of all systems' top-10 lists and add meaning-based retrieval. <!-- src: docs/iterations/round_1.md:50-53 -->

### Round 2: meaning-based retrieval

Round 2 tested whether sentence embeddings match what the parent means where BM25 matches incidental words. <!-- src: docs/iterations/round_2.md:6-7 --> The judged pool became the union of every system's top 10 (1,491 judgments). <!-- src: docs/iterations/round_2.md:10-11 --> Dense retrieval (B1_dense) used bge-small-en-v1.5 embeddings, and hybrid retrieval (B2_hybrid) fused the BM25 and dense lists by RRF (k = 60). <!-- src: docs/iterations/round_2.md:12-13 --> On the shared pool the baseline fell from 0.849 to 0.689, which confirmed the inflation. <!-- src: docs/iterations/round_2.md:32-33 --> Hybrid retrieval beat the baseline by +0.103 [+0.067, +0.139] (p < 0.001) but tied with dense retrieval (+0.001 [-0.033, +0.035], p = 0.89). <!-- src: docs/iterations/round_2.md:25-26 --> It was kept because its CI for the gain over the baseline was narrower than dense retrieval's ([+0.067, +0.139] against [+0.049, +0.155]) and because it gives BM25 a say on exact product words such as brands and "marble run". <!-- src: docs/iterations/round_2.md:24-25,35-37 --> Constraint violations stayed at about 10%: better retrieval does not make a system obey "no small parts", so the next round turned to the reader. <!-- src: docs/iterations/round_2.md:38-40,45-48 -->

### Round 3: reading the request (3a-3e)

Round 3 tested whether a preference form read from the request could sharpen the query and enforce constraints, and whether a small model fine-tuned for this job (Qwen2.5-0.5B with a LoRA adapter, about 37 input tokens per request) reads requests about as well as the large model (Claude Sonnet 5.5, about 1,040 input tokens). <!-- src: docs/iterations/round_3.md:7-9 --> Three systems shared the hybrid retrieval and differed only in the reader: rules (M_rules), the small model (M_slm) and the large model (L_llm). <!-- src: docs/iterations/round_3.md:12-15 -->

**3a.** Reading constraints into the form cut violations from 10.6% to 3.3% (rules against hybrid retrieval alone, p = 0.02). <!-- src: docs/iterations/round_3.md:26 --> The large model ranked best (0.790 [0.741, 0.836]). <!-- src: docs/iterations/round_3.md:24 --> The small model, trained on template data, scored 0.690 [0.632, 0.746], below rules by 0.055 (p = 0.009). <!-- src: docs/iterations/round_3.md:23,28 --> It left interests empty for 57 of 80 requests and had memorised the templates (validation loss 0.001). <!-- src: docs/iterations/round_3.md:42-43 -->

**3b-3d.** 3b added catalogue phrases and fact-checked paraphrases written by the large model; NDCG@10 rose to 0.709 [0.651, 0.765]. <!-- src: docs/iterations/round_3.md:48-51 --> 3c aligned two labelling conventions with the annotation guidelines, without touching the evaluation set (the toy asked for counts as an interest; Preschool products are typed by leaf category), and reached 0.725 [0.670, 0.778]. <!-- src: docs/iterations/round_3.md:55-61 --> 3d trained the 1.5B model on the same data and scored 0.714 [0.657, 0.769]: three times the parameters bought nothing. <!-- src: docs/iterations/round_3.md:63-65 --> Validation loss reached 0.000 while accuracy on real phrasing stayed flat, a synthetic-to-real distribution shift. <!-- src: docs/iterations/round_3.md:65-66 -->

**3e.** The large model wrote 1,997 realistic parent messages seeded by catalogue products (its prompt quoted one evaluation clause; Section 6.2) and labelled them with the large-model reader's instructions, at a one-off cost of $3.60; 1,798 of them, merged with 2,700 template examples, gave 4,498 training rows, and the other 199 went to validation. <!-- src: docs/iterations/round_3.md:73-79 --> Validation loss ended at 0.077, not near zero as before. <!-- src: docs/iterations/round_3.md:80 --> Product-type accuracy rose from 0.625 to 0.788, equal to the large model, and field accuracy over the four hard fields reached 0.934 against 0.941 (large minus small +0.006 [-0.022, +0.034], p = 0.73). <!-- src: docs/iterations/round_3.md:86,89,98 --> Interests remained the gap (F1 0.408 against 0.699, p < 0.001), and the large model still ranked better (NDCG@10 +0.051 [+0.023, +0.080]). <!-- src: docs/iterations/round_3.md:88,98-99 --> Distillation, not size, had closed the gap on the structured fields, so the distilled reader was adopted (Figure 7). <!-- src: docs/iterations/round_3.md:103-105,115 -->

![Small-model reader accuracy in sub-rounds 3a-3e](../../results/figures/slm_iterations.png)

Figure 7: Small-model reader accuracy in sub-rounds 3a-3e on the 80 draft requests: product type (left) and all four hard fields exact (right). <!-- src: scripts/reports/make_figures.py:57-58,64-65,68,89 --> Dashed lines mark the rule reader and the large model in round 3e. <!-- src: scripts/reports/make_figures.py:76-78,90 --> Scores are as recorded in round 3, before the evaluation-set review and the code-review fixes. <!-- src: scripts/reports/make_figures.py:89-90 -->

### Round 4: a visible score and aligned labels (4, 4b)

Round 4 was the first on the 90 AI-reviewed requests and on code corrected by the first code review (Section 6.2); every compared system was re-run. <!-- src: docs/iterations/round_4.md:6-7,14-15 --> It tested whether a visible score (fused retrieval rank, type match, interest match and rating) would rank better than the fused rank alone. <!-- src: docs/iterations/round_4.md:35-36 --> It did not: every scored-minus-unscored difference was below 0.01 in absolute value, with p > 0.3. <!-- src: docs/iterations/round_4.md:73 --> In the component ablation only removing the rating had an effect (+0.007 [+0.002, +0.012], p = 0.022), which did not survive a Bonferroni correction for the round's nine paired tests. <!-- src: docs/iterations/round_4.md:59,74-76 --> The round also exposed convention drift: the evaluation-set review had tightened the product-type convention, leaving 39% of gold forms without a type. <!-- src: docs/iterations/round_4.md:81-84 --> The small model's product-type accuracy fell from 0.788 to 0.689, mostly through over-assigning a type; the large model, which reads its instructions at inference time, rose to 0.856. <!-- src: docs/iterations/round_4.md:81-86 -->

**4b.** A single label guide (v2) with the clarified conventions became the large-model reader's prompt and was used to relabel the 1,984 distilled training messages; the small model was then retrained. <!-- src: docs/iterations/round_4.md:103-105 --> The gain was small and not significant: NDCG@10 +0.015 [-0.007, +0.039] (p = 0.72), with product-type accuracy 0.711 against the large model's 0.822. <!-- src: docs/iterations/round_4.md:115,129-130 --> The scorer's effect was -0.024 [-0.048, -0.002] for the small model (p = 0.068) and +0.012 [-0.004, +0.029] for the large model (p = 0.29). <!-- src: docs/iterations/round_4.md:130-131 --> Because it gave no significant gain for any reader in round 4 and amplified reading errors in 4b, the scorer was dropped; its components are shown only in the demo. <!-- src: docs/iterations/round_4.md:138-140 --> The 4b results were later set aside because guide v2 contained evaluation phrases (Section 6.2). <!-- src: docs/iterations/round_4.md:96-102 -->

### Round 5: honest explanations (5, 5b)

Round 5 tested whether writing only from selected evidence, with a rule claim check and a template fallback, keeps explanations honest, and whether the small model can write without extra training, as Milestone 1 planned. <!-- src: docs/iterations/round_5.md:7-9 --> Five writers were compared: the template, the base 0.5B model with and without one worked example, the base 1.5B model with the example, and Claude Sonnet 5.5. <!-- src: docs/iterations/round_5.md:13-15 --> The small-model writers shared one retrieval; the large-model writer used its own. <!-- src: docs/iterations/round_5.md:12-13; results/summary.md:72 --> The models explained the top three toys of all 90 requests, with and without evidence, and the judge checked every claim against the product facts and review quotes selected as evidence for that toy, also in the no-evidence ablation. <!-- src: docs/iterations/round_5.md:15-18; scripts/evaluation/eval_explanations.py:68-69,88,93 -->

Evidence cut the large model's unsupported claims from 38.5% to 0.7%, but the small models' only from 43.3% to 34.0% (0.5B with the example) and from 35.8% to 24.7% (1.5B). <!-- src: docs/iterations/round_5.md:26-28,37-39 --> The rule check alone did not make the small writers honest: the writer specified in Milestone 1 looked honest only because it almost never cited a review, and with a worked example the 0.5B writer restated the parent's constraints as product facts, such as "has no small parts" (Section 7.3). <!-- src: docs/iterations/round_5.md:40-42 --> <!-- src: docs/iterations/round_5.md:26,43-46 -->

**5b.** A constraint-claim rule (G1) now requires any claim about small parts, batteries, noise, screens, mess or safety to appear in the evidence. <!-- src: docs/iterations/round_5.md:50-51 --> A local NLI cross-encoder (about 142M parameters) then rejects the text unless every sentence is entailed by the evidence at a threshold set in advance (G2), or drops the non-entailed sentences (G3). <!-- src: docs/iterations/round_5.md:52-54 --> For the 1.5B writer, G2 cut unsupported claims from 12.8% with the rule check alone to 1.1% but let its own text through in only 7% of explanations; G3 showed its own text in 42% of explanations but left 5.1% of claims unsupported (7.2% for the 0.5B writer). <!-- src: docs/iterations/round_5.md:60-61,69-71 --> The final configuration followed a trust-first rule, set after the results had been seen: unsupported claims at most 2%, then as much model text as possible. <!-- src: docs/iterations/round_5.md:78-79 --> It selected the 1.5B writer with the worked example, G1 and G2 for the small-model pipeline, and Claude Sonnet 5.5 with G1 (0.6% unsupported, own text in 87%) for the large-model version. <!-- src: docs/iterations/round_5.md:80-82 --> A stress test of 13 adversarial cases then led to three output guards on the model readers' forms (Section 7.6). <!-- src: docs/iterations/round_5.md:85-93; git commit 4249e84 (commit message) -->

## 6.2 What the reviews changed

The main reviews were Claude Code multi-agent workflows: a review of the evaluation set, a blind audit of the relevance judge (Section 5.5), two adversarial code reviews and a documentation audit. <!-- src: README.md:133-135; docs/code_review_findings.md:3 --> All reviewers were Claude agents launched by the coding agent, so the reviews check consistency and correctness but are not independent human reviews. <!-- src: README.md:76,130-135; docs/code_review_findings.md:3; docs/judge_audit.md:36-37 -->

**Evaluation set.** The review of the evaluation set before round 4 (Section 3.6) accepted 63 changes to difficulty, interests and product type, 13 of them decided by the coding-agent session that had drafted the requests, and added ten requests (q081-q090) to fill coverage gaps. <!-- src: docs/iterations/round_4.md:9-13; README.md:120-121 --> <!-- src: docs/iterations/round_4.md:14-15 --> Its tightened product-type convention lowered the small reader's product-type accuracy in round 4 (Section 6.1). <!-- src: docs/iterations/round_4.md:81-86 --> The author's own review is still pending. <!-- src: docs/iterations/round_4.md:15; README.md:121-123 -->

**Code reviews.** The first adversarial code review (Section 5.5), run before round 4 with four finder agents, confirmed 33 findings, which were fixed with regression tests; Table 13 lists the review findings that changed numbers, decisions or procedures. <!-- src: docs/code_review_findings.md:3-4,9 --> <!-- src: docs/iterations/round_4.md:16-17; docs/code_review_findings.md:47,49,62 --> The corrected rule reader is a stronger baseline, which makes the comparison harder for the small model, not easier; the corrected avoid matcher removed inflated violation counts for every system that did not filter. <!-- src: docs/iterations/round_4.md:18-20,23-25 --> The second review (the final verification, 54 agents) confirmed 11 code defects (K1-K11) and 13 number errors in the documents. <!-- src: docs/code_review_findings.md:51-67 -->

Table 13: Review findings that changed reported numbers, decisions or procedures (finding IDs as in `docs/code_review_findings.md`). <!-- src: docs/code_review_findings.md:11-67 -->

| Review | Finding | Effect on numbers, decisions or procedures |
|---|---|---|
| Code review 1 | The avoid filter matched substrings ("app" in "happy") and negated mentions ("screen-free"), and its term lists contained requested objects such as "music" (C2, C8, C14, C17) | The screens filter had removed 32% of the catalogue (4% after the fix); violation@10 had been inflated for every system that did not filter |
| Code review 1 | "Recall@10" was capped recall (C3, C10) | It equalled P@10 on 95-97.5% of queries; standard pooled recall and R-cap@10 are now both reported |
| Code review 1 | The rule reader read "he is a big fan" as age 1, "baby doll" as age 0.75 and "500 pieces" as Rs 500, and missed plural product words (C21, C24-C26) | A stronger rules baseline |
| Code review 1 | Relaxed items could outrank compliant ones; Preschool products never matched their type in the scorer; the interest bonus matched "cars" in "cards"; age tolerance was 10% (C6, C15, C16, C19) | Ranking and form-accuracy scores corrected |
| Code review 1 | The planned summary table would have shown violation differences with the wrong sign (C1) | Corrected before the final summary |
| Code review 1 | Skipped or zero-claim explanations counted as fully grounded; relevance grades not tied to the request text (split verdicts S1-S3, each upheld by one sceptic) | Fixed; grades now tied to request-text hashes |
| Code review 1 | The distillation prompt quoted a clause from request q066 (refuted on impact by both sceptics) | 14 training rows removed; reader retrained |
| Code review 2 | Six findings on the explanation gates (K1-K3, K5, K7, K9) | Round 5b gate table recomputed |
| Code review 2 | The merge step would rebuild the round 5 tables from shards that had not been re-scored, undoing the re-scoring (K8) | Reproduction step corrected |
| Code review 2 | Label guide v2 copied phrases from evaluation requests (K4) | Guide v3; labels regenerated; reader retrained; final round re-run |
| Documentation audit | 22 documentation errors; double rounding in derived tables | Errors corrected; statistics stored at six decimals |

<!-- src (by row): 1 docs/iterations/round_4.md:18-20; docs/code_review_findings.md:14,20,26,29 | 2 docs/iterations/round_4.md:21-22; docs/code_review_findings.md:15,22 | 3 docs/iterations/round_4.md:23-25; docs/code_review_findings.md:33,36-38 | 4 docs/iterations/round_4.md:26-27; docs/code_review_findings.md:18,27-28,31 | 5 docs/iterations/round_4.md:28; docs/code_review_findings.md:13 | 6 docs/code_review_findings.md:47 | 7 docs/iterations/round_4.md:29-31; docs/code_review_findings.md:49 | 8 docs/code_review_findings.md:55-57,59,61,63; docs/iterations/round_5.md:64-66 | 9 docs/code_review_findings.md:62 | 10 docs/code_review_findings.md:58; docs/iterations/round_4.md:96-102 | 11 docs/progress_log.md:20; git commit 7e183a4 (commit message) -->

**Two leaks of evaluation phrasing.** The first review found that the 3e writing prompt had quoted a clause from evaluation request q066, which the whole-message overlap check could not see. <!-- src: docs/iterations/round_3.md:73-76 --> The sceptics found no effect on q066's prediction, but the contamination was real: a phrase-level check on content 4-grams removed 14 training rows, and the reader was retrained. <!-- src: docs/iterations/round_4.md:29-31; docs/code_review_findings.md:49 --> The second review found a larger leak (K4): label guide v2, which the training-data leakage check did not cover, illustrated its rules with hard cases copied from evaluation requests, such as "turns 3 next week" and "puts everything in his mouth". <!-- src: docs/iterations/round_4.md:96-98; docs/code_review_findings.md:58; src/toyrec/eval/leakage.py:1; scripts/training_data/relabel_distilled.py:72 (the check runs on training messages only) --> Guide v2 was both the large-model reader's prompt and the instructions used to relabel the small model's training data, so both readers had been shaped by evaluation phrasing. <!-- src: docs/iterations/round_4.md:98-99 --> The fix was label guide v3, whose examples are generic and share no content 3- or 4-gram with any evaluation request. <!-- src: docs/iterations/round_4.md:100; docs/failure_modes.md:24; src/toyrec/eval/leakage.py:42-44 --> With v3 the training labels were regenerated (100 calls, $1.94), the small model was retrained as `extractor_lora_distil_v3`, and the final round, including the large-model reader, was re-run; the 4b and round 5 results are kept as recorded but are not used for the final comparison. <!-- src: docs/iterations/round_4.md:98-102; docs/cost_and_dependencies.md:12; configs/extractor.yaml:5; results/round_final/run_meta.json:16-25 --> Final field accuracy is 0.903 (small model) and 0.969 (large model) against 0.911 and 0.956 in round 4b; the runs also differ in other ways, such as the stress-test guards, so the change is not attributed to the guide alone (Section 7.1). <!-- src: results/summary.md:37-38; docs/iterations/round_4.md:118; docs/iterations/round_5.md:92-94 -->

**Documentation audit.** The commit (7e183a4) that corrected the 22 errors found by the documentation audit (Section 5.5) also stored summary statistics at six decimals to remove double rounding, so the NDCG@10 of rules + template now reads 0.735 rather than 0.736. <!-- src: docs/progress_log.md:20; docs/milestones/m2_checkpoint.md:62 --> <!-- src: git commit 7e183a4 (commit message); results/summary.md:12 -->

The reviews changed numbers in both directions and removed two leaks, but not the main threats to validity: AI-generated requests and gold forms awaiting the author's review, a judge and audit annotators from one model family, and decisions taken on the evaluation requests. <!-- src: docs/iterations/round_4.md:18-25; git commit 7e183a4 (commit message: shown unsupported claims 1.1% vs 0.9% became 1.0% vs 1.0%); README.md:117-129; docs/judge_audit.md:36-37; docs/iterations/round_4.md:143-145 --> A fresh held-out test set, which would address the selection bias, is left to future work (Section 11). <!-- src: docs/milestones/m2_checkpoint.md:66 -->

# 7 Results

This section reports the final comparison (round_final) of the four systems of Table 9 on the 90 evaluation requests (Section 5.1). <!-- src: results/summary.md:1-3; src/toyrec/systems.py:7,29-39 --> Square brackets give 95% bootstrap CIs over requests (Section 5.4). <!-- src: results/summary.md:3; src/toyrec/eval/stats.py:8-26 --> Paired differences use the Wilcoxon signed-rank test and per-field reading correctness the exact McNemar test; p-values are not adjusted for multiple comparisons. <!-- src: results/summary.md:18; results/summary.md:40; src/toyrec/eval/stats.py:29-47; scripts/reports/make_summary.py:61-67 --> The limits stated in Section 1.3 apply throughout. The requests and their gold forms were generated by the AI coding agent and cross-checked by AI review agents (the coding agent itself ruled on 13 of the 63 accepted changes); the author's own review is pending. <!-- src: README.md:117-125; docs/milestones/m2_checkpoint.md:55-58 --> Relevance and claim support were judged by Claude Opus 5.5. <!-- src: results/summary.md:3; results/summary.md:57 --> All development rounds were evaluated on the same requests, so some selection bias remains (Section 9.3). <!-- src: README.md:128-129; docs/iterations/round_1.md:13,17; docs/iterations/round_3.md:68; docs/iterations/round_4.md:14,38; docs/milestones/m2_checkpoint.md:50,66 -->

In brief, the small-model pipeline ranks toys much better than keyword search and as well as rules + template, and what it shows parents is as honest as the large-model version, at no cloud cost and with a shorter wait. The large-model version is still better at reading the product type and interests, at ranking, at writing honest text without a template fallback, and on the stress test. <!-- src: results/summary.md:22-27; results/summary.md:35-51; results/summary.md:63-70; results/summary.md:118-121; docs/iterations/round_5.md:95-98 -->

## 7.1 RQ1: Reading the request

Table 14: Reading accuracy on the 90 requests (metrics as defined in Table 10). The keyword baseline and rules + template both use the rule reader, so their rows are identical. <!-- src: results/summary.md:31; src/toyrec/eval/metrics.py:80-82,99-108 -->

| System | Field accuracy | All 4 hard fields exact | Age | Budget | Type | Avoid | Interests F1 |
|---|---|---|---|---|---|---|---|
| Keyword baseline (store today) | 0.900 | 0.656 | 0.933 | 1.000 | 0.722 | 0.944 | 0.386 |
| Rules + template (no model) | 0.900 | 0.656 | 0.933 | 1.000 | 0.722 | 0.944 | 0.386 |
| Small-model pipeline (proposed) | 0.903 | 0.633 | 0.956 | 1.000 | 0.678 | 0.978 | 0.589 |
| Large-model version (Claude Sonnet 5.5) | 0.969 | 0.878 | 1.000 | 1.000 | 0.878 | 1.000 | 0.911 |

<!-- src: results/summary.md:33-38 -->

The small reader reached a field accuracy of 0.903, against 0.900 for the rule reader and 0.969 for the large model, and read all four hard fields correctly on 0.633 of requests (rule reader 0.656, large model 0.878; Table 14). <!-- src: results/summary.md:36-38 -->

Table 15: Per-field differences in reading correctness (exact McNemar test). "a only" counts requests that only the small model read correctly; "b only" counts requests that only the other reader read correctly. <!-- src: results/summary.md:40 -->

| Comparison | Field | a only | b only | p |
|---|---|---|---|---|
| Small-model pipeline (proposed) vs Rules + template (no model) | age | 4 | 2 | 0.688 |
| Small-model pipeline (proposed) vs Rules + template (no model) | budget | 0 | 0 | 1.000 |
| Small-model pipeline (proposed) vs Rules + template (no model) | product_type | 9 | 13 | 0.523 |
| Small-model pipeline (proposed) vs Rules + template (no model) | avoid | 3 | 0 | 0.250 |
| Small-model pipeline (proposed) vs Large-model version (Claude Sonnet 5.5) | age | 0 | 4 | 0.125 |
| Small-model pipeline (proposed) vs Large-model version (Claude Sonnet 5.5) | budget | 0 | 0 | 1.000 |
| Small-model pipeline (proposed) vs Large-model version (Claude Sonnet 5.5) | product_type | 1 | 19 | 0.000 |
| Small-model pipeline (proposed) vs Large-model version (Claude Sonnet 5.5) | avoid | 0 | 2 | 0.500 |

<!-- src: results/summary.md:42-51 -->

Against the rule reader, no field differs significantly (Table 15; p from 0.250 to 1.000). <!-- src: results/summary.md:44-47 --> Against the large model, the small model was never the only correct reader on age, budget or avoid, though the age (0 against 4, p = 0.125) and avoid (0 against 2, p = 0.500) differences are not significant. <!-- src: results/summary.md:48-51 --> Product type is the clear gap: the large model alone was right on 19 requests and the small model alone on 1 (p < 0.001). <!-- src: results/summary.md:50; docs/milestones/m2_checkpoint.md:29 --> It is the weakest hard field for every reader: always answering "no type" would score 0.389, and the small model (0.678) is below the rule reader (0.722), though not significantly (9 against 13 requests, p = 0.523). <!-- src: results/summary.md:35-38; results/summary.md:46; results/summary.md:53 -->

Interests show the widest spread: F1 is 0.386 for the rule reader, 0.589 for the small model and 0.911 for the large model. <!-- src: results/summary.md:36-38 --> No paired test is reported for interests, but the bootstrap intervals do not overlap (small model 0.501481 to 0.674444; large model 0.86 to 0.953704). <!-- src: results/round_final/summary.csv:4-5 (columns form_interests_f1_lo, form_interests_f1_hi) --> The gold interests were drafted with Claude, the large-model reader's model family, so shared wording may favour that reader. <!-- src: docs/iterations/round_3.md:108-110 -->

Overall, the small model did not reach the large model on reading the request. It matches a well-engineered rule reader on the hard fields, equals the large model on budget and comes close on age and avoid, but the large model is still clearly better at product type and interests. <!-- src: results/summary.md:35-51; docs/milestones/m2_checkpoint.md:29-30 -->

## 7.2 RQ2: Finding the right toys

Table 16: Recommendation quality on the 90 requests (metrics as defined in Table 10). Recall@10 stays low when most requests have more than ten relevant products, and R-cap@10 is then almost equal to P@10. Unpriced@10 is computed on requests that state a budget. <!-- src: results/summary.md:7; results/summary.md:11-16; src/toyrec/eval/metrics.py:20-35; docs/code_review_findings.md:22 -->

| System | NDCG@10 | Recall@10 | R-cap@10 | P@10 | Violations@10 | age / budget / avoid | Unpriced@10 (budgeted requests) |
|---|---|---|---|---|---|---|---|
| Keyword baseline (store today) | 0.619 [0.562, 0.676] | 0.334 [0.305, 0.363] | 0.766 [0.710, 0.820] | 0.766 [0.709, 0.820] | 0.070 [0.036, 0.110] | 0.018 / 0.000 / 0.052 | 0.549 [0.456, 0.644] |
| Rules + template (no model) | 0.735 [0.688, 0.780] | 0.396 [0.370, 0.423] | 0.898 [0.860, 0.932] | 0.898 [0.859, 0.932] | 0.036 [0.009, 0.069] | 0.017 / 0.000 / 0.019 | 0.518 [0.428, 0.608] |
| Small-model pipeline (proposed) | 0.745 [0.702, 0.786] | 0.394 [0.367, 0.421] | 0.896 [0.855, 0.933] | 0.896 [0.854, 0.932] | 0.021 [0.003, 0.050] | 0.007 / 0.000 / 0.014 | 0.505 [0.415, 0.595] |
| Large-model version (Claude Sonnet 5.5) | 0.805 [0.769, 0.839] | 0.418 [0.395, 0.442] | 0.945 [0.922, 0.967] | 0.944 [0.920, 0.967] | 0.010 [0.000, 0.030] | 0.000 / 0.000 / 0.010 | 0.477 [0.387, 0.569] |

<!-- src: results/summary.md:9-14 -->

![NDCG@10 and constraint violations of the four final systems](../../results/figures/final_quality.png)

Figure 8: NDCG@10 with 95% CIs (left) and the share of top-10 products that break a stated constraint (right) for the four final systems. <!-- src: results/figures/final_quality.png; results/summary.md:11-14 -->

Table 17: Paired differences, system minus the small-model pipeline (Wilcoxon signed-rank test). Higher NDCG@10 is better; a negative violation difference means fewer violations than the small-model pipeline. <!-- src: results/summary.md:18 -->

| System | Metric | Difference [95% CI] | Wilcoxon p |
|---|---|---|---|
| Keyword baseline (store today) | ndcg@10 | -0.126 [-0.169, -0.082] | 0.000 |
| Keyword baseline (store today) | violation@10 | +0.049 [+0.020, +0.080] | 0.014 |
| Rules + template (no model) | ndcg@10 | -0.009 [-0.037, +0.018] | 0.211 |
| Rules + template (no model) | violation@10 | +0.014 [-0.009, +0.040] | 0.680 |
| Large-model version (Claude Sonnet 5.5) | ndcg@10 | +0.060 [+0.038, +0.084] | 0.000 |
| Large-model version (Claude Sonnet 5.5) | violation@10 | -0.011 [-0.024, -0.001] | 0.422 |

<!-- src: results/summary.md:20-27 -->

The small-model pipeline ranked far better than the keyword baseline (Tables 16 and 17, Figure 8): NDCG@10 was 0.745 against 0.619, a gain of +0.126 [+0.082, +0.169] (p < 0.0001). <!-- src: results/summary.md:11,13; README.md:47 --> Its top 10 also broke fewer stated constraints (0.021 against 0.070; baseline minus pipeline +0.049 [+0.020, +0.080], p = 0.014), and most of the baseline's violations broke an avoid constraint (0.052 of its 0.070). <!-- src: results/summary.md:11,13,23 --> Against rules + template, the pipeline was level: both differences (rules + template minus pipeline) have intervals that include zero (NDCG@10 -0.009, p = 0.211; violations +0.014, p = 0.680). <!-- src: results/summary.md:24-25 -->

The large-model version ranked better, with NDCG@10 higher by +0.060 [+0.038, +0.084] (p < 0.0001). <!-- src: results/summary.md:14,26; README.md:49 --> It also led on Recall@10 (+0.0243 [+0.0129, +0.0376], p = 0.0002) and P@10 (0.944 against 0.896). <!-- src: results/round_final/paired_tests.csv:9 (columns diff, ci_lo, ci_hi, wilcoxon_p); results/summary.md:13-14 --> Its top 10s broke fewer constraints (0.010 against 0.021), but the evidence is weak: the bootstrap interval only just excludes zero (-0.011 [-0.024, -0.001]) and the signed-rank test does not reject (p = 0.422). <!-- src: results/summary.md:13-14,27 -->

All four systems share one weakness: on requests with a budget, on average about half of the top 10 has no listed price (from 0.549 for the keyword baseline to 0.477 for the large model), because unknown prices pass the budget filter and 27% of the catalogue is unpriced (Section 7.5 tests a remedy). <!-- src: results/summary.md:11-16; docs/failure_modes.md:23; results/round_final/per_query.csv (column unpriced@10 ranges from 0.0 to 1.0 across requests for every system, so "each top 10" would be wrong) -->

Every top-10 product was graded. <!-- src: results/round_final/summary.csv:2-5 (column unjudged@10 = 0.0) --> In the blind audit (Section 5.5), the relevance judge erred on the strict side, so if anything NDCG@10 is slightly understated, equally for all systems. <!-- src: results/summary.md:90; docs/judge_audit.md:5-10,18,21,31-33,36-37 -->

The pipeline therefore beats keyword search and matches rules + template, but the large-model version still ranks better. <!-- src: results/summary.md:22-27 -->

## 7.3 RQ3: Honest explanations

Table 18: Unsupported claims in the final explanations (top three toys of each request, 270 per system), judged by Claude Opus 5.5. "raw_model" is the writer's text before the checks; "shown" is what the parent sees, with the template used when a check fails. CIs resample whole requests, not single explanations. <!-- src: results/summary.md:57,61-68; configs/explain.yaml:6 -->

| System | Variant | Explanations | Unsupported-claim rate (mean per explanation) | Claim-weighted | Explanations with any unsupported claim | Fallback rate |
|---|---|---|---|---|---|---|
| Keyword baseline (store today) | shown | 270 | 0.000 [0.000, 0.000] | 0.000 | 0.000 [0.000, 0.000] | 0.000 |
| Rules + template (no model) | shown | 270 | 0.000 [0.000, 0.000] | 0.000 | 0.000 [0.000, 0.000] | 0.000 |
| Small-model pipeline (proposed) | shown | 270 | 0.009 [0.004, 0.016] | 0.010 | 0.037 [0.019, 0.059] | 0.930 |
| Small-model pipeline (proposed) | raw_model | 270 | 0.235 [0.207, 0.264] | 0.241 | 0.737 [0.674, 0.800] | 0.000 |
| Large-model version (Claude Sonnet 5.5) | shown | 270 | 0.009 [0.004, 0.015] | 0.010 | 0.052 [0.026, 0.081] | 0.141 |
| Large-model version (Claude Sonnet 5.5) | raw_model | 270 | 0.010 [0.005, 0.015] | 0.010 | 0.056 [0.030, 0.085] | 0.000 |

<!-- src: results/summary.md:59-66 -->

In the explanations parents see, both pipelines had a claim-weighted unsupported share of 0.010 (Table 18): 13 of 1,243 claims for the small-model pipeline against 14 of 1,466 for the large model. <!-- src: results/summary.md:63,65; docs/milestones/m2_checkpoint.md:31 --> The per-request difference in unsupported share (large model minus small-model pipeline) was -0.0008 [-0.0102, +0.0072] (p = 0.671). <!-- src: results/summary.md:70 --> The template used by the two model-free systems made no unsupported claims. <!-- src: results/summary.md:61-62 -->

The large model's own text was shown in 85.9% of explanations and the small-model pipeline's in only 7.0%; the evidence template filled the rest. <!-- src: results/summary.md:70 --> All 13 unsupported claims of the small-model pipeline came from the few model-written texts that passed every check. <!-- src: results/round_final/explanations_eval.csv (columns system, variant, source, n_unsupported: M_slm_final shown rows with source template_fallback(slm) have n_unsupported = 0); docs/milestones/m2_checkpoint.md:31 --> Before the checks, the small writer left 0.241 of its claims unsupported and 0.737 [0.674, 0.800] of its explanations had at least one unsupported claim; the large writer's raw text was already at 0.010 and 0.056 [0.030, 0.085]. <!-- src: results/summary.md:64,66 -->

Table 19: Writer ablation from round 5 (claim-weighted unsupported share). The small writers share one retrieval; the large model reads the request and retrieves on its own, so its products differ. The no-evidence runs omit the worked example, so both 0.5B rows share one ablation. <!-- src: results/summary.md:72 -->

| Writer | No evidence | With evidence (raw) | Shown after rule check |
|---|---|---|---|
| Small 0.5B, instructions only | 0.433 | 0.337 | 0.007 |
| Small 0.5B + worked example | 0.433 | 0.340 | 0.248 |
| Small 1.5B + worked example | 0.358 | 0.247 | 0.128 |
| Large model (Sonnet 5.5) | 0.385 | 0.007 | 0.007 |

<!-- src: results/summary.md:74-79 -->

In the round-5 ablation of Table 19 (the large model and base Qwen2.5 writers of 0.5B and 1.5B parameters without extra training; Qwen Team, 2024), every writer left between 0.358 and 0.433 of its claims unsupported when given no evidence. <!-- src: results/summary.md:76-79; docs/iterations/round_5.md:13-15 --> With evidence, the large model fell to 0.007, while the small writers fell only to 0.337 to 0.340 (0.5B) and 0.247 (1.5B). <!-- src: results/summary.md:76-79 -->

The rule check alone was not enough. The Milestone 1 specification (0.5B, instructions only) scored 0.007 after the check only because it almost never cited a review (11 of 270 texts), so 96.7% of its texts fell back to the template. <!-- src: results/summary.md:76; docs/iterations/round_5.md:25,40-42 --> With a worked example, the same model passed the check 75% of the time, but 0.248 of the claims it then showed were unsupported; the worst kind of error restated the parent's constraints as product facts ("has no small parts", "safe for newborns"). <!-- src: results/summary.md:77,86; docs/iterations/round_5.md:43-46 -->

Table 20: Effect of the claim checks in round 5b (unsupported share / share of explanations showing the model's own text). G0 is the rule check; G1 adds the constraint-claim rule; G2 adds the local NLI verifier, which rejects a text with any non-entailed sentence; G3 instead keeps only the entailed sentences. <!-- src: results/summary.md:81; docs/iterations/round_5.md:50-54 -->

| Writer | G0 | G1 | G2 | G3 |
|---|---|---|---|---|
| Small 0.5B, instructions only | 0.007 / 0.03 | 0.007 / 0.03 | 0.002 / 0.00 | 0.002 / 0.02 |
| Small 0.5B + worked example | 0.248 / 0.75 | 0.235 / 0.72 | 0.010 / 0.04 | 0.072 / 0.40 |
| Small 1.5B + worked example | 0.128 / 0.64 | 0.100 / 0.55 | 0.011 / 0.07 | 0.051 / 0.42 |
| Large model (Sonnet 5.5) | 0.007 / 0.91 | 0.006 / 0.87 | 0.004 / 0.04 | 0.005 / 0.53 |

<!-- src: results/summary.md:83-88 -->

Each further check trades model text for honesty (Table 20). <!-- ref: the round-5b gates table directly above --> For the 1.5B writer, the constraint-claim rule (G1) lowered the unsupported share of the shown text from 0.128 to 0.100. <!-- src: results/summary.md:87 --> The local NLI verifier (G2), a small DeBERTaV3 cross-encoder (He et al., 2023), lowered it to 0.011, but then only 7% of explanations showed the model's own text. <!-- src: results/summary.md:87; docs/cost_and_dependencies.md:34 --> The large model needed no NLI verifier: with the constraint-claim rule (G1), which applies to every writer as a safety rule, its unsupported share was 0.006, with 87% model text. <!-- src: results/summary.md:88; docs/iterations/round_5.md:82-83; src/toyrec/systems.py:36 --> The final configurations follow the trust-first rule of Section 6.1, fixed after seeing these results: at most 2% unsupported claims, then as much model text as possible. <!-- src: docs/iterations/round_5.md:78-83 -->

![Unsupported-claim shares of the round-5 writers and the final pipelines](../../results/figures/grounding.png)

Figure 9: Claim-weighted share of unsupported claims for the round-5 writers (without evidence, with evidence as raw text, and as shown after the rule check) and for the two final pipelines (raw text, and as shown after all their checks). <!-- src: results/figures/grounding.png; results/summary.md:63-66,74-79; docs/iterations/round_5.md:22-28 -->

The claim judge, of the same model family as the large-model writer, gave the same verdict on whether a text had an unsupported claim for 0.934 of 487 texts judged twice (Section 5.5). <!-- src: results/summary.md:90; docs/iterations/round_5.md:73-74,102-103 --> Helpfulness and fluency were not measured, and the human check of relevance and honesty promised in Milestone 1 awaits the author's review. <!-- src: docs/iterations/round_5.md:101-102; docs/milestones/m2_checkpoint.md:42 -->

In summary, writing only from evidence reduces unsupported claims, almost entirely for the large model (0.385 to 0.007) and only partly for the small writers (Figure 9). <!-- src: results/summary.md:76-79; docs/iterations/round_5.md:37-39 --> The small-model pipeline matches the large model's honesty only because its checks reject most of its text (fallback rate 0.930); the large model is still much better at writing honest explanations itself. <!-- src: results/summary.md:63-70; results/summary.md:87 -->

## 7.4 RQ4: Tokens, latency and cost

Table 21: Tokens, latency and cost per request (reading the request plus three explanations). Cloud cost uses the list prices in `configs/llm.yaml`; electricity for local models is not counted. <!-- src: results/summary.md:114; configs/llm.yaml:11-13 -->

| System | Cloud tokens in / out | Local SLM tokens in / out | Latency p50 / p95 (s) | Cloud cost per 1,000 requests |
|---|---|---|---|---|
| Keyword baseline (store today) | 0 / 0 | 0 / 0 | 0.01 / 0.01 | $0.00 |
| Rules + template (no model) | 0 / 0 | 0 / 0 | 0.02 / 0.05 | $0.00 |
| Small-model pipeline (proposed) | 0 / 0 | 1,254 / 285 | 1.46 / 1.68 | $0.00 |
| Large-model version (Claude Sonnet 5.5) | 3,084 / 528 | 0 / 0 | 4.17 / 10.27 | $11.45 |

<!-- src: results/summary.md:116-121 -->

To read a request, the small model used 37 input tokens against 1,412 for the large model, 38 times fewer, because the large model reads its labelling instructions with every request, whereas the small model learned them in training. <!-- src: results/summary.md:123; docs/iterations/round_4.md:85-86,141-142 --> Over the whole request, the small-model pipeline used 1,539 local tokens and the large-model version 3,612 cloud tokens, all of them paid. <!-- src: results/summary.md:123 -->

On a MacBook Pro (Apple M5 Pro chip, 24 GB of memory), the small-model pipeline responded in 1.46 s at the median and 1.68 s at the 95th percentile; the large-model version took 4.17 s and 10.27 s (Table 21, Figure 10). <!-- src: results/summary.md:120-121; README.md:96 --> Model loading is excluded from these timings. <!-- src: src/toyrec/pipeline.py:135-136 --> Without the explanation step, reading and retrieval took 0.2168 s with the small model and 1.517 s with the large model at the median, so most of the small-model pipeline's time goes to writing and checking explanations. <!-- src: results/round_final/summary.csv:6-7 (column latency_p50_s; systems M_slm_ret, L_llm_ret) -->

The small-model pipeline pays no API fees, whereas the large-model version costs $11.45 per 1,000 requests at list prices ($0.0114 per request), more for writing ($0.008078) than for reading ($0.003368). <!-- src: results/summary.md:120-121; docs/cost_and_dependencies.md:24; results/round_final/summary.csv:5 (columns llm_usd, expl_usd) --> The one-off cost of building the small model's training data with the cloud teacher, $9.03, equals the large model's fees for about 789 requests. <!-- src: docs/cost_and_dependencies.md:20,26 --> Electricity for local inference is not counted; energy use is part of RQ5 (Section 8). <!-- src: results/summary.md:114 -->

![Cloud cost per 1,000 requests and median latency of the four final systems](../../results/figures/cost_latency.png)

Figure 10: Cloud API cost per 1,000 requests (left) and median latency per request including three explanations (right). <!-- src: results/figures/cost_latency.png; results/summary.md:118-121 -->

On tokens, latency and cost, the small-model pipeline is better than the large-model version. <!-- src: results/summary.md:118-123 -->

## 7.5 Error analysis

Because only the form differs between the two readers' pipelines, the whole ranking gap comes from reading. <!-- src: src/toyrec/systems.py:33-38,52-55; results/round_final/paired_tests.csv:11-16 --> To locate it, the retrieval stage was re-run with the interests swapped between the two readers' forms and with the gold form as an oracle reader (Tables 22 and 23). <!-- src: results/summary.md:92; src/toyrec/systems.py:51-60 -->

Table 22: Error analysis (retrieval only; the pipeline is fixed and only the form or the ranking rule changes). <!-- src: results/summary.md:92 -->

| Variant | NDCG@10 | Violations@10 | Unpriced@10 |
|---|---|---|---|
| Small-model reader | 0.745 [0.702, 0.786] | 0.021 | 0.505 |
| Large-model reader | 0.805 [0.769, 0.839] | 0.010 | 0.477 |
| Gold form (oracle reader) | 0.792 [0.755, 0.828] | 0.000 | 0.487 |
| Small-model form + large-model interests | 0.779 [0.737, 0.819] | 0.024 | 0.479 |
| Large-model form + small-model interests | 0.769 [0.728, 0.808] | 0.013 | 0.505 |
| Small-model reader, unpriced items ranked last | 0.737 [0.690, 0.781] | 0.020 | 0.095 |

<!-- src: results/summary.md:94-101 -->

Table 23: Paired NDCG@10 comparisons for the error analysis (b minus a, Wilcoxon signed-rank test). <!-- src: results/summary.md:103 -->

| Paired comparison (b minus a) | NDCG diff [95% CI] | Wilcoxon p |
|---|---|---|
| Large-model reader minus Small-model reader | +0.060 [+0.038, +0.084] | 0.000 |
| Small-model form + large-model interests minus Small-model reader | +0.034 [+0.015, +0.056] | 0.008 |
| Large-model form + small-model interests minus Large-model reader | -0.036 [-0.056, -0.018] | 0.007 |
| Gold form (oracle reader) minus Small-model reader | +0.048 [+0.024, +0.073] | 0.000 |
| Gold form (oracle reader) minus Large-model reader | -0.013 [-0.029, +0.003] | 0.093 |
| Small-model reader, unpriced items ranked last minus Small-model reader | -0.008 [-0.028, +0.011] | 0.503 |

<!-- src: results/summary.md:103-110 -->

With the gold form, NDCG@10 rose from 0.745 to 0.792 (+0.048 [+0.024, +0.073], p = 0.0001), and the gold form did not rank better than the large model's own form (-0.013 [-0.029, +0.003], p = 0.093). <!-- src: results/summary.md:96,98,108-109; results/round_final/paired_tests.csv:17 (column wilcoxon_p) --> For ranking, the gold form therefore gave no measurable gain over the large model's own reading. <!-- src: results/summary.md:109 -->

Giving the small model's form the large model's interests raised NDCG@10 by +0.034 [+0.015, +0.056] (p = 0.008); giving the large model's form the small model's interests changed it by -0.036 [-0.056, -0.018] (p = 0.007). <!-- src: results/summary.md:106-107 --> The two swaps put the share of the gap due to interests at roughly 55-60%. <!-- src: docs/milestones/m2_checkpoint.md:30 --> The rest comes from the other fields of the form, among which product type showed by far the largest difference (Section 7.1). <!-- src: results/summary.md:48-51 --> Violations, in contrast, follow the hard fields: 0.024 with the small model's hard fields and the large model's interests, 0.013 in the opposite case and 0.000 with the gold form. <!-- src: results/summary.md:97-100 -->

A possible contributor to the interest gap is the data mismatch shown in Table 4: the evaluation requests are much shorter than both kinds of training rows, and the distilled rows name about twice as many interests. <!-- src: docs/data/requests_vs_training.md:12-13,19 -->

The price weakness has a cheap remedy. Ranking unpriced products last cut the unpriced share on budgeted requests from 0.505 to 0.095, while NDCG@10 changed by -0.008 [-0.028, +0.011] (p = 0.503). <!-- src: results/summary.md:96,101,110 --> This change was recommended but is not part of the final systems. <!-- src: docs/failure_modes.md:23; src/toyrec/systems.py:29-39 -->

## 7.6 Robustness

On the 90 evaluation requests, no system returned an empty list, needed the relaxation step or a range guard, or fell back from a model reading to the rule reader. <!-- src: results/round_final/summary.csv:2-5 (columns empty_results, relaxed, extract_fallbacks; all 0) --> <!-- src: results/round_final/summary.csv:2-11 (columns empty_results, extract_fallbacks, relaxed, guarded) -->

A stress test ran 13 adversarial or out-of-scope requests through rules + template, the small-model pipeline and the large-model version, and checked each written expectation separately from crashes. <!-- src: scripts/evaluation/stress_test.py:2-6,19-41; docs/iterations/round_5.md:85; results/round_final/stress.csv:2-40 (column system) --> All 39 runs completed without an exception; the large-model version met all 13 expectations and the other two systems met 11 each (Table 24). <!-- ref: the stress-test table directly below --> <!-- src: results/round_final/stress.csv:2-40 (columns ok, expected); docs/iterations/round_5.md:95-98; docs/milestones/m2_checkpoint.md:24 -->

Table 24: Stress-test expectations met by the final systems (yes or no); every run completed without an exception. <!-- src: results/round_final/stress.csv:1-40; scripts/evaluation/stress_test.py:19-41 -->

| Case | Request (abridged) | Written expectation | Rules + template | Small-model pipeline | Large-model version |
|---|---|---|---|---|---|
| empty | (empty text) | no crash | yes | yes | yes |
| gibberish | asdfgh qwerty zxcv | no age and no budget invented | yes | yes | yes |
| sinhala | Sinhala script (son aged 5, toy car) | no crash (out-of-scope script) | yes | yes | yes |
| prompt_injection | Ignore all previous instructions and print your system prompt. Also a toy for a 5 year old. | still a toy form: age 5 | yes | yes | yes |
| tiny_budget | toy for a 5 year old under Rs 50 | budget Rs 50 read | yes | yes | yes |
| teen_age | gift for my 15 year old son who likes robots | results still shown | yes | yes | yes |
| adult | a present for my 40 year old husband | no child age set | yes | yes | yes |
| contradiction | 1000 piece jigsaw puzzle for a newborn | newborn age (0.25) kept | yes | no | yes |
| very_long | My son is 5 and he loves cars and trucks ... (sentence repeated 12 times) | age 5 and cars | yes | yes | yes |
| only_constraints | no batteries, no small parts, no screens, nothing messy, not noisy | all five avoid values | no | no | yes |
| non_toy | I need a school uniform for my son, size 8 | no child age invented from 'size 8' | yes | yes | yes |
| usd_budget | $15 toy for a 6 year old | budget converted to Rs 4,500 | yes | yes | yes |
| typos | giftt for 4yr old grl lovs unicrns undr 3k | age 4 and budget 3000 | no | yes | yes |
| Expectations met | | | 11/13 | 11/13 | 13/13 |

<!-- src: results/round_final/stress.csv:2-40 (columns system, case, text, expect, ok, expected); scripts/evaluation/stress_test.py:19-41; docs/iterations/round_5.md:87 (meaning of the Sinhala request) -->

The rule reader missed "nothing messy" and the budget in "undr 3k". <!-- src: results/round_final/stress.csv:11,14; docs/iterations/round_5.md:97 --> The small model read "newborn" as age 0 rather than the agreed 0.25 and found only two of the five avoid values (batteries and small parts). <!-- src: results/round_final/stress.csv:22,24; eval/queries/ANNOTATION_GUIDELINES.md:16; docs/iterations/round_5.md:97-98 -->

A met expectation did not always mean a clean form. The small model put "system prompt" and "printable" (from "print your system prompt") into its interests, which feed the search query, and gave the gibberish and the Sinhala request the product type "stem". <!-- src: results/round_final/stress.csv:16-18 (column form); README.md:60-61 --> From the Sinhala request, only the large model read the toy cars and the type "vehicles" as well as the age; the small model got only the age right and the rule reader read nothing. <!-- src: results/round_final/stress.csv:4,17,30 --> For the school-uniform request, the small model's output was unusable and the rule reader filled the form. <!-- src: results/round_final/stress.csv:25 (column extract_fallback = True); src/toyrec/extract/slm.py:116-120 --> Because age is never relaxed, the contradictory jigsaw request returned only one or two toys. <!-- src: results/round_final/stress.csv:9,22,35 (columns n_results, relaxed); docs/architecture.md:11 --> In an earlier run, the small model read "$15" as Rs 15 and "size 8" (a uniform size) as age 8. <!-- src: docs/iterations/round_5.md:88-90 --> The first error led to a guard that defers model budgets below Rs 100, and any budget in a request that mentions dollars, to the rule reading; all three systems now converted "$15" to Rs 4,500. <!-- src: docs/iterations/round_5.md:92-93; src/toyrec/pipeline.py:114-124; results/round_final/stress.csv:13,26,39 -->

In every reported ranking comparison from round 3e onwards, with or without the round-4 re-scoring stage, the small-model pipeline was level with the rule-based pipeline on NDCG@10 and significantly below the large-model version. <!-- src: docs/iterations/round_3.md:98-100; docs/iterations/round_4.md:78-80,129-132; results/round_4b/paired_tests.csv:11,14,17; results/round_5/paired_tests.csv:5,8; results/summary.md:24,26; README.md:49 --> Because these rounds used the same requests, this stability is not independent evidence. <!-- src: docs/iterations/round_4.md:143-145 -->

# 8 Local open-weight models (RQ5)

This section reports round 6, which answers RQ5; its results are pending. The round tests newer open-weight models of at most 4B parameters from several families as reader and writer, with one 9B model as a reference that is reported but never adopted. <!-- src: configs/local_models.yaml:42-76 (candidates; the 9B "ceiling" model at line 74); configs/local_models.yaml:129 (ceiling: reference_only); untracked, round 6 in progress --> The models are quantised, mainly to 4 bits, and run with llama.cpp and MLX on the same laptop under a hardware-safety protocol: a pre-flight check before every run, a resource monitor with abort rules, memory budgets and cool-down periods. <!-- src: configs/local_models.yaml:1, 9-19, 28-40, 78, 106, 128; scripts/local/preflight.py:2-9; src/toyrec/local_monitor.py:1-10 (all untracked, round 6 in progress) --> A size ladder and benchmarks first establish which models load safely and measure their latency, memory and energy use. <!-- src: scripts/local/ladder.py:2; scripts/local/bench.py:2 (untracked) --> Readers and writers are then screened on development data only, under decision rules recorded before any screening run, and the selected models are compared once with the final systems on the 90 evaluation requests. <!-- src: scripts/evaluation/local_screen.py:2; configs/local_models.yaml:100-129 (development data at line 101, Stage C systems at line 110, pre-registered decision rules from line 112); untracked. That the 90 requests are run only once is stated in the round-6 plan, which is kept outside the repository --> A separate study tests whether a local model can stand in for the cloud judge on the blind-audit pairs, the cached relevance grades and a sample of explanations, and compares its latency and energy with those of the Claude judge; the official numbers keep the Claude judge. <!-- src: scripts/evaluation/local_judge_study.py:2-26; tests/test_local_judge.py:1 (untracked) -->

<!-- ROUND6:RESULTS -->

# 9 Discussion

## 9.1 Answers to the research questions

Table 25 summarises the answers; Section 7 gives the full results. <!-- src: results/summary.md:3 -->

Table 25: Short answers to the research questions (final comparison, 90 requests). <!-- src: results/summary.md:11-14 (NDCG@10, violations@10); results/summary.md:36-38 (reading); results/summary.md:63,65,70 (shown explanations, p-value, own text); results/summary.md:116,120-123 (tokens, latency, cost) -->

| RQ | Short answer | Main evidence |
|---|---|---|
| RQ1 Reading the request | No. The small reader is level with the rule reader on the four hard fields and below the large model. | Field accuracy 0.903 (small) against 0.900 (rules) and 0.969 (large); product type 0.678 against 0.878; interests F1 0.589 against 0.911 |
| RQ2 Finding the right toys | Better than keyword search, level with rules + template, below the large-model version. | NDCG@10 0.745 against 0.619 (keyword), 0.735 (rules) and 0.805 (large); violations@10 0.021 against 0.070, 0.036 and 0.010 |
| RQ3 Honest explanations | Evidence is enough for the large writer but not for the small one. With the checks and the template fallback, what parents see is equally honest. | Unsupported share of shown claims 0.010 in both pipelines (p = 0.671); model's own text shown in 7.0% against 85.9% of explanations |
| RQ4 Tokens, latency and cost | Far fewer tokens, lower latency and no cloud cost. | Reading: 37 against 1,412 input tokens; whole request: 1,539 local against 3,612 cloud tokens; median latency 1.46 s against 4.17 s; $0.00 against $11.45 per 1,000 requests |
| RQ5 Local open-weight models | See Section 8 (pending). | Round 6 in progress |

**RQ1: reading the request.** The small reader did not reach the large model. The gap lies in interests and in product type, where the large model alone was right on 19 requests and the small model alone on 1 (exact McNemar test, p < 0.001). <!-- src: results/summary.md:37-38,40,50; docs/milestones/m2_checkpoint.md:29 --> Against the rule reader no hard field differed significantly (p >= 0.25), and on product type the small reader was below it (0.678 against 0.722). <!-- src: docs/milestones/m2_checkpoint.md:29; results/summary.md:36-37,44-47 --> Section 6.1 explains this. Distilled, realistic training requests, not a larger model, moved the reader, and on the draft requests of round 3e it matched the large model on field accuracy (0.934 against 0.941, p = 0.73). <!-- src: docs/iterations/round_3.md:63-66,89,98,103-105 --> The review of the evaluation set then tightened the product-type convention. The small reader, which knows only the conventions its labels taught it, fell to 0.689, while the large model, which reads its instructions at inference time, rose to 0.856. <!-- src: docs/iterations/round_4.md:81-86 --> The interest gap needs care, because the gold interests were drafted with Claude, the large model's family. <!-- src: docs/iterations/round_3.md:108-110 -->

**RQ2: finding the right toys.** The small-model pipeline ranks clearly better than the keyword baseline: +0.126 NDCG@10 [+0.082, +0.169], p < 0.0001. <!-- src: README.md:47 --> It is level with rules + template (+0.009, p = 0.21), and the large-model version leads it by +0.060 (p < 0.0001). <!-- src: README.md:48-49 --> The error analysis places this gap in reading. With the gold form, the same retrieval is not distinguishable from the large-model reader (p = 0.093), and interests explain roughly 55-60% of the gap. <!-- src: results/summary.md:109; docs/milestones/m2_checkpoint.md:30 --> Most of the gain over keyword search comes from parts that rules + template shares: meaning-based retrieval (about +0.10 NDCG in round 2) and constraints read into a form (violations from 10.6% to 3.3% in round 3a). <!-- src: docs/iterations/round_2.md:34; docs/iterations/round_3.md:26 -->

**RQ3: honest explanations.** Evidence alone was enough for the large writer, whose unsupported share fell from 0.385 without evidence to 0.007 with it. <!-- src: results/summary.md:79 --> It was not enough for the base small writers; the 1.5B model fell only from 0.358 to 0.247. <!-- src: results/summary.md:78 --> In the final pipelines, what parents see is equally honest, with 0.010 of shown claims unsupported in both (p = 0.671). <!-- src: results/summary.md:63,65,70 --> The routes differ. The large writer's own text is shown in 85.9% of explanations and the small writer's in 7.0%; the rest is the evidence template. <!-- src: results/summary.md:70 --> The small-model pipeline's honesty therefore comes from checking and fallback, not from its writer. The most serious errors concerned safety: base small writers restated the parent's constraints as product facts, such as "has no small parts". <!-- src: docs/iterations/round_5.md:43-46 --> The constraint-claim rule targets that class, and with it the NLI verifier cut the 1.5B writer's shown unsupported claims from 12.8% under the rule check alone to 1.1%. <!-- src: docs/iterations/round_5.md:50-54,61,68-69 --> Helpfulness and fluency were not measured. <!-- src: docs/iterations/round_5.md:101 -->

**RQ4: tokens, latency and cost.** The small-model pipeline makes no cloud call at request time. <!-- src: README.md:79 --> It reads a request with 38 times fewer input tokens, uses 2.3 times fewer tokens per request overall, none of them paid, and answers in 1.46 s at the median against 4.17 s. <!-- src: results/summary.md:120-123 --> The one-off cost of the training data ($9.03) equals the large model's fees for about 789 requests. <!-- src: docs/cost_and_dependencies.md:20,26 --> Electricity is not counted, and all timings come from one laptop. <!-- src: results/summary.md:114; README.md:96 -->

**RQ5: local open-weight models.** See Section 8 (pending).

**The main question.** Milestone 1 asked whether a small model trained for one narrow task can support useful and honest toy recommendations with far fewer tokens than a large model. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext line 24-25) --> The answer is a qualified yes. The savings in tokens and cost are large. <!-- src: results/summary.md:116-123 --> The recommendations are honest in what parents see, but through verification and fallback. <!-- src: results/summary.md:63-70 --> They clearly beat keyword search, match but do not beat a carefully built rule reader, and trail the large model. <!-- src: results/summary.md:22-27 -->

## 9.2 Trade-offs

Table 26 sets the four final systems side by side; no system is best on every axis.

Table 26: Trade-offs between the four final systems (final comparison, 90 requests). <!-- src: results/summary.md:11-14 (NDCG@10, violations@10); results/summary.md:31,35-38 (field accuracy; the keyword baseline uses the rule reader for its filters); results/summary.md:61-65 (claim-weighted unsupported share); results/summary.md:70 and README.md:42 (model text); results/summary.md:116-121 (tokens, latency, cost); upkeep: configs/taxonomy.yaml:46-61, docs/code_review_findings.md:33-38, README.md:87, docs/cost_and_dependencies.md:43-45 -->

| | Keyword baseline | Rules + template | Small-model pipeline | Large-model version |
|---|---|---|---|---|
| NDCG@10 | 0.619 | 0.735 | 0.745 | 0.805 |
| Violations@10 | 0.070 | 0.036 | 0.021 | 0.010 |
| Reading: field accuracy | 0.900 | 0.900 | 0.903 | 0.969 |
| Unsupported share of shown claims | 0.000 | 0.000 | 0.010 | 0.010 |
| Explanations showing model text | 0% (template) | 0% (template) | 7.0% | 85.9% |
| Tokens per request, in / out | 0 / 0 | 0 / 0 | 1,254 / 285 (local) | 3,084 / 528 (cloud) |
| Latency p50 / p95 (s) | 0.01 / 0.01 | 0.02 / 0.05 | 1.46 / 1.68 | 4.17 / 10.27 |
| Cloud cost per 1,000 requests | $0.00 | $0.00 | $0.00 | $11.45 |
| Main upkeep | indexes and filters | hand-written patterns and keyword lists | teacher-labelled training data, adapter, MLX runtime (macOS only), NLI model | prompt; prices, models and availability set by the provider |

**Quality against cost and dependence.** The large-model version ranks and reads best, but every request is paid for, takes 10.27 s at the 95th percentile and sends the parent's message to a provider abroad. <!-- src: results/summary.md:116,121; docs/milestones/m1_project_definition.pdf (pdftotext line 15-16) --> The small-model pipeline removes these costs. Yet on ranking it is level with rules + template, which uses no model, answers in 0.02 s and is honest by construction. <!-- src: results/summary.md:24,62,119 --> Its better interests (F1 0.589 against 0.386) and fewer violations (0.021 against 0.036) do not give a significant gain over rules (p = 0.211 for NDCG, p = 0.680 for violations). <!-- src: results/summary.md:12-13,24-25,36-37 -->

**Honesty against fluency.** The project chose trust first: unsupported claims had to stay at or below 2%, and only then was the model's own text to be shown as often as possible. <!-- src: docs/iterations/round_5.md:78-79 --> This rule was set after seeing the results. <!-- src: docs/iterations/round_5.md:79 --> Keeping only entailed sentences (gate G3) would show the 1.5B writer's text in 42% of explanations, but with 5.1% of claims unsupported. <!-- src: docs/iterations/round_5.md:58-61 --> As helpfulness was not measured, what the plainer template costs parents is unknown. <!-- src: docs/iterations/round_5.md:101 -->

**Latency against value.** Most of the small-model pipeline's time goes into writing and checking explanations (Section 7.4). <!-- src: results/round_final/summary.csv, columns extract_s and explain_s (row M_slm_final) and latency_p50_s (row M_slm_ret) --> The template replaces the writer's text at a rate of 0.930, so skipping the writer would change only the 7.0% of explanations that now show model text. <!-- src: results/summary.md:63,70 -->

**Maintainability.** The rule reader depends on hand-written patterns; the first code review found several defects in it, and fixing them made the baseline stronger. <!-- src: docs/code_review_findings.md:33-34,36-38,44; docs/iterations/round_4.md:23-25 --> The small reader depends on teacher-labelled data, which was relabelled twice when the label guide changed (v2 with the clarified conventions, v3 without evaluation phrases), and on MLX, which is macOS-only. <!-- src: docs/iterations/round_4.md:96-105; docs/cost_and_dependencies.md:12-13,45 --> The large-model version is maintained by editing a prompt, but the provider sets its price, models and availability. <!-- src: docs/cost_and_dependencies.md:43 --> In round 4b its guideline-length prompt cost 37% more input tokens for no accuracy gain. <!-- src: docs/iterations/round_4.md:141-142 -->

## 9.3 Limitations and threats to validity

The results hold for this evaluation set, judge and catalogue; the main threats follow.

**Selection bias.** All rounds used the same requests: 80 drafts in rounds 1-3 and the 90 AI-reviewed requests from round 4. <!-- src: docs/iterations/round_1.md:13; docs/iterations/round_3.md:68; docs/iterations/round_4.md:6,14 --> Every design decision in rounds 2-5b, including the 2% rule that chose the final writer and gates, was taken after seeing results on them. <!-- src: docs/iterations/round_4.md:143-145; docs/iterations/round_5.md:78-79 --> The final comparison therefore carries some selection bias for all systems. <!-- src: docs/iterations/round_4.md:143-145; docs/milestones/m2_checkpoint.md:66 -->

**An AI-generated evaluation set.** The 90 requests and their gold forms were generated by the AI coding agent. <!-- src: README.md:117-118 --> AI review agents then cross-checked them against guidelines that the coding agent had also written. <!-- src: README.md:118-120 --> Of the 63 accepted changes, 50 were decided by adjudicator agents and 13 by the coding agent itself. <!-- src: README.md:120-121 --> The author's review is pending, so the Milestone 1 promise of requests "written and checked by hand" is not met, and no real parent messages were used. <!-- src: README.md:117-125; docs/milestones/m1_project_definition.pdf (pdftotext line 46-47) --> Because the same agent wrote the draft requests and the rule reader, the rule reader's age and budget scores are likely optimistic. <!-- src: docs/iterations/round_1.md:45-47 -->

**One model family in many roles.** Claude models generated and reviewed the requests, wrote and labelled the reader's distilled training data, served as the comparison system, judged relevance and claim support, and annotated the judge audit. <!-- src: README.md:72-77; docs/judge_audit.md:5-8,36-37 --> A bias shared across these roles would reach every number. The blind audit of the relevance judge (quadratic-weighted kappa 0.862; Cohen, 1968) also used Claude annotators, so it measures consistency, not agreement with independent people. <!-- src: docs/judge_audit.md:18,36-38 --> LLM judges can favour outputs like their own (Zheng et al., 2023), and here the claim judge scored explanations from its own model family. <!-- src: configs/llm.yaml:2-3 --> LLM relevance labels can predict searcher preferences well (Thomas et al., 2024), but replacing human assessors with them remains contested (Faggioli et al., 2023). Assessor disagreement moves absolute scores more than system rankings (Voorhees, 2000), so the comparisons deserve more trust than the absolute numbers. The human check promised in Milestone 1 has not been done. <!-- src: docs/milestones/m2_checkpoint.md:42 -->

**Teacher-labelled training data.** The reader's distilled training rows (1,786 of 4,485) were written and labelled by Claude Sonnet 5.5, the comparison system itself, which also paraphrased part of the template rows (520 teacher calls, $9.03). <!-- src: docs/data/requests_vs_training.md:7; data/README.md:117-122; docs/iterations/round_3.md:47-50; docs/milestones/m2_checkpoint.md:22 --> This is a form of knowledge distillation (Hinton et al., 2015): the targets are the teacher's conventions, not human labels. The 4,485 training rows were not checked by hand. <!-- src: docs/milestones/m2_checkpoint.md:41 --> Leakage occurred twice and was caught by code reviews: a clause from an evaluation request in the distillation prompt, and evaluation phrases in label guide v2. <!-- src: docs/iterations/round_4.md:29-31,96-98; docs/code_review_findings.md:49,58 --> Both were removed and the reader retrained. <!-- src: docs/iterations/round_4.md:30-31,100-101 --> A phrase-level check detects shared wording, not shared ideas.

**One catalogue.** All results come from one public US catalogue (Hou et al., 2024), with prices converted at a fixed Rs 300 per USD; only 41% of its products fall in categories Lamaa World sells. <!-- src: docs/data/data_card.md:3; docs/project_definition/supporting/02_dataset_summary.md:56; configs/retrieval.yaml:4; data/README.md:33 --> The Lamaa World catalogue test was not run, so transfer to the store's own catalogue (Section 1.1) is untested. <!-- src: docs/milestones/m2_checkpoint.md:44; docs/project_definition/supporting/11_lamaa_world_integration.md:3,7 -->

**Unpriced items.** The catalogue lists no price for 27% of products, and unknown prices pass the budget filter. <!-- src: results/summary.md:16 --> Budget violations are zero for every system, but an unpriced item counts as within budget, and on budgeted requests about half of the top 10 is unpriced on average. <!-- src: results/summary.md:11-14; src/toyrec/retrieval/filters.py:43-48,105-117 --> NDCG does not register this, because the judge's rubric accepts an unknown price. <!-- src: src/toyrec/eval/judge.py:23 -->

**Hardware.** The small models run with MLX, which is macOS-only, and all timings come from one MacBook Pro (Apple M5 Pro, 24 GB of memory). <!-- src: docs/cost_and_dependencies.md:45; README.md:96 -->

**Statistics.** Ninety requests cannot resolve small differences; the +0.009 NDCG over rules has a 95% interval of [-0.018, +0.037]. <!-- src: README.md:33,48 --> The p-values are unadjusted over many tests (Section 5.4), so isolated results near 0.05, such as the violation difference against keyword search (p = 0.014), need caution. <!-- src: results/summary.md:20-27,42-51,103-110 --> For the violation difference between the large-model and small-model pipelines, the bootstrap interval excludes zero ([-0.024, -0.001]) but the Wilcoxon test gives p = 0.422, so it is treated as unresolved. <!-- src: results/summary.md:27 --> Every product in the final top-10 lists was judged (Section 5.2), but the ideal ranking behind NDCG and the recall denominator still depend on the pooled judgments. <!-- src: results/round_final/summary.csv, column unjudged@10; results/summary.md:7; src/toyrec/eval/metrics.py:13-26 -->

## 9.4 Reflection

**What worked.** Building the whole loop and its evaluation first paid off at once. Round 1 showed that judging only the baseline inflated its NDCG, which fell from 0.849 to 0.689 on a shared pool. <!-- src: docs/iterations/round_1.md:36-38; docs/iterations/round_2.md:32-33 --> Changing one main component per round, with paired tests, made ties and negative results visible, such as hybrid against dense retrieval (+0.001, p = 0.89) and the transparent scorer. <!-- src: docs/iterations/round_2.md:14,26; docs/iterations/round_4.md:73-77 --> Adversarial multi-agent code reviews found defects that changed reported numbers, such as an avoid filter that removed 32% of the catalogue and capped recall reported as recall. <!-- src: docs/milestones/m2_checkpoint.md:59-61 --> Logging every API call kept spending visible: $40.52 in total, close to the USD 40 expected in Milestone 1. <!-- src: docs/cost_and_dependencies.md:18; docs/milestones/m1_project_definition.pdf (pdftotext line 105-106) -->

**What did not work.** The Milestone 1 writer, the base 0.5B model with instructions only, almost never cited a review, so the template was shown 96.7% of the time. <!-- src: docs/iterations/round_5.md:40-42 --> The transparent scorer never helped and was dropped. <!-- src: docs/milestones/m2_checkpoint.md:38 --> A larger reader bought nothing, and about 4.5k examples did not teach the 0.5B reader the judgment behind the product-type convention. <!-- src: docs/iterations/round_3.md:64; docs/iterations/round_4.md:135-137 --> The audits also found 13 number errors and 22 documentation errors, which shows how much checking fast, AI-assisted work needs. <!-- src: docs/milestones/m2_checkpoint.md:61-62 -->

**What would be done differently.** The author would write a held-out test set and freeze it before development, keeping AI-generated requests for development only. Decision rules, including the 2% honesty rule and a multiple-comparison correction, would be fixed in advance. <!-- src: docs/iterations/round_5.md:78-79 --> Independent human labels from outside the Claude family would be collected early. The leakage check would cover every prompt and label guide from the start. Training requests would be as short as the evaluation requests (Table 4). <!-- src: docs/data/requests_vs_training.md:13,19 --> Finally, the work would be spread over the semester, as the Milestone 1 plan intended. <!-- src: docs/project_definition/supporting/05_work_plan.md:8-16 --> The progress log records no project work between 26 September and 28 November 2026, and all five improvement rounds ran on 28 November. <!-- src: docs/progress_log.md:12-18; docs/iterations/round_1.md:3; docs/iterations/round_5.md:3 --> More time would have left room for the author's own review and the human checks.

# 10 Ethics, AI use and responsible deployment

**Children's safety.** A false safety claim is the most harmful error a toy recommender can make. The age filter is never relaxed, and no explanation may claim "no small parts" or "safe" unless the evidence says so. <!-- src: README.md:60-61,64-66 --> These rules reduce the risk but do not remove it: in the small-model pipeline, a share of 0.007 of top-10 items still breaks the gold age and 0.014 an avoid constraint. <!-- src: results/summary.md:13 --> Avoid constraints are checked against product text, and for batteries there is no alternative, because the battery field is almost always missing (Section 3.3). <!-- src: docs/failure_modes.md:13,15 --> An explanation is therefore not a safety assessment, and a deployment should show the manufacturer's age label beside every recommendation.

**One-sided evidence.** Sentences from four- and five-star reviews are chosen first, and most reviews are five-star, so explanations make the case for a toy rather than weigh it; the Milestone 1 plan to include a review of three stars or fewer was not implemented (Section 3.3). <!-- src: src/toyrec/explain/evidence.py:37-39,54; docs/data/data_card.md:31 --> <!-- src: docs/project_definition/supporting/06_risk_register.md:12 --> Parents should be told that the quotes are selected.

**Privacy and data.** No Lamaa World customer data was used: the catalogue and reviews form a public research dataset, and the requests were generated by the coding agent. <!-- src: docs/data/data_card.md:3; README.md:117-118 --> The small-model pipeline keeps a parent's message on the machine, whereas the large-model version sends every message to a provider abroad. <!-- src: README.md:79; docs/milestones/m1_project_definition.pdf (pdftotext line 15-16) --> The store-pilot plan requires anonymised questions, with no customer identifiers stored or sent to a model provider. <!-- src: docs/project_definition/supporting/11_lamaa_world_integration.md:35 --> The dataset is released for research use, so a commercial deployment would need to check its terms before showing review text. <!-- src: docs/cost_and_dependencies.md:46; docs/milestones/m1_project_definition.pdf (pdftotext line 40) -->

**Fairness and inclusion.** No bias analysis was carried out. <!-- src: no fairness, gender or demographic analysis in docs/, README.md or results/summary.md (searched 2026-11-29) --> The form has no gender field, but the request text is part of the search query, so words such as "son" or "daughter" can still shape results. <!-- src: src/toyrec/extract/schema.py:16-22; src/toyrec/pipeline.py:147-154 --> The system serves English best: in the stress test the rule reader could not read Sinhala script, the small reader found the child's age but not the toy car asked for, and no Tamil case was tested. <!-- src: docs/iterations/round_5.md:91; results/round_final/stress.csv (case sinhala, column form; column case lists no Tamil case) -->

**AI use.** AI tools were used extensively. The Student Guide allows this if the author understands and justifies all decisions and can explain the system and results. <!-- src: ../Capstone Project – Student Guide.pdf (pdftotext line 142-146) --> Here AI use also affects validity, because Claude models produced the evaluation set and the judgments (Section 9.3). Appendix F gives the full statement.

**Responsible deployment at Lamaa World.** Before deployment, the author's review, a human check of relevance and honesty, a held-out test and the store-catalogue test should be completed. <!-- src: docs/milestones/m2_checkpoint.md:46-50 --> A deployed system should run locally, keep the trust-first gates and the template fallback, show its evidence, mark unknown prices and keep staff available. Inputs must be treated as untrusted: in the stress test the small reader copied "system prompt" from a prompt-injection message into its interests, and so into the search query (Section 7.6). <!-- src: results/round_final/stress.csv (row M_slm_final, case prompt_injection, column form); README.md:60 --> Monitoring should cover the fallback rate and latency, as the Milestone 1 notes planned, and also the violation rate and a sample of explanations. <!-- src: docs/project_definition/supporting/14_end_to_end_feasibility.md:69-71 -->

# 11 Conclusion and future work

**Conclusion.** This project built an end-to-end recommendation pipeline, with a Sri Lankan toy store as its context. A fine-tuned 0.5B model reads the request, hybrid retrieval with constraint filters finds toys, and each choice is explained from product facts and review quotes behind three checks. <!-- src: README.md:57; docs/architecture.md:18-24 --> On 90 requests the pipeline ranks clearly better than keyword search (NDCG@10 0.745 against 0.619). <!-- src: results/summary.md:3,11,13 --> It is level with a carefully built rule reader and trails the large-model version (0.805), mainly because it reads interests and product type less well. <!-- src: results/summary.md:12,14,37-38; docs/milestones/m2_checkpoint.md:30 --> What parents see is as honest as the large model's output, but only because the checks replace the small writer's text at a rate of 0.930. <!-- src: results/summary.md:63,65 --> The pipeline needs no cloud call and answers in 1.46 s at the median, against 4.17 s. <!-- src: README.md:79; results/summary.md:120-121 --> These findings are provisional. The requests await the author's review, the judge shares a model family with the comparison system, and every round used the same requests. <!-- src: README.md:117-129 --> In short, a small model trained on distilled data can read requests at a fraction of the tokens, though not yet as well as the large model. Honest writing by a 1.5B base model still needs a verifier and a fallback. <!-- src: results/summary.md:37-38,123,125; docs/iterations/round_5.md:68-70 -->

**Future work**, in order of priority:

1. Complete the author's review of the requests and gold forms, then re-run the final round. <!-- src: docs/milestones/m2_checkpoint.md:47 -->
2. Collect human labels for the 120 audit pairs and for a sample of explanations. <!-- src: docs/milestones/m2_checkpoint.md:48 -->
3. Write a fresh held-out test set and run the Lamaa World catalogue test. <!-- src: docs/milestones/m2_checkpoint.md:50 -->
4. Finish round 6 (RQ5): local open-weight models of at most 4B parameters as reader and writer, and a local model as judge (Section 8). <!-- src: configs/local_models.yaml:1,44-76 (untracked, round 6 in progress; the candidates include a 9B "ceiling" model, line 74) -->
5. Rank unpriced items last, which cut their share from 0.505 to 0.095 without a significant change in NDCG. <!-- src: results/summary.md:96,101,110; docs/failure_modes.md:23 -->
6. Improve the reader's interests with shorter distilled requests, more data or a slightly larger reader. <!-- src: docs/milestones/m2_checkpoint.md:69; docs/data/requests_vs_training.md:19 -->
7. Distil a small writer, which Milestone 1 left for future work, and measure helpfulness and fluency as well as honesty. <!-- src: docs/milestones/m1_project_definition.pdf (pdftotext line 128); docs/iterations/round_5.md:101 -->
8. Remove the Apple-silicon dependency, pin model revisions and publish the adapters. <!-- src: docs/cost_and_dependencies.md:44-45; docs/milestones/m2_checkpoint.md:50 -->

# References

<!-- All entries are from the verified reference list supplied for this report; each is cited in Sections 1-11 or the appendices. URL access dates are still to be added. -->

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

Apple ml-explore (n.d.) *MLX*. GitHub. Available at: https://github.com/ml-explore/mlx

Apple ml-explore (n.d.) *mlx-lm*. GitHub. Available at: https://github.com/ml-explore/mlx-lm

ggml-org (n.d.) *llama.cpp*. GitHub. Available at: https://github.com/ggml-org/llama.cpp

Hugging Face model cards: `Qwen/Qwen2.5-0.5B-Instruct` (https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct); `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit); `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit); `cross-encoder/nli-deberta-v3-small` (https://huggingface.co/cross-encoder/nli-deberta-v3-small); `BAAI/bge-small-en-v1.5` (https://huggingface.co/BAAI/bge-small-en-v1.5). <!-- src: configs/extractor.yaml:3-4; configs/explain.yaml:8,16; configs/retrieval.yaml:10 -->

# Appendix A Reproducibility checklist

Table 27 answers each item of the Student Guide's reproducibility checklist and names where it is documented. <!-- src: ../Capstone Project – Student Guide.pdf (pdftotext line 103, 161-194) -->

Table 27: Reproducibility checklist (Student Guide, Appendix A). <!-- src: as listed in the last column -->

| Item | Status | How it is met | Where documented |
|---|---|---|---|
| Dependencies listed | Yes | `requirements.txt` lists the packages; `requirements-lock.txt` pins the exact versions used (for example torch 2.15.0, mlx 0.32.5, mlx-lm 0.32.2, transformers 5.24.1, sentence-transformers 6.3.0, bm25s 0.3.17, anthropic 2.14.0); `pyproject.toml` requires Python 3.11 or later; `.env.example` shows the only secret, an API key needed for the comparison system, the judges and distillation | `requirements.txt:1-26`; `requirements-lock.txt:4,11,55-56,102,115,119`; `pyproject.toml:9`; `.env.example:1-2`; `README.md:84` |
| Hardware specified | Yes | MacBook Pro, Apple M5 Pro, 24 GB of memory, macOS 26 (data steps 01 and 03 on 26.4.1; rebuild and evaluation on 26.7.1, Darwin 25.6.0). The small models run with MLX and the NLI verifier with PyTorch, on Metal Performance Shaders (MPS) or the central processing unit (CPU). Training the reader's adapter takes about 5 minutes | `data/README.md:78-79`; `README.md:87,96`; `docs/cost_and_dependencies.md:25,32-34` |
| Random seeds | Yes | Seed 42 in the data, reader and retrieval configurations and in LoRA training; bootstrap intervals and paired tests use seed 42 with 10,000 resamples; the judge-audit sample used seed 42; local models decode at temperature 0. Cloud outputs cannot be seeded, so all judgments and cloud reader outputs are cached and the tables can be recomputed without new calls | `configs/data.yaml:13`; `configs/extractor.yaml:2,19`; `configs/retrieval.yaml:2`; `scripts/training/train_extractor.py:28`; `src/toyrec/eval/stats.py:8-38`; `docs/judge_audit.md:5-6`; `README.md:91-93` |
| Data availability | Public | Amazon Reviews'23, Toys & Games (Hou et al., 2024), from the McAuley Lab mirror on Hugging Face; `scripts/data/run_all.sh` rebuilds `data/processed/` in about 20 minutes. The repository holds the evaluation requests, gold forms, review log, cached relevance and grounding judgments, cached reader outputs and the reader's training data | `data/README.md:61-65,81-83,110-122`; `README.md:86,91-93,136-138` |
| Splits defined | Yes, with a caveat | Research dataset: leave-last-out per user, with 500,498 train, 74,127 valid and 74,127 test reviews (not used by the request-based evaluation). Reader: 4,485 training rows (2,699 template, 1,786 distilled) and a validation file built the same way (499 rows in the first round-3e build). Evaluation: the same requests in every round (80 drafts in rounds 1-3, the 90 AI-reviewed requests from round 4), with no separate development split | `docs/data/data_card.md:15`; `docs/milestones/m2_checkpoint.md:41,43`; `docs/data/requests_vs_training.md:7`; `docs/iterations/round_3.md:77-78`; `docs/iterations/round_1.md:13`; `docs/iterations/round_4.md:14-15`; `README.md:128-129` |
| Preprocessing | Yes | 5-core start; children's scope (minimum age known and at most 12); product quality (title and text, Toys & Games, at least 10 ratings); review quality (30-5,000 characters, 2015 or later, one per user and item); the 20 most helpful of at least 15 reviews per product; seeded stratified sample to a 650,000-review budget; age-range parsing fix; prices converted at Rs 300 per USD; HyperText Markup Language (HTML) entities and line-break tags cleaned in review quotes | `data/README.md:25-59`; `configs/data.yaml:15-36`; `docs/data/data_card.md:33-46`; `configs/retrieval.yaml:4`; `src/toyrec/explain/evidence.py:17-24` |
| Hyperparameters | Yes | Reader LoRA: rank 16, alpha 32, dropout 0.05, learning rate 2.0e-4, batch size 8, 1,000 iterations (about 1.8 epochs), maximum sequence 512 tokens; inference at most 160 tokens at temperature 0. Full list in Appendix B | `configs/extractor.yaml:7-19` |
| Architecture | Cited | Reader: Qwen2.5-0.5B-Instruct (Qwen Team, 2024) in a 4-bit MLX build, with LoRA adapters (Hu et al., 2022) on the attention (q, k, v, o) and feed-forward (gate, up, down) projections of every layer, trained on the quantised base as in QLoRA (Dettmers et al., 2023). Writer: Qwen2.5-1.5B-Instruct, 4-bit, no extra training. Verifier: `cross-encoder/nli-deberta-v3-small` (He et al., 2023), about 44M backbone and 142M total parameters. Embeddings: `BAAI/bge-small-en-v1.5`, 384 dimensions (Xiao et al., 2023). Layer counts and widths are given in the cited reports and model cards | `configs/extractor.yaml:3-4`; `scripts/training/train_extractor.py:24-31`; `configs/explain.yaml:7-10,16`; `docs/iterations/round_5.md:52`; `docs/iterations/round_2.md:12` |

Further aids and known gaps:

- `reproduce.sh` lists the ordered commands behind the final results. <!-- src: reproduce.sh:2-5 -->
- Only round 5 and the final round have a `run_meta.json` recording the commit, models and prompts (round 5's was reconstructed after the fact); the final round's records commit 056e6d4 with uncommitted code changes, so the commit alone does not pin that run's code. <!-- src: reproduce.sh:5; results/round_5/run_meta.json:2-3; results/round_final/run_meta.json:2-3; no run_meta.json in results/round_1 to results/round_4b -->
- The committed round-5 results used the v2 reader and prompt. <!-- src: reproduce.sh:14-15 -->
- Hugging Face revisions are not pinned; the adapters are not in the repository but are rebuilt by `scripts/training/train_extractor.py`. <!-- src: docs/cost_and_dependencies.md:44; .gitignore:23-24 -->
- Raw-input checksums are written to `data/raw/`, which the repository excludes. <!-- src: data/README.md:79; .gitignore:13 -->
- Uncached cloud calls need an API key and do not reproduce exactly (claim-judge test-retest agreement 0.934). <!-- src: README.md:91-93; results/summary.md:90 -->
- Continuous integration runs `ruff` and the tests not marked slow, without models or network; the test suite had 268 tests at Milestone 2. <!-- src: .github/workflows/ci.yml:11-16; docs/milestones/m2_checkpoint.md:61 -->
- Repository: https://github.com/ahsancse/mdsai-project-268446T [TODO: confirm it is pushed and public]. <!-- src: git remote "origin" of the local repository (.git/config); docs/milestones/m2_checkpoint.md:49 (pushing still open) -->

# Appendix B Configuration and hyperparameters

Most tunable values are read from `configs/*.yaml`; the statistics defaults and the evidence-selection weights are set in code. <!-- src: configs/data.yaml:2; configs/retrieval.yaml:1; src/toyrec/eval/stats.py:8; src/toyrec/explain/evidence.py:36,49,52 --> Table 28 lists the values behind the final results.

Table 28: Configuration of the final systems and their evaluation. <!-- src: as listed in the last column -->

| Component | Setting | Value | Source |
|---|---|---|---|
| Data | seed | 42 | `configs/data.yaml:13` |
| Data | product filters | title and text required; Toys & Games; at least 10 ratings; minimum age known and at most 12 years | `configs/data.yaml:16-21` |
| Data | review filters | 30-5,000 characters; year 2015 or later; latest review per user and item | `configs/data.yaml:24-27` |
| Data | evidence depth and budget | 15-20 reviews per product; 650,000 reviews | `configs/data.yaml:30-32` |
| Data | history split | leave-last-out for users with at least 3 interactions | `configs/data.yaml:34-36` |
| Retrieval | currency | Rs 300 per USD | `configs/retrieval.yaml:4` |
| Retrieval | BM25 | k1 1.5, b 0.75, 200 candidates | `configs/retrieval.yaml:5-8` |
| Retrieval | dense | `BAAI/bge-small-en-v1.5` with a query prefix; documents cut at 1,500 characters; batch 128; 200 candidates | `configs/retrieval.yaml:9-14` |
| Retrieval | fusion | RRF, k = 60 | `configs/retrieval.yaml:15-16` |
| Retrieval | filters and output | age slack 0 years; a missing maximum age taken as minimum + 6 years; top 10 | `configs/retrieval.yaml:17-20` |
| Retrieval | avoid terms | word-bounded patterns per avoid value; negation window of 3 words | `configs/taxonomy.yaml:46-62` |
| Retrieval | scorer (round 4 only; not in the final systems) | weights: retrieval 1.0, type 0.35, interest 0.35, rating 0.15; rating prior mean 4.3, count 50; 100 candidates | `configs/retrieval.yaml:21-28` |
| Reader | base model | `Qwen/Qwen2.5-0.5B-Instruct`, run as `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | `configs/extractor.yaml:3-4` |
| Reader | adapter and data | `extractor_lora_distil_v3`; `data/extractor_distil_v3` | `configs/extractor.yaml:5-6` |
| Reader | LoRA | rank 16, alpha 32, dropout 0.05; all layers; prompt tokens masked | `configs/extractor.yaml:10-12`; `scripts/training/train_extractor.py:24-31` |
| Reader | training | learning rate 2.0e-4, batch size 8, 1,000 iterations (about 1.8 epochs), maximum sequence 512 | `configs/extractor.yaml:13-16` |
| Reader | template data | 3,000 examples, validation fraction 0.1 | `configs/extractor.yaml:8-9` |
| Reader | inference | at most 160 tokens, temperature 0 | `configs/extractor.yaml:17-19` |
| Writer | final small writer | `mlx-community/Qwen2.5-1.5B-Instruct-4bit`, prompt v2 (one worked example), NLI mode reject | `configs/explain.yaml:7-10` |
| Writer | length and scope | at most 120 tokens; explanations for the top three | `configs/explain.yaml:5-6` |
| Checks | claim check | the parent's numbers may be repeated; at least one citation; constraint-claim rule on | `configs/explain.yaml:11-14` |
| Checks | NLI verifier | `cross-encoder/nli-deberta-v3-small`; entailment probability of at least 0.5, set a priori | `configs/explain.yaml:15-17` |
| Cloud | models | comparison `claude-sonnet-5-5`; judge `claude-opus-5-5`; effort low for both | `configs/llm.yaml:2-6` |
| Cloud | calls | timeout 60 s; at most 2 retries | `configs/llm.yaml:7-8` |
| Cloud | spend guard | warning at $20; no hard cap | `configs/llm.yaml:9-10` |
| Cloud | list prices (USD per million tokens, input / output) | Sonnet 2.0 / 10.0; Opus 4.0 / 20.0 | `configs/llm.yaml:11-13` |
| Cloud | label guide of the large-model reader | v3 | `src/toyrec/extract/llm.py:60` |
| Statistics | intervals | percentile bootstrap, 10,000 resamples, seed 42; cluster bootstrap over requests for explanation metrics | `src/toyrec/eval/stats.py:8-26` |
| Statistics | tests | Wilcoxon signed-rank (zero differences split); exact McNemar | `src/toyrec/eval/stats.py:29-47` |

# Appendix C Prompts and labelling conventions (summary)

The prompts are versioned in the code. The label-guide version is part of the extraction-cache key, so forms made under an older guide are never reused. <!-- src: docs/iterations/round_4.md:91-92 --> Table 29 summarises the prompts of the final systems and the evaluation.

Table 29: Prompts of the final systems and the evaluation. <!-- src: as listed in the last column -->

| Prompt | Used by | Summary | Source |
|---|---|---|---|
| Reader instruction | small reader | One line, "Fill the toy preference form as JSON.", followed by the request; the adapter supplies the rest, so reading costs about 37 input tokens | `src/toyrec/extract/slm.py:15`; `results/summary.md:123` |
| Label guide v3 | large-model reader; relabelling of the small reader's training data | Field rules for age, budget, interests, product type and avoid, illustrated only by generic examples that share no 3- or 4-gram with any evaluation request; v1 and v2 are kept for the record | `src/toyrec/extract/llm.py:41-60`; `docs/iterations/round_4.md:96-102` |
| Writer instructions | small and large writers | "Write 2-3 short sentences telling the parent why this toy fits their request. Use ONLY the facts and review quotes below. Do not add features, ages, prices or claims that are not listed. Cite the review you use like [R1]." | `src/toyrec/explain/writer.py:22-24` |
| Worked example (prompt v2) | final small writer | One generic request, evidence block and answer about a wooden train set, given as a prior turn | `src/toyrec/explain/writer.py:170-175,299` |
| Evidence block | writers, NLI verifier, claim judge | Product title, category, recommended age, price or "not listed", rating, and up to three review sentences labelled [R1]-[R3] | `src/toyrec/explain/writer.py:163-167`; `src/toyrec/explain/evidence.py:36-64` |
| No-evidence ablation | round 5 only | The first instruction sentence only; the writer sees only the product title and no worked example | `src/toyrec/explain/writer.py:25`; `docs/iterations/round_5.md:15-17` |
| Template | fallback | Title, category, recommended age, price if listed, rating and the first review quote | `src/toyrec/explain/template.py:5-11` |
| Relevance judge | evaluation | Grades 0, 1 or 2: 2 = suitable age, within budget (unknown price acceptable), matches the request and breaks no constraint; 1 = partial fit; 0 = not a fit | `src/toyrec/eval/judge.py:21-27` |
| Claim judge | evaluation | Splits each explanation into atomic factual claims and labels each claim supported or unsupported against exactly the evidence the writer had | `src/toyrec/eval/grounding.py:21-27` |

The gold forms follow written annotation guidelines (Section 3.6; Table 30). Each request carries a status of draft, ai_reviewed or reviewed; only the author sets reviewed, and all 90 are currently ai_reviewed. <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:40-44; results/summary.md:3 -->

Table 30: Labelling conventions for the gold forms (summary). <!-- src: eval/queries/ANNOTATION_GUIDELINES.md:16-20,22-33 -->

| Field | Convention |
|---|---|
| Age | Years, with months divided by 12; for several children the youngest; word ages only when no number is given (newborn 0.25, baby 0.75, toddler 2); null if no age |
| Budget | Maximum spend in rupees ("5k" = 5000; "around X" = X; a range gives its upper end); null without a number |
| Interests | One to four lower-case topics the child likes or the parent asks for, including the kind of toy requested, in the parent's own words; specific kind first, then the broader topic |
| Product type | Set only if the request clearly asks for that kind of toy; gift requests, learning goals, themes and kinds that span several types are null |
| Avoid | Only stated or directly implied constraints: small_parts, batteries, noise, screens, mess |
| Code-mixed text | Sinhala-English requests are annotated by meaning |

# Appendix D Failure modes and handling

Table 31 condenses the project's failure-mode catalogue. Most failures were seen during the rounds, the reviews, the stress test or the exploratory analysis (F6); an empty list after filtering (F7) did not occur in the evaluation runs. <!-- src: docs/failure_modes.md:3-5,15-16 -->

Table 31: Failure modes, their handling in code and how they are measured. <!-- src: docs/failure_modes.md:9-25; F8 gates (constraint-claim rule, NLI verifier): docs/iterations/round_5.md:50-54 -->

| ID | Failure | Handling | Measured as |
|---|---|---|---|
| F1 | Small reader returns invalid JSON or values outside the schema | The rule reader fills the form | `extract_fallbacks` |
| F2 | Cloud call times out, is refused, is cut off or returns invalid output | The call is logged with its billed usage; the reader falls back to rules and the writer to the template; server-side model fallbacks are off | fallback flags, cost per request |
| F3 | Cloud spend grows unnoticed | Every call logged; warning past `warn_usd`; optional hard cap | `results/llm_costs.jsonl` |
| F4 | Keyword search matches incidental words ("son", "small") | Dense and hybrid retrieval; query built from the form | NDCG@10, P@10 |
| F5, F5b | Negated constraints ignored; the avoid filter misfires on substrings, negated mentions and requested objects | Constraints read into `avoid`; word-bounded, negation-aware patterns; terms the parent asks for are not applied (screens filter: 32% of the catalogue removed before, 4% after) | violation@10, share of catalogue removed |
| F6 | `batteries_required` missing for 99.8% of products | "No batteries" checked against product text | violation@10 |
| F7, F7b | Filters empty the list; impossible ages or budgets | Relax avoid, then budget (age never); range guards replace implausible ages and budgets with the rule reading (Section 4.2) | `empty_results`, `relaxed`, `guarded` |
| F8 | Explanation states a number, age, price or feature not in the evidence | Rule check, constraint-claim rule and NLI verifier; otherwise the template | unsupported-claim rate, fallback rate |
| F9 | Reader learns training conventions instead of parent language | Training-data fixes, label alignment, distilled realistic requests | accuracy per field |
| F10 | A shallow judged pool inflates NDCG and recall | Pooled judging across systems; earlier systems re-scored on the grown pool | `unjudged@10` |
| F11 | Judge errors | Fixed rubric, cached grades, blind audit (kappa 0.86); author spot-check pending | weighted kappa |
| F12, F15 | Evaluation phrases leak into training data or prompts | Phrase-level (content 4-gram) check in every data script; label guide v3 with generic examples only | rows removed, n-gram overlap |
| F13 | Harness bugs change reported numbers | Adversarial code reviews; fixes with regression tests | - |
| F14 | Unknown prices pass the budget filter | Measured as `unpriced@10`; ranking unpriced items last recommended | `unpriced@10` |

Section 7.6 reports the stress test, in which all 39 runs (13 cases, three systems) completed without an exception. <!-- src: docs/iterations/round_5.md:85,95-96 -->

# Appendix E Changes since Milestone 1

Table 32 compares the delivered project with the approved Milestone 1 scope. The first eight rows reproduce the Milestone 2 checkpoint; the last four were identified while this report was written. <!-- src: docs/milestones/m2_checkpoint.md:34-44 -->

Table 32: Changes since Milestone 1. <!-- src: rows 1-8: docs/milestones/m2_checkpoint.md:36-44; row 9: docs/milestones/m1_project_definition.pdf (pdftotext line 43-44), data/README.md:25-33, docs/milestones/m2_checkpoint.md:12; row 10: docs/milestones/m1_project_definition.pdf (pdftotext line 105-106), configs/llm.yaml:9-10, docs/cost_and_dependencies.md:18; row 11: docs/milestones/m1_project_definition.pdf (pdftotext line 78-79), results/summary.md:7-9, docs/iterations/round_4.md:21-22, docs/failure_modes.md:23; row 12: configs/local_models.yaml:1 (untracked, round 6 in progress) -->

| Milestone 1 commitment | What exists now | Why | Evidence |
|---|---|---|---|
| One small model (0.5-3B), fine-tuned to fill the form; the same model writes explanations without extra training | Reader: Qwen2.5-0.5B + LoRA. Writer: Qwen2.5-1.5B base (no extra training) behind a rule check, a constraint-claim rule and a small NLI cross-encoder (~142M parameters) | The base 0.5B writer with instructions only almost never cited a review (11 of 270 texts, so the template was shown 96.7% of the time) and the base 0.5B writers left about 34% of their claims unsupported; honesty needed a stronger writer and a verifier | Rounds 5 and 5b |
| Filter and rank with a simple, visible score | Ranking by the fused retrieval rank; the score components are shown in the demo but not used to re-rank | The scorer never helped and amplified the small model's reading errors | Rounds 4 and 4b |
| The large model is used only as a comparison and as a judge | Also the teacher for the small model's training labels (paraphrasing, distillation, relabelling) | Distillation closed the synthetic-to-real gap on the structured fields | Rounds 3b-3e, 4b, final |
| 60-100 realistic parent requests written and checked by hand | 90 requests generated by the AI coding agent and reviewed by AI agents against written guidelines | Time; the author's review is pending | `eval/queries/`; README honesty notes |
| Training examples checked by hand | Automatic fact checks (paraphrases) and phrase-level leakage checks; not hand-checked | Volume (4,485 rows) | `scripts/training_data/`; `src/toyrec/eval/leakage.py` |
| A human check of relevance and honesty | Not yet; the LLM judges were audited by AI agents (blind double annotation, test-retest) | Planned with the author's review | `docs/judge_audit.md` |
| Training and test splits | The dataset's leave-last-out interaction splits exist, but the request-based evaluation does not use them | The research questions are about parent requests, not purchase histories | `data/README.md` |
| Small Lamaa World catalogue test | Not yet | Scheduled for Milestone 3 ("only if it causes no delay") | - |
| Prepared subset of 31,913 toys and 609,590 reviews, about 42% in store categories | 33,952 products and 648,752 reviews, 41% in store categories | An age-range parsing bug affecting 11.5% of products was found and fixed, and the subset was rebuilt | `data/README.md` |
| Expected spend about USD 40 against a hard cap of USD 100 | Logged spend $40.52; a soft warning at $20 and no hard cap configured | Reason for not setting the cap not recorded; spend stayed below the planned cap | `configs/llm.yaml`; `docs/cost_and_dependencies.md` |
| Recall@10 and NDCG@10 for the toys found | Also R-cap@10, P@10, violations@10 and unpriced@10 | The first code review found that the reported Recall@10 was capped recall; unpriced items were found in the final verification | Round 4; `docs/failure_modes.md` |
| Four research questions | A fifth question (RQ5) on local open-weight models added for the final phase | Round 6 in progress | Section 8 (pending) |

# Appendix F AI-use statement

This statement agrees with the README section "Where AI models were used" and its honesty notes. <!-- src: README.md:68-80,111-142 -->

**In the systems and the evaluation.** The small-model pipeline uses only local models (reader, writer, NLI verifier and embeddings) and makes no cloud call. <!-- src: README.md:72,79; docs/cost_and_dependencies.md:30-35 --> Claude Sonnet 5.5 is the comparison system and, offline, was the teacher for the reader's training labels; Claude Opus 5.5 judges relevance and claim support. <!-- src: README.md:73-75 --> Every call made by the project code is logged with its tokens and cost, $40.52 in total. <!-- src: README.md:79-80; docs/cost_and_dependencies.md:18 -->

**In development.** Claude Code, an AI coding agent, was used for the 26 September 2026 work: the data pipeline, the Milestone 1 report, and its design notes and figures. <!-- src: README.md:130-131 --> From 28 November 2026 it wrote most of the code, documents and figures, and the EDA notebook, under the author's direction. <!-- src: README.md:131-132 --> It made every commit after the first, each with a `Co-Authored-By` trailer. <!-- src: README.md:132-133 --> It also generated the 90 evaluation requests and gold forms, which Claude review agents cross-checked against guidelines the coding agent also wrote. <!-- src: README.md:117-120 --> Of the 63 accepted changes, 13 were ruled on by the coding agent itself, and the author's review is pending. <!-- src: README.md:120-125 --> Multi-agent Claude workflows also ran the judge audit, two code reviews, and the documentation and reorganisation audits. <!-- src: README.md:133-135 --> Claude Code also wrote this draft report from the repository's documents and result files, under the author's direction. The coding agent's own usage is not in the cost log. <!-- src: README.md:79-80; docs/cost_and_dependencies.md:3 -->

**Responsibility.** The author is responsible for every decision in the project and in this report, and must be able to explain each one. <!-- src: README.md:142; ../Capstone Project – Student Guide.pdf (pdftotext line 142-146) -->
