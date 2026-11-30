# Cheap and Useful, Honest by Abstention: Small Specialised Language Models for Evidence-Grounded Toy Recommendation on Small-Business Hardware

Student 268446T, MSc in Data Science and Artificial Intelligence

*Draft of 30 November 2026. Passages marked PENDING are results that are still being computed.*

<!-- Source comments ("src") name the repository files behind each paragraph or table; paths are relative to the repository root. -->

## Abstract

Small businesses can cut language-model costs by running small specialised models on hardware they already have, keeping a large cloud model only where it earns its price. We test this for evidence-grounded toy recommendation for Lamaa World, a Sri Lankan toy store. A fine-tuned 0.5-billion-parameter reader turns a parent's request into a preference form, hybrid retrieval finds toys, and a 1.5-billion-parameter writer explains each choice from product facts and reviews, behind rule checks, an entailment verifier and a template fallback. On 90 development requests the pipeline raises ranking quality (NDCG@10) over keyword search from 0.619 to 0.745 at no cloud cost, but stays below a cloud-model version (0.805). Only 1.0% of the claims it shows are unsupported, yet its writer's own text appears in 7.0% of explanations: the honesty comes from abstention. On a held-out, double-annotated test set a hand-written rule reader falls from 0.900 to 0.715 field accuracy. In a pre-registered study a fine-tuned 4-billion-parameter reader is adopted, although the same model prompted reads the evaluation requests better. On local-language requests of a modelled Sri Lankan dataset, the rule reader scores 0.539 against 0.935 for the cloud model. Small-model results on the held-out and local-context sets are being computed.

<!-- src: results/summary.md; results/round_test/pre/summary.csv; results/round_6/stage_c/adoption.csv; results/round_6/stage_c/summary.csv; results/round_local/parts/cloud/summary.csv -->

## 1 Introduction

Lamaa World is a Sri Lankan online toy store whose customers write to it by chat. A parent may send a request such as "My son is 5 and loves cars. Something he can learn from, under Rs 5,000. Nothing with small parts please." (an illustrative request from our development set; Rs denotes Sri Lankan rupees). A web store's category and price filters lose most of this meaning. Chat assistants built on large language models (LLMs) keep it, but nothing checks their answers, and every message is paid for and sent to a service abroad.

<!-- src: docs/report/final_report.md (Section 1.1); eval/queries/parent_requests.jsonl (q001) -->

The motivation of this work is economic. A small business can cut LLM and token costs by running small specialised language models (SLMs) on hardware it already has, and keep a large cloud model only where it earns its price. A fine-tuned small model holds its instructions in its weights, so it also needs far fewer tokens per request. The open question is trust: a recommendation that wrongly states "no small parts" is worse than no recommendation, and small generators add statements that their evidence does not support.

<!-- src: docs/report/final_report.md (Sections 1.1, 2.1, 2.4) -->

We build a pipeline in which a fine-tuned model of 0.5 billion parameters (0.5B), the *reader*, turns the request into a preference form (age, budget, interests, product type, things to avoid). Hybrid retrieval finds toys, and a 1.5B model, the *writer*, explains each choice only from product facts and customer reviews. Rule checks and a small natural language inference (NLI) verifier decide whether the writer's text is shown; otherwise an evidence template is shown. A cloud LLM is the comparison system, the judge and the offline teacher for training labels, and the small pipeline never calls it at request time.

<!-- src: docs/report/final_report.md (Sections 1.1, 4.1) -->

Six research questions (RQs) structure the study. RQ1: does the small model read a request as accurately as a large model? RQ2: does the pipeline find the right toys at least as well as keyword search and a large-model version? RQ3: does writing only from evidence reduce untrue claims? RQ4: how much smaller are token use, latency and cost? RQ5: can a newer open-weight model of at most 4B parameters, run locally, close the gap to the cloud model? RQ6: does the approach carry over to the local context, with requests and reviews in Sinhala, Sinhala written in Latin letters (Singlish) and Sri Lankan English, and what does it take to adapt the reader? A held-out test set checks whether the conclusions survive outside the development requests.

<!-- src: docs/report/final_report.md (Section 1.2, Table 1); docs/data/evaluation_sets_card.md -->

The answers are two-sided. The small pipeline is useful and cheap, but its trust comes from grounding and abstention, not from the small writer. Hand-written rules that looked adequate on development requests do not hold on held-out or local-language requests. A newer 4B reader passes a pre-registered adoption test, yet the selection procedure picked the weaker of two variants of that model.

<!-- src: results/summary.md; results/round_test/pre/summary.csv; docs/iterations/round_6.md -->

The paper makes five contributions:

1. **A local pipeline and a controlled comparison** with keyword search, a rules-and-template system and a cloud-LLM version on shared judgments, with confidence intervals and paired tests.
2. **A risk-coverage analysis of the explanation gates**, which separates the unsupported-claim rate of the text a reader sees from the rate within the model's own text, and shows that the small pipeline is honest mainly by abstaining.
3. **A held-out, double-annotated test set**, frozen before any system ran on it, which shows how far hand-written rules had been fitted to the development requests.
4. **A pre-registered, safety-monitored study of newer local models**, including a lesson on selecting models with teacher-labelled data.
5. **A local-context model study**: a modelled Sri Lankan dataset with local-language requests and reviews, on which the same pipeline runs unchanged.

<!-- src: docs/report/final_report.md (Section 1.3); docs/data/evaluation_sets_card.md; docs/iterations/round_6.md; scripts/evaluation/risk_coverage.py (docstring) -->

## 2 Related work

**Small models, distillation and adapters.** The open-weight Qwen2.5 family includes instruction-tuned models from 0.5B parameters (Qwen Team, 2024). Knowledge distillation trains a small student to imitate a larger teacher (Hinton et al., 2015); here the teacher writes and labels training text. Low-rank adaptation (LoRA) trains small low-rank update matrices on frozen weights (Hu et al., 2022), and QLoRA keeps the frozen base in 4-bit precision (Dettmers et al., 2023). Guided generation enforces an output format during decoding (Willard and Louf, 2023).

<!-- src: docs/report/final_report.md (Sections 2.1, 2.2) -->

**Hybrid retrieval.** BM25 weights query terms that are frequent in a document and rare in the collection (Robertson and Zaragoza, 2009). Dense retrieval compares separately encoded query and document vectors (Reimers and Gurevych, 2019); we use a model of the BGE family (Xiao et al., 2023). Reciprocal rank fusion (RRF) combines ranked lists without training (Cormack et al., 2009).

<!-- src: docs/report/final_report.md (Section 2.3) -->

**Grounded generation.** Retrieval-augmented generation (RAG) conditions a generator on retrieved passages (Lewis et al., 2020), yet hallucination persists (Ji et al., 2023). FActScore measures factual precision by splitting a text into atomic claims and checking each against a source (Min et al., 2023). NLI models detect inconsistency well when applied sentence by sentence (Laban et al., 2022); our verifier is a cross-encoder built on DeBERTaV3 (He et al., 2023).

<!-- src: docs/report/final_report.md (Section 2.4) -->

**LLM judges and pooled relevance.** Normalised discounted cumulative gain (NDCG) rewards highly relevant items near the top of a list (Järvelin and Kekäläinen, 2002). System comparisons are fairly stable across assessors (Voorhees, 2000), but unjudged items distort measures (Buckley and Voorhees, 2004). LLM judges can approach human agreement yet show self-enhancement and other biases (Zheng et al., 2023; Thomas et al., 2024; Faggioli et al., 2023).

<!-- src: docs/report/final_report.md (Section 2.5) -->

## 3 System

A parent's message passes through four stages: the reader fills the preference form; retrieval and filters find candidate toys; rules select evidence for the top three; and the writer explains them, subject to gates that can replace its text with a template.

<!-- src: docs/report/final_report.md (Section 4.1) -->

**Hardware and deployment view.** All local models run on one machine with an Apple M5 Pro chip (6 performance and 12 efficiency cores of the central processing unit, a 20-core graphics processing unit, GPU) and 24 GB of unified memory. We treat this specification as a benchmark of what a small business can run: it is the class of machine such a business owns or can rent as a small virtual machine. The intended deployment hosts the pipeline on a virtual machine behind an application programming interface (API) that a WhatsApp chatbot calls. This work delivers the data-science core; the API and the chatbot integration were not built.

<!-- src: docs/iterations/round_6.md (Setup: machine) -->

**Reader.** The reader is Qwen2.5-0.5B-Instruct in 4-bit precision with a LoRA adapter (rank 16, alpha 32, dropout 0.05), trained for 1,000 iterations at batch size 8 and learning rate 2.0e-4. At inference it receives a one-line instruction and the request, about 37 input tokens, and decodes greedily with no grammar constraint. Output that fails the form's schema goes to a rule reader built from regular expressions, which also serves as a model-free baseline.

<!-- src: docs/report/final_report.md (Section 4.2); configs/extractor.yaml -->

**Retrieval.** BM25 (k1 = 1.5, b = 0.75) and a dense index (bge-small-en-v1.5) each pass up to 200 candidates to RRF (k = 60); the form's interests and product type extend the query. Hard filters then apply the form. The child's age must lie within the product's recommended range. The price, converted at Rs 300 per US dollar, must not exceed the budget, but a product without a price passes. Avoid values are matched as whole words in the product text, ignoring negated mentions. If fewer than ten candidates survive, the avoid filter and then the budget filter are relaxed, never the age filter.

<!-- src: docs/report/final_report.md (Section 4.3); configs/retrieval.yaml -->

**Evidence and template.** For each of the top three toys, rules collect the facts (title, category, recommended age range, price, rating) and up to three review sentences, labelled [R1] to [R3], from four- and five-star reviews first. A template fills a fixed sentence pattern with the facts and the first quote, so it is grounded by construction.

<!-- src: docs/report/final_report.md (Section 4.4) -->

**Writer and gates.** The small writer is the base Qwen2.5-1.5B-Instruct (4-bit, no adapter), prompted with an instruction, one worked example, the request and the evidence. Its text passes three gates, and if any fails the template is shown:

- **G0, rule check.** Every number appears in the evidence or in the form; an age stated for the product lies in its range; at least one review is cited.
- **G1, constraint-claim rule.** A claim that the toy has no small parts, needs no batteries, is quiet, screen-free, mess-free or safe must also appear in the evidence.
- **G2, NLI verifier.** A local cross-encoder (`cross-encoder/nli-deberta-v3-small`, about 142 million parameters) must find every sentence entailed by the evidence with a probability of at least 0.5, a threshold fixed in advance.

<!-- src: docs/report/final_report.md (Section 4.4); configs/explain.yaml -->

Table 1 lists the four systems compared. They share the catalogue, indexes, evidence selection and template. <!-- src: docs/report/final_report.md (Section 5.1) -->

Table 1: The four systems of the main comparison.

| System | Reader | Retrieval and filters | Explanations (top three toys) |
|:--|:--|:--|:--|
| Keyword baseline | rule reader, for the age and budget filters only | BM25 on the raw request | template |
| Rules + template | rule reader | hybrid retrieval with the query from the form; age, budget and avoid filters; relaxation | template |
| Small-model pipeline | Qwen2.5-0.5B + LoRA | as for rules + template | Qwen2.5-1.5B writer; gates G0, G1, G2; template fallback |
| Large-model version | Claude Sonnet 5.5 with a written label guide | as for rules + template | Claude Sonnet 5.5 writer; gates G0, G1; template fallback |

<!-- src: docs/report/final_report.md (Section 5.1, Table 4); src/toyrec/systems.py -->

## 4 Data and evaluation protocol

### 4.1 Development catalogue

The system was developed on the Toys and Games category of Amazon Reviews'23 (Hou et al., 2024). After filters for children's products, product text, at least 10 ratings and at least 15 qualifying reviews, the catalogue has 33,952 products and 648,752 reviews. Prices come from the United States marketplace, and 9,144 products (26.9%) have no listed price.

<!-- src: docs/report/final_report.md (Sections 3.1, 3.2); docs/data/data_card.md -->

### 4.2 Reader training data

The reader is trained on 4,485 request-form pairs: 2,699 composed from catalogue products and phrase templates, and 1,786 distilled rows, which are realistic parent messages written and labelled offline by the teacher model (Claude Sonnet 5.5) with a written label guide. A further 498 pairs form the validation set. Building the data cost $9.03 in model-call fees. Every training-data script drops rows that share a content 4-gram with an evaluation request.

<!-- src: docs/report/final_report.md (Sections 3.3, 5.5); docs/data/evaluation_sets_card.md -->

To adapt the reader to the customers' languages, the teacher rewrote a seeded sample of training rows into Sinhala script and Singlish, with labels unchanged. Each rewrite was fact-checked for age and budget and checked against every evaluation request; 445 of 450 Sinhala and 365 of 450 Singlish rewrites were kept. The extended set has 5,295 training rows and 586 validation rows.

<!-- src: data/extractor_distil_v4_si/translate_report.json; docs/data/evaluation_sets_card.md; scripts/training_data/translate_extractor_data.py (docstring) -->

### 4.3 Request sets

All request sets are written and annotated by LLMs under written protocols: seeded scenario grids, annotation from written guidelines, independent double annotation on different models, blinded adjudication, agreement statistics, and a freeze before evaluation. Table 2 lists the data. One rule governs it: nothing used to choose a model or a rule is used to report its final quality. <!-- src: docs/data/evaluation_sets_card.md -->

Table 2: Data splits and their roles.

| Split | Size | Role | Used for selection |
|:--|:--|:--|:--|
| Reader training | 4,485 request-form pairs | fits the small reader | training |
| Reader validation | 498 pairs | screening of local readers (Section 5.4) | yes |
| Development requests | 90 | every development round; pre-registered adoption test | yes |
| Held-out test requests | 120 | unbiased comparison; each system run once | no |
| Local-language requests | 90 (40 Singlish, 30 Sinhala script, 20 English) | reading and recommending in the customers' languages | no |
| Local-context dataset | 598 products, 10,410 reviews | the same study in the Sri Lankan context | no |
| Reader training, local languages | 4,485 + 810 Sinhala and Singlish rows | retrains the reader for the customers' languages | training |

<!-- src: docs/data/evaluation_sets_card.md (Roles of the splits) -->

**Development requests.** The 90 requests and gold forms were written by an LLM agent from annotation guidelines that ask for messages a parent might send to a Sri Lankan toy store. Independent LLM reviewers (three reviewers and one adjudicator per batch, plus a global critic) cross-checked them; 63 label changes were accepted and logged. Every development round used these requests, so results on them carry selection bias.

<!-- src: docs/report/final_report.md (Sections 3.4, 9.3); eval/queries/review_log.jsonl -->

**Held-out test requests.** A seeded grid of 120 scenarios is stratified by sender, age band, budget phrasing, request shape, constraint and writing style. Claude Opus 5.5 wrote one request per scenario, under automatic checks against wording shared with the training rows or the development requests. Two annotators on different models (Claude Opus 5.5, and a Claude Fable 5.2 agent with no access to the first annotator's labels) produced gold forms independently. A third, blinded adjudicator ruled on the 58 requests where they differed. The comparison system took no part. Before adjudication the annotators agreed on age for 99.2% of requests, budget 99.2%, avoid 93.3% and product type 85.8% (Cohen's kappa 0.78); interests F1 was 0.87. Scored as a reader, one annotator reaches a `form_score5` (the mean of age, budget, type and avoid accuracy and interests F1) of 0.93 against the other, a practical ceiling for readers. The set was frozen by a committed hash before any system ran on it.

<!-- src: docs/data/evaluation_sets_card.md (Held-out test requests); results/test_set/annotation_agreement.json -->

**Local-language requests.** A third set has 90 requests in the customers' languages: 40 in Singlish, 30 in Sinhala script and 20 in Sri Lankan English. The content comes from a seeded grid over the store's catalogue categories, and the protocol is that of the held-out set. For style, the writer was given a description of the customers' register and a few anonymised messages as examples, read at run time and stored nowhere. Gold forms annotate the meaning. The annotators agreed on every structured field, and 5 interest lists were adjudicated.

<!-- src: docs/data/evaluation_sets_card.md (Lamaa-style requests); results/local/requests_annotation_agreement.json -->

### 4.4 Local-context dataset

The local-context dataset is a model study. It asks what the same pipeline could achieve if the store had its own product, review and request data, as the Amazon dataset has. It has the tables and columns of the development catalogue, so every script runs on it unchanged.

<!-- src: docs/data/evaluation_sets_card.md (Local-context dataset); scripts/local_data/build_local_dataset.py (docstring) -->

Two things in it are real. The first is the store's catalogue export: names, categories and prices in rupees of 118 products. The second is an aggregate language profile of the store's WhatsApp chats, computed over 1,209 messages from 390 conversations: the shares of messages in Latin letters, Sinhala script and mixed script (86.9%, 7.2% and 3.1%), the message length (median 3 words), and the 123 words and 18 word pairs that occur in at least five conversations. No customer message is part of any dataset or experiment, and none is quoted in this paper.

<!-- src: docs/data/evaluation_sets_card.md (Local-context dataset); data/local/style_profile.json; data/local/processed/stats.json -->

Everything else is modelled, written by Claude Opus 5.5 from seeded plans. The model supplied the attributes the export lacks (age range, categories, features, description). It added 480 further products typical of Sri Lankan toy retail. It wrote 10,410 customer reviews, 15 to 20 per product, with star ratings drawn to match the Amazon subset (67.9% five-star, 6.1% one-star) and languages that follow the profile (54% Singlish, 35% English, 7% Sinhala script, 3% mixed). The dataset has 598 products with a median price of Rs 3,875. Because attributes and reviews are modelled, quality numbers on this dataset are expectations under these assumptions, not measurements of the live store.

<!-- src: docs/data/evaluation_sets_card.md (Local-context dataset); data/local/processed/stats.json -->

### 4.5 Judging

Claude Opus 5.5 grades relevance as 2 (good fit), 1 (partial fit) or 0. The top 10 products of every system for every request form a shared pool. For claim support, the judge receives each explanation with exactly the evidence its writer saw, splits it into atomic factual claims and labels each supported or unsupported.

<!-- src: docs/report/final_report.md (Section 5.2) -->

Two checks measure the judge's consistency. On 120 judged pairs stratified by grade, the judge reached a quadratic-weighted kappa (Cohen, 1968) of 0.862 against the consensus of independent blind LLM annotators. Of 487 explanation texts judged twice, 93.4% received the same verdict on whether an unsupported claim was present.

<!-- src: results/summary.md (Judge reliability); docs/report/final_report.md (Section 5.5) -->

### 4.6 Metrics and statistics

Reading is scored by field accuracy (the mean correctness of age, budget, product type and avoid set), a soft interests F1 and `form_score5`. Ranking is scored by NDCG@10, precision at 10 (P@10) and violations@10, the share of the top 10 that breaks the gold age, budget or avoid constraint. Honesty is the claim-weighted share of unsupported claims, reported with the share of explanations that show the model's own text (coverage). Cost is reported as tokens, median (p50) and 95th-percentile (p95) latency and cloud cost at list prices.

<!-- src: docs/report/final_report.md (Section 5.3) -->

Confidence intervals (CIs) are 95% percentile bootstrap intervals (Efron and Tibshirani, 1993) from 10,000 resamples of requests. Paired comparisons report the mean difference with a paired bootstrap CI and a two-sided Wilcoxon signed-rank test (Wilcoxon, 1945); per-field reading correctness uses an exact McNemar test (McNemar, 1947). P-values are unadjusted except in the pre-registered adoption tests, which use Holm's correction (Holm, 1979). A difference whose CI includes zero is reported as no significant difference, which is not evidence of equivalence.

<!-- src: docs/report/final_report.md (Section 5.4); configs/local_models.yaml (decision:) -->

## 5 Results

### 5.1 Development-set comparison (RQ1-RQ4)

Table 3 condenses the comparison on the 90 development requests; Figure 1 shows ranking quality and constraint violations. <!-- src: results/summary.md -->

Table 3: The four systems on the 90 development requests (95% CIs in brackets). "Unsupported shown" is the claim-weighted share of unsupported claims in the explanations shown; "own text" is the share of explanations that show the model's text.

| System | Field accuracy | Interests F1 | NDCG@10 | Violations@10 | Unsupported shown | Own text | Latency p50 / p95 (s) | Cloud cost per 1,000 requests |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Keyword baseline | 0.900 | 0.386 | 0.619 [0.562, 0.676] | 0.070 [0.036, 0.110] | 0.000 | template only | 0.01 / 0.01 | $0.00 |
| Rules + template | 0.900 | 0.386 | 0.735 [0.688, 0.780] | 0.036 [0.009, 0.069] | 0.000 | template only | 0.02 / 0.05 | $0.00 |
| Small-model pipeline | 0.903 | 0.589 | 0.745 [0.702, 0.786] | 0.021 [0.003, 0.050] | 0.010 | 7.0% | 1.46 / 1.68 | $0.00 |
| Large-model version | 0.969 | 0.911 | 0.805 [0.769, 0.839] | 0.010 [0.000, 0.030] | 0.010 | 85.9% | 4.17 / 10.27 | $11.45 |

<!-- src: results/summary.md (RQ1, RQ2, RQ3 and RQ4 tables) -->

![NDCG@10 and constraint violations of the four systems](../../results/figures/final_quality.png)

Figure 1 (`results/figures/final_quality.png`): NDCG@10 with 95% CIs and the share of top-10 products that break a stated constraint, for the four systems on the development requests.

<!-- src: results/figures/final_quality.png; results/summary.md -->

**RQ1, reading.** The small reader's field accuracy is 0.903, against 0.900 for the rule reader and 0.969 for the cloud reader. No hard field differs significantly between the small and rule readers (exact McNemar p from 0.250 to 1.000); on `form_score5`, which includes interests, the small reader is higher by 0.043 [0.008, 0.077] (p = 0.033). Against the cloud reader the gap lies in product type, where the cloud reader alone is right on 19 requests and the small reader alone on 1 (p < 0.001), and in interests (F1 0.589 against 0.911).

<!-- src: results/summary.md (Reading the request); results/round_6/stage_c/paired_tests.csv (form_score5, M_rules_final against M_slm_final) -->

**RQ2, ranking.** The pipeline's NDCG@10 exceeds the keyword baseline's by 0.126 [0.082, 0.169] (p < 0.001), and its top 10 breaks fewer stated constraints (difference 0.049 [0.020, 0.080], p = 0.014). Against rules + template there is no significant difference (+0.009 [-0.018, +0.037], p = 0.211). The cloud version ranks higher by 0.060 [0.038, 0.084] (p < 0.001). Retrieval with the gold form reaches 0.792 [0.755, 0.828], with no significant difference from the cloud reader's form (-0.013 [-0.029, +0.003], p = 0.093), so the remaining gap is a reading gap.

<!-- src: results/summary.md (Recommendation quality; Error analysis) -->

**RQ3, honesty.** Both pipelines leave 1.0% of shown claims unsupported, with no significant per-request difference (-0.0008 [-0.0102, +0.0072], p = 0.671). Section 5.2 shows that this parity hides two different mechanisms.

<!-- src: results/summary.md (Honest explanations) -->

**RQ4, cost.** The fine-tuned reader needs 37 input tokens per request against 1,412 for the prompted cloud reader, and a whole request uses 1,539 local tokens against 3,612 paid cloud tokens. Median latency is 1.46 s against 4.17 s, and the cloud version costs $11.45 per 1,000 requests at list prices. Local electricity is not priced.

<!-- src: results/summary.md (Tokens, time and cost per request) -->

### 5.2 Honesty by abstention

The pooled rate of Table 3 mixes model text with template text. The small pipeline shows its writer's own text in 19 of 270 explanations (7.0%). Within that text 13 of 105 claims are unsupported (12.4%). The cloud writer's 232 shown texts contain 14 unsupported claims out of 1,300 (1.1%). Before the gates, 24.1% of the small writer's claims are unsupported, against 1.0% for the cloud writer. The template makes no unsupported claim, so the small pipeline's pooled rate of 1.0% is produced by showing the template 93.0% of the time.

<!-- src: results/summary.md (Honest explanations: table, "Model-written explanations that were shown") -->

To measure what the verifier contributes, we take as confidence the lowest sentence-level entailment probability it assigns to a text that passes the rule gates (G1). Sweeping the acceptance threshold gives coverage and risk, the share of unsupported claims within the model text still shown. The analysis reuses the judgments of an earlier writer study with 270 explanations per writer, so its operating points differ slightly from the final run (for the 1.5B writer, 12 of 104 claims here against 13 of 105).

<!-- src: scripts/evaluation/risk_coverage.py (docstring); results/analysis/risk_coverage.csv; results/summary.md -->

Table 4: Risk and coverage of three writers at two operating points (G1: rule gates only; G2: rule gates and the verifier at threshold 0.5). "Pooled" is the unsupported share over all shown claims, with template text counted as free of unsupported claims. The last column is the Spearman rank correlation between verifier confidence and the presence of an unsupported claim, over texts that pass G1.

| Writer | G1 coverage | G1 risk in own text | G1 pooled | G2 coverage | G2 risk in own text | G2 pooled | Mean risk over coverage | Spearman |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Qwen2.5-0.5B | 71.9% | 31.1% | 23.3% | 4.1% | 18.6% | 0.9% | 24.9% | -0.195 |
| Qwen2.5-1.5B | 55.2% | 16.3% | 9.9% | 7.0% | 11.5% | 1.0% | 15.4% | -0.076 |
| Claude Sonnet 5.5 | 87.4% | 0.7% | 0.6% | 4.1% | 0.0% | 0.0% | 0.4% | -0.030 |

<!-- src: results/analysis/risk_coverage_summary.csv -->

![Risk-coverage curves of the three writers](../../results/figures/risk_coverage.png)

Figure 2 (`results/figures/risk_coverage.png`): unsupported claims in the model's own text against the share of explanations shown as model text, as the verifier threshold is swept.

<!-- src: results/figures/risk_coverage.png; results/analysis/risk_coverage.csv -->

Table 4 and Figure 2 show that the verifier buys honesty by reducing coverage, not by selecting the supported texts. For the 1.5B writer, adding the verifier cuts coverage from 55.2% to 7.0%, while the risk within the text still shown falls only from 16.3% to 11.5%. The pooled rate falls from 9.9% to 1.0% because template text replaces model text. A stricter threshold does not help: at 0.95, coverage is 3.3% and the risk is 15.2% (7 of 46 claims). The rank correlation between verifier confidence and judged support is weak for every writer (-0.195, -0.076 and -0.030), so the confidence does not order texts by their support. The verifier is also conservative towards well-supported text: it passes only 11 of the 236 Claude texts that pass G1, although only 9 of the 1,346 claims in those 236 texts are unsupported.

<!-- src: results/analysis/risk_coverage_summary.csv; results/analysis/risk_coverage.csv (thresholds 0.0, 0.5, 0.95) -->

A pooled unsupported-claim rate should therefore be reported with its coverage: two systems with the same pooled rate can differ by an order of magnitude in the honesty of their own text.

<!-- src: results/summary.md (Honest explanations); results/analysis/risk_coverage_summary.csv -->

### 5.3 Held-out test set

At the time of writing, three systems have been run once on the 120 held-out requests: the keyword baseline, rules + template and the large-model version. Their relevance was judged on a pool of those three systems only, so the NDCG@10 values in Table 5 are preliminary and will be re-scored when further systems join the pool. <!-- src: results/round_test/pre/summary.csv; results/round_test/pre/run_meta.json -->

Table 5: Three systems on the development requests (n = 90) and the held-out test requests (n = 120), with 95% CIs. The keyword baseline and rules + template share the rule reader. Held-out relevance is judged on a pool of these three systems only.

| System | Set | form_score5 | Field accuracy | NDCG@10 | P@10 | Violations@10 |
|:--|:--|--:|--:|--:|--:|--:|
| Keyword baseline | development | 0.797 [0.763, 0.830] | 0.900 | 0.619 [0.562, 0.676] | 0.766 | 0.070 [0.036, 0.110] |
| Keyword baseline | held-out | 0.628 [0.588, 0.666] | 0.715 | 0.372 [0.319, 0.425] | 0.478 | 0.218 [0.166, 0.274] |
| Rules + template | development | 0.797 [0.763, 0.830] | 0.900 | 0.735 [0.688, 0.780] | 0.898 | 0.036 [0.009, 0.069] |
| Rules + template | held-out | 0.628 [0.588, 0.666] | 0.715 | 0.567 [0.515, 0.618] | 0.656 | 0.203 [0.148, 0.263] |
| Large-model version | development | 0.958 [0.941, 0.973] | 0.969 | 0.805 [0.769, 0.839] | 0.944 | 0.010 [0.000, 0.030] |
| Large-model version | held-out | 0.936 [0.919, 0.952] | 0.948 | 0.767 [0.729, 0.805] | 0.815 | 0.015 [0.000, 0.038] |

<!-- src: results/round_test/pre/summary.csv; results/summary.md; results/round_6/stage_c/summary.csv (development form_score5) -->

The rule reader does not hold its development accuracy. Its field accuracy falls from 0.900 to 0.715, and the share of requests with all four hard fields correct falls from 0.656 to 0.292. Budget, read perfectly on the development requests, falls to 0.842. The cloud reader moves from 0.969 to 0.948, and its `form_score5` of 0.936 is at the level one annotator reaches against the other (0.93). The held-out set is harder by design (52 of 120 scenarios are hard, against 33 of 90 development requests), so the fall cannot be attributed to fitting alone. The contrast between the two readers nevertheless indicates that the hand-written patterns, which were written alongside the development requests, were fitted to their phrasing.

<!-- src: results/round_test/pre/summary.csv; results/summary.md; results/test_set/annotation_agreement.json; docs/data/evaluation_sets_card.md; eval/queries/parent_requests.jsonl (difficulty labels); docs/report/final_report.md (Section 9.3) -->

All systems were then run once on the held-out requests and scored on one judged pool in which every top-10 product has a grade (Table 6).

Table 6: Held-out test set (120 requests, each system run once, one judged pool). "Own text shown" is the share of explanations showing the model's own text; "unsupported, own text" is the claim-weighted rate within that text.

| System | NDCG@10 [95% CI] | Violations@10 | form_score5 | Own text shown | Unsupported, own text | Median latency (s) |
|:--------------------------|:----------------|------:|------:|------:|:-----------|------:|
| Keyword baseline | 0.354 [0.302, 0.407] | 21.8% | 0.628 | - | - | 0.01 |
| Rules + template | 0.536 [0.485, 0.588] | 20.3% | 0.628 | - | - | 0.02 |
| Small-model pipeline | 0.656 [0.607, 0.704] | 8.7% | 0.795 | 1.9% | 13.2% (5/38) | 1.56 |
| Qwen3.5-4B reader, fine-tuned (retrieval only) | 0.689 [0.643, 0.734] | 4.6% | 0.862 | - | - | 0.79 |
| Qwen3.5-4B reader, prompted (retrieval only) | 0.692 [0.648, 0.737] | 0.8% | 0.856 | - | - | 0.64 |
| Qwen3.5-4B fine-tuned reader + small writer | 0.689 [0.643, 0.734] | 4.6% | 0.862 | 1.7% | 14.7% (5/34) | 2.08 |
| Large-model version | 0.719 [0.678, 0.760] | 1.5% | 0.936 | 67.2% | 2.6% (35/1,354) | 4.46 |

<!-- src: results/round_test/final/summary.csv; results/round_test/final/explanations_summary.csv; results/round_test/final/explanations_eval.csv -->

The small-model pipeline is clearly better than rules + template on unseen requests: NDCG@10 0.656 against 0.536 (+0.119 [+0.079, +0.160], p < 0.0001). On the development requests the same comparison showed no significant difference (+0.009 [-0.018, +0.037], p = 0.21). The hand-written rules had been fitted to the development requests; the fine-tuned reader generalises and the rules do not. The large-model version stays ahead of the small pipeline by about the same margin on both sets (+0.063 [+0.024, +0.103], p = 0.03 held-out; +0.060 [+0.038, +0.084], p < 0.0001 development), so that gap is not an artefact of selection.

<!-- src: results/round_test/final/paired_tests.csv; results/round_6/stage_c/paired_tests.csv -->

The fine-tuned Qwen3.5-4B reader of Section 5.4 keeps its advantage over the small reader on the held-out requests (`form_score5` +0.068 [+0.040, +0.097], p < 0.0001). With it, the pipeline shows no significant difference from the large-model version in NDCG@10 (-0.030 [-0.062, +0.000], p = 0.43), although its reading remains less accurate. The prompted and the fine-tuned Qwen3.5-4B read the held-out requests equally well (`form_score5` 0.856 and 0.862).

<!-- src: results/round_test/final/paired_tests.csv; results/round_test/final/summary.csv -->

The abstention pattern of Section 5.2 repeats. The small pipeline shows its own text in 1.9% of the 360 explanations, and 5 of the 38 claims in that text are unsupported; the large-model version shows its own text in 67.2% with 35 of 1,354 claims unsupported. Pooled over everything shown, the small pipeline looks more honest (0.3% against 1.9%) only because the template carries almost all of its explanations.

<!-- src: results/round_test/final/explanations_summary.csv; results/round_test/final/explanations_eval.csv -->

### 5.4 Newer local models under pre-registration (RQ5)

**Set-up.** RQ5 was studied with six open-weight candidates of at most 4B parameters: Qwen3.5 at 0.8B, 2B and 4B, Granite-4.2-3B, LFM3-1.7B and NuExtract-2.0-2B. Two runtimes served them on the machine of Section 3: llama.cpp with 4-bit model files in its GGUF format, which can constrain decoding to a JavaScript Object Notation (JSON) schema, and Apple's MLX with mlx-lm, which cannot but supports LoRA training. All six loaded and answered in feasibility runs, with peak GPU-wired memory at or below 5.85 GB. A planned 9B reference model was never started, because its estimated memory exceeded the pre-flight budget.

<!-- src: docs/iterations/round_6.md (Setup; Stage A); results/round_6/stage_a/ladder.json -->

The decision rules were committed before any screening run. A reader is eligible with at least 99% valid forms, a p95 latency of at most 2 s and a server of at most 5 GB; the chosen reader is the smallest eligible model within 0.02 `form_score5` of the best. Adoption on the 90 development requests requires a paired `form_score5` gain over the current reader with a Holm-corrected CI that excludes zero, and an NDCG@10 difference of at least -0.01. A writer is adopted only if its own text is shown in more than 7.0% of explanations, with a significant paired gain, and at most 2% of shown claims are unsupported.

<!-- src: configs/local_models.yaml (decision:); docs/iterations/round_6.md (Pre-registered decisions) -->

**Reader screen.** Each candidate read the 498 validation rows of the reader's training data, prompted with the label guide and four generic worked examples, with and without the JSON grammar. The best prompted model, Qwen3.5-4B, was then fine-tuned with the current reader's recipe and data (Table 7, Figure 3). <!-- src: docs/iterations/round_6.md (Stage B) -->

Table 7: Local readers on the 498 development rows. `form_score5` (95% CI), type, interests F1 and p95 latency are for the listed condition; "distilled rows" is `form_score5` on the 198 distilled rows; the last column is the share of valid forms without the grammar.

| Reader | Condition | Valid forms | form_score5 | Distilled rows | Type | Interests F1 | p95 (s) | Valid forms, free decoding |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| Qwen3.5-4B + LoRA | fine-tuned, free decoding | 99.6% | 0.966 [0.959, 0.973] | 0.918 | 0.926 | 0.940 | 0.91 | 99.6% |
| Current reader (Qwen2.5-0.5B + LoRA) | fine-tuned, free decoding | 98.0% | 0.953 [0.943, 0.962] | 0.886 | 0.904 | 0.922 | 0.25 | 98.0% |
| Qwen3.5-4B | few-shot + grammar | 100.0% | 0.904 [0.894, 0.913] | 0.878 | 0.735 | 0.849 | 0.73 | 99.4% |
| Granite-4.2-3B | few-shot + grammar | 99.8% | 0.867 [0.855, 0.879] | 0.832 | 0.618 | 0.851 | 0.64 | 97.0% |
| Qwen3.5-2B | few-shot + grammar | 100.0% | 0.841 [0.829, 0.853] | 0.836 | 0.622 | 0.782 | 0.33 | 94.0% |
| NuExtract-2.0-2B | own template + grammar | 100.0% | 0.826 [0.812, 0.840] | 0.729 | 0.578 | 0.725 | 0.28 | not run |
| LFM3-1.7B | few-shot + grammar | 100.0% | 0.819 [0.805, 0.832] | 0.751 | 0.466 | 0.835 | 0.32 | 59.0% |
| Qwen3.5-0.8B | few-shot + grammar | 100.0% | 0.734 [0.719, 0.748] | 0.684 | 0.428 | 0.756 | 0.21 | 92.4% |

<!-- src: results/round_6/stage_b/reader_summary.csv; docs/iterations/round_6.md (reader screen and strata tables) -->

![Reading quality and latency of local readers](../../results/figures/round6_readers.png)

Figure 3 (`results/figures/round6_readers.png`): `form_score5` with 95% CIs against p95 latency for the current reader, the prompted local readers and the fine-tuned Qwen3.5-4B reader on the 498 development rows.

<!-- src: results/figures/round6_readers.png; results/round_6/stage_b/reader_summary.csv -->

No prompted model reaches the current reader on these rows, and the JSON grammar matters for validity, not for accuracy: constrained runs give 99.8% to 100% valid forms, free decoding 59.0% to 99.4%. The fine-tuned Qwen3.5-4B reader reaches 0.966 against 0.953 for the current reader and 0.904 for the same model prompted, and the pre-registered rule chooses it. Its training history deviates from the recipe. Training lost mains power twice and was resumed once, which restarts the optimizer state, and the adapter kept is the checkpoint at 800 of the 1,000 planned optimizer steps, where the validation loss had been flat at 0.069.

<!-- src: results/round_6/stage_b/reader_summary.csv; results/round_6/stage_b/reader_decision.json; results/round_6/training/train_extractor_lora_r6_q35_4b.json; docs/iterations/round_6.md (LoRA on the new bases) -->

**Writer screen.** On 60 development requests (180 explanations) no local writer gets much of its own text past the three gates: Qwen3.5-2B 3.9% [1.7%, 6.7%], the current writer 3.3% [1.1%, 6.1%], LFM3-1.7B and Qwen3.5-0.8B 1.7% each. The NLI verifier passes between 2.2% and 6.1% of the texts that reach it. The rule chose Qwen3.5-2B. Qwen3.5-4B was not screened as a writer, because the resource monitor stopped its run.

<!-- src: results/round_6/stage_b/writer_summary.csv; results/round_6/stage_b/writer_decision.json; docs/iterations/round_6.md (Writers) -->

**Adoption test.** Table 8 gives the single run on the 90 development requests. <!-- src: docs/iterations/round_6.md (Stage C) -->

Table 8: Round-6 systems on the 90 development requests, one judged pool with the four systems of Table 1 (NDCG@10 with 95% CIs). The prompted reader was run for retrieval only and is exploratory.

| System | NDCG@10 | form_score5 | Type | Interests F1 | Own text shown | Unsupported shown | Unsupported in own text | Latency p50 / p95 (s) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Small-model pipeline (current) | 0.745 [0.702, 0.786] | 0.840 | 0.678 | 0.589 | 7.0% | 1.0% | 12.4% (13/105) | 1.46 / 1.68 |
| Fine-tuned Qwen3.5-4B reader + current writer | 0.764 [0.718, 0.808] | 0.864 | 0.800 | 0.566 | 8.1% | 1.2% | 12.7% (15/118) | 1.93 / 2.21 |
| Current reader + Qwen3.5-2B writer | 0.745 [0.702, 0.786] | 0.840 | 0.678 | 0.589 | 5.9% | 0.8% | 14.5% (10/69) | 1.79 / 2.04 |
| Prompted Qwen3.5-4B reader, retrieval only | 0.783 [0.746, 0.819] | 0.926 | 0.800 | 0.873 | - | - | - | 0.57 / 0.65 |
| Large-model version | 0.805 [0.769, 0.839] | 0.958 | 0.878 | 0.911 | 85.9% | 1.0% | 1.1% (14/1,300) | 4.17 / 10.27 |

<!-- src: results/round_6/stage_c/summary.csv; results/round_6/stage_c/explanations_summary.csv; docs/iterations/round_6.md (Stage C table) -->

The reader is adopted. The fine-tuned Qwen3.5-4B reader gains 0.024 `form_score5` over the current reader (Holm-adjusted p = 0.013; CI at the corrected level [0.002, 0.047]). Its NDCG@10 difference of +0.019 [-0.001, +0.041] is not significant but clears the non-inferiority margin, it meets 11 of 13 stress-test expectations, and it reads a request in 0.85 s at p95. The writer is not adopted: Qwen3.5-2B shows its own text in 5.9% of explanations against 7.0% for the current writer (difference -0.011 [-0.056, +0.033]). Under the rules, the new reader with the current writer replaces the small pipeline, at a p95 latency of 2.21 s and 5.99 GB of models. It remains 0.041 NDCG@10 [0.019, 0.064] below the large-model version (p = 0.006).

<!-- src: results/round_6/stage_c/adoption.csv; results/round_6/stage_c/adoption.json; results/round_6/stage_c/paired_tests.csv -->

**A selection lesson (exploratory).** The development screen chose the weaker of the two Qwen3.5-4B readers. On the 90 requests the same model, prompted, reaches a `form_score5` of 0.926 against 0.864 for the fine-tuned version, and its NDCG@10 exceeds the current pipeline's by 0.038 [0.016, 0.062] (p = 0.001). The difference is the interests field: F1 0.873 prompted, 0.566 fine-tuned, 0.589 for the current reader. On the development rows the order was reversed (0.904 against 0.966). Those rows carry the teacher's labels, so they reward a model for copying the teacher's way of labelling interests, which is the current reader's weak field. A screen on teacher-labelled data therefore selects for imitation of the teacher, and model selection needs requests that were labelled independently of the training data. This comparison was not pre-registered and does not change the decision.

<!-- src: results/round_6/stage_c/summary.csv; results/round_6/stage_c/paired_tests.csv; results/round_6/stage_b/reader_summary.csv; docs/iterations/round_6.md (Failures and surprises) -->

**Safety monitoring.** A pre-flight check precedes every model start, and a monitor samples power, temperature and memory every second. The monitor stopped the first fine-tuning probe, which raised GPU-wired memory by 17.0 GB in 11.5 s, three runs after short losses of mains power, a writer run whose swap had grown by 2.0 GB, and a session with two model servers loaded that came under memory pressure. Each stop ended the run by rule with a record of its cause, which is what the protocol was for; the author later relaxed the power and swap rules, and left the memory-pressure and wired-memory limits unchanged.

<!-- src: docs/iterations/round_6.md (Safety protocol; LoRA on the new bases; Writers; Decision; Failures and surprises); configs/local_models.yaml (safety:); results/round_6/training/probe_extractor_lora_r6_q35_4b_batch8_aborted.json -->

<!-- PENDING: the local-judge study (agreement of a local Qwen3.5-4B judge with the Claude judge on relevance and claim support); results/round_6/stage_d/summary.csv -->

*The local-judge study is being computed.*

### 5.5 Local-context model study (RQ6)

The pipeline runs unchanged on the local-context dataset of Section 4.4, with the 90 local-language requests. So far the rule reader and the large model have been run. Table 9 gives their reading scores. <!-- src: results/round_local/parts/cloud/summary.csv; results/round_local/parts/cloud/run_meta.json -->

Table 9: Reading the local-language requests (n = 90). `form_score5` overall with 95% CIs and by language; field scores over all 90 requests.

| Reader | form_score5 | Singlish (n = 40) | Sinhala script (n = 30) | English (n = 20) | Age | Budget | Type | Avoid | Interests F1 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Rule reader | 0.539 [0.494, 0.586] | 0.529 | 0.400 | 0.768 | 0.311 | 0.633 | 0.533 | 0.856 | 0.363 |
| Claude Sonnet 5.5 | 0.935 [0.915, 0.954] | 0.920 | 0.963 | 0.924 | 0.989 | 1.000 | 0.733 | 1.000 | 0.954 |

<!-- src: results/round_local/parts/cloud/summary.csv; results/round_local/parts/cloud/per_query.csv (mean of form_score5 by the language in column `difficulty`) -->

The rule reader was written for English. It reads the child's age correctly in 19 of the 20 English requests, but in 7 of the 40 Singlish requests and 2 of the 30 Sinhala-script requests. With its forms, 54.6% [47.3%, 61.8%] of the top-10 products of rules + template break a gold constraint, against 1.1% [0.0%, 3.3%] for the large-model version. Keyword search on the message as typed returns nothing for 26 of the 90 requests. The cloud reader reads the three languages about equally well (0.920 to 0.963).

<!-- src: results/round_local/parts/cloud/per_query.csv (form_age summed by language); results/round_local/parts/cloud/summary.csv; results/round_test/pre/summary.csv -->

A preliminary relevance judgment exists for these three systems, on a pool of those three only. NDCG@10 is 0.289 [0.222, 0.358] for keyword search, 0.348 [0.282, 0.414] for rules + template and 0.856 [0.814, 0.894] for the large-model version. Rules + template gains 0.059 [0.011, 0.105] over keyword search (p = 0.002), and the large-model version gains 0.508 [0.431, 0.582] over rules + template (p < 0.001). Under the assumptions of the model study, the form-driven design therefore carries over to the local context when the reader understands the request, and a reader built for English does not.

<!-- src: results/round_local/pre/summary.csv; results/round_local/pre/paired_tests.csv -->

What adaptation takes on the small-model side is the open part of RQ6: the current reader was trained on English requests, and the 810 Sinhala and Singlish rows of Section 4.2 are the proposed adaptation.

<!-- src: data/extractor_distil_v4_si/translate_report.json; scripts/training_data/translate_extractor_data.py (docstring) -->

All systems were run once on the 90 local-language requests against the modelled catalogue and scored on one judged pool (Table 10).

Table 10: Local-context dataset (90 requests; 598 products). Each system run once, one judged pool. The dataset is modelled, so the numbers are expectations under its assumptions.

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

The claim checks transfer less well than the reader. With reviews in Singlish, English and Sinhala as evidence, the small writer's own text is shown in 18.1% of the explanations, and 54 of its 292 claims are unsupported (18.5%); over everything shown the rate is 4.1%, about four times the rate on the English data. The verifier is an English entailment model, so evidence in Singlish or Sinhala no longer constrains what passes. The large model's own text is shown in 68.1% of the explanations with 20 of 1,052 claims unsupported.

<!-- src: results/round_local/final/summary.csv; results/round_local/final/per_query.csv (form_score5 by difficulty = request language); results/round_local/final/paired_tests.csv; results/round_local/final/explanations_summary.csv; results/round_local/final/explanations_eval.csv -->

## 6 Discussion

**Where small models suffice.** The economic case holds on the development data. A fine-tuned 0.5B reader with conventional retrieval gains 0.126 NDCG@10 over keyword search with 37 input tokens per request and no fee, and a 4B reader on the same machine narrows the gap to the cloud version to 0.041 at a p95 latency of 2.21 s. For explanations, an evidence template behind gates gives a low unsupported rate today.

<!-- src: results/summary.md; results/round_6/stage_c/adoption.csv; results/round_6/stage_c/paired_tests.csv -->

**Where the large model still earns its price.** Three places remain. The first is reading interests and product type, where the cloud reader leads every fine-tuned reader. The second is writing: the cloud writer's own text is shown in 85.9% of explanations with 1.1% unsupported claims, while no local writer exceeds 8.1% coverage and their shown text is an order of magnitude less well supported. The third, until the retrained reader has been measured, is reading local-language requests. A business can therefore route by need: template explanations and local reading by default, and a cloud call where fluent explanations or difficult requests justify the fee.

<!-- src: results/summary.md; results/round_6/stage_c/summary.csv; results/round_6/stage_c/explanations_summary.csv; results/round_local/parts/cloud/summary.csv -->

**What does not transfer.** Hand-written rules do not: the rule reader's field accuracy is 0.900 on the development requests, 0.715 on held-out requests and 0.583 on the local-language requests. Rules need held-out data before their scores are believed. The same holds for model selection. A screen on teacher-labelled rows preferred the fine-tuned 4B reader, while independently labelled requests preferred the prompted one; the pre-registration made this visible, because the decision could not be changed after the fact.

<!-- src: results/summary.md; results/round_test/pre/summary.csv; results/round_local/parts/cloud/summary.csv; docs/iterations/round_6.md -->

**Running models on small-business hardware.** Models of up to 4B parameters ran within 24 GB of unified memory, but fine-tuning the 4B model and loading two model servers together reached its limits, so a resource monitor with stop rules is a practical requirement for this class of machine.

<!-- src: docs/iterations/round_6.md; results/round_6/training/probe_extractor_lora_r6_q35_4b_batch8_aborted.json -->

## 7 Limitations

No label in this study is human-annotated. Requests, gold forms, relevance grades and claim judgments all come from LLMs, and the judge, the annotators, the teacher and the comparison system belong to one model family, so shared biases cannot be ruled out and the agreement statistics measure consistency under written guidelines, not agreement with people.

<!-- src: docs/data/evaluation_sets_card.md; docs/report/final_report.md (Section 9.3) -->

The development-set comparison carries selection bias, and its p-values are unadjusted. The adoption test of Section 5.4 also uses the development requests. The held-out and local-context results so far cover three systems on pools of those systems only, without explanation measures. The risk-coverage analysis uses the judgments of an earlier writer study and counts template text as free of unsupported claims, so its pooled rates are slightly lower than those judged directly.

<!-- src: docs/report/final_report.md (Section 9.3); docs/data/evaluation_sets_card.md; scripts/evaluation/risk_coverage.py; results/summary.md (Gates table) -->

The local-context dataset is a model study. Its product attributes, 480 of its products and all of its reviews are modelled, by a model of the same family as the judge, so results on it are expectations under its assumptions and say nothing about real customer demand.

<!-- src: docs/data/evaluation_sets_card.md (Local-context dataset) -->

In the local-model study the fine-tuned adapter deviates from the planned recipe, the second model of the fine-tuning shortlist and the 4B writer were not evaluated, the 9B reference could not be run, and the safety rules for power and swap were relaxed during the study. All timings come from one machine, and helpfulness and fluency were not measured.

<!-- src: docs/iterations/round_6.md; docs/report/final_report.md (Section 9.3) -->

## 8 Conclusion

Small businesses can cut LLM and token costs by running small specialised models on hardware they already have. In this study a fine-tuned reader with conventional retrieval, on one machine with an Apple M5 Pro chip and 24 GB of memory, ranks better than keyword search at no cloud cost, and a newer 4B reader adopted under pre-registered rules narrows the gap to a cloud model. The trust in what the pipeline shows does not come from the small writer. It comes from evidence grounding and abstention: 1.0% of shown claims are unsupported because the template is shown 93.0% of the time, while 12.4% of the claims in the writer's own text are unsupported. A large cloud model still earns its price for fluent explanations and for the hardest reading.

<!-- src: results/summary.md; results/round_6/stage_c/adoption.csv -->

Two checks qualify these results. Hand-written rules that matched the small reader on development requests lose much of their accuracy on held-out and local-language requests, and selecting a reader on teacher-labelled data chose the weaker variant of the best model. Whether the small pipeline holds its place on the held-out set and in the modelled local context is being computed.

<!-- src: results/round_test/pre/summary.csv; results/round_local/parts/cloud/summary.csv; docs/iterations/round_6.md -->

Future work is the deployment itself: hosting the pipeline on a virtual machine behind an API, connecting a WhatsApp chatbot to it, and replacing the modelled local data with the store's own data.

<!-- src: docs/data/evaluation_sets_card.md (Local-context dataset) -->

## AI-use statement

An AI coding agent (Claude Code) wrote most of the code and drafted the text of this paper under the author's direction. LLMs also served as writers of the request sets and of the modelled local-context dataset, annotators, the teacher for the reader's training labels, the comparison system and the judge, as described in Sections 3 and 4. The author is responsible for every decision and claim in the paper.

<!-- src: docs/report/final_report.md (Appendix F); README.md (Where AI models were used) -->

## References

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

Hugging Face model cards (accessed 29 November 2026): `Qwen/Qwen2.5-0.5B-Instruct` (https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct); `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit); `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit); `cross-encoder/nli-deberta-v3-small` (https://huggingface.co/cross-encoder/nli-deberta-v3-small); `BAAI/bge-small-en-v1.5` (https://huggingface.co/BAAI/bge-small-en-v1.5).

<!-- src: docs/report/final_report.md (References; entries copied verbatim) -->
