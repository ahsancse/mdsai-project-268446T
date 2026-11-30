# Cheap and Useful, Honest by Abstention: Small Language Models for Evidence-Grounded Toy Recommendation and the Real Chat Traffic of a Sri Lankan Store

Student 268446T, MSc in Data Science and Artificial Intelligence

*First full draft, 30 November 2026. Passages marked PENDING are results that are still being computed.*

<!-- Source comments ("src") name the repository files behind each paragraph or table; paths are relative to the repository root. -->

## Abstract

Small language models that run on one laptop promise private, low-cost assistants for small businesses, but it is unclear where their trustworthiness comes from. We study evidence-grounded toy recommendation for Lamaa World, a Sri Lankan online toy store. A fine-tuned 0.5-billion-parameter reader turns a parent's request into a preference form, hybrid retrieval finds toys, and a 1.5-billion-parameter writer explains each choice from product facts and reviews, behind rule checks, a natural language inference verifier and an evidence-template fallback. On 90 development requests the pipeline raises ranking quality (NDCG@10) over keyword search from 0.619 to 0.745 at no cloud cost, shows no significant difference from a rules-and-template system, and stays below a cloud-model version (0.805). Only 1.0% of the claims it shows are unsupported, but its writer's own text is shown in 7.0% of explanations and 12.4% of the claims in that text are unsupported: the honesty comes from abstention. On a held-out, double-annotated test set a hand-written rule reader falls from 0.900 to 0.715 field accuracy. Of 1,180 labelled real customer messages, 7 ask for a recommendation. Small-model results on the held-out set, the real-chat tasks and a pre-registered study of newer local models are being computed.

<!-- src: results/summary.md; results/round_test/parts/cloud/summary.csv; results/lamaa/label_stats.json; docs/data/evaluation_sets_card.md -->

## 1 Introduction

Lamaa World is a Sri Lankan online toy store whose customers write to it by chat. A parent may send a request such as "My son is 5 and loves cars. Something he can learn from, under Rs 5,000. Nothing with small parts please." (an illustrative request from our development set; Rs denotes Sri Lankan rupees). A web store's category and price filters lose most of this meaning. Chat assistants built on large language models (LLMs) keep it, but nothing checks their answers, and every message goes to a paid service abroad.

<!-- src: docs/report/final_report.md (Section 1.1); eval/queries/parent_requests.jsonl (q001) -->

Small language models (SLMs) that run on one laptop are an attractive alternative for a small business: messages stay on the machine, there is no fee per request, and a fine-tuned model holds its instructions in its weights. The open question is trust. A recommendation that wrongly states "no small parts" is worse than no recommendation, and small generators add statements that their evidence does not support. This paper asks how far a small model can be trusted in this setting, and where that trust comes from.

<!-- src: docs/report/final_report.md (Sections 1.1, 2.1, 2.4) -->

We build a pipeline in which a fine-tuned model of 0.5 billion parameters (0.5B), the *reader*, turns the request into a preference form (age, budget, interests, product type, things to avoid). Hybrid retrieval finds toys, and a 1.5B model, the *writer*, explains each choice only from product facts and customer reviews. Rule checks and a small natural language inference (NLI) verifier decide whether the writer's text is shown; otherwise an evidence template is shown. A cloud LLM is the comparison system, the judge and the offline teacher for training labels, and the small pipeline never calls it at request time.

<!-- src: docs/report/final_report.md (Sections 1.1, 4.1) -->

Five research questions (RQs) structure the study. RQ1: does the small model read a request as accurately as a large model? RQ2: does the pipeline find the right toys at least as well as keyword search and a large-model version? RQ3: does writing only from evidence reduce untrue claims? RQ4: how much smaller are token use, latency and cost? RQ5: can a newer open-weight model of at most 4B parameters, run locally, close the gap to the cloud model? Two further questions test external validity: whether the conclusions hold on a held-out test set, and whether the assumed task matches the store's real chat traffic, languages and catalogue.

<!-- src: docs/report/final_report.md (Section 1.2, Table 1); docs/data/evaluation_sets_card.md -->

The answers are two-sided. The small pipeline is useful and cheap, but its trust comes from grounding and abstention, not from the small writer. Hand-written rules that looked adequate on development requests do not hold on held-out requests. And in the store's real chats most customers ask about price, availability and delivery, often in Sinhala written in Latin letters (Singlish).

<!-- src: results/summary.md; results/round_test/parts/cloud/summary.csv; results/lamaa/label_stats.json -->

The paper makes five contributions:

1. **A local pipeline and a controlled comparison** with keyword search, a rules-and-template system and a cloud-LLM version on shared judgments, with confidence intervals and paired tests.
2. **A risk-coverage analysis of the explanation gates**, which separates the unsupported-claim rate of the text a reader sees from the rate within the model's own text, and shows that the small pipeline is honest mainly by abstaining.
3. **A held-out, double-annotated test set**, frozen before any system ran on it, which shows how far hand-written rules had been fitted to the development requests.
4. **A real-chat study of a Sri Lankan store**: an anonymised corpus of customer messages, a 15-intent benchmark in Sinhala, Singlish and English, and a retrieval test on the store's own catalogue.
5. **A pre-registered, safety-monitored study of newer local models**, with decision rules fixed before screening and a resource monitor that stopped unsafe runs on a consumer laptop.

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

A parent's message passes through four stages: the reader fills the preference form; retrieval and filters find candidate toys; rules select evidence for the top three; and the writer explains them, subject to gates that can replace its text with a template. The local models run on a MacBook Pro with an Apple M5 Pro chip and 24 GB of memory.

<!-- src: docs/report/final_report.md (Sections 2.1, 4.1) -->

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

### 4.1 Catalogues

The system was developed on the Toys and Games category of Amazon Reviews'23 (Hou et al., 2024). After filters for children's products, product text, at least 10 ratings and at least 15 qualifying reviews, the catalogue has 33,952 products and 648,752 reviews. Prices come from the United States marketplace, and 9,144 products (26.9%) have no listed price.

<!-- src: docs/report/final_report.md (Sections 3.1, 3.2); docs/data/data_card.md -->

For the real-catalogue test we use an export of the store's own catalogue (name, category, price in rupees, quantity on hand): 121 products in 14 categories, 105 of them in stock, with a median price of Rs 9,900. It has no age labels and no reviews, so it supports a retrieval test but not the explanation step.

<!-- src: results/lamaa/catalogue_stats.json; scripts/lamaa/07_catalogue_test.py (docstring); configs/lamaa.yaml -->

### 4.2 Reader training data

The reader is trained on 4,485 request-form pairs: 2,699 composed from catalogue products and phrase templates, and 1,786 distilled rows, which are realistic parent messages written and labelled offline by the teacher model (Claude Sonnet 5.5) with a written label guide. A further 498 pairs form the validation set. Building the data cost $9.03 in model-call fees. Every training-data script drops rows that share a content 4-gram with an evaluation request.

<!-- src: docs/report/final_report.md (Sections 3.3, 5.5); docs/data/evaluation_sets_card.md -->

### 4.3 Request sets

All request sets are written and annotated by LLMs under written protocols: seeded scenario grids, annotation from written guidelines, independent double annotation on different models, blinded adjudication, agreement statistics, and a freeze before evaluation. Table 2 lists the sets. One rule governs them: nothing used to choose a model or a rule is used to report its final quality. <!-- src: docs/data/evaluation_sets_card.md -->

Table 2: Data splits and their roles.

| Split | Size | Role | Used for selection |
|:--|:--|:--|:--|
| Reader training | 4,485 request-form pairs | fits the small reader | training |
| Reader validation | 498 pairs | screening of local readers (Section 5.6) | yes |
| Development requests | 90 | every development round | yes |
| Held-out test requests | 120 | unbiased comparison; each system run once | no |
| Lamaa-style requests | 90 (40 Singlish, 30 Sinhala script, 20 English) | reading in the customers' languages; real-catalogue test | no |
| Real customer messages | 898 / 82 / 229 messages (train / validation / test) | intent classification on real chat traffic | validation only |

<!-- src: docs/data/evaluation_sets_card.md (Roles of the splits) -->

**Development requests.** The 90 requests and gold forms were written by an LLM agent from annotation guidelines that ask for messages a parent might send to a Sri Lankan toy store. Independent LLM reviewers (three reviewers and one adjudicator per batch, plus a global critic) cross-checked them; 63 label changes were accepted and logged. Every development round used these requests, so results on them carry selection bias.

<!-- src: docs/report/final_report.md (Sections 3.4, 9.3); eval/queries/review_log.jsonl -->

**Held-out test requests.** A seeded grid of 120 scenarios is stratified by sender, age band, budget phrasing, request shape, constraint and writing style. Claude Opus 5.5 wrote one request per scenario, under automatic checks against wording shared with the training rows or the development requests. Two annotators on different models (Claude Opus 5.5, and a Claude Fable 5.2 agent with no access to the first annotator's labels) produced gold forms independently. A third, blinded adjudicator ruled on the 58 requests where they differed. The comparison system took no part. Before adjudication the annotators agreed on age for 99.2% of requests, budget 99.2%, avoid 93.3% and product type 85.8% (Cohen's kappa 0.78); interests F1 was 0.87. Scored as a reader, one annotator reaches a `form_score5` (the mean of age, budget, type and avoid accuracy and interests F1) of 0.93 against the other, a practical ceiling for readers. The set was frozen by a committed hash before any system ran on it.

<!-- src: docs/data/evaluation_sets_card.md (Held-out test requests); results/test_set/annotation_agreement.json -->

**Lamaa-style requests.** Real messages that ask for a recommendation are rare and are personal data (Section 5.4). This set therefore takes its style from the real messages and its content from a seeded grid over the store's catalogue categories: 40 requests in Singlish, 30 in Sinhala script and 20 in English. The protocol is that of the held-out set; the writer saw a description of the register and a few anonymised real messages from the training split of the chat corpus. The annotators agreed on every structured field, and 5 interest lists were adjudicated.

<!-- src: docs/data/evaluation_sets_card.md (Lamaa-style requests); results/lamaa/requests_annotation_agreement.json -->

### 4.4 Real chat corpus

The corpus consists of WhatsApp conversations between customers and the store, which is the author's own business, from 19 September to 21 October 2026. Of 651 exported conversations, 605 contain messages: 7,193 in total, 1,918 from customers. The messages are private personal data and are not released. Processing is local. Conversations receive salted identifiers; phone numbers, dates and long digit runs are masked; messages carrying order details are replaced by a placeholder; and messages that an annotator flags as still showing personal data are masked and excluded from modelling. Only anonymised text was sent to the annotation model. This paper quotes no customer message; the examples in Section 5.4 are invented.

<!-- src: docs/data/evaluation_sets_card.md (Real customer messages); results/lamaa/corpus_stats.json; scripts/lamaa/01_parse_chats.py and 03_annotate.py (docstrings); docs/report/final_report.md (Section 1.1) -->

Each customer content message is labelled with one primary intent out of 15, a language, and slots for child age, budget and product mention. Training labels come from one annotator (Claude Opus 5.5). Validation and test labels are double-annotated on different models, and the 28 intent disagreements were adjudicated. On the 311 validation and test messages the annotators agreed on intent for 91.0% (kappa 0.90) and on language for 97.4% (kappa 0.96). The split is by conversation in time order (70% / 10% / 20%), so the test messages are later than all training messages.

<!-- src: docs/data/evaluation_sets_card.md; results/lamaa/annotation_agreement.json; configs/lamaa.yaml; eval/lamaa/ANNOTATION_GUIDELINES.md -->

### 4.5 Judging

Claude Opus 5.5 grades relevance as 2 (good fit), 1 (partial fit) or 0. On the development catalogue, the top 10 products of every system for every request form a shared pool. On the store's catalogue, every request is judged against every product (10,890 grades, no pooling). For claim support, the judge receives each explanation with exactly the evidence its writer saw, splits it into atomic factual claims and labels each supported or unsupported.

<!-- src: docs/report/final_report.md (Section 5.2); results/lamaa/catalogue_stats.json; scripts/lamaa/07_catalogue_test.py (docstring) -->

Two checks measure the judge's consistency. On 120 judged pairs stratified by grade, the judge reached a quadratic-weighted kappa (Cohen, 1968) of 0.862 against the consensus of independent blind LLM annotators. Of 487 explanation texts judged twice, 93.4% received the same verdict on whether an unsupported claim was present.

<!-- src: results/summary.md (Judge reliability); docs/report/final_report.md (Section 5.5) -->

### 4.6 Metrics and statistics

Reading is scored by field accuracy (the mean correctness of age, budget, product type and avoid set), a soft interests F1 and `form_score5`. Ranking is scored by NDCG@10 and violations@10, the share of the top 10 that breaks the gold age, budget or avoid constraint; on the store's small catalogue we report NDCG@5, precision at 5 (P@5) and the shares of the top 5 that are over budget or out of stock. Honesty is the claim-weighted share of unsupported claims, reported with the share of explanations that show the model's own text (coverage). Intent classification is scored by accuracy and macro-averaged F1. Cost is reported as tokens, median (p50) and 95th-percentile (p95) latency and cloud cost at list prices.

<!-- src: docs/report/final_report.md (Section 5.3); scripts/lamaa/05_intent_baselines.py and 07_catalogue_test.py (docstrings) -->

Confidence intervals (CIs) are 95% percentile bootstrap intervals (Efron and Tibshirani, 1993) from 10,000 resamples of requests; intent CIs are clustered by conversation. Paired comparisons report the mean difference with a paired bootstrap CI and a two-sided Wilcoxon signed-rank test (Wilcoxon, 1945); per-field reading correctness uses an exact McNemar test (McNemar, 1947). P-values on the development set are unadjusted, with no correction such as Holm's (Holm, 1979). A difference whose CI includes zero is reported as no significant difference, which is not evidence of equivalence.

<!-- src: docs/report/final_report.md (Section 5.4); scripts/lamaa/05_intent_baselines.py (docstring) -->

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

**RQ1, reading.** The small reader's field accuracy is 0.903, against 0.900 for the rule reader and 0.969 for the cloud reader. No hard field differs significantly between the small and rule readers (exact McNemar p from 0.250 to 1.000). Against the cloud reader the gap lies in product type, where the cloud reader alone is right on 19 requests and the small reader alone on 1 (p < 0.001), and in interests (F1 0.589 against 0.911).

<!-- src: results/summary.md (Reading the request) -->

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

At the time of writing, the rule reader and the cloud reader have been run once on the 120 held-out requests, and relevance has not yet been judged. Table 5 gives their reading scores, with the development-set scores for reference. <!-- src: results/round_test/parts/cloud/summary.csv; results/round_test/parts/cloud/run_meta.json -->

Table 5: Reading scores on the development requests (n = 90) and the held-out test requests (n = 120), with 95% CIs. `form_score5` was not reported for the development round.

| Reader | Set | form_score5 | Field accuracy | All four hard fields | Age | Budget | Type | Avoid | Interests F1 |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Rule reader | development | - | 0.900 [0.869, 0.931] | 0.656 | 0.933 | 1.000 | 0.722 | 0.944 | 0.386 |
| Rule reader | held-out | 0.628 [0.588, 0.666] | 0.715 [0.669, 0.758] | 0.292 | 0.775 | 0.842 | 0.567 | 0.675 | 0.281 [0.214, 0.351] |
| Claude Sonnet 5.5 | development | - | 0.969 [0.953, 0.986] | 0.878 | 1.000 | 1.000 | 0.878 | 1.000 | 0.911 |
| Claude Sonnet 5.5 | held-out | 0.936 [0.919, 0.952] | 0.948 [0.929, 0.965] | 0.792 | 0.983 | 0.992 | 0.900 | 0.917 | 0.887 [0.850, 0.921] |

<!-- src: results/round_test/parts/cloud/summary.csv; results/summary.md (Reading the request); results/round_final/summary.csv (CIs of field accuracy) -->

The rule reader does not hold its development accuracy. Its field accuracy falls from 0.900 to 0.715, and the share of requests with all four hard fields correct falls from 0.656 to 0.292. Budget, read perfectly on the development requests, falls to 0.842. The cloud reader moves from 0.969 to 0.948, and its `form_score5` of 0.936 is at the level one annotator reaches against the other (0.93). The held-out set is harder by design (52 of 120 scenarios are hard, against 33 of 90 development requests), so the fall cannot be attributed to fitting alone. The contrast between the two readers nevertheless indicates that the hand-written patterns, which were written alongside the development requests, were fitted to their phrasing.

<!-- src: results/round_test/parts/cloud/summary.csv; results/summary.md; results/test_set/annotation_agreement.json; docs/data/evaluation_sets_card.md; eval/queries/parent_requests.jsonl (difficulty labels); docs/report/final_report.md (Section 9.3) -->

The reading errors reach the ranked lists. With the rule reader's forms, 20.3% [14.8%, 26.3%] of top-10 products break a gold constraint on the held-out requests, against 1.5% [0.0%, 3.8%] with the cloud reader's forms; on the development requests the shares were 3.6% and 1.0%. The development-set result that the small pipeline and rules + template do not differ significantly therefore has to be re-tested on held-out data.

<!-- src: results/round_test/parts/cloud/summary.csv (violation@10); results/summary.md -->

<!-- PENDING: reading scores of the small-model pipeline (M_slm_final) and of the local models on the 120 held-out requests; expected in further parts under results/round_test/parts/ (summary.csv) -->

*Reading scores for the small-model pipeline and the local models on the held-out set are being computed.*

<!-- PENDING: relevance numbers (NDCG@10, paired tests) and explanation numbers (unsupported-claim rates, coverage) for all systems on the held-out set; expected in the merged summary files of results/round_test/ once the pool has been judged -->

*Relevance and explanation results on the held-out set are being computed.*

### 5.4 The store's real chats

**What customers write.** In 527 of the 605 conversations the first customer message is the default text of a click-to-chat advertisement. After removing those openers, media and masked order details, 1,209 content messages remain, with a median length of 3 words. Of the 1,180 labelled messages usable for modelling, 51.5% are Singlish, 33.0% English and 7.5% Sinhala script.

<!-- src: results/lamaa/corpus_stats.json; results/lamaa/label_stats.json (language counts summed over the three splits) -->

Table 6: Primary intent of the 1,180 usable customer messages (all splits).

| Intent | Messages | Share | Intent | Messages | Share |
|:--|--:|--:|:--|--:|--:|
| price | 240 | 20.3% | opener | 44 | 3.7% |
| availability | 195 | 16.5% | other | 43 | 3.6% |
| acknowledgement | 138 | 11.7% | promotion | 37 | 3.1% |
| delivery | 135 | 11.4% | payment | 22 | 1.9% |
| product information | 107 | 9.1% | after-sale | 12 | 1.0% |
| media | 76 | 6.4% | recommendation | 7 | 0.6% |
| order | 70 | 5.9% | order details | 6 | 0.5% |
| store information | 48 | 4.1% | | | |

<!-- src: results/lamaa/label_stats.json (intent counts summed over train, valid and test) -->

Table 6 shows the finding that reshaped the study. Price, availability, delivery and product details dominate, and only 7 messages describe a child or a need and ask what would suit; 19 messages state a child's age. Typical wording, in examples invented for the annotation guide, is "kiyada" (how much) or "red eka thiyanawada" (is there a red one). Most conversations start from an advertisement for one product. On this channel and in this period, the long preference request that the pipeline was designed for is the exception.

<!-- src: results/lamaa/label_stats.json; eval/lamaa/ANNOTATION_GUIDELINES.md (invented examples); docs/data/evaluation_sets_card.md -->

**Intent classification.** Table 7 reports the test split of 227 usable messages. <!-- src: results/lamaa/label_stats.json -->

Table 7: Intent classification on the test split (n = 227), with 95% CIs clustered by conversation, and accuracy by language and by whether the exact string occurs in training.

| System | Accuracy | Macro-F1 | Singlish (n = 129) | English (n = 68) | Sinhala script (n = 19) | Seen string (n = 34) | Unseen string (n = 193) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Majority class | 0.203 [0.153, 0.255] | 0.026 [0.021, 0.033] | 0.20 | 0.21 | 0.26 | 0.44 | 0.16 |
| Keyword rules | 0.533 [0.461, 0.609] | 0.444 [0.373, 0.554] | 0.51 | 0.68 | 0.32 | 0.94 | 0.46 |
| TF-IDF n-grams + logistic regression | 0.648 [0.579, 0.725] | 0.569 [0.485, 0.646] | 0.64 | 0.72 | 0.53 | 0.94 | 0.60 |
| The same, with the previous message | 0.652 [0.587, 0.723] | 0.529 [0.439, 0.607] | 0.64 | 0.72 | 0.68 | 0.91 | 0.61 |
| Claude Sonnet 5.5, guidelines prompt | 0.908 [0.869, 0.945] | 0.870 [0.798, 0.932] | - | - | - | - | - |

<!-- src: results/lamaa/intent_baselines.csv; results/lamaa/intent_subsets.csv; results/lamaa/intent_llms.csv -->

The model-free baselines are hand-written keyword rules and a logistic regression on character and word n-grams weighted by term frequency-inverse document frequency (TF-IDF). Both reach 0.94 accuracy on the 34 test messages whose exact string occurs in training, but on the 193 unseen strings the rules fall to 0.46 and the classifier to 0.60. Both are weakest on Sinhala script, a subset of only 19 messages. The cloud LLM, prompted with the annotation guidelines and no training messages, reaches 0.908 accuracy, the level of agreement between the two annotators (91.0%), and its CI lies above that of the best baseline. It costs $4.13 per 1,000 messages at list prices, with a median latency of 1.28 s.

<!-- src: results/lamaa/intent_subsets.csv; results/lamaa/intent_llms.csv; results/lamaa/annotation_agreement.json; scripts/lamaa/05_intent_baselines.py and 06_intent_llms.py (docstrings) -->

<!-- PENDING: the fine-tuned Qwen2.5-0.5B classifier and the prompted local models (Qwen3.5-0.8B, 2B and 4B) on the chat-intent test split; rows to be added to results/lamaa/intent_llms.csv -->

*Results for the fine-tuned small model and the prompted local models on the intent task are being computed.*

### 5.5 Customers' languages and the real catalogue

**Reading by language.** Table 8 gives the reading scores of the rule reader and the cloud reader on the 90 Lamaa-style requests. <!-- src: results/round_lamaa/parts/cloud/summary.csv -->

Table 8: Reading the Lamaa-style requests (n = 90). `form_score5` overall with 95% CIs and by language; field scores over all 90 requests.

| Reader | form_score5 | Singlish (n = 40) | Sinhala script (n = 30) | English (n = 20) | Age | Budget | Type | Avoid | Interests F1 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Rule reader | 0.539 [0.494, 0.586] | 0.529 | 0.400 | 0.768 | 0.311 | 0.633 | 0.533 | 0.856 | 0.363 |
| Claude Sonnet 5.5 | 0.935 [0.915, 0.954] | 0.920 | 0.963 | 0.924 | 0.989 | 1.000 | 0.733 | 1.000 | 0.954 |

<!-- src: results/round_lamaa/parts/cloud/summary.csv; results/round_lamaa/parts/cloud/per_query.csv (mean of form_score5 by the language in column `difficulty`) -->

The rule reader was written for English. It reads the child's age correctly in 19 of the 20 English requests, but in 7 of the 40 Singlish requests and 2 of the 30 Sinhala-script requests. With its forms, 52.0% [44.6%, 59.3%] of top-10 products from the development catalogue break a gold constraint, against 3.0% [0.3%, 6.4%] with the cloud reader's forms. The cloud reader reads the three languages about equally well (0.920 to 0.963), and its overall `form_score5` of 0.935 matches its score on the held-out English requests (0.936).

<!-- src: results/round_lamaa/parts/cloud/per_query.csv (form_age summed by language); results/round_lamaa/parts/cloud/summary.csv; results/round_test/parts/cloud/summary.csv -->

**Real-catalogue test.** Each request was judged against all 121 store products; every request has at least one relevant product, and the median is 24. Keyword search on the message as typed stands for the store's search today. The form-driven systems add the form's interests and product type to the query, fuse BM25 and dense retrieval, and remove products that are over the stated budget or out of stock.

<!-- src: results/lamaa/catalogue_stats.json; scripts/lamaa/07_catalogue_test.py (docstring) -->

Table 9: Retrieval from the store's catalogue for the Lamaa-style requests (top 5; n = 90; 95% CIs). Over-budget shares are computed on requests that state a budget. The last column is the paired NDCG@5 difference from keyword search.

| System | NDCG@5 | P@5 | Over budget@5 | Out of stock@5 | NDCG@5 Singlish | NDCG@5 Sinhala | NDCG@5 English | Difference from keyword search |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Keyword search on the message | 0.406 [0.335, 0.480] | 0.487 | 0.590 [0.488, 0.683] | 0.291 [0.258, 0.322] | 0.518 | 0.181 | 0.521 | reference |
| Form-driven, rule reader | 0.408 [0.340, 0.478] | 0.502 | 0.424 [0.317, 0.532] | 0.000 | 0.508 | 0.181 | 0.547 | +0.0015 [-0.0491, +0.0525], p = 0.901 |
| Form-driven, Claude Sonnet 5.5 reader | 0.590 [0.523, 0.658] | 0.709 | 0.000 | 0.000 | 0.589 | 0.544 | 0.662 | +0.184 [+0.116, +0.252], p < 0.001 |
| Form-driven, gold form | 0.638 [0.575, 0.700] | 0.749 | 0.000 | 0.000 | 0.641 | 0.610 | 0.675 | +0.232 [+0.161, +0.302], p < 0.001 |

<!-- src: results/lamaa/catalogue_test.csv; results/lamaa/catalogue_paired.csv; scripts/lamaa/07_catalogue_test.py (over_budget@5 definition) -->

Three results stand out. First, keyword search shows unavailable or unaffordable products: 29.1% of its top 5 are out of stock, and on requests with a budget 59.0% are over it. Second, the form-driven design helps only when the form is right. With the gold form NDCG@5 rises by 0.232 and with the cloud reader's form by 0.184, but with the rule reader's form there is no significant difference from keyword search, and 42.4% of its top 5 remain over budget. Third, the language gap is large for keyword search, whose NDCG@5 on Sinhala-script requests is 0.181 against 0.521 on English requests, and it narrows once the request is read into English topics (0.544 with the cloud reader's form, 0.610 with the gold form).

<!-- src: results/lamaa/catalogue_test.csv; results/lamaa/catalogue_paired.csv -->

<!-- PENDING: the small reader (Qwen2.5-0.5B + LoRA), the reader retrained with added Sinhala and Singlish rows, and the Qwen3.5-4B reader on the 90 Lamaa-style requests; expected in further parts under results/round_lamaa/parts/ (summary.csv, per_query.csv) -->

*Reading scores of the small reader, the reader retrained with Sinhala and Singlish rows, and the Qwen3.5-4B reader on the Lamaa-style requests are being computed.*

<!-- PENDING: the same three readers in the real-catalogue test; rows to be added to results/lamaa/catalogue_test.csv and results/lamaa/catalogue_paired.csv -->

*Real-catalogue results with the forms of these three readers are being computed.*

### 5.6 Newer local models under pre-registration

**Set-up.** RQ5 was studied with six open-weight candidates of at most 4B parameters: Qwen3.5 at 0.8B, 2B and 4B, Granite-4.2-3B, LFM3-1.7B and NuExtract-2.0-2B, a model trained for structured extraction. Two runtimes served them: llama.cpp with 4-bit model files in its GGUF format, which can constrain decoding to a JavaScript Object Notation (JSON) schema, and Apple's MLX with mlx-lm, which cannot but supports LoRA training. Every model file was pinned to a repository revision and checksum, and servers listened on the local address only.

<!-- src: docs/iterations/round_6.md (Setup; models table); configs/local_models.yaml -->

The decision rules were committed before any screening run. A reader is eligible with at least 99% valid forms, a p95 latency of at most 2 s and a server of at most 5 GB; the chosen reader is the smallest eligible model within 0.02 `form_score5` of the best. Adoption requires a paired `form_score5` gain over the current reader with a CI that excludes zero, with Holm's correction, and an NDCG@10 difference of at least -0.01. Screening uses development data only.

<!-- src: configs/local_models.yaml (decision:); docs/iterations/round_6.md (Pre-registered decisions) -->

**Safety protocol.** Exhausted graphics-processor (GPU) memory can freeze a laptop. A pre-flight check runs before every model start: mains power, swap of at most 4 GB, and enough available memory for the model's estimated footprint with 3 GB to spare. A monitor samples power, temperature and memory every second and stops a run on battery power, critical memory pressure, 16 GB of GPU-wired memory, 2 GB of new swap or sustained heat.

<!-- src: docs/iterations/round_6.md (Safety protocol); configs/local_models.yaml (safety:) -->

**Feasibility.** All six candidates loaded and answered on the GPU with llama.cpp, and the four that MLX supports loaded with MLX. In these size-ladder runs, peak GPU-wired memory stayed at or below 5.85 GB and no run added swap. Generation speed fell with size, from 236 tokens per second for Qwen3.5-0.8B to 72 for Qwen3.5-4B. A planned 9B reference model was never started: its estimated 6.4 GB plus the 3 GB reserve exceeded the 9.0 GB available.

<!-- src: results/round_6/stage_a/ladder.json; results/round_6/stage_a/parity.json; docs/iterations/round_6.md (Stage A tables) -->

**Reader screen.** Each candidate read the 498 validation rows of the reader's training data, with the label guide and four generic worked examples, with and without the JSON grammar (Table 10, Figure 3). <!-- src: docs/iterations/round_6.md (Stage B) -->

Table 10: Local readers on the 498 development rows. `form_score5` (95% CI), type, interests F1 and p95 latency are for the listed condition; "distilled rows" is `form_score5` on the 198 distilled rows; the last column is the share of valid forms without the grammar.

| Reader | Condition | Valid forms | form_score5 | Distilled rows | Type | Interests F1 | p95 (s) | Valid forms, free decoding |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| Current reader (Qwen2.5-0.5B + LoRA) | fine-tuned, free decoding | 98.0% | 0.953 [0.943, 0.962] | 0.886 | 0.904 | 0.922 | 0.25 | 98.0% |
| Qwen3.5-4B | few-shot + grammar | 100.0% | 0.904 [0.894, 0.913] | 0.878 | 0.735 | 0.849 | 0.73 | 99.4% |
| Granite-4.2-3B | few-shot + grammar | 99.8% | 0.867 [0.855, 0.879] | 0.832 | 0.618 | 0.851 | 0.64 | 97.0% |
| Qwen3.5-2B | few-shot + grammar | 100.0% | 0.841 [0.829, 0.853] | 0.836 | 0.622 | 0.782 | 0.33 | 94.0% |
| NuExtract-2.0-2B | own template + grammar | 100.0% | 0.826 [0.812, 0.840] | 0.729 | 0.578 | 0.725 | 0.28 | not run |
| LFM3-1.7B | few-shot + grammar | 100.0% | 0.819 [0.805, 0.832] | 0.751 | 0.466 | 0.835 | 0.32 | 59.0% |
| Qwen3.5-0.8B | few-shot + grammar | 100.0% | 0.734 [0.719, 0.748] | 0.684 | 0.428 | 0.756 | 0.21 | 92.4% |

<!-- src: results/round_6/stage_b/reader_summary.csv; docs/iterations/round_6.md (reader screen and strata tables) -->

![Reading quality and latency of local readers](../../results/figures/round6_readers.png)

Figure 3 (`results/figures/round6_readers.png`): `form_score5` with 95% CIs against p95 latency for the current fine-tuned reader and the prompted local readers on the 498 development rows.

<!-- src: results/figures/round6_readers.png; results/round_6/stage_b/reader_summary.csv -->

The pre-registered rule chose Qwen3.5-4B with the grammar: it is the best eligible candidate, and no smaller eligible model lies within 0.02 of it. No prompted model reaches the fine-tuned 0.5B reader overall (0.953). This comparison is in-distribution for the current reader, however: the rows come from the teacher-labelled distribution it was trained on. Its lead lies in the template and paraphrased rows, which resemble its training data (0.995 and 0.998 against 0.926 and 0.911 for Qwen3.5-4B). On the 198 distilled rows, the most realistic requests, the two are close (0.886 against 0.878).

<!-- src: results/round_6/stage_b/reader_decision.json; results/round_6/stage_b/reader_summary.csv (strata); docs/iterations/round_6.md -->

The grammar matters for validity, not for accuracy. Constrained runs give 99.8% to 100% valid forms; free decoding gives 59.0% to 99.4%. Invalid outputs fall back to the rule reader, so the `form_score5` of a model differs by at most 0.02 between the two conditions. The current reader, which decodes freely, produces valid forms on 98.0% of the rows, below the 99% that a new reader must reach.

<!-- src: results/round_6/stage_b/reader_summary.csv (json_valid, form_score5); docs/iterations/round_6.md -->

**Fine-tuning and the monitor stops.** Fine-tuning Qwen3.5-4B with the current recipe produced monitor stops of two kinds. The first probe (20 iterations, batch size 8, no gradient checkpointing) raised GPU-wired memory by 17.0 GB in 11.5 s and reached critical memory pressure, and the monitor stopped it. The settings were changed to micro-batches of 1 with 8 accumulation steps and gradient checkpointing, and a second probe peaked at 5.91 GB, within the 10 GB training budget. The full run was then stopped after 49 minutes because the laptop had been unplugged, and a run resumed from the last checkpoint was stopped for the same reason after 129 minutes. The adapter kept is the checkpoint at 800 of the 1,000 planned optimizer steps, so it is close to, but not the same as, an uninterrupted run of the recipe.

<!-- src: results/round_6/training/probe_extractor_lora_r6_q35_4b_batch8_aborted.json; probe_extractor_lora_r6_q35_4b.json; train_extractor_lora_r6_q35_4b_on_battery_aborted.json; train_extractor_lora_r6_q35_4b_on_battery_aborted_2.json; train_extractor_lora_r6_q35_4b.json; docs/iterations/round_6.md (LoRA on the new bases) -->

We read these stops as evidence that the protocol did its job: each run ended by rule with a record of the cause, and no limit was relaxed in response. The first stop also shows the protocol's limit: memory grew faster than a one-second monitor can contain, so wired memory peaked at 19.63 GB and swap grew by 6.1 GB before the run ended.

<!-- src: results/round_6/training/probe_extractor_lora_r6_q35_4b_batch8_aborted.json; configs/local_models.yaml (safety.abort) -->

<!-- PENDING: the fine-tuned Qwen3.5-4B reader on the 498 development rows; a further condition in results/round_6/stage_b/reader_summary.csv -->

*Development-row results for the fine-tuned Qwen3.5-4B reader are being computed.*

<!-- PENDING: the writer screen on development requests (share of model text shown after all gates, latency); results/round_6/stage_b/ and the writer table of docs/iterations/round_6.md -->

*The screening of local writers is being computed.*

<!-- PENDING: the single run on the 90 development requests and the adoption decision under the pre-registered rules; results/round_6/stage_c/ and the Decision section of docs/iterations/round_6.md -->

*The final run and the adoption decision under the pre-registered rules are pending.*

<!-- PENDING: the local-judge study (agreement of a local judge with the Claude judge on relevance and claim support); results/round_6/stage_d/ and results/round_6/local_judge/ -->

*The local-judge study is being computed.*

## 6 Discussion

**What transfers.** The form-driven design transfers when the form is right. On the development catalogue the pipeline gains 0.126 NDCG@10 over keyword search, and on the store's own catalogue a correct form gains 0.232 NDCG@5, in three languages. Hard filters transfer directly: they remove the out-of-stock and over-budget products that make up 29.1% and 59.0% of keyword search's top 5. An LLM reader also transfers across sets and languages (Section 5.5).

<!-- src: results/summary.md; results/lamaa/catalogue_test.csv; results/lamaa/catalogue_paired.csv; results/round_test/parts/cloud/summary.csv; results/round_lamaa/parts/cloud/summary.csv -->

**What does not transfer.** Hand-written rules do not. The rule reader's field accuracy is 0.900 on the development requests, 0.715 on held-out requests and 0.583 on the Lamaa-style requests, and on the store's catalogue its forms give no significant gain over keyword search. The small writer's fluency does not transfer into trust: its own text is rarely shown, and when shown it is an order of magnitude less well supported than the cloud writer's. Finally, the task assumption does not transfer. The store's customers mostly ask short questions about one advertised product.

<!-- src: results/summary.md; results/round_test/parts/cloud/summary.csv; results/round_lamaa/parts/cloud/summary.csv; results/lamaa/catalogue_paired.csv; results/lamaa/label_stats.json -->

**Implications for a small business.** First, the measured demand is for intent routing, not open recommendation. A model-free classifier reaches 0.648 accuracy and a prompted cloud LLM 0.908; whether a small local model closes that gap is the pending result that matters most for deployment. Second, stock and budget filters on a reliable form give immediate value, whichever model reads the request. Third, an evidence template with gates gives a low unsupported rate today, and coverage shows how much of the output is model text. Fourth, rules are cheap, but they need held-out data before their scores are believed. Fifth, local fine-tuning on a consumer laptop needs a memory probe and a monitor.

<!-- src: results/lamaa/intent_baselines.csv; results/lamaa/intent_llms.csv; results/summary.md; results/round_6/training/probe_extractor_lora_r6_q35_4b_batch8_aborted.json -->

## 7 Limitations

No label in this study is human-annotated. Requests, gold forms, intent labels, relevance grades and claim judgments all come from LLMs, and the judge, the annotators, the teacher and the comparison system belong to one model family, so shared biases cannot be ruled out and the agreement statistics measure consistency under written guidelines, not agreement with people.

<!-- src: docs/data/evaluation_sets_card.md; docs/report/final_report.md (Section 9.3) -->

The development-set comparison carries selection bias, and its p-values are unadjusted. The held-out results so far cover two readers and no relevance or explanation measure. The risk-coverage analysis uses the judgments of an earlier writer study and counts template text as free of unsupported claims, so its pooled rates are slightly lower than those judged directly.

<!-- src: docs/report/final_report.md (Section 9.3); scripts/evaluation/risk_coverage.py; results/summary.md (Gates table) -->

The chat corpus covers one store, one channel and 33 days, and cannot be released. Some subsets are small: 19 Sinhala-script messages and 3 recommendation messages in the intent test split. The Lamaa-style requests are synthetic in content. The store's catalogue has no age labels or reviews, so the real-catalogue test covers retrieval only, without the age filter and without explanations.

<!-- src: results/lamaa/corpus_stats.json; results/lamaa/label_stats.json; results/lamaa/catalogue_stats.json; docs/data/evaluation_sets_card.md -->

The development catalogue is a United States catalogue with prices converted at a fixed rate. All timings come from one laptop, and helpfulness and fluency were not measured. In the local-model study the reader screen is in-distribution for the current reader, the fine-tuned adapter deviates from the planned recipe, and the 9B reference could not be run.

<!-- src: docs/report/final_report.md (Section 9.3); docs/iterations/round_6.md; results/round_6/stage_a/ladder.json -->

## 8 Conclusion

A small, fine-tuned reader with conventional retrieval gives a toy store useful recommendations at no cloud cost: on development requests it ranks better than keyword search and answers in 1.46 s at the median. The trust in what it shows does not come from the small writer. It comes from evidence grounding and abstention: 1.0% of shown claims are unsupported because the template is shown 93.0% of the time, while 12.4% of the claims in the writer's own text are unsupported.

<!-- src: results/summary.md -->

The external checks changed the picture of the task. A held-out, double-annotated test set showed that a rule reader which matched the small reader on development requests loses much of its accuracy on unseen phrasing. The store's real chats showed that customers mostly ask about price, availability and delivery, often in Singlish. Whether small local models can read these languages, classify these intents and replace the current reader and writer under pre-registered rules is being computed.

<!-- src: results/round_test/parts/cloud/summary.csv; results/lamaa/label_stats.json; results/lamaa/catalogue_test.csv; docs/iterations/round_6.md -->

## AI-use statement

An AI coding agent (Claude Code) wrote most of the code and drafted the text of this paper under the author's direction. LLMs also served as writers of the request sets, annotators, the teacher for the reader's training labels, the comparison system and the judge, as described in Sections 3 and 4. The author is responsible for every decision and claim in the paper.

<!-- src: docs/report/final_report.md (Appendix F) -->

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
