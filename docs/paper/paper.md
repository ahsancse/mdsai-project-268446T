# Cheap and Useful, Honest by Abstention: Small Specialised Language Models for Evidence-Grounded Toy Recommendation on Small-Business Hardware

Student 268446T, MSc in Data Science and Artificial Intelligence

<!-- Source comments ("src") name the repository files behind each paragraph or table; paths are relative to the repository root. -->

## Abstract

Small businesses can cut language-model costs by running small specialised models on hardware they already have, keeping a large cloud model only where it earns its price. We test this for evidence-grounded toy recommendation for Lamaa World, a Sri Lankan toy store. A fine-tuned 0.5-billion-parameter reader turns a parent's request into a preference form, hybrid retrieval finds toys, and a 1.5-billion-parameter writer explains each choice from product facts and reviews, behind rule checks, a verifier and a template fallback. On 120 held-out requests the pipeline reaches ranking quality (NDCG@10) of 0.656, against 0.354 for keyword search, 0.536 for a rules-and-template system that had matched it on the development set, and 0.719 for a cloud-model version costing $12.32 per 1,000 requests. Its explanations are honest by abstention: the writer's own text is shown in 1.9% of them, and a risk-coverage analysis shows the verifier removes text rather than selecting supported text. A fine-tuned 4-billion-parameter reader, adopted under pre-registered rules, shows no significant NDCG@10 difference from the cloud model on held-out requests. In a modelled Sri Lankan dataset the English-trained reader degrades on Singlish and Sinhala; 810 rewritten training rows recover reading but not ranking, and the cloud model stays far ahead.

<!-- src: results/round_test/final/summary.csv; results/round_test/final/paired_tests.csv; results/round_test/final/explanations_summary.csv; results/analysis/risk_coverage_summary.csv; results/round_6/stage_c/adoption.csv; results/round_local/final/summary.csv; results/round_local/final/paired_tests.csv -->

## 1 Introduction

Lamaa World is a Sri Lankan online toy store whose customers write to it by chat. A parent may send a request such as "My son is 5 and loves cars. Something he can learn from, under Rs 5,000. Nothing with small parts please." (an illustrative request from our development set; Rs denotes Sri Lankan rupees). A web store's category and price filters lose most of this meaning. Chat assistants built on large language models (LLMs) keep it, but nothing checks their answers, and every message is paid for and sent to a service abroad.

<!-- src: docs/report/final_report.md (Section 1.1); eval/queries/parent_requests.jsonl (q001) -->

A small business can cut LLM and token costs by running small specialised language models (SLMs) on hardware it already has, and keep a large cloud model only where it earns its price. The open question is trust: a recommendation that wrongly states "no small parts" is worse than no recommendation, and small generators add statements that their evidence does not support.

<!-- src: docs/report/final_report.md (Sections 1.1, 2.1, 2.4) -->

We build a pipeline in which a fine-tuned model of 0.5 billion parameters (0.5B), the *reader*, turns the request into a preference form (age, budget, interests, product type, things to avoid), hybrid retrieval finds toys, and a 1.5B *writer* explains each choice only from product facts and customer reviews. Rule checks and a small natural language inference (NLI) verifier decide whether the writer's text or an evidence template is shown. A cloud LLM is the comparison system, the judge and the offline teacher for training labels; the small pipeline never calls it at request time.

<!-- src: docs/report/final_report.md (Sections 1.1, 4.1) -->

Six research questions (RQs) structure the study. RQ1: does the small model read a request as accurately as a large model? RQ2: does the pipeline find the right toys at least as well as keyword search and a large-model version? RQ3: does writing only from evidence reduce untrue claims? RQ4: how much smaller are token use, latency and cost? RQ5: can a newer open-weight model of at most 4B parameters, run locally, close the gap to the cloud model? RQ6: does the approach carry over to the local context, with requests and reviews in Sinhala, Sinhala written in Latin letters (Singlish) and Sri Lankan English, and what does it take to adapt the reader? A held-out test set checks whether the conclusions survive outside the development requests.

<!-- src: docs/report/final_report.md (Section 1.2, Table 1); docs/data/evaluation_sets_card.md -->

The answers are two-sided. On unseen requests the small pipeline ranks clearly better than keyword search and hand-written rules, at no cloud cost. But the trust in its explanations comes from grounding and abstention, not from the small writer, and in the local languages both the reader and the verifier lose much of their strength.

<!-- src: results/round_test/final/summary.csv; results/round_test/final/paired_tests.csv; results/round_local/final/summary.csv -->

The paper makes five contributions:

1. **A local pipeline and a controlled comparison** with keyword search, a rules-and-template system and a cloud-LLM version on shared judgments.
2. **A risk-coverage analysis of the explanation gates**, which shows that the small pipeline is honest mainly by abstaining.
3. **A held-out, double-annotated test set**, frozen before any system ran on it, which shows that hand-written rules had been fitted to the development requests while the fine-tuned reader generalises.
4. **A pre-registered, safety-monitored study of newer local models**, with an adoption confirmed on held-out data and a lesson on selection sets.
5. **A local-context model study**: a modelled Sri Lankan dataset with local-language requests and reviews, which measures what an English-trained pipeline loses in Singlish and Sinhala and what a small adaptation recovers.

<!-- src: docs/report/final_report.md (Section 1.3); docs/data/evaluation_sets_card.md; docs/iterations/round_6.md; scripts/evaluation/risk_coverage.py (docstring); results/round_test/final/paired_tests.csv; results/round_local/final/paired_tests.csv -->

## 2 Related work

**Small models, distillation and adapters.** The open-weight Qwen2.5 family includes instruction-tuned models from 0.5B parameters (Qwen Team, 2024). Knowledge distillation trains a small student to imitate a larger teacher (Hinton et al., 2015); here the teacher writes and labels training text. Low-rank adaptation (LoRA) trains small low-rank update matrices on frozen weights (Hu et al., 2022), and QLoRA keeps the frozen base in 4-bit precision (Dettmers et al., 2023). Guided generation enforces an output format during decoding (Willard and Louf, 2023).

<!-- src: docs/report/final_report.md (Sections 2.1, 2.2) -->

**Retrieval and grounded generation.** We fuse BM25 (Robertson and Zaragoza, 2009) with dense retrieval (Reimers and Gurevych, 2019; Xiao et al., 2023) by reciprocal rank fusion (RRF; Cormack et al., 2009). Retrieval-augmented generation (RAG) conditions a generator on retrieved passages (Lewis et al., 2020), yet hallucination persists (Ji et al., 2023). FActScore measures factual precision by checking atomic claims against a source (Min et al., 2023), and NLI models detect inconsistency when applied sentence by sentence (Laban et al., 2022); our verifier is a cross-encoder built on DeBERTaV3 (He et al., 2023).

<!-- src: docs/report/final_report.md (Sections 2.3, 2.4) -->

**LLM judges and pooled relevance.** Normalised discounted cumulative gain (NDCG) rewards highly relevant items near the top of a list (Järvelin and Kekäläinen, 2002). System comparisons are fairly stable across assessors (Voorhees, 2000), but unjudged items distort measures (Buckley and Voorhees, 2004). LLM judges can approach human agreement yet show self-enhancement and other biases (Zheng et al., 2023; Thomas et al., 2024; Faggioli et al., 2023).

<!-- src: docs/report/final_report.md (Section 2.5) -->

## 3 System

A message passes through four stages: reading into the preference form, retrieval with filters, rule-based evidence selection for the top three toys, and gated explanation.

<!-- src: docs/report/final_report.md (Section 4.1) -->

**Hardware and deployment view.** All local models run on one machine with an Apple M5 Pro chip (6 performance and 12 efficiency cores of the central processing unit, a 20-core graphics processing unit, GPU) and 24 GB of unified memory. We treat this specification as a benchmark of what a small business can run: it is the class of machine such a business owns or can rent as a small virtual machine. The intended deployment hosts the pipeline on a virtual machine behind an application programming interface (API) that a WhatsApp chatbot calls. This work delivers the data-science core; the API and the chatbot integration were not built.

<!-- src: docs/iterations/round_6.md (Setup: machine) -->

**Reader.** The reader is Qwen2.5-0.5B-Instruct in 4-bit precision with a LoRA adapter (rank 16, alpha 32, dropout 0.05). At inference it receives a one-line instruction and the request, about 37 input tokens, and decodes greedily with no grammar constraint. Output that fails the form's schema goes to a rule reader built from regular expressions, which also serves as a model-free baseline.

<!-- src: docs/report/final_report.md (Section 4.2); configs/extractor.yaml -->

**Retrieval.** BM25 (k1 = 1.5, b = 0.75) and a dense index (bge-small-en-v1.5) each pass up to 200 candidates to RRF (k = 60); the form's interests and product type extend the query. Hard filters then apply the form: the child's age must lie within the product's recommended range, the price (converted at Rs 300 per US dollar) must not exceed the budget, and avoid values are matched as whole words in the product text. If fewer than ten candidates survive, the avoid filter and then the budget filter are relaxed, never the age filter.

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

To adapt the reader to the customers' languages, the teacher rewrote a seeded sample of training rows into Sinhala script and Singlish, with labels unchanged. After a fact check on age and budget and a leakage check, 445 of 450 Sinhala and 365 of 450 Singlish rewrites were kept. The extended set has 5,295 training rows and 586 validation rows.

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

**Development requests.** The 90 requests and gold forms were written by an LLM agent from annotation guidelines that ask for messages a parent might send to a Sri Lankan toy store. Independent LLM reviewers (three reviewers and an adjudicator per batch) cross-checked them; 63 label changes were accepted and logged. Every development round used these requests, so results on them carry selection bias.

<!-- src: docs/report/final_report.md (Sections 3.4, 9.3); eval/queries/review_log.jsonl -->

**Held-out test requests.** A seeded grid of 120 scenarios is stratified by sender, age band, budget phrasing, request shape, constraint and writing style. Claude Opus 5.5 wrote one request per scenario, under automatic leakage checks. Two annotators on different models (Claude Opus 5.5, and a Claude Fable 5.2 agent with no access to the first annotator's labels) produced gold forms independently. A third, blinded adjudicator ruled on the 58 requests where they differed. The comparison system took no part. Before adjudication the annotators agreed on age for 99.2% of requests, budget 99.2%, avoid 93.3% and product type 85.8% (Cohen's kappa 0.78); interests F1 was 0.87. Scored as a reader, one annotator reaches a `form_score5` (the mean of age, budget, type and avoid accuracy and interests F1) of 0.93 against the other, a practical ceiling for readers. The set was frozen by a committed hash before any system ran on it.

<!-- src: docs/data/evaluation_sets_card.md (Held-out test requests); results/test_set/annotation_agreement.json -->

**Local-language requests.** A third set has 90 requests in the customers' languages: 40 in Singlish, 30 in Sinhala script and 20 in Sri Lankan English. The content comes from a seeded grid over the store's catalogue categories, and the protocol is that of the held-out set. For style, the writer was given a description of the customers' register and a few anonymised messages as examples, read at run time and stored nowhere. The annotators agreed on every structured field, and 5 interest lists were adjudicated.

<!-- src: docs/data/evaluation_sets_card.md (Lamaa-style requests); results/local/requests_annotation_agreement.json -->

**Author's check.** The author then checked 100 test items: 50 held-out test requests and 50 Lamaa-style requests, sampled with a fixed seed and stratified by difficulty and by language. With the gold labels visible, the author judged 98 of the 100 forms fully correct (98%, 95% CI [0.95, 1.00]): 48 of 50 held-out and 50 of 50 Lamaa-style forms. Both disagreements concern a labelling convention, not a misreading: whether the word "baby" alone fixes an age (the guidelines assign 0.75 years) and whether "nothing electronic" also excludes batteries (the guidelines map it to screens only). This is a verification, not a blind annotation, so it bounds the error rate of the labels from above loosely; the frozen request files were not changed. <!-- src: results/test_set/author_check.json; eval/queries/author_check.csv; eval/queries/author_check_sheet.xlsx; scripts/evaluation/author_check_stats.py -->

### 4.4 Local-context dataset

The local-context dataset is a model study. It asks what the same pipeline could achieve if the store had its own product, review and request data, as the Amazon dataset has. It has the tables and columns of the development catalogue, so every script runs on it unchanged.

<!-- src: docs/data/evaluation_sets_card.md (Local-context dataset); scripts/local_data/build_local_dataset.py (docstring) -->

Two things in it are real. The first is the store's catalogue export: names, categories and prices in rupees of 118 products. The second is an aggregate language profile of the store's WhatsApp chats, computed over 1,209 messages from 390 conversations: the shares of messages in Latin letters, Sinhala script and mixed script (86.9%, 7.2% and 3.1%), the message length (median 3 words), and the 123 words and 18 word pairs that occur in at least five conversations. No customer message is part of any dataset or experiment, and none is quoted in this paper.

<!-- src: docs/data/evaluation_sets_card.md (Local-context dataset); data/local/style_profile.json; data/local/processed/stats.json -->

Everything else is modelled, written by Claude Opus 5.5 from seeded plans. The model supplied the attributes the export lacks (age range, categories, features, description). It added 480 further products typical of Sri Lankan toy retail. It wrote 10,410 customer reviews, 15 to 20 per product, with star ratings drawn to match the Amazon subset (67.9% five-star, 6.1% one-star) and languages that follow the profile (54% Singlish, 35% English, 7% Sinhala script, 3% mixed). Because attributes and reviews are modelled, quality numbers on this dataset are expectations under these assumptions, not measurements of the live store.

<!-- src: docs/data/evaluation_sets_card.md (Local-context dataset); data/local/processed/stats.json -->

### 4.5 Judging

Claude Opus 5.5 grades relevance as 2 (good fit), 1 (partial fit) or 0. The top 10 products of every system for every request form a shared pool. For claim support, the judge receives each explanation with exactly the evidence its writer saw, splits it into atomic factual claims and labels each supported or unsupported.

<!-- src: docs/report/final_report.md (Section 5.2) -->

Two checks measure the judge's consistency. On 120 judged pairs stratified by grade, the judge reached a quadratic-weighted kappa (Cohen, 1968) of 0.862 against the consensus of independent blind LLM annotators. Of 487 explanation texts judged twice, 93.4% received the same verdict on whether an unsupported claim was present.

<!-- src: results/summary.md (Judge reliability); docs/report/final_report.md (Section 5.5) -->

### 4.6 Metrics and statistics

Reading is scored by field accuracy (the mean correctness of age, budget, product type and avoid set), a soft interests F1 and `form_score5`. Ranking is scored by NDCG@10 and violations@10, the share of the top 10 that breaks the gold age, budget or avoid constraint. Honesty is the claim-weighted share of unsupported claims, reported with the share of explanations that show the model's own text (coverage). Cost is reported as tokens, median (p50) and 95th-percentile (p95) latency and cloud cost at list prices.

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

**RQ2, ranking.** The pipeline's NDCG@10 exceeds the keyword baseline's by 0.126 [0.082, 0.169] (p < 0.001), and its top 10 breaks fewer stated constraints (difference 0.049 [0.020, 0.080], p = 0.014). Against rules + template there is no significant difference (+0.009 [-0.018, +0.037], p = 0.211). The cloud version ranks higher by 0.060 [0.038, 0.084] (p < 0.001).

<!-- src: results/summary.md (Recommendation quality) -->

**RQ3, honesty.** Both pipelines leave 1.0% of shown claims unsupported, with no significant per-request difference (-0.0008 [-0.0102, +0.0072], p = 0.671). Section 5.2 shows that this parity hides two different mechanisms.

<!-- src: results/summary.md (Honest explanations) -->

**RQ4, cost.** The fine-tuned reader needs 37 input tokens per request against 1,412 for the prompted cloud reader. Median latency is 1.46 s against 4.17 s, and the cloud version costs $11.45 per 1,000 requests at list prices. Local electricity is not priced.

<!-- src: results/summary.md (Tokens, time and cost per request) -->

### 5.2 Honesty by abstention

The pooled rate of Table 3 mixes model text with template text. The small pipeline shows its writer's own text in 19 of 270 explanations (7.0%). Within that text 13 of 105 claims are unsupported (12.4%). The cloud writer's 232 shown texts contain 14 unsupported claims out of 1,300 (1.1%). Before the gates, 24.1% of the small writer's claims are unsupported, against 1.0% for the cloud writer. The template makes no unsupported claim, so the small pipeline's pooled rate of 1.0% is produced by showing the template 93.0% of the time.

<!-- src: results/summary.md (Honest explanations: table, "Model-written explanations that were shown") -->

To measure what the verifier contributes, we take as confidence the lowest sentence-level entailment probability it assigns to a text that passes the rule gates (G1), and sweep the acceptance threshold. Risk is the share of unsupported claims within the model text still shown. The analysis reuses the judgments of an earlier writer study (270 explanations per writer), so its operating points differ slightly from the final run.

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

Table 4 and Figure 2 show that the verifier buys honesty by reducing coverage, not by selecting the supported texts. For the 1.5B writer, adding the verifier cuts coverage from 55.2% to 7.0%, while the risk within the text still shown falls only from 16.3% to 11.5%. The pooled rate falls from 9.9% to 1.0% because template text replaces model text. The rank correlation between verifier confidence and judged support is weak for every writer (-0.195, -0.076 and -0.030), so the confidence does not order texts by their support. It also rejects well-supported text: only 11 of the 236 Claude texts that pass G1 pass the verifier.

<!-- src: results/analysis/risk_coverage_summary.csv; results/analysis/risk_coverage.csv (thresholds 0.0, 0.5) -->

A pooled unsupported-claim rate should therefore be reported with its coverage: two systems with the same pooled rate can differ by an order of magnitude in the honesty of their own text.

<!-- src: results/summary.md (Honest explanations); results/analysis/risk_coverage_summary.csv -->

### 5.3 Held-out test set

Every system was run once on the 120 held-out requests and scored on one judged pool in which every top-10 product has a grade. Table 5 gives the results beside the development-set scores. <!-- src: results/round_test/final/summary.csv; results/round_test/final/run_meta.json -->

Table 5: Held-out test set (120 requests, each system run once, one judged pool), with development-set scores (dev, 90 requests) for comparison. "Own text shown" is the share of held-out explanations showing the model's own text; "unsupported, own text" is the claim-weighted rate within that text. "Viol." is violations@10, "reading" is `form_score5`, "own text" is the share of explanations showing the model's own text.

| System | NDCG@10 [95% CI] | NDCG dev | Viol. | Reading | Reading dev | Own text | Unsupported in own text | Median s |
|:------------------------------------|:-----------------------|-------:|------:|-------:|-------:|-------:|:-----------------|------:|
| Keyword baseline | 0.354 [0.302, 0.407] | 0.619 | 21.8% | 0.628 | 0.797 | - | - | 0.01 |
| Rules + template | 0.536 [0.485, 0.588] | 0.735 | 20.3% | 0.628 | 0.797 | - | - | 0.02 |
| Small-model pipeline | 0.656 [0.607, 0.704] | 0.745 | 8.7% | 0.795 | 0.840 | 1.9% | 13.2% (5/38) | 1.56 |
| Qwen3.5-4B reader, fine-tuned (retrieval only) | 0.689 [0.643, 0.734] | 0.764 | 4.6% | 0.862 | 0.864 | - | - | 0.79 |
| Qwen3.5-4B reader, prompted (retrieval only) | 0.692 [0.648, 0.737] | 0.783 | 0.8% | 0.856 | 0.926 | - | - | 0.64 |
| Qwen3.5-4B fine-tuned reader + small writer | 0.689 [0.643, 0.734] | 0.764 | 4.6% | 0.862 | 0.864 | 1.7% | 14.7% (5/34) | 2.08 |
| Large-model version | 0.719 [0.678, 0.760] | 0.805 | 1.5% | 0.936 | 0.958 | 67.2% | 2.6% (35/1,354) | 4.46 |

<!-- src: results/round_test/final/summary.csv; results/round_test/final/explanations_summary.csv; results/round_test/final/explanations_eval.csv; results/round_6/stage_c/summary.csv (development columns) -->

Reading shows who had been fitted to the development requests. The rule reader's `form_score5` falls from 0.797 to 0.628 and its field accuracy from 0.900 to 0.715; budget, which it read perfectly on the development requests, falls to 0.842. The small reader falls from 0.840 to 0.795, and the cloud reader from 0.958 to 0.936, the level one annotator reaches against the other (0.93). The held-out set is harder by design, so some fall is expected for every reader, but the rule reader's is by far the largest. Its patterns were written alongside the development requests.

<!-- src: results/round_test/final/summary.csv; results/round_6/stage_c/summary.csv; results/summary.md; results/test_set/annotation_agreement.json; docs/data/evaluation_sets_card.md (scenario difficulty) -->

<!-- src: results/round_test/final/summary.csv; results/round_test/final/explanations_summary.csv; results/round_test/final/explanations_eval.csv -->

The small-model pipeline is clearly better than rules + template on unseen requests: NDCG@10 0.656 against 0.536 (+0.119 [+0.079, +0.160], p < 0.0001). On the development requests the same comparison showed no significant difference (+0.009 [-0.018, +0.037], p = 0.21). The hand-written rules had been fitted to the development requests; the fine-tuned reader generalises and the rules do not. The large-model version stays ahead of the small pipeline by about the same margin on both sets (+0.063 [+0.024, +0.103], p = 0.03 held-out; +0.060 [+0.038, +0.084], p < 0.0001 development), so that gap is not an artefact of selection.

<!-- src: results/round_test/final/paired_tests.csv; results/round_6/stage_c/paired_tests.csv -->

The fine-tuned Qwen3.5-4B reader of Section 5.4 keeps its advantage over the small reader on the held-out requests (`form_score5` +0.068 [+0.040, +0.097], p < 0.0001). With it, the pipeline shows no significant difference from the large-model version in NDCG@10 (-0.030 [-0.062, +0.000], p = 0.43), although its reading remains less accurate; its NDCG@10 gain over the small pipeline is not significant either (+0.033 [-0.003, +0.070], p = 0.34). The prompted and the fine-tuned Qwen3.5-4B read the held-out requests equally well (`form_score5` 0.856 and 0.862).

<!-- src: results/round_test/final/paired_tests.csv; results/round_test/final/summary.csv -->

The abstention pattern of Section 5.2 repeats. The small pipeline shows its own text in 1.9% of the 360 explanations, and 5 of the 38 claims in that text are unsupported; the large-model version shows its own text in 67.2% with 35 of 1,354 claims unsupported. Pooled over everything shown, the small pipeline looks more honest (0.3% against 1.9%) only because the template carries almost all of its explanations.

<!-- src: results/round_test/final/explanations_summary.csv; results/round_test/final/explanations_eval.csv -->

### 5.4 Newer local models under pre-registration (RQ5)

**Set-up.** RQ5 was studied with six open-weight candidates of at most 4B parameters: Qwen3.5 at 0.8B, 2B and 4B, Granite-4.2-3B, LFM3-1.7B and NuExtract-2.0-2B. Two runtimes served them on the machine of Section 3: llama.cpp with 4-bit model files in its GGUF format, which can constrain decoding to a JavaScript Object Notation (JSON) schema, and Apple's MLX with mlx-lm, which cannot but supports LoRA training. All six ran within 5.85 GB of GPU-wired memory in feasibility runs; a planned 9B reference model exceeded the memory budget and was not run.

<!-- src: docs/iterations/round_6.md (Setup; Stage A); results/round_6/stage_a/ladder.json -->

The decision rules were committed before any screening run. The chosen reader is the smallest eligible model (at least 99% valid forms, a p95 latency of at most 2 s) within 0.02 `form_score5` of the best. Adoption on the 90 development requests requires a paired `form_score5` gain over the current reader with a Holm-corrected CI that excludes zero and an NDCG@10 difference of at least -0.01. A writer must have its own text shown in more than 7.0% of explanations, with a significant paired gain.

<!-- src: configs/local_models.yaml (decision:); docs/iterations/round_6.md (Pre-registered decisions) -->

**Reader screen.** Each candidate read the 498 validation rows of the reader's training data, prompted with the label guide and four generic worked examples, with and without the JSON grammar. The best prompted model, Qwen3.5-4B, was then fine-tuned with the current reader's recipe and data (Table 6, Figure 3). <!-- src: docs/iterations/round_6.md (Stage B) -->

Table 6: Local readers on the 498 development rows. `form_score5` (95% CI), type, interests F1 and p95 latency are for the listed condition; "distilled rows" is `form_score5` on the 198 distilled rows; the last column is the share of valid forms without the grammar.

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

No prompted model reaches the current reader on these rows, and the JSON grammar matters for validity, not for accuracy: constrained runs give 99.8% to 100% valid forms, free decoding 59.0% to 99.4%. The fine-tuned Qwen3.5-4B reader reaches 0.966 against 0.953 for the current reader and 0.904 for the same model prompted, and the pre-registered rule chooses it. Its training deviates from the recipe: it lost mains power twice and was resumed once, which restarts the optimizer state, and the adapter kept is the checkpoint at 800 of the 1,000 planned optimizer steps.

<!-- src: results/round_6/stage_b/reader_summary.csv; results/round_6/stage_b/reader_decision.json; results/round_6/training/train_extractor_lora_r6_q35_4b.json; docs/iterations/round_6.md (LoRA on the new bases) -->

**Writer screen.** On 60 development requests (180 explanations) no local writer gets much of its own text past the three gates: Qwen3.5-2B 3.9% [1.7%, 6.7%], the current writer 3.3% [1.1%, 6.1%], LFM3-1.7B and Qwen3.5-0.8B 1.7% each. The NLI verifier passes between 2.2% and 6.1% of the texts that reach it. The rule chose Qwen3.5-2B. Qwen3.5-4B was not screened as a writer, because the resource monitor stopped its run.

<!-- src: results/round_6/stage_b/writer_summary.csv; results/round_6/stage_b/writer_decision.json; docs/iterations/round_6.md (Writers) -->

**Adoption test.** Table 7 gives the single run on the 90 development requests. <!-- src: docs/iterations/round_6.md (Stage C) -->

Table 7: Round-6 systems on the 90 development requests, one judged pool with the four systems of Table 1 (NDCG@10 with 95% CIs). The prompted reader was run for retrieval only and is exploratory.

| System | NDCG@10 | form_score5 | Type | Interests F1 | Own text shown | Unsupported shown | Unsupported in own text | Latency p50 / p95 (s) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Small-model pipeline (current) | 0.745 [0.702, 0.786] | 0.840 | 0.678 | 0.589 | 7.0% | 1.0% | 12.4% (13/105) | 1.46 / 1.68 |
| Fine-tuned Qwen3.5-4B reader + current writer | 0.764 [0.718, 0.808] | 0.864 | 0.800 | 0.566 | 8.1% | 1.2% | 12.7% (15/118) | 1.93 / 2.21 |
| Current reader + Qwen3.5-2B writer | 0.745 [0.702, 0.786] | 0.840 | 0.678 | 0.589 | 5.9% | 0.8% | 14.5% (10/69) | 1.79 / 2.04 |
| Prompted Qwen3.5-4B reader, retrieval only | 0.783 [0.746, 0.819] | 0.926 | 0.800 | 0.873 | - | - | - | 0.57 / 0.65 |
| Large-model version | 0.805 [0.769, 0.839] | 0.958 | 0.878 | 0.911 | 85.9% | 1.0% | 1.1% (14/1,300) | 4.17 / 10.27 |

<!-- src: results/round_6/stage_c/summary.csv; results/round_6/stage_c/explanations_summary.csv; docs/iterations/round_6.md (Stage C table) -->

The reader is adopted. The fine-tuned Qwen3.5-4B reader gains 0.024 `form_score5` over the current reader (Holm-adjusted p = 0.013; CI at the corrected level [0.002, 0.047]). Its NDCG@10 difference of +0.019 [-0.001, +0.041] is not significant but clears the non-inferiority margin, and it reads a request in 0.85 s at p95. The writer is not adopted: Qwen3.5-2B shows its own text in 5.9% of explanations against 7.0% for the current writer (difference -0.011 [-0.056, +0.033]). Under the rules, the new reader with the current writer replaces the small pipeline, at a p95 latency of 2.21 s and 5.99 GB of models. On these requests it remains 0.041 NDCG@10 [0.019, 0.064] below the large-model version (p = 0.006). A system with both new models was run but not scored: with the reader and writer servers loaded together the machine came under memory pressure, and the monitor stopped the session.

<!-- src: results/round_6/stage_c/adoption.csv; results/round_6/stage_c/adoption.json; results/round_6/stage_c/paired_tests.csv -->

**A selection lesson (exploratory).** Two selection sets ranked the two Qwen3.5-4B readers in opposite orders. The teacher-labelled development rows favoured the fine-tuned reader (0.966 against 0.904). The 90 development requests favoured the prompted one: `form_score5` 0.926 against 0.864, with an NDCG@10 gain over the current pipeline of 0.038 [0.016, 0.062] (p = 0.001), driven by interests (F1 0.873 against 0.566). The held-out requests, labelled independently of both, show the two level (Table 5). Teacher-labelled rows reward a model for copying the teacher's way of labelling, and requests used throughout development are not neutral either, so a choice between variants should rest on held-out data. This comparison was not pre-registered and does not change the decision.

<!-- src: results/round_6/stage_c/summary.csv; results/round_6/stage_c/paired_tests.csv; results/round_6/stage_b/reader_summary.csv; results/round_test/final/summary.csv; docs/iterations/round_6.md (Failures and surprises) -->

**Safety monitoring.** A pre-flight check precedes every model start, and a monitor samples power, temperature and memory every second. The monitor stopped the first fine-tuning probe, which raised GPU-wired memory by 17.0 GB in 11.5 s, three runs after short losses of mains power, a writer run whose swap had grown by 2.0 GB, and the two-server session above. Each stop ended the run by rule with a record of its cause, which is what the protocol was for; the author later relaxed the power and swap rules, and left the limits on memory pressure, wired memory and heat unchanged.

<!-- src: docs/iterations/round_6.md (Safety protocol; LoRA on the new bases; Writers; Decision; Failures and surprises); configs/local_models.yaml (safety:); results/round_6/training/probe_extractor_lora_r6_q35_4b_batch8_aborted.json -->

**Local judge.** A local Qwen3.5-4B was given the Claude judge's prompts and schemas. On relevance it graded 118 of the 120 blind-audit pairs: its quadratic-weighted kappa is 0.62 [0.49, 0.73] against the audit consensus and 0.58 [0.44, 0.70] against the Claude judge, below the pre-registered 0.70, while the Claude judge reaches 0.86 against the same consensus. On claim support it judged 54 of a sample of 300 explanations before the monitor stopped the run under memory pressure (the judge needs a context of 8,192 tokens): it agreed with the Claude judge on whether a text contains an unsupported claim in 69% of them [0.56, 0.81], with a kappa of 0.37, against required values of 0.85 and 0.60 and the Claude judge's own test-retest agreement of 93%. The local model grades a relevance pair in 0.8 s at no cloud cost, but it fails every check it reached, so under the pre-registered rule it is not fit to stand in for the paid judge. The re-grading of all cached relevance grades was not run, and the claim-support figures rest on a partial sample. <!-- src: results/round_6/stage_d/summary.csv (judge q35_4b, parts D1, D3 and decision; judge claude, parts D1 and D3); docs/iterations/round_6.md (Stage D); configs/local_models.yaml (decision: judge_fit_for_screening) -->

### 5.5 Local-context model study (RQ6)

The pipeline runs unchanged on the local-context dataset of Section 4.4. All systems were run once on the 90 local-language requests against the modelled catalogue and scored on one judged pool (Table 8). <!-- src: results/round_local/final/summary.csv; results/round_local/final/run_meta.json -->

Table 8: Local-context dataset (90 requests; 598 products). Each system run once, one judged pool. The dataset is modelled, so the numbers are expectations under its assumptions. "Viol." is violations@10, "reading" is `form_score5`, "own text" is the share of explanations showing the model's own text.

| System | NDCG@10 [95% CI] | Viol. | Reading | En / Singlish / Sinhala | Own text | Unsupported in own text | Median s |
|:--------------------------------------|:------------------------|------:|-------:|:----------------------|-------:|:------------------|------:|
| Keyword baseline | 0.282 [0.217, 0.351] | 33.7% | 0.539 | 0.768 / 0.529 / 0.400 | - | - | 0.00 |
| Rules + template | 0.336 [0.272, 0.402] | 54.6% | 0.539 | 0.768 / 0.529 / 0.400 | - | - | 0.01 |
| Small-model pipeline as built | 0.447 [0.372, 0.522] | 36.8% | 0.574 | 0.805 / 0.530 / 0.480 | 18.1% | 18.5% (54/292) | 1.37 |
| Small-model pipeline, reader retrained with Sinhala and Singlish rows | 0.491 [0.417, 0.568] | 17.0% | 0.691 | 0.757 / 0.682 / 0.660 | 18.1% | 15.6% (46/294) | 1.42 |
| Qwen3.5-4B fine-tuned reader + small writer | 0.556 [0.480, 0.628] | 13.8% | 0.665 | 0.819 / 0.607 / 0.640 | 14.8% | 20.0% (47/235) | 1.89 |
| Qwen3.5-4B reader, prompted (retrieval only) | 0.586 [0.515, 0.654] | 24.0% | 0.771 | 0.869 / 0.684 / 0.822 | - | - | 0.55 |
| Large-model version | 0.805 [0.761, 0.846] | 1.1% | 0.935 | 0.924 / 0.920 / 0.963 | 68.1% | 1.9% (20/1,052) | 5.79 |

<!-- src: results/round_local/final/summary.csv; results/round_local/final/per_query.csv (form_score5 by difficulty = request language); results/round_local/final/paired_tests.csv; results/round_local/final/explanations_summary.csv; results/round_local/final/explanations_eval.csv -->

The rule reader was written for English (Table 8), and keyword search on the message as typed returns nothing for 26 of the 90 requests.

<!-- src: results/round_local/final/per_query.csv; results/round_local/final/summary.csv (empty_results) -->

The small-model pipeline as built on the English data reads the local-language requests poorly: its `form_score5` is 0.574 overall, 0.805 on the English requests but 0.530 on Singlish and 0.480 on Sinhala script, and it reads the child's age correctly in 51% of the requests. It still ranks better than rules + template (NDCG@10 0.447 against 0.336), because dense retrieval partly bridges the languages.

<!-- src: results/round_local/final/summary.csv; results/round_local/final/per_query.csv -->

Retraining the reader with the 810 Sinhala and Singlish rows raises `form_score5` to 0.691 (+0.117 [+0.073, +0.160], p < 0.0001), with age read correctly in 81% of the requests and constraint violations falling from 36.8% to 17.0% of the top-10 products. The gain in NDCG@10, from 0.447 to 0.491, is not significant (+0.044 [-0.034, +0.123], p = 0.16): the interests, which drive the query, remain the weak field (F1 0.424), since the reader must turn Sinhala words into English topics. On the English requests of this set the retrained reader scores 0.757 against 0.805 for the original.

<!-- src: results/round_local/final/summary.csv; results/round_local/final/paired_tests.csv; results/round_local/final/per_query.csv -->

The newer 4B reader helps more. Fine-tuned (on English data only), it brings the pipeline to NDCG@10 0.556 (+0.109 [+0.029, +0.188], p = 0.005); prompted, it reaches 0.586 with the best interests among the local readers (F1 0.778), reading Sinhala script well (`form_score5` 0.822) but Singlish less well (0.684).

<!-- src: results/round_local/final/summary.csv; results/round_local/final/paired_tests.csv; results/round_local/final/per_query.csv -->

The large-model version is far ahead in this setting: NDCG@10 0.805, +0.358 [+0.275, +0.440], p < 0.0001 over the small pipeline as built, a much wider gap than on the English requests, at a cloud cost of $13.46 per 1,000 requests and a median latency of 5.79 s against 1.37 s.

<!-- src: results/round_local/final/summary.csv (llm_usd + expl_usd); results/round_local/final/paired_tests.csv -->

The claim checks transfer less well than the reader. With reviews in Singlish, English and Sinhala as evidence, the small writer's own text is shown in 18.1% of the explanations, and 54 of its 292 claims are unsupported (18.5%); over everything shown the rate is 4.1%, about four times the rate on the English data. The verifier is an English entailment model, so evidence in Singlish or Sinhala no longer constrains what passes. The large model's own text is shown in 68.1% of the explanations with 20 of 1,052 claims unsupported.

<!-- src: results/round_local/final/explanations_summary.csv; results/round_local/final/explanations_eval.csv; results/summary.md -->

## 6 Discussion

**What to run locally.** On unseen requests the small pipeline reaches NDCG@10 0.656, against 0.354 for keyword search and 0.536 for rules + template, with no cloud fee and a median latency of 1.56 s. With the fine-tuned 4B reader it reaches 0.689 at 2.08 s and 5.99 GB of models, and its difference from the cloud version is no longer significant. Explanations should come from the evidence template: no local writer had more than 8.1% of its own text shown on either English set, and at least 12% of the claims in that text were unsupported.

<!-- src: results/round_test/final/summary.csv; results/round_test/final/paired_tests.csv; results/round_test/final/explanations_summary.csv; results/round_test/final/explanations_eval.csv; results/round_6/stage_c/adoption.csv; results/round_6/stage_c/explanations_summary.csv; docs/iterations/round_6.md (Stage C table) -->

**What a cloud model is still worth paying for.** The cloud version costs $11.45 to $13.46 per 1,000 requests across the three sets, at median latencies of 4.17 to 5.79 s. It buys explanations in its own words (on held-out requests, shown in 67.2% of explanations with 2.6% of their claims unsupported), more accurate reading (`form_score5` 0.936 against 0.862 for the best local reader) and the local languages, where it reaches NDCG@10 0.805 against 0.447 to 0.586 for the local systems. A business can route by need: local reading and template explanations by default, and a cloud call where fluent explanations or local-language requests justify the fee.

<!-- src: results/summary.md; results/round_test/final/summary.csv (llm_usd + expl_usd); results/round_test/final/explanations_summary.csv; results/round_local/final/summary.csv (llm_usd + expl_usd) -->

**Honesty depends on the gates and on their language.** On both English sets a low pooled unsupported rate (1.0% development, 0.3% held-out) hides a writer whose own text is rarely shown and often unsupported: the verifier abstains, it does not select. With evidence in Singlish and Sinhala the English verifier lets more text through, and the pooled rate rises to 4.1%. Until a verifier reads those languages, the template alone is the safer default there.

<!-- src: results/summary.md; results/round_test/final/explanations_summary.csv; results/analysis/risk_coverage_summary.csv; results/round_local/final/explanations_summary.csv -->

**Rules, selection and held-out data.** The development-set tie between rules + template and the small pipeline became a difference of 0.119 NDCG@10 on held-out requests, and two selection sets ranked the two 4B readers in opposite orders while held-out data shows them level. Pre-registration fixed the decision in advance; the held-out set showed what it was worth.

<!-- src: results/round_test/final/paired_tests.csv; results/round_test/final/summary.csv; results/round_6/stage_c/summary.csv; results/round_6/stage_b/reader_summary.csv -->

**Adapting to the local context.** Under the assumptions of the model study, rewriting 810 training rows recovers reading and more than halves constraint violations, but the ranking gain is not significant, because interests must still be turned into English topics. A larger reader helps more, and neither approaches the cloud model.

<!-- src: results/round_local/final/summary.csv; results/round_local/final/paired_tests.csv -->

**Hardware limits.** The 4B reader with the small writer needs 5.99 GB of the machine's 24 GB, but separate servers for a new reader and a new writer together exceeded its memory headroom. A resource monitor with stop rules is a practical requirement for this class of machine.

<!-- src: docs/iterations/round_6.md (LoRA on the new bases; Decision); results/round_6/stage_c/adoption.csv -->

## 7 Limitations

No label in this study was produced by a human annotator; the only human check is the author's verification of 100 test forms with the labels visible (98 of 100 judged correct, Section 4.3). Requests, gold forms, relevance grades and claim judgments all come from LLMs, and the judge, the annotators, the teacher and the comparison system belong to one model family, so shared biases cannot be ruled out and the agreement statistics measure consistency under written guidelines, not agreement with people.

<!-- src: docs/data/evaluation_sets_card.md; docs/report/final_report.md (Section 9.3) -->

The development-set comparison carries selection bias, and the adoption test of Section 5.4 uses the development requests. On the held-out set each system was run once, and p-values are unadjusted. The non-significant difference between the 4B-reader pipeline and the large-model version on held-out requests is not evidence of equivalence.

<!-- src: docs/report/final_report.md (Section 9.3); docs/data/evaluation_sets_card.md; results/round_test/final/paired_tests.csv -->

The local-context dataset is a model study. Its product attributes, 480 of its products and all of its reviews are modelled, by a model of the same family as the judge, so results on it are expectations under its assumptions and say nothing about real customer demand.

<!-- src: docs/data/evaluation_sets_card.md (Local-context dataset) -->

In the local-model study the fine-tuned adapter deviates from the planned recipe, the second model of the fine-tuning shortlist and the 4B writer were not evaluated, the 9B reference could not be run, and the safety rules for power and swap were relaxed during the study. Whether a local model can replace the cloud judge is not yet answered. All timings come from one machine, and helpfulness and fluency were not measured.

<!-- src: docs/iterations/round_6.md; docs/report/final_report.md (Section 9.3) -->

## 8 Conclusion

Small businesses can cut LLM and token costs by running small specialised models on hardware they already have. On one machine with an Apple M5 Pro chip and 24 GB of unified memory, a fine-tuned reader with conventional retrieval ranks toys clearly better than keyword search and hand-written rules on unseen requests, at no cloud cost and a median latency of 1.56 s. With a 4B reader adopted under pre-registered rules, its ranking shows no significant difference from a cloud model's, at 2.08 s.

<!-- src: results/round_test/final/summary.csv; results/round_test/final/paired_tests.csv; results/round_6/stage_c/adoption.csv -->

The trust in what the pipeline shows does not come from the small writer. It comes from evidence grounding and abstention: on both English sets the template carries almost all explanations, and 12.4% and 13.2% of the claims in the small writer's own text are unsupported.

<!-- src: results/summary.md; results/round_test/final/explanations_summary.csv; results/round_test/final/explanations_eval.csv -->

The practical conclusion for a small business is plain. Run reading, retrieval, filtering and template explanations locally. Pay for a cloud model, at $11.45 to $13.46 per 1,000 requests and a median latency of 4.17 to 5.79 s, where explanations in fluent and supported text matter, and for requests in Singlish and Sinhala, where the modelled local study puts the cloud model far ahead and the English verifier no longer constrains the small writer's claims.

<!-- src: results/summary.md; results/round_test/final/summary.csv; results/round_local/final/summary.csv; results/round_local/final/explanations_summary.csv -->

Future work is the deployment itself: hosting the pipeline on a virtual machine behind an API, connecting a WhatsApp chatbot to it, replacing the modelled local data with the store's own data, and adding a reader and a verifier for the local languages.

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
