# Architecture diagrams

Twelve diagrams. The first six give the high-level view of the project: the business problem, how the data was engineered, how the small models were
trained and selected, how one WhatsApp message is answered, where the system will be hosted, and how it was evaluated.
Each diagram is a 16:9 vector file (`.svg`) with a 3200 x 1800 image (`.png`) for slides and documents.

**Colour code (the same in the report and the slides)**

| Colour | Meaning |
|---|---|
| Teal, solid outline | Implemented and evaluated in this project |
| Amber, dashed outline, "Future work" tag | Target deployment - future work |
| Navy | Headings and the selected or proposed system |

## 1. The business problem and the solution

[![The business problem and the solution](01_business_problem_and_solution.png)](01_business_problem_and_solution.svg)

A small toy store (Lamaa World, Sri Lanka) answers parents on WhatsApp in Sinhala, Singlish and English. Manual
replies are slow and a paid large-model API charges per token and sends customer messages outside the business. The
solution is a small-language-model recommender on the store's own hardware: it reads the request, retrieves from the
catalogue, explains with review evidence and falls back safely.
*Implemented:* the four-step recommender. *Future work:* the WhatsApp connection.

## 2. Data engineering pipeline

[![Data engineering pipeline](02_data_engineering_pipeline.png)](02_data_engineering_pipeline.svg)

Two datasets go through the same six stages (ingest, clean, enrich, filter and assemble, split / freeze / EDA,
index) and end in one schema: the public Amazon Reviews'23 Toys & Games benchmark and the Lamaa World local dataset
(WhatsApp conversation exports and the store catalogue). The counts on the diagram are read from
`data/amazon/processed/stats.json`, `data/local/processed/stats.json` and `data/local/corpus_stats.json`.
*Implemented:* every stage, for both datasets.

## 3. Model training and fine-tuning pipeline

[![Model training and fine-tuning pipeline](03_model_training_and_finetuning_pipeline.png)](03_model_training_and_finetuning_pipeline.svg)

From training data (templates, paraphrasing, teacher distillation, relabelling, Sinhala and Singlish rows) through
LoRA fine-tuning of the request reader, model selection under pre-registered decision rules and a quantisation check,
to validation on three request sets and the selected models packaged for serving.
*Implemented:* every stage.

## 4. Inference pipeline for a WhatsApp message

[![Inference pipeline for a WhatsApp message](04_whatsapp_inference_pipeline.png)](04_whatsapp_inference_pipeline.svg)

One parent request, end to end: request reader (preference form), hybrid retrieval with hard filters, evidence
selection, explanation writer, three checks on every reason, and a safe reply. The example message is invented for
the diagram.
*Implemented:* steps 1 to 6. *Future work:* the WhatsApp message and reply ends.

## 5. Target deployment: AWS EC2, vLLM on CPU, n8n and WhatsApp

[![Target deployment](05_deployment_aws_vllm_n8n.png)](05_deployment_aws_vllm_n8n.svg)

The validated pipeline behind a REST API on an AWS EC2 CPU instance, with the fine-tuned reader and the writer served
by vLLM on CPU, connected to the store's WhatsApp Business number through an n8n workflow (webhook, session, API
call, reply formatting, human hand-off), with catalogue sync from the store's inventory system.
*Implemented:* the recommendation pipeline, the fine-tuned reader, the writer, the retrieval indexes and the claim
verifier. *Future work:* EC2 hosting, vLLM serving, the REST API, n8n, the WhatsApp webhook, catalogue sync and
monitoring. Benchmark hardware used in this project: Apple M5 Pro, 24 GB unified memory, llama.cpp and MLX.

## 6. Evaluation methodology

[![Evaluation methodology](06_evaluation_methodology.png)](06_evaluation_methodology.svg)

Three evaluation sets, four systems (keyword baseline, rules pipeline, small-model pipeline, large-model reference),
the metrics (reading the request, ranking quality, grounded explanations, speed and cost), the judge with its human
audit, the statistics, and the pre-registered decision rules.
*Implemented:* all of it.

## 7 to 15. The working system, the process and the vision (final report and presentation)

| Diagram | What it shows |
|---|---|
| [`07_working_chat_system`](07_working_chat_system.png) | The working chat assistant: web page, chat service with the dialogue manager, model server, and what runs on the benchmark hardware |
| [`08_message_workflow`](08_message_workflow.png) | How one message becomes a reply: rules decide the route, small models read and write, checks repair |
| [`10_end_to_end_process`](10_end_to_end_process.png) | The whole process: data sources, data engineering, training data, fine-tuning, evaluation, hosting and the chat reply |
| [`12_staged_plan`](12_staged_plan.png) | From this project to deployment: a staged plan with a criterion for each stage |
| [`14_whatsapp_data_engineering`](14_whatsapp_data_engineering.png) | From WhatsApp chat exports to the local-context dataset, and the aspects that were modelled |
| [`15_vision_all_channels_n8n`](15_vision_all_channels_n8n.png) | The vision: every online and in-store channel connected to one assistant through an n8n workflow hub |
