# Notebooks (executed, with outputs)

| Notebook | What it shows |
|---|---|
| [`01_amazon_data_engineering.ipynb`](01_amazon_data_engineering.ipynb) | Amazon Reviews'23 Toys & Games: source files, cleaning rules, parsing, the filtering funnel, quality checks, final tables |
| [`02_amazon_eda.ipynb`](02_amazon_eda.ipynb) | exploratory analysis of the Amazon research dataset and the design decisions it led to |
| [`03_lamaa_data_engineering.ipynb`](03_lamaa_data_engineering.ipynb) | Lamaa World local-context dataset: conversation parsing and anonymisation, language profile, catalogue cleaning and enrichment, review table, schema alignment, quality checks |
| [`04_lamaa_eda.ipynb`](04_lamaa_eda.ipynb) | exploratory analysis of the local dataset and a comparison with the Amazon dataset |
| [`05_results_baseline_vs_improved.ipynb`](05_results_baseline_vs_improved.ipynb) | results: baseline against improved methods on the three request sets, reading accuracy, trust, latency and cost |

Notebooks 01 and 02 need the Amazon data (`scripts/data/run_all.sh`); notebooks 03 to 05 run from files in the repository.
