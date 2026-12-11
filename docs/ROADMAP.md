# Roadmap

Split of work: the scaffold, plumbing, API and UI wiring are prepared for you; **you write the core** (EDA, features, models, explainability, RAG). Each phase ends with a checkpoint.

| Phase | What | Who | Status |
|---|---|---|---|
| 0 | Repo, Docker, schema, loader, pattern parser, CI | scaffold | done |
| 1 | EDA notebook | **you** | next |
| 2 | Feature engineering (tabular + graph) | **you** | |
| 3 | Models, imbalance, time-based evaluation, tuning | **you** | |
| 4 | SHAP explanations + scoring into `alerts` | **you** | |
| 5 | Knowledge base + retrieval (ChromaDB) | **you** | |
| 6 | Investigation assistant (SQL tools + LLM + citations + guardrails) | **you** | |
| 7 | API endpoints: alerts, graph, cases, assistant, report | scaffold + you | |
| 8 | Streamlit dashboard | scaffold | |
| 9 | README results, architecture diagram, demo video, resume bullets | together | |

## Phase 1 task: EDA (`notebooks/01_eda.ipynb`)

**Goal:** understand the data before modelling. Answer each question with a number or a chart, and write one sentence of interpretation under each.

1. How many transactions, unique accounts, banks, currencies and payment formats?
2. What fraction is laundering? (This sets your baseline for PR-AUC.)
3. Laundering rate by payment format and by currency. Which formats are over-represented?
4. Amount distributions (log scale) for laundering vs normal.
5. Time range of the data. Transactions per day. Is laundering concentrated in particular periods? (This decides how we split train/test by time.)
6. Account activity: distribution of out-degree and in-degree. Do laundering accounts have more counterparties?
7. From `laundering_patterns`: count of each typology. How many laundering transactions are *not* in any pattern?
8. Any data quality issues: duplicates, self-transfers, `amount_paid != amount_received`?

Hints: query Postgres with `pd.read_sql` / `pl.read_database_uri`, or use DuckDB directly on the CSV for speed (`duckdb.sql("select ... from 'data/raw/HI-Small_Trans.csv'")`).

**Checkpoint:** commit the notebook with outputs, then tell me your three most surprising findings. We'll use them to design features in Phase 2.
