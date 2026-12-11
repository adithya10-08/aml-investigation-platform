# AML Investigation Platform

An anti-money-laundering (AML) investigation workbench that combines **classical machine learning** for detection with a **retrieval-augmented (RAG) investigation assistant** that explains alerts using cited evidence.

> Status: **Phase 0 (scaffold)**. Results and metrics will be added here only from real evaluation runs.

## What it does (target)

1. Scores transactions for laundering risk (Logistic Regression, Random Forest, XGBoost, Isolation Forest).
2. Explains each alert with SHAP reason codes.
3. Shows an account's transaction network and known laundering typologies (fan-in, fan-out, cycle, ...).
4. Lets an investigator ask questions; answers cite evidence tagged as `RECORD`, `PREDICTION`, `DOCUMENT` or `SYNTHETIC`, and never treat a model flag as proof.
5. Manages investigation cases and exports structured reports.

## Architecture

```
IBM AML CSV ─► loader (Polars) ─► PostgreSQL ◄─ FastAPI ◄─ Streamlit
                                     │             │
                     features + models (sklearn/XGBoost/SHAP)
                                                   │
                         RAG: SQL evidence tools + ChromaDB docs + local LLM (Ollama)
```

## Dataset

[IBM Transactions for Anti-Money Laundering](https://github.com/IBM/AML-Data) (synthetic, public; Altman et al., NeurIPS 2023). We use the `HI-Small` variant. See [data/README.md](data/README.md).

## Quick start (Windows)

See [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md) for the full guide.

```powershell
copy .env.example .env
docker compose up -d db              # Postgres with the schema
python -m venv .venv; .venv\Scripts\activate
pip install -e ".[ml,rag,ui,dev]"
python -m aml.data.load --sample 500000   # or no flag for the full dataset
uvicorn api.main:app --reload         # http://localhost:8000/docs
streamlit run ui/app.py               # http://localhost:8501
```

## Repository layout

```
src/aml/
  config.py          settings from .env
  db/                schema.sql, engine, init
  data/              CSV reader, patterns parser, Postgres loader
  features/          Phase 2  (tabular + graph features)
  models/            Phases 3-4 (training, evaluation, SHAP, scoring)
  rag/               Phases 5-6 (knowledge base, SQL tools, assistant, eval)
api/                 FastAPI app
ui/                  Streamlit dashboard
tests/               pytest
notebooks/           EDA and experiments
docs/                setup guide, roadmap
```

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md).

## Responsible use

All data is synthetic. Model outputs are risk indicators for human review, not findings of wrongdoing.
