# AML Investigation Platform

An anti-money-laundering (AML) investigation workbench. **Classical machine learning** finds suspicious transactions, and a **retrieval-augmented (RAG) assistant** helps an investigator understand them, citing every claim and never inventing evidence.

Built on the public, synthetic [IBM Transactions for Anti-Money Laundering](https://github.com/IBM/AML-Data) dataset (HI-Small: about 5M transactions).

> **Results:** see [Results](#results). Every number there is produced by `python -m aml.pipeline` on the real dataset; nothing is hand-entered.

## Features

- **Detection:** Logistic Regression, Random Forest, XGBoost and Isolation Forest, compared on a strict **time-based** split with PR-AUC and precision/recall at a fixed alert budget. Ablations test whether SMOTE and graph features help.
- **Leakage-safe features:** 44 features in total. They cover amount, format and currency signals, plus past-only velocity (rolling windows that exclude the current transaction) and counterparty novelty. Graph features (degree, PageRank, cycle membership, flow-through) come from daily snapshots of the trailing 7-day network, strictly before each transaction's day.
- **Explainability:** SHAP reason codes stored with every alert, translated into plain English.
- **Investigation:** an alert queue, account profiles, an interactive 2-hop transaction network with cycle detection, and case management (open, review, escalate, close).
- **RAG assistant:** a local LLM (Ollama, free) answers questions using:
  - exact **SQL evidence tools** for transactions, accounts, alerts and network analysis. Records are never embedded or guessed.
  - **semantic search** (sentence-transformers + ChromaDB) over typology guidance, investigation procedures, an auto-generated model card and clearly-labelled synthetic case notes.
  - **numbered, typed evidence** (`RECORD`, `PREDICTION`, `ANALYSIS`, `DOCUMENT`, `SYNTHETIC`), with mandatory `[E#]` citations.
  - **automatic answer checks** that flag citations to non-existent evidence, numbers that appear nowhere in the evidence, and claims that laundering is "proven".
- **Reports:** one-click structured case reports in Markdown, separating facts, predictions and AI-written text.
- **Evaluation of the RAG layer:** retrieval hit@k and MRR on a labelled question set, plus citation validity, hallucinated-number rate and over-claiming on real alerts, including adversarial "is this person guilty?" prompts.

## Architecture

```
            IBM AML CSV + Patterns.txt
                       │  aml.data.load (Polars, COPY)
                       ▼
 ┌──────────────── PostgreSQL ────────────────┐
 │ transactions · laundering_patterns          │
 │ txn_scores · alerts(SHAP reasons) · cases   │
 └─────▲──────────────────────────▲────────────┘
       │ aml.models.score          │ SQL evidence tools
 features (Polars + scipy graph)    │
 → LR / RF / XGBoost / IForest      │        ChromaDB ◄─ knowledge/ + model card
 → SHAP                             │           ▲         + SYNTHETIC case notes
                                    │           │ semantic search
                              ┌─────┴───────────┴─────┐
                              │  RAG assistant         │── Ollama (local LLM)
                              │  evidence → prompt →   │
                              │  answer → checks       │
                              └──────────▲─────────────┘
                                         │
                  FastAPI  (/alerts /accounts /network /cases /assistant /report)
                                         │
                               Streamlit dashboard
```

## Quick start (Windows)

Full guide: [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md).

```powershell
copy .env.example .env
docker compose up -d db                    # Postgres
python -m venv .venv; .venv\Scripts\activate
pip install -e ".[ml,rag,ui,dev]"
# put HI-Small_Trans.csv and HI-Small_Patterns.txt in data\raw  (see data/README.md)
python -m aml.pipeline                     # load → features → train → score → index → eval
ollama pull llama3.2:3b                    # local LLM for the assistant
uvicorn api.main:app                       # http://localhost:8000/docs
streamlit run ui/app.py                    # http://localhost:8501
python -m aml.rag.evaluate --assistant 20  # assistant faithfulness eval (needs Ollama)
```

To smoke-test without the real data, run `python -m aml.pipeline --sample`. It uses a tiny generated sample, and its metrics are meaningless.

## Results

_Fill in from `artifacts/metrics.md` and `artifacts/rag_eval.json` after running the pipeline on HI-Small. Report the real numbers, including weak ones._

## Design decisions

| Decision | Why |
|---|---|
| AML on IBM AMLworld instead of credit-card or PaySim data | Has accounts, networks and labelled typologies to investigate. The credit-card set is anonymised PCA features, and PaySim's balance columns leak the label. |
| Time-based split, threshold picked on validation | A random split trains on the future and inflates results. |
| PR-AUC and precision@budget instead of accuracy | With roughly 0.1% positives, "always say no" is 99.9% accurate. |
| Graph features from daily trailing snapshots | Every row sees a graph built only from earlier days, the same way in train and test. A first version used one training-period graph; the model without graph features then won, revealing the mismatch. |
| Records via SQL tools, not embeddings | Embedding millions of numeric rows retrieves poorly. Exact lookups are faster and verifiable. |
| Own RAG code instead of LangChain | About 300 lines that are fully understood and testable. Easy to swap in a framework later. |
| Small local LLM (3B, Ollama) | Free, private, runs on a 4 GB laptop GPU. The guardrails matter more than model size. |
| Ground-truth labels hidden from the assistant | Only shown in an "evaluation only" panel, so the assistant can't cheat. |

## Repository layout

```
src/aml/
  data/        CSV reader, patterns parser, Postgres loader, synthetic sample generator
  features/    tabular + velocity (past-only) + graph features, plain-English descriptions
  models/      time split, training & comparison, metrics, SHAP, scoring
  rag/         evidence types, embeddings, ingest, retrieval, SQL tools, assistant, report, eval
  network.py   2-hop ego network + cycle detection (NetworkX)
  pipeline.py  one command for the whole pipeline
api/           FastAPI
ui/            Streamlit
knowledge/     typology and procedure documents for retrieval
eval/          labelled retrieval questions
tests/         unit tests + end-to-end test (CI runs it against Postgres)
docs/          setup guide, WALKTHROUGH.md (study guide)
```

## Limitations

- The data is synthetic. Performance on real bank data would differ.
- Graph snapshots are daily, so same-day structure is only captured by velocity features.
- The answer checks are heuristics: they catch invented numbers and citations, but not every unsupported sentence.
- A 3B model sometimes ignores instructions. The checks surface this as warnings rather than hiding it.

## Responsible use

All data is synthetic. Model outputs are risk indicators for human review, not findings of wrongdoing.
