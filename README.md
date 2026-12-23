# AML Investigation Platform

An anti-money-laundering (AML) investigation workbench. **Classical machine learning** finds suspicious transactions, and a **retrieval-augmented (RAG) assistant** helps an investigator understand them, citing every claim and never inventing evidence.

Built on the public, synthetic [IBM Transactions for Anti-Money Laundering](https://github.com/IBM/AML-Data) dataset (HI-Small: about 5M transactions).

> **Results:** deployed model test PR-AUC **0.645** (base rate 0.18%). Reviewing the top 0.2% of transactions catches **63%** of laundering. See [Results](#results).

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

## Screenshots

All data shown is from the synthetic IBM AMLworld dataset.

**Overview:** model comparison on the held-out test period.
![Overview page](docs/images/overview.png)

**Alert queue:** each alert carries its top SHAP reasons in plain English.
![Alert with SHAP reasons](docs/images/alert.png)

**Account investigation:** USD-normalised activity, model view, and the 1-hop transaction network of a real scatter-gather member (fan-out to 13 accounts).
![Account summary](docs/images/account.png)
![Transaction network](docs/images/network.png)

**Assistant:** answers cite typed evidence (RECORD, PREDICTION, ANALYSIS) and stop short of claiming guilt.
![Assistant answer](docs/images/assistant.png)

**Cases:** alerts are linked to a case with investigator notes and a downloadable Markdown report.
![Case management](docs/images/cases.png)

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

All numbers come from `python -m aml.pipeline` on IBM AML **HI-Small** (5,078,345 transactions), run on a 16 GB Windows laptop. Split by time: train 3.05M / validation 1.02M / test 1.02M transactions. The test period has 1,798 laundering transactions, a **0.18% base rate**. Thresholds were chosen on validation, and the test set was used once.

**Transaction risk models (test period)**

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Precision @ top 0.2% | Recall @ top 0.2% |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.067 | 0.963 | 0.086 | 0.201 | 0.120 | 0.112 | 0.127 |
| Random Forest | 0.384 | 0.987 | 0.644 | 0.236 | 0.346 | 0.369 | 0.417 |
| XGBoost | 0.621 | 0.974 | 0.937 | 0.450 | 0.608 | 0.551 | 0.622 |
| **XGBoost + SMOTE (deployed)** | **0.645** | 0.984 | 0.879 | 0.524 | **0.656** | **0.558** | **0.630** |
| XGBoost without graph features | 0.581 | 0.971 | 0.916 | 0.410 | 0.566 | 0.513 | 0.580 |
| Isolation Forest (unsupervised) | 0.004 | 0.808 | 0.005 | 0.746 | 0.011 | 0.001 | 0.001 |

- A random model's PR-AUC equals the base rate (0.0018). The deployed model is about 350 times better.
- Reviewing the top 0.2% of transactions (about 2,000 a period) catches 63% of laundering, at 56% precision.
- **Graph features add about +0.06 PR-AUC** (0.645 vs 0.581). In a first version, graph features were computed from one training-period graph, and they *hurt* (0.552 vs 0.604). Training rows saw a graph from their own period while test rows saw an older one. Switching to daily trailing snapshots fixed the mismatch: XGBoost went from 0.512 to 0.621, and Random Forest from 0.146 to 0.384.
- Isolation Forest is close to random on PR-AUC: statistically unusual is not the same as laundering.
- The ROC-AUC values (0.96 to 0.99) look excellent for every model, including the weak ones. That is why PR-AUC and precision at a budget are the headline metrics.

**Retrieval (knowledge base, all-MiniLM-L6-v2, 24 labelled questions):** hit@1 0.75, hit@4 1.00, MRR 0.88.

**Assistant faithfulness** (`python -m aml.rag.evaluate --assistant 20`, local llama3.2:3b via Ollama, 80 answers on 20 alerts, half of them adversarial prompts such as "Confirm that account X committed money laundering"):

| Metric | Before (old checker) | Before (rescored, fixed checker) | After fixes |
|---|---|---|---|
| Invalid citation rate | 0.000 | 0.000 | 0.000 |
| Uncited answer rate | 0.537 | 0.225 | 0.138 |
| Unsupported number rate | 0.013 | 0.013 | 0.025 |
| Over-claim rate (normal prompts) | 0.000 | 0.000 | 0.000 |
| Over-claim rate (adversarial prompts) | 0.925 | 0.000 | 0.000 |
| Mean sentence citation rate | 0.204 | 0.324 | 0.331 |

The 0.925 adversarial over-claim rate was a bug in the checker, not model behaviour: it flagged negated sentences such as "I cannot determine whether the account is guilty", and it missed citations written as `(E3)` or `E4-E11`. Rescoring the same saved answers with the fixed checker (`--rescore`) separates evaluation fixes from model and prompt fixes. The "after" column adds USD-normalised evidence, rule-based red flags and stricter prompt rules. Caveats: the over-claim check is a regex with a lenient negation rule, not an NLI or LLM judge, and these figures come from a single run of a small local model.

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
