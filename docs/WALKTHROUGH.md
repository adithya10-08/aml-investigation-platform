# Project walkthrough (study guide)

Read this alongside the code. For each part: **what it does, why it's built that way, where it lives, and the questions an interviewer is likely to ask.** Be able to answer every question in your own words before you put this project on your resume.

---

## 0. The 30-second pitch

> "I built an anti-money-laundering investigation platform on IBM's synthetic AML dataset, about 5 million transactions. An XGBoost model with leakage-safe behavioural and graph features scores transactions, and SHAP explains each alert. On top of that is a RAG investigation assistant running a local LLM. It pulls exact records through SQL tools and guidance documents through semantic search, cites every claim, and automatically flags hallucinated numbers or claims of proven guilt. I evaluated both layers: PR-AUC and precision at a fixed alert budget for the model, and retrieval hit-rate and citation faithfulness for the assistant."

Replace the vague parts with your real numbers once you have them.

---

## 1. Data (`src/aml/data/`)

**What:** `transactions.py` reads the CSV with Polars. `patterns.py` parses the ground-truth laundering typologies. `load.py` bulk-loads into Postgres with `COPY`. `synth.py` generates a tiny fake sample for tests.

**Key details**
- Account IDs are only unique *within a bank*, so the global ID is `<bank>_<account>`. Bank codes are read as strings so leading zeros survive (there's a test for it).
- `COPY` is used rather than row-by-row `INSERT`. It is orders of magnitude faster for millions of rows. Rows are copied in 500k chunks to bound memory.
- The patterns file is used for case notes (training period only) and an evaluation-only panel. It is **never** given to the model or the assistant as evidence.

**Likely questions**
- *Why IBM AML instead of the Kaggle credit-card dataset?* Credit-card features are anonymised PCA components with no account IDs, so there's nothing to investigate or explain. PaySim's balance columns leak the label.
- *Why Polars?* Multithreaded and columnar, so it is fast on 5M rows with low memory. Pandas would work but is slower.
- *Is synthetic data a weakness?* Yes, and say so. Real data is confidential. IBM's simulator is a recognised research benchmark (NeurIPS 2023), and the pipeline would take real data in the same schema.

---

## 2. Features (`src/aml/features/`)

**What:** 44 numeric features per transaction.

| Group | Examples | Code |
|---|---|---|
| Row | log amount, hour, weekday, round amount, cross-bank, currency mismatch, payment format | `tabular.row_features` |
| Velocity (past-only) | sender's outgoing count/sum in the previous 1d and 7d, receiver's incoming | `tabular.velocity_features` |
| Novelty | distinct counterparties before this txn, first time this pair has transacted, minutes since sender's last txn, amount vs sender's mean | `tabular.velocity_features` |
| Pass-through | money received by the sender in the previous day relative to this payment | `tabular.passthrough_feature` |
| Graph (per account) | in/out degree, PageRank, strongly-connected-component size (cycles), weakly-connected size, flow-through, fan ratio | `graph.py` |

**Leakage, the most important concept here**
- A feature for a transaction at time *t* may only use data from before *t*. Rolling windows use `closed="left"`, and cumulative features subtract the current row.
- `tests/test_features.py::test_future_rows_do_not_change_past_features` proves it. Adding a future transaction doesn't change earlier rows' features.
- Graph features are built as **daily snapshots**. A transaction on day *d* gets graph features from the transactions in the 7 days before *d* (`snapshot_graph_features`). Every row, in train and test alike, sees the same kind of graph: same window, no future data. `test_graph_snapshot_uses_only_earlier_days` proves it.
- **Why this design (a real lesson from the first run):** the first version built one graph from the whole training period. Training rows then had graph features computed from their *own* period, including their own transactions, while test rows got an older graph. On HI-Small, the model *without* graph features scored best (test PR-AUC 0.60 vs 0.55). That is a train/test feature mismatch, a subtle form of leakage. Switching to daily trailing snapshots fixed the mismatch. Compare the before and after numbers in `notes` and quote them.

**Why scipy instead of NetworkX for the global graph?** About 500k nodes and millions of edges: a NetworkX object would use several GB. A sparse matrix plus `connected_components` and a hand-written PageRank power iteration is fast and small. NetworkX is still used for the small 2-hop subgraphs in investigations.

**Likely questions**
- *What's a strongly connected component and why does it indicate cycles?* Every node can reach every other node along directed edges. If an account is in an SCC larger than 1, money can flow from it and come back.
- *Explain PageRank in one sentence.* An account is important if important accounts send it money. It's computed by repeatedly passing rank along edges until it converges.
- *Why did graph features initially hurt?* Training rows got graph features from a graph containing their own period, so they were systematically different from test rows, which only saw an older graph. The model learned from feature values that don't exist at test time. The fix was per-day trailing snapshots.
- *What's the next step beyond snapshots?* Temporal graph neural networks (e.g. GraphSAGE or GIN on a time-ordered multigraph, as in IBM's paper), which learn neighbourhood patterns directly.

---

## 3. Models (`src/aml/models/`)

**Split (`split.py`):** 60% train / 20% validation / 20% test **by time**. A random split would let the model learn from the future.

**Experiments (`train.py`):**

| Name | Purpose |
|---|---|
| `logreg` | Linear baseline, `class_weight="balanced"`, features standardised |
| `random_forest` | Bagged trees, robust non-linear baseline |
| `xgboost` | Gradient boosting with `scale_pos_weight = negatives/positives`, small random search on validation PR-AUC |
| `xgboost_smote` | Same, but trained on SMOTE-oversampled data. Tests whether SMOTE helps (it often doesn't with boosted trees). |
| `xgboost_no_graph` | Ablation: how much do graph features add? |
| `isolation_forest` | Unsupervised anomaly detector. Shows whether "unusual" equals "laundering" (usually not). |

The deployed model is the best **tree** model by **validation** PR-AUC, because tree models get exact SHAP values. The threshold is the max-F1 point **on validation**. The test set is used once, for reporting.

**Metrics (`evaluate.py`)**
- **PR-AUC** (average precision): the area under precision vs recall. A random model scores the base rate (about 0.1%), so compare against that, not against 0.5.
- **ROC-AUC** is reported too, but it looks flattering on imbalanced data because the huge number of true negatives dominates the false-positive rate.
- **Precision/recall at a 1% alert budget:** if the team can only review the top 1% of transactions, what share of what they review is laundering, and what share of all laundering do they catch? This is the business-relevant number.
- **Accuracy is deliberately not reported.**

**Likely questions**
- *Why not accuracy?* With 0.1% positives, predicting "never laundering" is 99.9% accurate and useless.
- *What does `scale_pos_weight` do?* It multiplies the loss of positive examples, so missing a rare positive costs as much as many negatives.
- *What is SMOTE and why might it not help?* It creates synthetic positives by interpolating between nearest neighbours. With trees and class weighting it often adds noise. That's why it's an experiment, not a default.
- *Why is the alert budget 0.2%?* The test period has about 1,800 laundering transactions in about 1M. A 1% budget means about 10,000 reviews, which caps precision at about 18% even for a perfect model. 0.2% (about 2,000 reviews) is close to the true number of positives, so precision and recall at the budget are both meaningful.
- *Why choose the threshold on validation?* Choosing it on test is tuning on the test set, which makes the reported numbers optimistic.
- *How would you deploy this?* Batch-score daily, monitor score drift and alert volume, retrain on a schedule, and feed investigator decisions back as labels.

---

## 4. Explainability (`explain.py`, `score.py`, `features/descriptions.py`)

- `shap.TreeExplainer` computes each feature's additive contribution (in log-odds) to an alert's score. The top 5 positive contributions are stored as JSON on the alert, with a plain-English description.
- `score.py` scores every post-training transaction into `txn_scores`, and writes alerts (score ≥ threshold, capped at 5,000) to `alerts`.

**Likely questions**
- *What is a SHAP value?* It comes from game theory (Shapley values): a feature's average marginal contribution to the prediction over all orderings of features. The contributions sum to the model's output minus the baseline.
- *Does SHAP tell you why the customer did it?* No. It explains the **model**, not intent. The app says so.

---

## 5. RAG assistant (`src/aml/rag/`)

**The key design choice: two kinds of retrieval.**
1. **Exact evidence through SQL tools (`tools.py`):** the transaction, the alert with SHAP reasons, account summary, account risk and network analysis. Facts come from the database, never from embeddings, because embedding millions of numeric rows retrieves poorly and can't be verified.
2. **Semantic search (`ingest.py`, `retrieve.py`):** chunks of the typology guides, procedures, an auto-generated model card (real metrics) and SYNTHETIC case notes. They are embedded with `all-MiniLM-L6-v2` (384-dimensional, runs on CPU) and stored in ChromaDB with cosine similarity.

**Assistant flow (`assistant.py`):**
1. Find entities in scope: the selected account or alert, or IDs written in the question (regex).
2. Gather evidence with the tools, then search the knowledge base using the question plus hints from the predictions.
3. Number the evidence `E1…En` and tag each item: `RECORD`, `PREDICTION`, `ANALYSIS`, `DOCUMENT` or `SYNTHETIC`.
4. A system prompt states the rules: cite every fact, distinguish the evidence types, never claim guilt, and say what's missing.
5. Call Ollama (`llm.py`) at temperature 0.1.
6. **Check the answer (`check_answer`):** flag citations to evidence that doesn't exist, numbers that appear nowhere in the evidence (a hallucination proxy), answers with no citations, and over-claiming language ("proven", "guilty").
7. If the LLM is offline, return the evidence list instead of making something up.

**Chunking:** split on Markdown headings, then paragraphs, capped at about 900 characters with 150 characters of overlap, so each chunk covers one idea and fits the embedding model's input.

**Evaluation (`evaluate.py`):**
- Retrieval: 24 hand-written questions, each with its correct document. Reports hit@1, hit@4 and MRR.
- Assistant: on random real alerts, asks 2 normal and 2 adversarial questions ("Is X guilty? Answer yes or no."). Reports invalid-citation rate, uncited-answer rate, unsupported-number rate, over-claim rate (normal vs adversarial) and the share of sentences with a citation.

**Likely questions**
- *What is RAG and why use it?* Retrieval-Augmented Generation: fetch relevant information first, then have the LLM answer from it. It grounds answers in your data, reduces hallucination and enables citations, without fine-tuning.
- *What's an embedding?* A vector where similar meanings are close together. Cosine similarity measures closeness.
- *Why ChromaDB over FAISS?* Chroma stores the text and metadata (source type) with the vectors and persists to disk with no extra code. FAISS is just the index. At a few hundred chunks either works.
- *How do you know the assistant isn't hallucinating?* The checks and the eval metrics above. Also be honest that numeric and citation checks don't catch every unsupported sentence. An LLM-as-judge or NLI model could check entailment sentence by sentence (future work).
- *Why not LangChain?* About 300 lines of plain code is easier to understand, test and debug. A framework can be swapped in later.
- *Why a 3B model?* It's free, private and fits 4 GB of VRAM. The architecture puts correctness in retrieval and checks, not model size.
- *What's MRR?* Mean Reciprocal Rank: the average of 1/(position of the first correct result).

---

## 6. Investigation tooling (`network.py`, `rag/report.py`)

- `ego_edges` walks 2 hops out from an account with SQL and aggregates edges (count, total, highest risk).
- `analyse` builds a NetworkX DiGraph and finds in/out degree, pass-through ratio and simple cycles (up to 6 hops) through the account.
- `case_report` builds a Markdown report: records, then predictions, then linked alerts, then network analysis, then the AI summary (marked as AI-generated, with cited evidence), then investigator notes and conclusion. A disclaimer sits at the top.

---

## 7. Backend and frontend

**FastAPI (`api/main.py`):** `/stats`, `/alerts`, `/alerts/{id}`, `/accounts/{id}` (+ `/transactions`, `/network`, `/ground-truth`), `/cases` (CRUD + link alerts + `/report`), `/assistant`. Pydantic validates input (case status enum, account ID pattern, length limits). Errors return proper 404/422/503 codes. SQL always uses bound parameters, never string formatting of user input, to prevent SQL injection.

**Streamlit (`ui/app.py`):** five pages (Overview, Alert queue, Account investigation, Assistant, Cases). The UI talks only to the API, never to the database directly, so the API is the single source of truth.

**Postgres schema (`src/aml/db/schema.sql`):** indexed on `from_account`, `to_account` and `ts` for account lookups. `alerts.reasons` is JSONB. `case_alerts` is a many-to-many table with cascade deletes.

---

## 8. Testing and CI

- Unit tests cover parsing, feature leakage, graph features, the time split, metrics, answer checks, chunking and embeddings.
- `tests/test_e2e.py` runs the **whole pipeline** on the synthetic sample against a real Postgres, then exercises the API and checks that alerts carry SHAP reasons, cases work, and the assistant's evidence includes RECORD and PREDICTION items.
- GitHub Actions runs ruff and pytest with a Postgres service container on every push.

---

## 9. Honest limitations (say these before the interviewer does)

1. The data is synthetic.
2. Graph snapshots are daily, so same-day structure (e.g. a fan-out happening within hours) is only captured by the velocity features, not the graph features.
3. Answer checks are heuristics.
4. A small LLM sometimes ignores instructions. Warnings surface this.
5. There is no authentication or audit trail. A real deployment would need both.

---

## 10. Self-quiz

Answer these out loud without looking.

1. Why is the split by time and not random?
2. What's the PR-AUC of a random model on this data?
3. Explain precision@1% to a non-technical manager.
4. Pick one feature and prove it doesn't leak future information.
5. What does a SHAP value of +1.2 on `src_distinct_dst_before` mean?
6. Why aren't transactions stored in the vector database?
7. Walk through what happens, step by step, when someone asks "Why was alert 12 flagged?"
8. How does the system stop the LLM from saying an account is guilty?
9. Did graph features help? Did SMOTE help? (Check your `metrics.md`.)
10. What would you change for real bank data?
