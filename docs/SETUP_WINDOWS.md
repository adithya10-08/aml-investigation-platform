# Setup on Windows (16 GB RAM, RTX 2050)

## 1. Install tools

| Tool | Why | Link |
|---|---|---|
| Git | version control | <https://git-scm.com/download/win> |
| Python 3.12 (tick "Add to PATH") | everything | <https://www.python.org/downloads/> |
| Docker Desktop (WSL 2 backend) | Postgres, and later the full stack | <https://www.docker.com/products/docker-desktop/> |
| VS Code + Python extension | editor | <https://code.visualstudio.com/> |
| Ollama for Windows | local LLM on your GPU (Phase 6) | <https://ollama.com/download> |

Check in a new PowerShell window:

```powershell
git --version; python --version; docker --version
```

## 2. Clone and create the environment

```powershell
git clone https://github.com/adithya10-08/aml-investigation-platform.git
cd aml-investigation-platform
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[ml,rag,ui,dev]"
copy .env.example .env
```

If PowerShell blocks `activate`, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 3. Start Postgres

```powershell
docker compose up -d db
docker compose ps        # db should be "healthy"
```

The schema in `src/aml/db/schema.sql` is applied automatically the first time. If you change it later, run `python -m aml.db.init` (it uses `CREATE TABLE IF NOT EXISTS`), or reset with `docker compose down -v`.

## 4. Get the data

Follow [data/README.md](../data/README.md): put `HI-Small_Trans.csv` and `HI-Small_Patterns.txt` in `data\raw\`.

## 5. Run the pipeline (one command)

```powershell
python -m aml.pipeline
```

This creates the schema, loads about 5M transactions, builds features, trains and compares 6 models, scores the post-training period, writes alerts with SHAP reasons, indexes the knowledge base and evaluates retrieval. Expect roughly 20 to 60 minutes on a 16 GB laptop. Model training is the slowest part.

- Results: `artifacts\metrics.md` (models) and `artifacts\rag_eval.json` (retrieval).
- If a step fails, fix it and resume from that step: `python -m aml.pipeline --from-step train`.
- Faster first try: `python -m aml.pipeline --tune 0` skips hyperparameter search.
- GPU for XGBoost: `python -m aml.models.train --device cuda` (needs the CUDA build of XGBoost, which the default pip wheel on Windows includes).
- The first `ingest` run downloads the embedding model (about 90 MB) from Hugging Face.

## 6. Local LLM and the app

```powershell
ollama pull llama3.2:3b             # about 2 GB; fits the RTX 2050's 4 GB VRAM
uvicorn api.main:app                # terminal 1 -> http://localhost:8000/docs
streamlit run ui/app.py             # terminal 2 -> http://localhost:8501
python -m aml.rag.evaluate --assistant 20   # assistant faithfulness metrics
```

Without Ollama running, the assistant still works. It lists the evidence it found instead of writing an answer.

## 7. Check everything

```powershell
ruff check .
pytest -q
```

## Hardware notes

- 16 GB RAM is enough for the full HI-Small dataset with Polars. Close browsers when training.
- XGBoost can use your GPU (`device="cuda"`), but CPU is fine for this dataset size.
