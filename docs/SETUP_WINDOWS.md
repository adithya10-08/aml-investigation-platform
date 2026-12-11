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

## 4. Get the data and load it

Follow [data/README.md](../data/README.md), then:

```powershell
python -m aml.data.load --sample 500000   # fast first try
python -m aml.data.load                   # full HI-Small (~5M rows, a few minutes)
```

## 5. Run the app

```powershell
uvicorn api.main:app --reload      # http://localhost:8000/docs
streamlit run ui/app.py            # http://localhost:8501 (second terminal)
```

Or everything in Docker: `docker compose up --build`.

## 6. Ollama (Phase 6 only)

The RTX 2050 has 4 GB of VRAM. A 3B model at 4-bit quantisation fits:

```powershell
ollama pull llama3.2:3b
ollama run llama3.2:3b "Say hello"
```

## 7. Check everything

```powershell
ruff check .
pytest -q
```

## Hardware notes

- 16 GB RAM is enough for the full HI-Small dataset with Polars. Close browsers when training.
- XGBoost can use your GPU (`device="cuda"`), but CPU is fine for this dataset size.
