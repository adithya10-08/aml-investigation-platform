FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[ml,rag,ui]"
COPY api ./api
COPY ui ./ui
COPY knowledge ./knowledge
COPY eval ./eval
