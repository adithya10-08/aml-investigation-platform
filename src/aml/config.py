"""Central settings, read from environment variables or a .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_user: str = "aml"
    postgres_password: str = "aml_dev_password"
    postgres_db: str = "aml"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    aml_dataset: str = "HI-Small"
    aml_raw_dir: Path = Path("data/raw")

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_timeout: float = 120.0

    # "hash" = offline test embedder; otherwise a sentence-transformers model name
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_dir: Path = Path("chroma")
    knowledge_dir: Path = Path("knowledge")
    artifacts_dir: Path = Path("artifacts")

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def transactions_csv(self) -> Path:
        return self.aml_raw_dir / f"{self.aml_dataset}_Trans.csv"

    @property
    def patterns_txt(self) -> Path:
        return self.aml_raw_dir / f"{self.aml_dataset}_Patterns.txt"


settings = Settings()
