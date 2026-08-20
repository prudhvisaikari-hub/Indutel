from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


class Settings(BaseSettings):
    app_name: str = "InduIntel API"
    app_version: str = "1.0.0"

    # Admin credentials for JWT login (default for development)
    # PostgreSQL connection URL (override via .env)
    postgres_url: str = ""
    admin_username: str = "admin"
    # JWT secret for authentication (store in .env)
    jwt_secret: str = "supersecretkey"


    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    exports_dir: Path = Path("data/exports")

    qdrant_url: str = ":memory:"
    qdrant_collection: str = "product_documents"

    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # LLM provider settings — set these in .env
    llm_provider: str = "anthropic"
    llm_model: str = "claude-3-5-sonnet-20240620"
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    google_api_key: str = ""

    confidence_approval_threshold: float = 0.90

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()

for directory in (settings.raw_dir, settings.processed_dir, settings.exports_dir):
    directory.mkdir(parents=True, exist_ok=True)


