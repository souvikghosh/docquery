"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Central configuration for docquery."""

    # API keys
    anthropic_api_key: str = ""

    # ChromaDB
    chroma_persist_dir: str = "./data/chroma"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 50

    # Models
    embedding_model: str = "voyage-3"
    generation_model: str = "claude-sonnet-4-5-20250929"

    # Retrieval
    max_retrieval_results: int = 5

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
