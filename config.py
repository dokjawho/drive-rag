"""All settings come from environment variables or a .env file (see .env.example)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


INDEX_FORMAT = "1"  # bump when parsing or chunking code changes, to force a rebuild


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Google Drive
    drive_folder_id: str = ""  # required: the folder to sync (subfolders included)
    google_auth_mode: str = "auto"  # auto | service_account | oauth | adc
    google_service_account_file: Path = Path("secrets/service_account.json")
    google_oauth_client_file: Path = Path("secrets/credentials.json")
    google_oauth_token_file: Path = Path("secrets/token.json")
    drive_api_base: str = "https://www.googleapis.com/drive/v3"
    excluded_folders: str = "Restricted"  # comma separated; never downloaded or indexed
    archive_folders: str = "Archive"  # comma separated; indexed but hidden by default
    max_file_mb: int = 50
    download_concurrency: int = 4

    # Storage
    data_dir: Path = Path("data")

    # Chunking (tokens of the embedding model; MiniLM reads at most 256)
    chunk_max_tokens: int = 200
    chunk_min_tokens: int = 80
    chunk_overlap_tokens: int = 40
    ocr_enabled: bool = True

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 32

    # Retrieval
    top_k: int = 6
    min_dense_score: float = 0.30  # see "Retrieval" in the README

    # LLM: any OpenAI compatible endpoint. The default is a local Ollama.
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5-coder:7b"
    llm_api_key: str = "ollama"
    llm_timeout_s: float = 120

    # API
    api_key: str = ""  # if set, callers must send it as X-API-Key
    answer_cache_size: int = 256

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag.sqlite3"

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    @property
    def index_config(self) -> str:
        """Everything that shapes the stored chunks. A change means a full rebuild."""
        return "|".join(map(str, (
            INDEX_FORMAT, self.embedding_model, self.chunk_max_tokens, self.chunk_min_tokens,
            self.chunk_overlap_tokens, self.ocr_enabled,
        )))

    @staticmethod
    def _names(value: str) -> set[str]:
        return {v.strip().lower() for v in value.split(",") if v.strip()}

    @property
    def excluded_folder_names(self) -> set[str]:
        return self._names(self.excluded_folders)

    @property
    def archive_folder_names(self) -> set[str]:
        return self._names(self.archive_folders)


@lru_cache
def get_settings() -> Settings:
    return Settings()
