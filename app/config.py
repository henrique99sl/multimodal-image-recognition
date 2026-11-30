"""Settings read from the .env file (or from environment variables / deploy secrets)."""
import logging
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Vision LLM
    vision_backend: str = "ollama"   # ollama (local) | gemini (cloud)
    vision_fallback: str = ""        # gemini | ollama | empty
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_min_interval: float = 6.0
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5vl:7b"
    ollama_timeout: float = 300
    vision_max_side: int = 1280

    # OCR
    ocr_backend: str = "auto"        # auto | apple | tesseract | none
    ocr_languages: str = "en-US"

    # Database (empty = no database)
    database_url: str = ""

    # Indexing (Phase 2; empty QDRANT_URL = search disabled)
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "multimodal_v2"
    index_on_ingest: bool = True

    # Reference knowledge base and RAG (Phase 3)
    kb_target: int = 100_000
    rag_reference_images: int = 2    # retrieved originals sent to the Vision LLM

    read_only: bool = False          # dry runs: PostgreSQL and Qdrant writes are refused

    # API protection
    admin_api_key: str = ""          # empty = write endpoints only from this computer
    rate_limit_per_minute: int = 20
    public_site: bool = False        # hides the API documentation
    trust_proxy: bool = False        # read the client IP from X-Forwarded-For

    # Storage
    keep_images: bool = False
    data_dir: Path = Path("data")
    save_json: bool = True
    max_images: int = 200

    # Sources
    hf_token: str = ""
    drive_folder_id: str = ""
    drive_recursive: bool = True
    google_credentials_file: Path = Path("secrets/credentials.json")
    google_token_file: Path = Path("secrets/token.json")

    # Validation
    min_side_px: int = 64
    max_file_mb: int = 20

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"

    @property
    def ocr_language_list(self) -> list[str]:
        return [x.strip() for x in self.ocr_languages.split(",") if x.strip()]

    @property
    def qdrant_enabled(self) -> bool:
        return bool(self.qdrant_url.strip())

    @property
    def db_enabled(self) -> bool:
        return bool(self.database_url.strip())


settings = Settings()


def quiet_http_logs() -> None:
    """Request logs include signed URLs and the account id: they must not reach public CI logs.
    A level is not enough, because huggingface_hub sets its own."""
    for name in ("httpx", "httpx2", "httpcore", "httpcore2"):  # huggingface_hub bundles "httpx2"
        logging.getLogger(name).disabled = True
