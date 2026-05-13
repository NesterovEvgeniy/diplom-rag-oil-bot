from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    telegram_bot_token: str = Field(default="", validation_alias="TELEGRAM_BOT_TOKEN")
    telegram_parse_mode: str = Field(default="html", validation_alias="TELEGRAM_PARSE_MODE")
    telegram_request_timeout: int = Field(default=30, validation_alias="TELEGRAM_REQUEST_TIMEOUT")

    llm_base_url: str = Field(default="http://127.0.0.1:1234/v1", validation_alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="", validation_alias="LLM_API_KEY")
    llm_model: str = Field(default="qwen2.5-7b-instruct", validation_alias="LLM_MODEL")
    llm_timeout: int = Field(default=120, validation_alias="LLM_TIMEOUT")
    llm_temperature: float = Field(default=0.1, validation_alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=1024, validation_alias="LLM_MAX_TOKENS")

    question_normalization_enabled: bool = Field(
        default=True,
        validation_alias="QUESTION_NORMALIZATION_ENABLED",
    )
    question_validation_enabled: bool = Field(
        default=True,
        validation_alias="QUESTION_VALIDATION_ENABLED",
    )
    question_clarification_enabled: bool = Field(
        default=True,
        validation_alias="QUESTION_CLARIFICATION_ENABLED",
    )
    question_max_length: int = Field(default=1000, validation_alias="QUESTION_MAX_LENGTH")

    embed_base_url: str = Field(default="http://127.0.0.1:1234/v1", validation_alias="EMBED_BASE_URL")
    embed_api_key: str = Field(default="", validation_alias="EMBED_API_KEY")
    embed_model: str = Field(
        default="text-embedding-nomic-embed-text-v1.5",
        validation_alias="EMBED_MODEL",
    )
    embed_dim: int = Field(default=768, validation_alias="EMBED_DIM")
    embed_timeout: int = Field(default=60, validation_alias="EMBED_TIMEOUT")

    qdrant_url: str = Field(default="http://127.0.0.1:6333", validation_alias="QDRANT_URL")
    qdrant_api_key: str = Field(default="", validation_alias="QDRANT_API_KEY")
    qdrant_collection: str = Field(default="aroma_chunks", validation_alias="QDRANT_COLLECTION")
    qdrant_timeout: int = Field(default=30, validation_alias="QDRANT_TIMEOUT")

    rag_top_k_dense: int = Field(default=10, validation_alias="RAG_TOP_K_DENSE")
    rag_top_k_bm25: int = Field(default=10, validation_alias="RAG_TOP_K_BM25")
    rag_top_k_final: int = Field(default=5, validation_alias="RAG_TOP_K_FINAL")
    rag_min_score: float = Field(default=0.2, validation_alias="RAG_MIN_SCORE")
    rag_context_max_chars: int = Field(default=8000, validation_alias="RAG_CONTEXT_MAX_CHARS")
    rag_fusion_method: str = Field(default="rrf", validation_alias="RAG_FUSION_METHOD")
    rag_rrf_k: int = Field(default=60, validation_alias="RAG_RRF_K")
    rag_dense_weight: float = Field(default=1.0, validation_alias="RAG_DENSE_WEIGHT")
    rag_bm25_weight: float = Field(default=1.0, validation_alias="RAG_BM25_WEIGHT")
    rag_default_corpus: str = Field(default="experimental", validation_alias="RAG_DEFAULT_CORPUS")
    strict_citations: bool = Field(default=True, validation_alias="STRICT_CITATIONS")

    chunk_size_chars: int = Field(default=1000, validation_alias="CHUNK_SIZE_CHARS")
    chunk_overlap_chars: int = Field(default=150, validation_alias="CHUNK_OVERLAP_CHARS")
    chunk_min_chars: int = Field(default=150, validation_alias="CHUNK_MIN_CHARS")

    s3_endpoint: str = Field(
        default="https://storage.yandexcloud.net",
        validation_alias="S3_ENDPOINT",
    )
    s3_access_key: str = Field(default="", validation_alias="S3_ACCESS_KEY")
    s3_secret_key: str = Field(default="", validation_alias="S3_SECRET_KEY")
    s3_region: str = Field(default="ru-central1", validation_alias="S3_REGION")
    s3_bucket_sources: str = Field(default="", validation_alias="S3_BUCKET_SOURCES")
    s3_public_base_url: str = Field(default="", validation_alias="S3_PUBLIC_BASE_URL")
    s3_force_path_style: bool = Field(default=False, validation_alias="S3_FORCE_PATH_STYLE")
    s3_presign_expires_seconds: int = Field(
        default=86400,
        validation_alias="S3_PRESIGN_EXPIRES_SECONDS",
    )
    s3_sources_prefix: str = Field(default="sources/raw", validation_alias="S3_SOURCES_PREFIX")

    viewer_base_url: str = Field(default="http://127.0.0.1:8000", validation_alias="VIEWER_BASE_URL")
    source_viewer_base_url: str = Field(
        default="http://127.0.0.1:8000",
        validation_alias="SOURCE_VIEWER_BASE_URL",
    )
    viewer_static_dir: str = Field(default="src/web/static", validation_alias="VIEWER_STATIC_DIR")

    sqlite_db_path: str = Field(
        default="data/runtime/runtime.sqlite3",
        validation_alias="SQLITE_DB_PATH",
    )
    log_level: str = Field(default="info", validation_alias="LOG_LEVEL")
    log_jsonl_export_dir: str = Field(
        default="data/runtime/exports",
        validation_alias="LOG_JSONL_EXPORT_DIR",
    )

    runtime_mode: str = Field(default="dev", validation_alias="RUNTIME_MODE")
    debug: bool = Field(default=False, validation_alias="DEBUG")

    @field_validator("telegram_parse_mode", "log_level", "runtime_mode", mode="before")
    @classmethod
    def normalize_lowercase(cls, value: str) -> str:
        return str(value).strip().lower()

    @field_validator(
        "question_normalization_enabled",
        "question_validation_enabled",
        "question_clarification_enabled",
        "strict_citations",
        "s3_force_path_style",
        "debug",
        mode="before",
    )
    @classmethod
    def normalize_bool(cls, value: bool | int | str) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value != 0
        normalized = str(value).strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off", ""}:
            return False
        return False

    @field_validator("rag_fusion_method", mode="before")
    @classmethod
    def validate_fusion_method(cls, value: str) -> str:
        method = str(value).strip().lower()
        if method != "rrf":
            raise ValueError("rag_fusion_method must be 'rrf'")
        return method

    @field_validator("rag_default_corpus", mode="before")
    @classmethod
    def normalize_rag_default_corpus(cls, value: str) -> str:
        corpus = str(value or "").strip().lower()
        if corpus not in {"", "test", "experimental", "extended", "all"}:
            raise ValueError("rag_default_corpus must be test, experimental, extended, all or empty")
        return corpus

    @field_validator(
        "telegram_request_timeout",
        "llm_timeout",
        "llm_max_tokens",
        "question_max_length",
        "embed_dim",
        "embed_timeout",
        "qdrant_timeout",
        "rag_top_k_dense",
        "rag_top_k_bm25",
        "rag_top_k_final",
        "rag_rrf_k",
        "rag_context_max_chars",
        "chunk_size_chars",
        "chunk_overlap_chars",
        "chunk_min_chars",
        "s3_presign_expires_seconds",
    )
    @classmethod
    def validate_positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("value must be positive")
        return value

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> "Settings":
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be less than chunk_size_chars")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
