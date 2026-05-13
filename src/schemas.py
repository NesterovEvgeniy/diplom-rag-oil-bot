from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


RagAnswerStatus = Literal["success", "no_answer", "clarification_required", "error"]
ValidationStatus = Literal["valid", "clarification_required", "rejected", "error"]
FeedbackValue = Literal["useful", "not_useful"]


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DocumentMetadata(StrictBaseModel):
    doc_id: str
    source_filename: str
    display_title: str = ""
    corpus_name: str = ""
    sha256: str
    object_key: str = ""
    page_count: int = Field(ge=0)
    created_at: datetime = Field(default_factory=utc_now)


class PageText(StrictBaseModel):
    doc_id: str
    source_filename: str
    display_title: str = ""
    corpus_name: str = ""
    page: int = Field(ge=1)
    page_label: str = ""
    text: str
    sha256: str = ""
    object_key: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class Chunk(StrictBaseModel):
    chunk_id: str
    doc_id: str
    source_filename: str
    display_title: str = ""
    corpus_name: str = ""
    page: int = Field(ge=1)
    page_label: str = ""
    chunk_index: int = Field(ge=0)
    text: str
    text_hash: str = ""
    sha256: str = ""
    object_key: str = ""
    char_start: int = Field(default=0, ge=0)
    char_end: int = Field(default=0, ge=0)
    embedding_model: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class RetrievedChunk(StrictBaseModel):
    chunk_id: str
    doc_id: str
    source_filename: str
    display_title: str = ""
    corpus_name: str = ""
    page: int = Field(ge=1)
    page_label: str = ""
    text: str
    object_key: str = ""
    sha256: str = ""
    dense_score: float = 0.0
    bm25_score: float = 0.0
    final_score: float = 0.0
    rank: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RagContext(StrictBaseModel):
    question: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    context_text: str = ""
    context_chars: int = 0


class SourceLink(StrictBaseModel):
    doc_id: str
    source_filename: str
    display_title: str = ""
    corpus_name: str = ""
    page: int = Field(ge=1)
    page_label: str = ""
    chunk_id: str = ""
    object_key: str = ""
    viewer_url: str


class Citation(StrictBaseModel):
    source_index: int = Field(ge=1, le=3)
    doc_id: str
    source_filename: str
    display_title: str = ""
    corpus_name: str = ""
    page: int = Field(ge=1)
    page_label: str = ""
    chunk_id: str = ""
    object_key: str = ""
    viewer_url: str = ""


class RagAnswer(StrictBaseModel):
    status: RagAnswerStatus
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    sources: list[SourceLink] = Field(default_factory=list)
    original_question: str = ""
    normalized_question: str = ""
    request_id: str = ""
    error_message_safe: str = ""


class QuestionProcessingResult(StrictBaseModel):
    original_question: str
    normalized_question: str = ""
    normalized_question_changed: bool = False
    status: ValidationStatus
    reason: str = ""
    clarification_question: str = ""


class ValidationResult(StrictBaseModel):
    status: ValidationStatus
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class RequestLog(StrictBaseModel):
    request_id: str
    telegram_user_id: int | None = None
    chat_id: int | None = None
    timestamp: datetime = Field(default_factory=utc_now)
    original_question: str = ""
    normalized_question: str = ""
    normalized_question_changed: bool = False
    validation_result: str = ""
    validation_reason: str = ""
    status: RagAnswerStatus
    clarification_question: str = ""
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    llm_answer: str = ""
    final_answer: str = ""
    context_chars: int = 0
    llm_model: str = ""
    embedding_model: str = ""
    retrieval_config: dict[str, Any] = Field(default_factory=dict)
    top_k_dense: int = 0
    top_k_bm25: int = 0
    top_k_final: int = 0
    strict_citations: bool = True
    retrieval_time: float = 0.0
    generation_time: float = 0.0
    total_time: float = 0.0
    token_usage: dict[str, Any] = Field(default_factory=dict)
    error_type: str = ""
    error_message_safe: str = ""
    feedback: str = ""


class UserFeedback(StrictBaseModel):
    request_id: str
    telegram_user_id: int | None = None
    chat_id: int | None = None
    feedback: FeedbackValue
    created_at: datetime = Field(default_factory=utc_now)


__all__ = [
    "Citation",
    "Chunk",
    "DocumentMetadata",
    "FeedbackValue",
    "PageText",
    "QuestionProcessingResult",
    "RagAnswer",
    "RagAnswerStatus",
    "RagContext",
    "RequestLog",
    "RetrievedChunk",
    "SourceLink",
    "StrictBaseModel",
    "UserFeedback",
    "ValidationResult",
    "ValidationStatus",
    "utc_now",
]
