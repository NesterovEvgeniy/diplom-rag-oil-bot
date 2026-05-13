from __future__ import annotations

from time import perf_counter
from typing import Any

from src.observability.redaction import safe_error_message, safe_error_type
from src.schemas import RagAnswer, RequestLog
from src.settings import Settings, get_settings


def runtime_metadata_from_settings(settings: Settings) -> dict[str, Any]:
    return {
        "llm_model": settings.llm_model,
        "embedding_model": settings.embed_model,
        "retrieval_config": {
            "qdrant_collection": settings.qdrant_collection,
            "rag_fusion_method": settings.rag_fusion_method,
            "rag_min_score": settings.rag_min_score,
            "rag_context_max_chars": settings.rag_context_max_chars,
            "rag_default_corpus": settings.rag_default_corpus,
        },
        "top_k_dense": settings.rag_top_k_dense,
        "top_k_bm25": settings.rag_top_k_bm25,
        "top_k_final": settings.rag_top_k_final,
        "strict_citations": settings.strict_citations,
    }


def secret_values_from_settings(settings: Settings) -> list[str]:
    return [
        value
        for value in (
            settings.telegram_bot_token,
            settings.llm_api_key,
            settings.embed_api_key,
            settings.qdrant_api_key,
            settings.s3_access_key,
            settings.s3_secret_key,
        )
        if value
    ]


def elapsed_seconds(started_at: float | None, finished_at: float | None = None) -> float:
    if started_at is None:
        return 0.0
    end = finished_at if finished_at is not None else perf_counter()
    return max(0.0, end - started_at)


def build_request_log(
    *,
    request_id: str,
    original_question: str,
    normalized_question: str,
    answer: RagAnswer,
    rag_result=None,
    telegram_user_id: int | None = None,
    chat_id: int | None = None,
    started_at: float | None = None,
    settings: Settings | None = None,
    error: BaseException | None = None,
) -> RequestLog:
    resolved_settings = settings if settings is not None else get_settings()
    runtime_metadata = runtime_metadata_from_settings(resolved_settings)

    context_chars = 0
    if rag_result is not None and rag_result.context_result is not None:
        context_chars = rag_result.context_result.context.context_chars

    retrieved_chunks = []
    if rag_result is not None and rag_result.retrieved_chunks is not None:
        retrieved_chunks = rag_result.retrieved_chunks
    retrieval_time = float(getattr(rag_result, "retrieval_time", 0.0) or 0.0)
    generation_time = float(getattr(rag_result, "generation_time", 0.0) or 0.0)
    service_total_time = float(getattr(rag_result, "total_time", 0.0) or 0.0)
    token_usage = getattr(rag_result, "token_usage", None) or {}

    normalized_changed = original_question != normalized_question
    secret_values = secret_values_from_settings(resolved_settings)

    return RequestLog(
        request_id=request_id,
        telegram_user_id=telegram_user_id,
        chat_id=chat_id,
        original_question=original_question,
        normalized_question=normalized_question,
        normalized_question_changed=normalized_changed,
        status=answer.status,
        retrieved_chunks=retrieved_chunks,
        citations=answer.citations,
        llm_answer=answer.answer,
        final_answer=answer.answer,
        context_chars=context_chars,
        llm_model=runtime_metadata["llm_model"],
        embedding_model=runtime_metadata["embedding_model"],
        retrieval_config=runtime_metadata["retrieval_config"],
        top_k_dense=runtime_metadata["top_k_dense"],
        top_k_bm25=runtime_metadata["top_k_bm25"],
        top_k_final=runtime_metadata["top_k_final"],
        strict_citations=runtime_metadata["strict_citations"],
        retrieval_time=retrieval_time,
        generation_time=generation_time,
        total_time=elapsed_seconds(started_at) if started_at is not None else service_total_time,
        token_usage=token_usage,
        error_type=safe_error_type(error),
        error_message_safe=safe_error_message(error, secret_values=secret_values),
    )


__all__ = [
    "build_request_log",
    "elapsed_seconds",
    "runtime_metadata_from_settings",
    "secret_values_from_settings",
]
