import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from src.observability.runtime_db import RuntimeDB
from src.schemas import RequestLog


def _iter_request_ids(db_path: Path) -> list[str]:
    connection = sqlite3.connect(db_path)
    try:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            select request_id
            from request_logs
            order by timestamp asc
            """
        ).fetchall()
    finally:
        connection.close()
    return [row["request_id"] for row in rows]


def _request_log_to_export_dict(log: RequestLog) -> dict[str, Any]:
    data = log.model_dump(mode="json")
    return {
        "request_id": data["request_id"],
        "telegram_user_id": data["telegram_user_id"],
        "chat_id": data["chat_id"],
        "timestamp": data["timestamp"],
        "original_question": data["original_question"],
        "normalized_question": data["normalized_question"],
        "normalized_question_changed": data["normalized_question_changed"],
        "validation_result": data["validation_result"],
        "validation_reason": data["validation_reason"],
        "status": data["status"],
        "clarification_question": data["clarification_question"],
        "retrieved_chunks": data["retrieved_chunks"],
        "citations": data["citations"],
        "llm_answer": data["llm_answer"],
        "final_answer": data["final_answer"],
        "context_chars": data["context_chars"],
        "llm_model": data["llm_model"],
        "embedding_model": data["embedding_model"],
        "retrieval_config": data["retrieval_config"],
        "top_k_dense": data["top_k_dense"],
        "top_k_bm25": data["top_k_bm25"],
        "top_k_final": data["top_k_final"],
        "strict_citations": data["strict_citations"],
        "retrieval_time": data["retrieval_time"],
        "generation_time": data["generation_time"],
        "total_time": data["total_time"],
        "token_usage": data["token_usage"],
        "error_type": data["error_type"],
        "error_message_safe": data["error_message_safe"],
        "feedback": data["feedback"],
    }


def export_logs_to_jsonl(
    db_path: str | Path,
    output_path: str | Path | None = None,
    export_dir: str | Path | None = None,
) -> Path:
    db_path = Path(db_path)
    if output_path is None:
        export_dir_path = Path(export_dir) if export_dir is not None else Path("data/runtime/exports")
        export_dir_path.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = export_dir_path / f"runtime_logs_{timestamp}.jsonl"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    if not db_path.exists():
        output_path.write_text("", encoding="utf-8")
        return output_path

    db = RuntimeDB(db_path)
    request_ids = _iter_request_ids(db_path)
    with output_path.open("w", encoding="utf-8") as file:
        for request_id in request_ids:
            log = db.get_request_log(request_id)
            if log is None:
                continue
            export_data = _request_log_to_export_dict(log)
            file.write(json.dumps(export_data, ensure_ascii=False) + "\n")

    return output_path


__all__ = ["export_logs_to_jsonl"]
