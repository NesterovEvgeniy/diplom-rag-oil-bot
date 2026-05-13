import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from src.schemas import Citation, RequestLog, RetrievedChunk, UserFeedback


def _dt_to_iso(value: datetime | str) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _json_loads(value: str) -> Any:
    return json.loads(value)


def _bool_to_int(value: bool) -> int:
    return 1 if value else 0


def _int_to_bool(value: int) -> bool:
    return bool(value)


def _ensure_column(
    connection: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_sql: str,
) -> None:
    rows = connection.execute(f"pragma table_info({table_name})").fetchall()
    existing_columns = {row["name"] for row in rows}
    if column_name not in existing_columns:
        connection.execute(f"alter table {table_name} add column {column_sql}")


class RuntimeDB:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("pragma foreign_keys = on")
        return connection

    def init_db(self) -> None:
        connection = self.connect()
        try:
            with connection:
                connection.executescript(
                    """
                    create table if not exists request_logs (
                        request_id text primary key,
                        telegram_user_id integer null,
                        chat_id integer null,
                        timestamp text not null,
                        original_question text not null default '',
                        normalized_question text not null default '',
                        normalized_question_changed integer not null default 0,
                        validation_result text not null default '',
                        validation_reason text not null default '',
                        status text not null,
                        clarification_question text not null default '',
                        llm_answer text not null default '',
                        final_answer text not null default '',
                        context_chars integer not null default 0,
                        llm_model text not null default '',
                        embedding_model text not null default '',
                        retrieval_config_json text not null default '{}',
                        top_k_dense integer not null default 0,
                        top_k_bm25 integer not null default 0,
                        top_k_final integer not null default 0,
                        strict_citations integer not null default 1,
                        retrieval_time real not null default 0,
                        generation_time real not null default 0,
                        total_time real not null default 0,
                        token_usage_json text not null default '{}',
                        error_type text not null default '',
                        error_message_safe text not null default '',
                        feedback text not null default ''
                    );

                    create table if not exists retrieved_chunks (
                        id integer primary key autoincrement,
                        request_id text not null,
                        chunk_id text not null,
                        doc_id text not null,
                        source_filename text not null,
                        display_title text not null default '',
                        corpus_name text not null default '',
                        page integer not null,
                        page_label text not null default '',
                        text text not null default '',
                        object_key text not null default '',
                        sha256 text not null default '',
                        dense_score real not null default 0,
                        bm25_score real not null default 0,
                        final_score real not null default 0,
                        rank integer null,
                        metadata_json text not null default '{}',
                        foreign key (request_id) references request_logs(request_id) on delete cascade
                    );

                    create table if not exists citations (
                        id integer primary key autoincrement,
                        request_id text not null,
                        source_index integer not null,
                        doc_id text not null,
                        source_filename text not null,
                        display_title text not null default '',
                        corpus_name text not null default '',
                        page integer not null,
                        page_label text not null default '',
                        chunk_id text not null default '',
                        object_key text not null default '',
                        viewer_url text not null default '',
                        foreign key (request_id) references request_logs(request_id) on delete cascade
                    );

                    create table if not exists feedback (
                        id integer primary key autoincrement,
                        request_id text not null,
                        telegram_user_id integer null,
                        chat_id integer null,
                        feedback text not null,
                        created_at text not null,
                        foreign key (request_id) references request_logs(request_id) on delete cascade
                    );

                    create index if not exists idx_retrieved_chunks_request_id
                        on retrieved_chunks(request_id);
                    create index if not exists idx_citations_request_id
                        on citations(request_id);
                    create index if not exists idx_feedback_request_id
                        on feedback(request_id);
                    """
                )
                _ensure_column(connection, "retrieved_chunks", "display_title", "display_title text not null default ''")
                _ensure_column(connection, "retrieved_chunks", "corpus_name", "corpus_name text not null default ''")
                _ensure_column(connection, "retrieved_chunks", "page_label", "page_label text not null default ''")
                _ensure_column(connection, "citations", "display_title", "display_title text not null default ''")
                _ensure_column(connection, "citations", "corpus_name", "corpus_name text not null default ''")
                _ensure_column(connection, "citations", "page_label", "page_label text not null default ''")
                _ensure_column(connection, "citations", "object_key", "object_key text not null default ''")
        finally:
            connection.close()

    def save_request_log(self, log: RequestLog) -> None:
        connection = self.connect()
        try:
            with connection:
                connection.execute("delete from retrieved_chunks where request_id = ?", (log.request_id,))
                connection.execute("delete from citations where request_id = ?", (log.request_id,))
                connection.execute(
                    """
                    insert or replace into request_logs (
                        request_id,
                        telegram_user_id,
                        chat_id,
                        timestamp,
                        original_question,
                        normalized_question,
                        normalized_question_changed,
                        validation_result,
                        validation_reason,
                        status,
                        clarification_question,
                        llm_answer,
                        final_answer,
                        context_chars,
                        llm_model,
                        embedding_model,
                        retrieval_config_json,
                        top_k_dense,
                        top_k_bm25,
                        top_k_final,
                        strict_citations,
                        retrieval_time,
                        generation_time,
                        total_time,
                        token_usage_json,
                        error_type,
                        error_message_safe,
                        feedback
                    ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        log.request_id,
                        log.telegram_user_id,
                        log.chat_id,
                        _dt_to_iso(log.timestamp),
                        log.original_question,
                        log.normalized_question,
                        _bool_to_int(log.normalized_question_changed),
                        log.validation_result,
                        log.validation_reason,
                        log.status,
                        log.clarification_question,
                        log.llm_answer,
                        log.final_answer,
                        log.context_chars,
                        log.llm_model,
                        log.embedding_model,
                        _json_dumps(log.retrieval_config),
                        log.top_k_dense,
                        log.top_k_bm25,
                        log.top_k_final,
                        _bool_to_int(log.strict_citations),
                        log.retrieval_time,
                        log.generation_time,
                        log.total_time,
                        _json_dumps(log.token_usage),
                        log.error_type,
                        log.error_message_safe,
                        log.feedback,
                    ),
                )
                connection.executemany(
                    """
                    insert into retrieved_chunks (
                        request_id,
                        chunk_id,
                        doc_id,
                        source_filename,
                        display_title,
                        corpus_name,
                        page,
                        page_label,
                        text,
                        object_key,
                        sha256,
                        dense_score,
                        bm25_score,
                        final_score,
                        rank,
                        metadata_json
                    ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            log.request_id,
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.source_filename,
                            chunk.display_title,
                            chunk.corpus_name,
                            chunk.page,
                            chunk.page_label,
                            chunk.text,
                            chunk.object_key,
                            chunk.sha256,
                            chunk.dense_score,
                            chunk.bm25_score,
                            chunk.final_score,
                            chunk.rank,
                            _json_dumps(chunk.metadata),
                        )
                        for chunk in log.retrieved_chunks
                    ],
                )
                connection.executemany(
                    """
                    insert into citations (
                        request_id,
                        source_index,
                        doc_id,
                        source_filename,
                        display_title,
                        corpus_name,
                        page,
                        page_label,
                        chunk_id,
                        object_key,
                        viewer_url
                    ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            log.request_id,
                            citation.source_index,
                            citation.doc_id,
                            citation.source_filename,
                            citation.display_title,
                            citation.corpus_name,
                            citation.page,
                            citation.page_label,
                            citation.chunk_id,
                            citation.object_key,
                            citation.viewer_url,
                        )
                        for citation in log.citations
                    ],
                )
        finally:
            connection.close()

    def get_request_log(self, request_id: str) -> RequestLog | None:
        connection = self.connect()
        try:
            log_row = connection.execute(
                "select * from request_logs where request_id = ?",
                (request_id,),
            ).fetchone()
            if log_row is None:
                return None

            chunk_rows = connection.execute(
                """
                select * from retrieved_chunks
                where request_id = ?
                order by id
                """,
                (request_id,),
            ).fetchall()
            citation_rows = connection.execute(
                """
                select * from citations
                where request_id = ?
                order by id
                """,
                (request_id,),
            ).fetchall()
        finally:
            connection.close()

        chunks = [
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                source_filename=row["source_filename"],
                display_title=row["display_title"],
                corpus_name=row["corpus_name"],
                page=row["page"],
                page_label=row["page_label"],
                text=row["text"],
                object_key=row["object_key"],
                sha256=row["sha256"],
                dense_score=row["dense_score"],
                bm25_score=row["bm25_score"],
                final_score=row["final_score"],
                rank=row["rank"],
                metadata=_json_loads(row["metadata_json"]),
            )
            for row in chunk_rows
        ]
        citations = [
            Citation(
                source_index=row["source_index"],
                doc_id=row["doc_id"],
                source_filename=row["source_filename"],
                display_title=row["display_title"],
                corpus_name=row["corpus_name"],
                page=row["page"],
                page_label=row["page_label"],
                chunk_id=row["chunk_id"],
                object_key=row["object_key"],
                viewer_url=row["viewer_url"],
            )
            for row in citation_rows
        ]

        return RequestLog(
            request_id=log_row["request_id"],
            telegram_user_id=log_row["telegram_user_id"],
            chat_id=log_row["chat_id"],
            timestamp=log_row["timestamp"],
            original_question=log_row["original_question"],
            normalized_question=log_row["normalized_question"],
            normalized_question_changed=_int_to_bool(log_row["normalized_question_changed"]),
            validation_result=log_row["validation_result"],
            validation_reason=log_row["validation_reason"],
            status=log_row["status"],
            clarification_question=log_row["clarification_question"],
            retrieved_chunks=chunks,
            citations=citations,
            llm_answer=log_row["llm_answer"],
            final_answer=log_row["final_answer"],
            context_chars=log_row["context_chars"],
            llm_model=log_row["llm_model"],
            embedding_model=log_row["embedding_model"],
            retrieval_config=_json_loads(log_row["retrieval_config_json"]),
            top_k_dense=log_row["top_k_dense"],
            top_k_bm25=log_row["top_k_bm25"],
            top_k_final=log_row["top_k_final"],
            strict_citations=_int_to_bool(log_row["strict_citations"]),
            retrieval_time=log_row["retrieval_time"],
            generation_time=log_row["generation_time"],
            total_time=log_row["total_time"],
            token_usage=_json_loads(log_row["token_usage_json"]),
            error_type=log_row["error_type"],
            error_message_safe=log_row["error_message_safe"],
            feedback=log_row["feedback"],
        )

    def save_feedback(self, feedback: UserFeedback) -> None:
        connection = self.connect()
        try:
            with connection:
                row = connection.execute(
                    "select status from request_logs where request_id = ?",
                    (feedback.request_id,),
                ).fetchone()
                if row is None or row["status"] != "success":
                    raise sqlite3.IntegrityError("feedback is allowed only for success request logs")
                connection.execute(
                    """
                    insert into feedback (
                        request_id,
                        telegram_user_id,
                        chat_id,
                        feedback,
                        created_at
                    ) values (?, ?, ?, ?, ?)
                    """,
                    (
                        feedback.request_id,
                        feedback.telegram_user_id,
                        feedback.chat_id,
                        feedback.feedback,
                        _dt_to_iso(feedback.created_at),
                    ),
                )
                connection.execute(
                    "update request_logs set feedback = ? where request_id = ?",
                    (feedback.feedback, feedback.request_id),
                )
        finally:
            connection.close()

    def list_feedback(self, request_id: str) -> list[UserFeedback]:
        connection = self.connect()
        try:
            rows = connection.execute(
                """
                select * from feedback
                where request_id = ?
                order by id
                """,
                (request_id,),
            ).fetchall()
        finally:
            connection.close()

        return [
            UserFeedback(
                request_id=row["request_id"],
                telegram_user_id=row["telegram_user_id"],
                chat_id=row["chat_id"],
                feedback=row["feedback"],
                created_at=row["created_at"],
            )
            for row in rows
        ]


__all__ = ["RuntimeDB"]
