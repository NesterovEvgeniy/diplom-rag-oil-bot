import re
from html import escape

from src.bot.messages import ERROR_MESSAGE
from src.rag.citations.dedup import deduplicate_citations_and_markers
from src.rag.generation.answer_generator import NO_ANSWER_TEXT, is_no_answer_text
from src.schemas import Citation, RagAnswer
from src.storage.page_map import resolve_page_label


MAX_TELEGRAM_SOURCES = 3
SOURCES_TITLE = "Источники"


def _format_source_line(citation: Citation) -> str:
    source = escape(citation.display_title or citation.source_filename or "")
    page_label = escape(
        resolve_page_label(citation.source_filename, citation.page, citation.page_label)
    )
    return f"[{citation.source_index}] {source} — стр. {page_label}"


def strip_source_markers(text: str) -> str:
    return re.sub(r"\s*\[\d+\]", "", text or "").strip()


def is_refusal_answer(answer: RagAnswer) -> bool:
    return answer.status == "no_answer" or is_no_answer_text(answer.answer)


def normalize_refusal_rag_answer(answer: RagAnswer) -> RagAnswer:
    if not is_refusal_answer(answer):
        return answer
    return answer.model_copy(
        update={
            "status": "no_answer",
            "answer": NO_ANSWER_TEXT,
            "citations": [],
            "sources": [],
        }
    )


def format_rag_answer_for_telegram(answer: RagAnswer) -> str:
    answer = normalize_refusal_rag_answer(answer)
    if answer.status == "error":
        return ERROR_MESSAGE

    text = answer.answer.strip()
    if not text:
        return ERROR_MESSAGE

    if answer.status != "success" or not answer.citations:
        return text

    text, citations = deduplicate_citations_and_markers(
        text,
        answer.citations,
        max_citations=MAX_TELEGRAM_SOURCES,
    )
    if not citations:
        return text

    source_lines = [
        _format_source_line(citation)
        for citation in citations[:MAX_TELEGRAM_SOURCES]
    ]
    if not source_lines:
        return text
    return f"{text}\n\n{SOURCES_TITLE}:\n" + "\n".join(source_lines)


__all__ = [
    "MAX_TELEGRAM_SOURCES",
    "SOURCES_TITLE",
    "format_rag_answer_for_telegram",
    "is_refusal_answer",
    "normalize_refusal_rag_answer",
    "strip_source_markers",
]