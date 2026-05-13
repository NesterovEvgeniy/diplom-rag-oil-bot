import re

from src.rag.citations.dedup import deduplicate_citations_and_markers
from src.rag.context_builder import ContextBuildResult
from src.schemas import Citation, RagAnswer, RetrievedChunk, SourceLink
from src.storage.page_map import resolve_page_label

_STOPWORDS = {
    "answer",
    "chunk",
    "source",
    "text",
    "а",
    "без",
    "был",
    "была",
    "были",
    "было",
    "в",
    "во",
    "для",
    "его",
    "если",
    "есть",
    "или",
    "как",
    "используют",
    "используется",
    "использовать",
    "использ",
    "масел",
    "масл",
    "масла",
    "масло",
    "на",
    "не",
    "но",
    "о",
    "об",
    "от",
    "по",
    "при",
    "про",
    "с",
    "со",
    "стр",
    "страница",
    "так",
    "такое",
    "текст",
    "то",
    "только",
    "чего",
    "что",
    "это",
    "этот",
    "эфирное",
    "эфирного",
    "эфирн",
}

_RUSSIAN_SUFFIXES = (
    "иями",
    "ями",
    "ами",
    "ого",
    "ему",
    "ыми",
    "ими",
    "ая",
    "яя",
    "ое",
    "ее",
    "ые",
    "ие",
    "ый",
    "ий",
    "ой",
    "ей",
    "ом",
    "ем",
    "ах",
    "ях",
    "ую",
    "юю",
    "а",
    "я",
    "ы",
    "и",
    "у",
    "ю",
    "е",
    "о",
)


def _chunk_key(chunk: RetrievedChunk) -> str:
    if chunk.chunk_id:
        return chunk.chunk_id
    return f"{chunk.doc_id}:{chunk.page}:{chunk.text[:80]}"


def _normalize_token(token: str) -> str:
    normalized = token.lower().replace("ё", "е")
    if normalized in _STOPWORDS:
        return ""
    for suffix in _RUSSIAN_SUFFIXES:
        if len(normalized) - len(suffix) >= 3 and normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
            break
    if len(normalized) < 3 or normalized in _STOPWORDS:
        return ""
    return normalized


def _tokens(text: str) -> set[str]:
    raw_tokens = re.findall(r"[0-9A-Za-zА-Яа-яЁё_]+", text or "")
    return {token for token in (_normalize_token(item) for item in raw_tokens) if token}


def _strip_citation_markers(text: str) -> str:
    return re.sub(r"\[\d+\]", " ", text or "")


def _marker_indexes(answer_text: str) -> list[int]:
    indexes: list[int] = []
    seen: set[int] = set()
    for match in re.findall(r"\[(\d+)\]", answer_text or ""):
        index = int(match)
        if index in seen:
            continue
        seen.add(index)
        indexes.append(index)
    return indexes


def _support_terms(answer_text: str, question: str) -> set[str]:
    return _tokens(f"{_strip_citation_markers(answer_text)} {question}")


def _citation_has_support(
    citation: Citation,
    context_result: ContextBuildResult,
    support_terms: set[str],
    question_terms: set[str],
) -> bool:
    if not support_terms:
        return True
    chunks = [
        chunk
        for chunk in context_result.used_chunks
        if chunk.doc_id == citation.doc_id
        and chunk.page == citation.page
        and (not citation.chunk_id or chunk.chunk_id == citation.chunk_id)
    ]
    if not chunks:
        return False
    chunk_terms = _tokens(" ".join(chunk.text for chunk in chunks))
    if question_terms and not (question_terms & chunk_terms):
        return False
    return bool(support_terms & chunk_terms)


def build_citations_from_context(
    context_result: ContextBuildResult,
) -> list[Citation]:
    citations: list[Citation] = []
    seen: set[tuple[int, str]] = set()

    for chunk in context_result.used_chunks:
        chunk_key = _chunk_key(chunk)
        source_index = context_result.source_index_by_chunk.get(chunk_key)
        if source_index is None:
            continue
        if source_index < 1 or source_index > len(context_result.sources):
            continue

        source = context_result.sources[source_index - 1]
        dedupe_key = (source_index, chunk.chunk_id)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        citations.append(
            Citation(
                source_index=source_index,
                doc_id=chunk.doc_id,
                source_filename=chunk.source_filename,
                display_title=source.display_title,
                corpus_name=source.corpus_name,
                page=chunk.page,
                page_label=resolve_page_label(
                    chunk.source_filename,
                    chunk.page,
                    chunk.page_label or source.page_label,
                ),
                chunk_id=chunk.chunk_id,
                object_key=source.object_key or chunk.object_key,
                viewer_url=source.viewer_url,
            )
        )
    return citations


def filter_citations_for_answer_support(
    answer_text: str,
    context_result: ContextBuildResult,
    citations: list[Citation],
) -> list[Citation]:
    markers = _marker_indexes(answer_text)
    marker_set = set(markers)
    candidates = [
        citation for citation in citations if not marker_set or citation.source_index in marker_set
    ]
    terms = _support_terms(answer_text, context_result.context.question)
    question_terms = _tokens(context_result.context.question)
    supported = [
        citation
        for citation in candidates
        if _citation_has_support(citation, context_result, terms, question_terms)
    ]
    return supported or candidates


def reindex_citations_and_markers(
    answer_text: str,
    citations: list[Citation],
) -> tuple[str, list[Citation]]:
    return deduplicate_citations_and_markers(answer_text, citations)


def citation_indexes(citations: list[Citation]) -> list[int]:
    indexes: list[int] = []
    seen: set[int] = set()
    for citation in citations:
        if citation.source_index in seen:
            continue
        seen.add(citation.source_index)
        indexes.append(citation.source_index)
    return indexes


def append_citation_markers(
    answer_text: str,
    citations: list[Citation],
    max_markers: int = 3,
) -> str:
    if max_markers <= 0:
        raise ValueError("max_markers must be positive")
    if not answer_text:
        return ""

    stripped_answer = answer_text.strip()
    if not citations:
        return stripped_answer

    existing_markers = {int(match) for match in re.findall(r"\[(\d+)\]", stripped_answer)}
    indexes = [
        index
        for index in citation_indexes(citations)
        if index not in existing_markers
    ][:max_markers]
    if not indexes:
        return stripped_answer
    markers = "".join(f"[{index}]" for index in indexes)
    return f"{stripped_answer} {markers}"


def attach_citations_to_answer(
    answer: RagAnswer,
    context_result: ContextBuildResult,
    append_markers: bool = True,
) -> RagAnswer:
    if answer.status != "success":
        return answer.model_copy(update={"citations": []})

    citations = build_citations_from_context(context_result)
    if not citations:
        return answer.model_copy(update={"citations": []})

    citations = filter_citations_for_answer_support(
        answer_text=answer.answer,
        context_result=context_result,
        citations=citations,
    )
    if not citations:
        return answer.model_copy(update={"citations": []})

    answer_text = (
        append_citation_markers(answer.answer, citations)
        if append_markers
        else answer.answer
    )
    answer_text, citations = reindex_citations_and_markers(answer_text, citations)
    return answer.model_copy(update={"answer": answer_text, "citations": citations})


build_answer_citations = build_citations_from_context


__all__ = [
    "build_citations_from_context",
    "build_answer_citations",
    "append_citation_markers",
    "attach_citations_to_answer",
    "citation_indexes",
    "filter_citations_for_answer_support",
    "reindex_citations_and_markers",
]
