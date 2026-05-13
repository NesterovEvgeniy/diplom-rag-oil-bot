from dataclasses import dataclass
import re

from src.schemas import RagContext, RetrievedChunk, SourceLink
from src.settings import get_settings
from src.storage.viewer_links import build_source_link
from src.storage.page_map import resolve_page_label
from src.storage.source_catalog import get_display_title


@dataclass
class ContextBuildResult:
    context: RagContext
    sources: list[SourceLink]
    used_chunks: list[RetrievedChunk]
    source_index_by_chunk: dict[str, int]


def _chunk_key(chunk: RetrievedChunk) -> str:
    if chunk.chunk_id:
        return chunk.chunk_id
    return f"{chunk.doc_id}:{chunk.page}:{chunk.text[:80]}"


def normalize_context_text(text: str) -> str:
    if not text:
        return ""
    without_line_breaks = re.sub(r"[\r\n]+", " ", text)
    return re.sub(r"\s+", " ", without_line_breaks).strip()


def deduplicate_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen: set[str] = set()
    deduplicated: list[RetrievedChunk] = []
    for chunk in chunks:
        key = _chunk_key(chunk)
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(chunk)
    return deduplicated


def resolve_source_display_title(chunk: RetrievedChunk) -> str | None:
    catalog_title = get_display_title(chunk.source_filename)
    if catalog_title and catalog_title != chunk.source_filename:
        return catalog_title
    return chunk.display_title or None


def build_source_links(
    chunks: list[RetrievedChunk],
    max_sources: int = 3,
) -> list[SourceLink]:
    sources: list[SourceLink] = []
    seen_sources: set[tuple[str, int]] = set()
    for chunk in chunks:
        source_key = (chunk.doc_id, chunk.page)
        if source_key in seen_sources:
            continue
        sources.append(
            build_source_link(
                doc_id=chunk.doc_id,
                source_filename=chunk.source_filename,
                display_title=resolve_source_display_title(chunk),
                corpus_name=chunk.corpus_name,
                page=chunk.page,
                page_label=resolve_page_label(chunk.source_filename, chunk.page, chunk.page_label),
                chunk_id=chunk.chunk_id,
                object_key=chunk.object_key,
            )
        )
        seen_sources.add(source_key)
        if len(sources) >= max_sources:
            break
    return sources


def assign_source_indexes(
    chunks: list[RetrievedChunk],
    sources: list[SourceLink],
) -> dict[str, int]:
    source_index_by_page = {
        (source.doc_id, source.page): index for index, source in enumerate(sources, start=1)
    }
    source_index_by_chunk: dict[str, int] = {}
    for chunk in chunks:
        source_index = source_index_by_page.get((chunk.doc_id, chunk.page))
        if source_index is not None:
            source_index_by_chunk[_chunk_key(chunk)] = source_index
    return source_index_by_chunk


def _format_context_block(chunk: RetrievedChunk, source_index: int, text: str) -> str:
    return "\n".join(
        [
            f"[Источник {source_index}]",
            f"Документ: {chunk.source_filename}",
            f"Страница: {chunk.page}",
            f"Печатная страница: {chunk.page_label or chunk.page}",
            f"Chunk: {chunk.chunk_id}",
            f"Текст: {text}",
        ]
    )


def _build_context_text_and_used_keys(
    chunks: list[RetrievedChunk],
    source_index_by_chunk: dict[str, int],
    max_chars: int,
) -> tuple[str, set[str]]:
    blocks: list[str] = []
    used_keys: set[str] = set()
    current_chars = 0

    for chunk in chunks:
        chunk_key = _chunk_key(chunk)
        source_index = source_index_by_chunk.get(chunk_key)
        if source_index is None:
            continue

        text = normalize_context_text(chunk.text)
        if not text:
            continue

        block = _format_context_block(chunk, source_index, text)
        separator = "\n\n" if blocks else ""
        candidate_length = current_chars + len(separator) + len(block)
        if candidate_length <= max_chars:
            blocks.append(block)
            used_keys.add(chunk_key)
            current_chars = candidate_length
            continue

        if blocks:
            break

        prefix = _format_context_block(chunk, source_index, "")
        available_text_chars = max_chars - len(prefix)
        if available_text_chars <= 0:
            break
        truncated_text = text[:available_text_chars].rstrip()
        if not truncated_text:
            break
        blocks.append(_format_context_block(chunk, source_index, truncated_text))
        used_keys.add(chunk_key)
        break

    return "\n\n".join(blocks), used_keys


def build_context_text(
    chunks: list[RetrievedChunk],
    source_index_by_chunk: dict[str, int],
    max_chars: int,
) -> str:
    context_text, _ = _build_context_text_and_used_keys(
        chunks=chunks,
        source_index_by_chunk=source_index_by_chunk,
        max_chars=max_chars,
    )
    return context_text


def build_rag_context(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    max_context_chars: int | None = None,
    max_sources: int = 3,
) -> ContextBuildResult:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must not be empty")

    resolved_max_context_chars = (
        max_context_chars if max_context_chars is not None else get_settings().rag_context_max_chars
    )
    if resolved_max_context_chars <= 0:
        raise ValueError("max_context_chars must be positive")
    if max_sources <= 0:
        raise ValueError("max_sources must be positive")

    deduplicated_chunks = deduplicate_chunks(retrieved_chunks)
    sources = build_source_links(deduplicated_chunks, max_sources=max_sources)
    source_index_by_chunk = assign_source_indexes(deduplicated_chunks, sources)
    context_text, used_keys = _build_context_text_and_used_keys(
        chunks=deduplicated_chunks,
        source_index_by_chunk=source_index_by_chunk,
        max_chars=resolved_max_context_chars,
    )
    used_chunks = [chunk for chunk in deduplicated_chunks if _chunk_key(chunk) in used_keys]
    context = RagContext(
        question=question,
        chunks=used_chunks,
        context_text=context_text,
        context_chars=len(context_text),
    )
    return ContextBuildResult(
        context=context,
        sources=sources,
        used_chunks=used_chunks,
        source_index_by_chunk=source_index_by_chunk,
    )


ContextBuilderResult = ContextBuildResult


__all__ = [
    "ContextBuildResult",
    "ContextBuilderResult",
    "normalize_context_text",
    "deduplicate_chunks",
    "resolve_source_display_title",
    "build_source_links",
    "assign_source_indexes",
    "build_context_text",
    "build_rag_context",
]
