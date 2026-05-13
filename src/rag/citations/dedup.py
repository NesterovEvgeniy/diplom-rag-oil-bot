import re
from dataclasses import dataclass

from src.schemas import Citation


MAX_UNIQUE_CITATIONS = 3


@dataclass(frozen=True)
class CitationDedupResult:
    citations: list[Citation]
    index_map: dict[int, int]


def _dedup_key(citation: Citation) -> tuple[str, int]:
    source_key = citation.doc_id.strip() or citation.source_filename.strip()
    return source_key, citation.page


def _merge_citation_fields(existing: Citation, candidate: Citation) -> Citation:
    updates = {}
    for field_name in (
        "doc_id",
        "source_filename",
        "display_title",
        "corpus_name",
        "page_label",
        "chunk_id",
        "object_key",
        "viewer_url",
    ):
        if not getattr(existing, field_name) and getattr(candidate, field_name):
            updates[field_name] = getattr(candidate, field_name)
    if updates:
        return existing.model_copy(update=updates)
    return existing


def deduplicate_citations(
    citations: list[Citation],
    max_citations: int = MAX_UNIQUE_CITATIONS,
) -> CitationDedupResult:
    if max_citations <= 0:
        raise ValueError("max_citations must be positive")

    by_key: dict[tuple[str, int], Citation] = {}
    order: list[tuple[str, int]] = []
    old_index_by_key: dict[tuple[str, int], list[int]] = {}

    for citation in citations:
        key = _dedup_key(citation)
        if key not in by_key:
            by_key[key] = citation
            order.append(key)
        else:
            by_key[key] = _merge_citation_fields(by_key[key], citation)
        old_index_by_key.setdefault(key, [])
        if citation.source_index not in old_index_by_key[key]:
            old_index_by_key[key].append(citation.source_index)

    deduped: list[Citation] = []
    index_map: dict[int, int] = {}
    for new_index, key in enumerate(order[:max_citations], start=1):
        citation = by_key[key].model_copy(update={"source_index": new_index})
        deduped.append(citation)
        for old_index in old_index_by_key[key]:
            index_map[old_index] = new_index

    return CitationDedupResult(citations=deduped, index_map=index_map)


def remap_answer_citation_markers(answer_text: str, index_map: dict[int, int]) -> str:
    if not answer_text:
        return ""

    def replace_marker(match: re.Match[str]) -> str:
        old_index = int(match.group(1))
        new_index = index_map.get(old_index)
        if new_index is None:
            return ""
        return f"[{new_index}]"

    remapped = re.sub(r"\[(\d+)\]", replace_marker, answer_text)

    def collapse_marker_group(match: re.Match[str]) -> str:
        seen: set[int] = set()
        indexes: list[int] = []
        for raw_index in re.findall(r"\[(\d+)\]", match.group(0)):
            index = int(raw_index)
            if index in seen:
                continue
            seen.add(index)
            indexes.append(index)
        return "".join(f"[{index}]" for index in indexes)

    remapped = re.sub(r"(?:\[\d+\])+", collapse_marker_group, remapped)
    remapped = re.sub(r"\s+", " ", remapped).strip()
    remapped = re.sub(r"\s+([,.;:!?])", r"\1", remapped)
    return remapped


def deduplicate_citations_and_markers(
    answer_text: str,
    citations: list[Citation],
    max_citations: int = MAX_UNIQUE_CITATIONS,
) -> tuple[str, list[Citation]]:
    result = deduplicate_citations(citations, max_citations=max_citations)
    return remap_answer_citation_markers(answer_text, result.index_map), result.citations


__all__ = [
    "CitationDedupResult",
    "MAX_UNIQUE_CITATIONS",
    "deduplicate_citations",
    "deduplicate_citations_and_markers",
    "remap_answer_citation_markers",
]
