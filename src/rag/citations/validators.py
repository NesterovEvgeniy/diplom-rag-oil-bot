from dataclasses import dataclass, field
import re

from src.schemas import Citation, RagAnswer


@dataclass
class CitationValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    markers: list[int] = field(default_factory=list)
    citation_indexes: list[int] = field(default_factory=list)


def extract_citation_markers(text: str) -> list[int]:
    if not text:
        return []
    return [int(match) for match in re.findall(r"\[(\d+)\]", text)]


def unique_indexes(indexes: list[int]) -> list[int]:
    unique: list[int] = []
    seen: set[int] = set()
    for index in indexes:
        if index in seen:
            continue
        seen.add(index)
        unique.append(index)
    return unique


def get_citation_indexes(citations: list[Citation]) -> list[int]:
    return unique_indexes([citation.source_index for citation in citations])


def _add_error(errors: list[str], error: str) -> None:
    if error not in errors:
        errors.append(error)


def validate_citation_markers(
    answer_text: str,
    citations: list[Citation],
) -> CitationValidationResult:
    markers = extract_citation_markers(answer_text)
    citation_indexes = get_citation_indexes(citations)
    errors: list[str] = []

    if not markers and not citation_indexes:
        return CitationValidationResult(
            is_valid=True,
            errors=[],
            markers=markers,
            citation_indexes=citation_indexes,
        )

    for marker in unique_indexes(markers):
        if marker <= 0:
            _add_error(errors, "invalid_marker_index")
        if marker not in citation_indexes:
            _add_error(errors, "marker_without_citation")

    marker_set = set(markers)
    for citation_index in citation_indexes:
        if citation_index not in marker_set:
            _add_error(errors, "citation_without_marker")

    return CitationValidationResult(
        is_valid=not errors,
        errors=errors,
        markers=markers,
        citation_indexes=citation_indexes,
    )


def validate_rag_answer(
    answer: RagAnswer,
    require_citations_for_success: bool = True,
) -> CitationValidationResult:
    markers = extract_citation_markers(answer.answer)
    citation_indexes = get_citation_indexes(answer.citations)
    errors: list[str] = []

    if answer.status == "success":
        if require_citations_for_success and not answer.citations:
            _add_error(errors, "success_without_citations")
        marker_result = validate_citation_markers(answer.answer, answer.citations)
        markers = marker_result.markers
        citation_indexes = marker_result.citation_indexes
        for error in marker_result.errors:
            _add_error(errors, error)
    elif answer.status == "no_answer":
        if answer.citations:
            _add_error(errors, "no_answer_with_citations")
        if markers:
            _add_error(errors, "no_answer_with_markers")
    elif answer.status == "clarification_required":
        if answer.citations:
            _add_error(errors, "clarification_with_citations")
    elif answer.status == "error":
        if answer.citations:
            _add_error(errors, "error_with_citations")
    else:
        _add_error(errors, "unknown_answer_status")

    return CitationValidationResult(
        is_valid=not errors,
        errors=errors,
        markers=markers,
        citation_indexes=citation_indexes,
    )


def ensure_valid_rag_answer(
    answer: RagAnswer,
    require_citations_for_success: bool = True,
) -> RagAnswer:
    result = validate_rag_answer(
        answer,
        require_citations_for_success=require_citations_for_success,
    )
    if not result.is_valid:
        raise ValueError(f"invalid answer citations: {result.errors}")
    return answer


validate_answer_citations = validate_rag_answer


__all__ = [
    "CitationValidationResult",
    "extract_citation_markers",
    "unique_indexes",
    "get_citation_indexes",
    "validate_citation_markers",
    "validate_rag_answer",
    "validate_answer_citations",
    "ensure_valid_rag_answer",
]
