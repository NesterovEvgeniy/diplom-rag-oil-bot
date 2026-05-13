from dataclasses import dataclass
from math import log2
from typing import Any

from src.evaluation.gold_dataset import GoldQuestion
from src.storage.page_map import resolve_page_label


@dataclass(frozen=True)
class ExpectedRetrievalItem:
    source_filename: str
    doc_id: str = ""
    page: int | None = None
    page_label: str = ""


@dataclass(frozen=True)
class RetrievedRetrievalItem:
    source_filename: str
    doc_id: str = ""
    page: int | None = None
    page_label: str = ""
    chunk_id: str = ""
    score: float = 0.0


def _contains_todo(value: Any) -> bool:
    if isinstance(value, str):
        return "TODO" in value.upper()
    if isinstance(value, list):
        return any(_contains_todo(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_todo(item) for item in value.values())
    return False


def question_has_todo(question: GoldQuestion) -> bool:
    return _contains_todo(question.model_dump(mode="json"))


def normalize_expected_sources(question: GoldQuestion) -> list[ExpectedRetrievalItem]:
    items: list[ExpectedRetrievalItem] = []
    for source in question.expected_sources + question.alternative_sources:
        for page, page_label in zip(source.pdf_pages, source.page_labels, strict=True):
            items.append(
                ExpectedRetrievalItem(
                    source_filename=source.source_filename,
                    page=int(page),
                    page_label=str(page_label),
                )
            )
    return items


def normalize_retrieved_chunks(chunks: list[Any]) -> list[RetrievedRetrievalItem]:
    items: list[RetrievedRetrievalItem] = []
    for chunk in chunks:
        source_filename = str(getattr(chunk, "source_filename", "") or "")
        page = getattr(chunk, "page", None)
        page_int = int(page) if page is not None else None
        page_label = str(
            getattr(chunk, "page_label", "") or resolve_page_label(source_filename, page_int or 0)
        )
        score = (
            getattr(chunk, "final_score", 0.0)
            or getattr(chunk, "score", 0.0)
            or getattr(chunk, "dense_score", 0.0)
            or getattr(chunk, "bm25_score", 0.0)
            or 0.0
        )
        items.append(
            RetrievedRetrievalItem(
                source_filename=source_filename,
                doc_id=str(getattr(chunk, "doc_id", "") or ""),
                page=page_int,
                page_label=page_label,
                chunk_id=str(getattr(chunk, "chunk_id", "") or ""),
                score=float(score),
            )
        )
    return items


def _source_key(item: ExpectedRetrievalItem | RetrievedRetrievalItem) -> str:
    return item.doc_id or item.source_filename


def _source_key_options(item: ExpectedRetrievalItem | RetrievedRetrievalItem) -> set[str]:
    return {value for value in (item.doc_id, item.source_filename) if value}


def _source_keys(items: list[ExpectedRetrievalItem | RetrievedRetrievalItem]) -> set[str]:
    keys: set[str] = set()
    for item in items:
        keys.update(_source_key_options(item))
    return keys


def _page_keys(items: list[ExpectedRetrievalItem | RetrievedRetrievalItem]) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    for item in items:
        if item.page is None:
            continue
        for source_key in _source_key_options(item):
            keys.add((source_key, int(item.page)))
    return keys


def _page_label_keys(items: list[ExpectedRetrievalItem | RetrievedRetrievalItem]) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for item in items:
        if not item.page_label:
            continue
        for source_key in _source_key_options(item):
            keys.add((source_key, item.page_label))
    return keys


def _chunk_keys(items: list[RetrievedRetrievalItem]) -> set[str]:
    return {item.chunk_id for item in items if item.chunk_id}


def _top_unique(items: list[RetrievedRetrievalItem], k: int) -> list[RetrievedRetrievalItem]:
    seen: set[tuple[str, int | None, str]] = set()
    unique_items: list[RetrievedRetrievalItem] = []
    for item in items:
        key = (_source_key(item), item.page, item.chunk_id)
        if key in seen:
            continue
        seen.add(key)
        unique_items.append(item)
        if len(unique_items) >= k:
            break
    return unique_items


def compute_recall_at_k(expected: list[ExpectedRetrievalItem], retrieved: list[RetrievedRetrievalItem], k: int) -> float:
    expected_pages = _page_keys(expected)
    if not expected_pages:
        return 0.0
    retrieved_pages = _page_keys(_top_unique(retrieved, k))
    return len(expected_pages & retrieved_pages) / len(expected_pages)


def compute_precision_at_k(expected: list[ExpectedRetrievalItem], retrieved: list[RetrievedRetrievalItem], k: int) -> float:
    top_items = _top_unique(retrieved, k)
    if not top_items:
        return 0.0
    expected_pages = _page_keys(expected)
    retrieved_pages = _page_keys(top_items)
    return len(expected_pages & retrieved_pages) / len(top_items)


def compute_mrr_at_k(expected: list[ExpectedRetrievalItem], retrieved: list[RetrievedRetrievalItem], k: int) -> float:
    expected_pages = _page_keys(expected)
    if not expected_pages:
        return 0.0
    for rank, item in enumerate(_top_unique(retrieved, k), start=1):
        if item.page is not None and any(
            (source_key, item.page) in expected_pages
            for source_key in _source_key_options(item)
        ):
            return 1.0 / rank
    return 0.0


def _matching_expected_page_indexes(
    expected: list[ExpectedRetrievalItem],
    item: RetrievedRetrievalItem,
) -> list[int]:
    if item.page is None:
        return []
    item_source_keys = _source_key_options(item)
    matches: list[int] = []
    for index, expected_item in enumerate(expected):
        if expected_item.page is None or int(expected_item.page) != int(item.page):
            continue
        if item_source_keys & _source_key_options(expected_item):
            matches.append(index)
    return matches


def compute_ndcg_at_k(expected: list[ExpectedRetrievalItem], retrieved: list[RetrievedRetrievalItem], k: int) -> float:
    expected_with_pages = [item for item in expected if item.page is not None]
    if not expected_with_pages:
        return 0.0

    top_items = _top_unique(retrieved, k)
    if not top_items:
        return 0.0

    dcg = 0.0
    matched_expected_indexes: set[int] = set()
    for rank, item in enumerate(top_items, start=1):
        matching_indexes = [
            index
            for index in _matching_expected_page_indexes(expected_with_pages, item)
            if index not in matched_expected_indexes
        ]
        if matching_indexes:
            matched_expected_indexes.add(matching_indexes[0])
            dcg += 1.0 / log2(rank + 1)

    ideal_hits = min(len(expected_with_pages), k)
    if ideal_hits <= 0:
        return 0.0
    idcg = sum(1.0 / log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg else 0.0
    return max(0.0, min(1.0, ndcg))


def compute_source_hit_at_k(expected: list[ExpectedRetrievalItem], retrieved: list[RetrievedRetrievalItem], k: int) -> float:
    return 1.0 if _source_keys(expected) & _source_keys(_top_unique(retrieved, k)) else 0.0


def compute_doc_hit_at_k(expected: list[ExpectedRetrievalItem], retrieved: list[RetrievedRetrievalItem], k: int) -> float:
    return compute_source_hit_at_k(expected, retrieved, k)


def compute_pdf_page_hit_at_k(expected: list[ExpectedRetrievalItem], retrieved: list[RetrievedRetrievalItem], k: int) -> float:
    return 1.0 if _page_keys(expected) & _page_keys(_top_unique(retrieved, k)) else 0.0


def compute_page_hit_at_k(expected: list[ExpectedRetrievalItem], retrieved: list[RetrievedRetrievalItem], k: int) -> float:
    return compute_pdf_page_hit_at_k(expected, retrieved, k)


def compute_page_label_hit_at_k(expected: list[ExpectedRetrievalItem], retrieved: list[RetrievedRetrievalItem], k: int) -> float:
    return 1.0 if _page_label_keys(expected) & _page_label_keys(_top_unique(retrieved, k)) else 0.0


def compute_chunk_hit_at_k(expected: list[ExpectedRetrievalItem], retrieved: list[RetrievedRetrievalItem], k: int) -> float:
    return 1.0 if _chunk_keys(_top_unique(retrieved, k)) else 0.0 if expected else 0.0


def compute_retrieval_metrics_for_question(
    question: GoldQuestion,
    retrieved_chunks: list[Any],
    k: int,
) -> dict[str, Any]:
    if not question.should_answer:
        return {"unsupported": True, "skipped_todo": False}
    if question_has_todo(question):
        return {"unsupported": False, "skipped_todo": True}

    expected = normalize_expected_sources(question)
    retrieved = normalize_retrieved_chunks(retrieved_chunks)
    return {
        "unsupported": False,
        "skipped_todo": False,
        "recall_at_k": compute_recall_at_k(expected, retrieved, k),
        "precision_at_k": compute_precision_at_k(expected, retrieved, k),
        "mrr_at_k": compute_mrr_at_k(expected, retrieved, k),
        "ndcg_at_k": compute_ndcg_at_k(expected, retrieved, k),
        "source_hit_at_k": compute_source_hit_at_k(expected, retrieved, k),
        "page_hit_at_k": compute_page_hit_at_k(expected, retrieved, k),
        "pdf_page_hit_at_k": compute_pdf_page_hit_at_k(expected, retrieved, k),
        "page_label_hit_at_k": compute_page_label_hit_at_k(expected, retrieved, k),
        "doc_hit_at_k": compute_doc_hit_at_k(expected, retrieved, k),
        "chunk_hit_at_k": compute_chunk_hit_at_k(expected, retrieved, k),
    }


def aggregate_retrieval_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    unsupported_count = sum(1 for result in results if result.get("unsupported"))
    skipped_todo_count = sum(1 for result in results if result.get("skipped_todo"))
    evaluated = [
        result
        for result in results
        if not result.get("unsupported") and not result.get("skipped_todo")
    ]
    metric_names = (
        "recall_at_k",
        "precision_at_k",
        "mrr_at_k",
        "ndcg_at_k",
        "source_hit_at_k",
        "page_hit_at_k",
        "pdf_page_hit_at_k",
        "page_label_hit_at_k",
        "doc_hit_at_k",
        "chunk_hit_at_k",
    )
    summary: dict[str, Any] = {
        "total_questions": len(results),
        "evaluated_questions": len(evaluated),
        "skipped_todo_count": skipped_todo_count,
        "unsupported_questions_count": unsupported_count,
    }
    for metric_name in metric_names:
        summary[metric_name] = (
            sum(float(result.get(metric_name, 0.0)) for result in evaluated) / len(evaluated)
            if evaluated
            else 0.0
        )
    return summary


__all__ = [
    "ExpectedRetrievalItem",
    "RetrievedRetrievalItem",
    "aggregate_retrieval_metrics",
    "compute_chunk_hit_at_k",
    "compute_doc_hit_at_k",
    "compute_mrr_at_k",
    "compute_ndcg_at_k",
    "compute_page_hit_at_k",
    "compute_page_label_hit_at_k",
    "compute_pdf_page_hit_at_k",
    "compute_precision_at_k",
    "compute_recall_at_k",
    "compute_retrieval_metrics_for_question",
    "compute_source_hit_at_k",
    "normalize_expected_sources",
    "normalize_retrieved_chunks",
    "question_has_todo",
]
