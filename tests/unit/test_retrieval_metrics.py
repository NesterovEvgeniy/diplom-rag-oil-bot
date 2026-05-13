import pytest

from src.evaluation.gold_dataset import GoldExpectedSource, GoldQuestion
from src.evaluation.retrieval_metrics import (
    ExpectedRetrievalItem,
    RetrievedRetrievalItem,
    aggregate_retrieval_metrics,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_page_hit_at_k,
    compute_page_label_hit_at_k,
    compute_pdf_page_hit_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_retrieval_metrics_for_question,
    compute_source_hit_at_k,
)
from src.schemas import RetrievedChunk


def _question(
    *,
    should_answer: bool = True,
    question: str = "что сказано?",
    expected_answer: str = "answer",
) -> GoldQuestion:
    return GoldQuestion(
        question_id="q1",
        question=question,
        expected_answer=expected_answer,
        question_type="fact",
        difficulty="easy",
        expected_sources=[
            GoldExpectedSource(
                source_filename="hill_doterra_essential_oils_chemistry.pdf",
                display_title="Hill",
                pdf_pages=[10],
                page_labels=["1"],
            )
        ]
        if should_answer
        else [],
        alternative_sources=[],
        should_answer=should_answer,
        notes="",
    )


def _retrieved(page: int = 10, page_label: str = "1") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"c-{page}",
        doc_id="hill-doc",
        source_filename="hill_doterra_essential_oils_chemistry.pdf",
        page=page,
        page_label=page_label,
        text="text",
        final_score=0.9,
    )


def test_exact_source_page_and_page_label_hit() -> None:
    expected = [
        ExpectedRetrievalItem(
            source_filename="hill_doterra_essential_oils_chemistry.pdf",
            page=10,
            page_label="1",
        )
    ]
    retrieved = [
        RetrievedRetrievalItem(
            source_filename="hill_doterra_essential_oils_chemistry.pdf",
            page=10,
            page_label="1",
        )
    ]

    assert compute_source_hit_at_k(expected, retrieved, 10) == 1.0
    assert compute_pdf_page_hit_at_k(expected, retrieved, 10) == 1.0
    assert compute_page_label_hit_at_k(expected, retrieved, 10) == 1.0
    assert compute_page_hit_at_k(expected, retrieved, 10) == 1.0


def test_precision_recall_and_mrr_at_k() -> None:
    expected = [ExpectedRetrievalItem(source_filename="book.pdf", page=2, page_label="2")]
    retrieved = [
        RetrievedRetrievalItem(source_filename="other.pdf", page=1, page_label="1"),
        RetrievedRetrievalItem(source_filename="book.pdf", page=2, page_label="2"),
    ]

    assert compute_recall_at_k(expected, retrieved, 2) == 1.0
    assert compute_precision_at_k(expected, retrieved, 2) == 0.5
    assert compute_mrr_at_k(expected, retrieved, 2) == 0.5
    assert compute_ndcg_at_k(expected, retrieved, 2) == pytest.approx(0.6309297535714575)


def test_ndcg_relevant_result_at_rank_one_is_one() -> None:
    expected = [ExpectedRetrievalItem(source_filename="book.pdf", page=2, page_label="2")]
    retrieved = [RetrievedRetrievalItem(source_filename="book.pdf", page=2, page_label="2")]

    assert compute_ndcg_at_k(expected, retrieved, 10) == 1.0


def test_ndcg_without_relevant_result_is_zero() -> None:
    expected = [ExpectedRetrievalItem(source_filename="book.pdf", page=2, page_label="2")]
    retrieved = [RetrievedRetrievalItem(source_filename="other.pdf", page=2, page_label="2")]

    assert compute_ndcg_at_k(expected, retrieved, 10) == 0.0


def test_ndcg_with_multiple_gold_references_is_capped_at_one() -> None:
    expected = [
        ExpectedRetrievalItem(source_filename="book.pdf", page=2, page_label="2"),
        ExpectedRetrievalItem(source_filename="book.pdf", page=3, page_label="3"),
    ]
    retrieved = [
        RetrievedRetrievalItem(source_filename="book.pdf", page=2, page_label="2", chunk_id="c1"),
        RetrievedRetrievalItem(source_filename="book.pdf", page=2, page_label="2", chunk_id="c2"),
        RetrievedRetrievalItem(source_filename="book.pdf", page=3, page_label="3", chunk_id="c3"),
    ]

    ndcg = compute_ndcg_at_k(expected, retrieved, 10)

    assert 0.0 <= ndcg <= 1.0
    assert ndcg < 1.0


def test_question_ndcg_metric_is_always_in_normalized_range() -> None:
    metrics = compute_retrieval_metrics_for_question(
        _question(),
        [
            _retrieved(),
            RetrievedChunk(
                chunk_id="duplicate-page",
                doc_id="hill-doc",
                source_filename="hill_doterra_essential_oils_chemistry.pdf",
                page=10,
                page_label="1",
                text="text",
                final_score=0.8,
            ),
        ],
        k=10,
    )

    assert 0.0 <= metrics["ndcg_at_k"] <= 1.0


def test_duplicate_retrieved_chunks_do_not_inflate_precision() -> None:
    expected = [ExpectedRetrievalItem(source_filename="book.pdf", page=2, page_label="2")]
    retrieved = [
        RetrievedRetrievalItem(source_filename="book.pdf", page=2, page_label="2", chunk_id="same"),
        RetrievedRetrievalItem(source_filename="book.pdf", page=2, page_label="2", chunk_id="same"),
    ]

    assert compute_precision_at_k(expected, retrieved, 10) == 1.0


def test_empty_retrieved_list_returns_zero_metrics() -> None:
    metrics = compute_retrieval_metrics_for_question(_question(), [], k=10)

    assert metrics["recall_at_k"] == 0.0
    assert metrics["precision_at_k"] == 0.0
    assert metrics["mrr_at_k"] == 0.0
    assert metrics["ndcg_at_k"] == 0.0
    assert metrics["page_hit_at_k"] == 0.0


def test_should_answer_false_is_marked_unsupported() -> None:
    metrics = compute_retrieval_metrics_for_question(
        _question(should_answer=False),
        [_retrieved()],
        k=10,
    )

    assert metrics == {"unsupported": True, "skipped_todo": False}


def test_todo_entries_are_skipped() -> None:
    metrics = compute_retrieval_metrics_for_question(
        _question(question="TODO", expected_answer="TODO"),
        [_retrieved()],
        k=10,
    )

    assert metrics == {"unsupported": False, "skipped_todo": True}


def test_aggregate_retrieval_metrics_counts_skipped_and_unsupported() -> None:
    summary = aggregate_retrieval_metrics(
        [
            compute_retrieval_metrics_for_question(_question(), [_retrieved()], k=10),
            compute_retrieval_metrics_for_question(_question(should_answer=False), [], k=10),
            compute_retrieval_metrics_for_question(_question(question="TODO"), [], k=10),
        ]
    )

    assert summary["total_questions"] == 3
    assert summary["evaluated_questions"] == 1
    assert summary["unsupported_questions_count"] == 1
    assert summary["skipped_todo_count"] == 1
    assert summary["recall_at_k"] == 1.0
    assert summary["ndcg_at_k"] == 1.0
    assert summary["page_hit_at_k"] == 1.0
