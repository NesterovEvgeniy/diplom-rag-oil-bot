from pathlib import Path

from scripts.compute_retrieval_context_triad import (
    aggregate_summary,
    compute_question_metrics,
    compute_retrieval_context_triad,
    infer_embedding_dim,
    reference_pairs,
)
from src.evaluation.gold_dataset import GoldExpectedSource, GoldQuestion
from src.schemas import RetrievedChunk


def _question(should_answer: bool = True) -> GoldQuestion:
    return GoldQuestion(
        question_id="q1",
        question="question",
        expected_answer="answer",
        question_type="factual",
        difficulty="easy",
        expected_sources=[
            GoldExpectedSource(
                source_filename="source.pdf",
                pdf_pages=[10, 11],
                page_labels=["10", "11"],
            )
        ]
        if should_answer
        else [],
        alternative_sources=[
            GoldExpectedSource(
                source_filename="alt.pdf",
                pdf_pages=[20],
                page_labels=["20"],
            )
        ]
        if should_answer
        else [],
        should_answer=should_answer,
    )


def _chunk(source: str, page: int, chunk_id: str = "chunk") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="doc",
        source_filename=source,
        page=page,
        page_label=str(page),
        text="text",
        final_score=1.0,
    )


def _valid_gold_question() -> GoldQuestion:
    return GoldQuestion(
        question_id="q_valid",
        question="valid question",
        expected_answer="answer",
        question_type="factual",
        difficulty="easy",
        expected_sources=[
            GoldExpectedSource(
                source_filename="festi_aromatherapy_family_health_2017.pdf",
                pdf_pages=[26],
                page_labels=["25"],
            )
        ],
        should_answer=True,
    )


def test_reference_pairs_include_primary_and_alternative() -> None:
    assert reference_pairs(_question()) == {
        ("source.pdf", 10),
        ("source.pdf", 11),
        ("alt.pdf", 20),
    }


def test_context_precision_at_k() -> None:
    metrics = compute_question_metrics(
        question=_question(),
        retrieved_chunks=[
            _chunk("source.pdf", 10, "a"),
            _chunk("noise.pdf", 99, "b"),
        ],
        k=10,
    )

    assert metrics["context_precision_at_k"] == 0.5


def test_context_recall_at_k() -> None:
    metrics = compute_question_metrics(
        question=_question(),
        retrieved_chunks=[
            _chunk("source.pdf", 10, "a"),
            _chunk("alt.pdf", 20, "b"),
        ],
        k=10,
    )

    assert metrics["context_recall_at_k"] == 2 / 3


def test_source_and_page_hit() -> None:
    source_only = compute_question_metrics(
        question=_question(),
        retrieved_chunks=[_chunk("source.pdf", 99, "a")],
        k=10,
    )
    page_match = compute_question_metrics(
        question=_question(),
        retrieved_chunks=[_chunk("source.pdf", 10, "a")],
        k=10,
    )

    assert source_only["source_hit_at_k"] == 1.0
    assert source_only["page_hit_at_k"] == 0.0
    assert page_match["page_hit_at_k"] == 1.0


def test_no_retrieval_results_are_graceful() -> None:
    metrics = compute_question_metrics(question=_question(), retrieved_chunks=[], k=10)

    assert metrics["context_precision_at_k"] == 0.0
    assert metrics["context_recall_at_k"] == 0.0
    assert metrics["warning"] == "no retrieval results"


def test_aggregate_summary_averages_metrics() -> None:
    summary = aggregate_summary(
        rows=[
            {"context_precision_at_k": 0.5, "context_recall_at_k": 1.0, "source_hit_at_k": 1.0, "page_hit_at_k": 1.0},
            {"context_precision_at_k": 0.0, "context_recall_at_k": 0.0, "source_hit_at_k": 0.0, "page_hit_at_k": 0.0},
        ],
        questions_total=3,
        strict_questions=1,
        output_dir="out",
        gold="gold.jsonl",
        collection="collection",
        embedding_model="text-embedding-bge-m3",
        k=10,
    )

    assert summary["context_precision_at_k"] == 0.25
    assert summary["context_recall_at_k"] == 0.5
    assert summary["source_hit_at_k"] == 0.5
    assert summary["page_hit_at_k"] == 0.5


def test_compute_with_fake_retriever_does_not_call_live_llm(tmp_path: Path, monkeypatch) -> None:
    import scripts.compute_retrieval_context_triad as script

    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text(_valid_gold_question().model_dump_json() + "\n", encoding="utf-8")
    monkeypatch.setattr(script, "load_and_validate_gold_questions", lambda *args, **kwargs: [_valid_gold_question()])

    class FakeRetriever:
        def search(self, query: str, top_k_final: int):
            return [_chunk("festi_aromatherapy_family_health_2017.pdf", 26, "a")]

    output_dir = tmp_path / "snapshot"
    compute_retrieval_context_triad(
        gold=gold_path,
        collection="collection",
        embedding_model="text-embedding-bge-m3",
        k=10,
        output_dir=output_dir,
        retriever=FakeRetriever(),
    )

    assert (output_dir / "retrieval_contexts.jsonl").exists()
    assert (output_dir / "retrieval_context_summary.json").exists()


def test_infer_embedding_dim_for_bge() -> None:
    assert infer_embedding_dim("text-embedding-bge-m3") == 1024
