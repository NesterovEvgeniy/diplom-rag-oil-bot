from scripts.compute_rag_triad_metrics import (
    context_metrics,
    faithfulness_proxy,
    gold_reference_pairs,
)


def _gold(should_answer: bool = True) -> dict:
    return {
        "should_answer": should_answer,
        "expected_sources": [
            {"source_filename": "source.pdf", "pdf_pages": [1, 2]},
        ],
        "alternative_sources": [
            {"source_filename": "alt.pdf", "pdf_pages": [5]},
        ],
    }


def _success_answer() -> dict:
    return {
        "status": "success",
        "citation_valid": True,
        "citations": [{"source_filename": "source.pdf", "page": 1}],
        "retrieved_chunks": [
            {"source_filename": "source.pdf", "page": 1},
            {"source_filename": "noise.pdf", "page": 99},
        ],
    }


def test_load_gold_references_from_primary_and_alternative() -> None:
    assert gold_reference_pairs(_gold()) == {
        ("source.pdf", 1),
        ("source.pdf", 2),
        ("alt.pdf", 5),
    }


def test_relevant_context_by_source_page_precision() -> None:
    metrics, warnings = context_metrics(answer=_success_answer(), gold_refs={("source.pdf", 1)}, k=10)

    assert warnings == []
    assert metrics["context_precision"] == 0.5


def test_context_recall_at_k() -> None:
    metrics, _warnings = context_metrics(
        answer=_success_answer(),
        gold_refs={("source.pdf", 1), ("source.pdf", 2)},
        k=10,
    )

    assert metrics["context_recall"] == 0.5
    assert metrics["source_hit"] == 1.0
    assert metrics["page_hit"] == 1.0


def test_faithfulness_proxy_for_correct_answer() -> None:
    value, warnings = faithfulness_proxy(_success_answer(), {"should_answer": True}, k=10)

    assert warnings == []
    assert value == 1


def test_faithfulness_proxy_for_correct_refusal() -> None:
    value, warnings = faithfulness_proxy({"status": "no_answer"}, {"should_answer": False}, k=10)

    assert warnings == []
    assert value == 1


def test_faithfulness_proxy_for_unsupported_generation() -> None:
    value, warnings = faithfulness_proxy(_success_answer(), {"should_answer": False}, k=10)

    assert warnings == []
    assert value == 0


def test_missing_retrieved_contexts_are_graceful() -> None:
    metrics, warnings = context_metrics(
        answer={"status": "success"},
        gold_refs={("source.pdf", 1)},
        k=10,
    )

    assert metrics["context_precision"] is None
    assert metrics["context_recall"] is None
    assert warnings


def test_script_does_not_import_live_llm_runner() -> None:
    import scripts.compute_rag_triad_metrics as script

    assert not hasattr(script, "run_llm_evaluation")
