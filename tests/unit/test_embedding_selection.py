import pytest

from scripts.smoke_test_embedding_selection import (
    EmbeddingSelectionError,
    select_best_by_page_hit,
    validate_selection,
)


def _config(selected_collection: str = "aroma_chunks_bge_m3_v2") -> dict:
    return {
        "selected_run_id": "bge_m3",
        "selected_embedding_model": "text-embedding-bge-m3",
        "selected_embedding_dim": 1024,
        "selected_qdrant_collection": selected_collection,
        "runs": [
            {
                "run_id": "nomic",
                "embedding_model": "model-a",
                "embedding_dim": 768,
                "qdrant_collection": "collection_a",
            },
            {
                "run_id": "bge_m3",
                "embedding_model": "text-embedding-bge-m3",
                "embedding_dim": 1024,
                "qdrant_collection": selected_collection,
            },
        ],
    }


def _selection_summary() -> dict:
    return {
        "selected_run_id": "bge_m3",
        "selected_metrics": {
            "recall_at_k": 0.9,
            "precision_at_k": 0.1,
            "mrr_at_k": 0.8,
            "ndcg_at_k": 0.7,
            "source_hit_at_k": 1.0,
            "page_hit_at_k": 0.9,
            "chunk_hit_at_k": 1.0,
            "avg_retrieval_time_sec_per_question": 0.2,
        },
    }


def test_best_by_page_hit_is_selected() -> None:
    rows = [
        {"run_id": "nomic", "page_hit_at_k": "0.7", "mrr_at_k": "0.8", "ndcg_at_k": "0.8"},
        {"run_id": "bge_m3", "page_hit_at_k": "0.9", "mrr_at_k": "0.6", "ndcg_at_k": "0.6"},
    ]

    assert select_best_by_page_hit(rows)["run_id"] == "bge_m3"


def test_tie_breaker_uses_mrr() -> None:
    rows = [
        {"run_id": "a", "page_hit_at_k": "0.9", "mrr_at_k": "0.6", "ndcg_at_k": "0.9"},
        {"run_id": "bge_m3", "page_hit_at_k": "0.9", "mrr_at_k": "0.7", "ndcg_at_k": "0.1"},
    ]

    assert select_best_by_page_hit(rows)["run_id"] == "bge_m3"


def test_selected_run_must_exist() -> None:
    config = _config()
    config["runs"] = []

    with pytest.raises(EmbeddingSelectionError, match="selected run does not exist"):
        validate_selection(
            config=config,
            selection_summary=_selection_summary(),
            comparison_rows=[
                {"run_id": "bge_m3", "page_hit_at_k": "0.9", "mrr_at_k": "0.8", "ndcg_at_k": "0.7"}
            ],
        )


def test_selected_collection_must_not_be_production() -> None:
    config = _config(selected_collection="aroma_chunks")
    config["selected_qdrant_collection"] = "aroma_chunks"

    with pytest.raises(EmbeddingSelectionError, match="selected collection"):
        validate_selection(
            config=config,
            selection_summary=_selection_summary(),
            comparison_rows=[
                {"run_id": "bge_m3", "page_hit_at_k": "0.9", "mrr_at_k": "0.8", "ndcg_at_k": "0.7"}
            ],
        )


def test_missing_selected_metrics_fails() -> None:
    summary = _selection_summary()
    summary["selected_metrics"].pop("page_hit_at_k")

    with pytest.raises(EmbeddingSelectionError, match="missing selected metrics"):
        validate_selection(
            config=_config(),
            selection_summary=summary,
            comparison_rows=[
                {"run_id": "bge_m3", "page_hit_at_k": "0.9", "mrr_at_k": "0.8", "ndcg_at_k": "0.7"}
            ],
        )
