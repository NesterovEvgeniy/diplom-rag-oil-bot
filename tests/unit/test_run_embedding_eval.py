import argparse
import json
from types import SimpleNamespace

from src.evaluation import run_embedding_eval as runner


def _fake_evaluator(config, questions, corpus_name, retriever_mode, k, fixed_llm_model):
    return runner.build_embedding_result_row(
        config=config,
        corpus_name=corpus_name,
        retriever_mode=retriever_mode,
        k=k,
        fixed_llm_model=fixed_llm_model,
        metrics={
            "total_questions": len(questions),
            "evaluated_questions": 6,
            "unsupported_questions_count": 3,
            "skipped_todo_count": 0,
            "recall_at_k": 1.0,
            "precision_at_k": 0.1,
            "mrr_at_k": 0.9,
            "ndcg_at_k": 1.2,
            "source_hit_at_k": 1.0,
            "page_hit_at_k": 1.0,
            "pdf_page_hit_at_k": 1.0,
            "page_label_hit_at_k": 1.0,
            "doc_hit_at_k": 1.0,
            "chunk_hit_at_k": 1.0,
        },
        retrieval_time_sec=3.0,
        created_at="2026-05-04T00:00:00",
    )


def test_parse_embedding_run_creates_config() -> None:
    config = runner.parse_embedding_run(
        "model=text-embedding-nomic-embed-text-v1.5,collection=aroma_chunks,dim=768"
    )

    assert config.embedding_model == "text-embedding-nomic-embed-text-v1.5"
    assert config.qdrant_collection == "aroma_chunks"
    assert config.embedding_dim == 768


def test_configs_from_args_uses_baseline_arguments() -> None:
    args = argparse.Namespace(
        embedding_run=[],
        embedding_model="baseline-model",
        collection="baseline_collection",
        embedding_dim=768,
    )

    configs = runner.configs_from_args(args)

    assert configs == [
        runner.EmbeddingEvalConfig(
            embedding_model="baseline-model",
            qdrant_collection="baseline_collection",
            embedding_dim=768,
        )
    ]


def test_parse_args_uses_settings_llm_model_when_not_explicit(monkeypatch) -> None:
    runner.get_settings.cache_clear()
    monkeypatch.setenv("LLM_MODEL", "test-llm-model-from-env")
    monkeypatch.setattr("sys.argv", ["prog"])

    try:
        args = runner.parse_args()
    finally:
        runner.get_settings.cache_clear()

    assert args.fixed_llm_model == "test-llm-model-from-env"


def test_parse_args_preserves_explicit_fixed_llm_model(monkeypatch) -> None:
    monkeypatch.setattr(
        runner,
        "get_settings",
        lambda: SimpleNamespace(
            embed_model="embed-model",
            qdrant_collection="collection",
            embed_dim=768,
            llm_model="qwen2.5-7b-instruct",
        ),
    )
    monkeypatch.setattr("sys.argv", ["prog", "--fixed-llm-model", "explicit-model"])

    args = runner.parse_args()

    assert args.fixed_llm_model == "explicit-model"


def test_build_summary_marks_embedding_evaluation() -> None:
    run = {
        "embedding_model": "model-a",
        "recall_at_k": 0.8,
        "mrr_at_k": 0.7,
    }

    summary = runner.build_summary(
        runs=[run],
        gold_path="gold.jsonl",
        corpus_name="experimental",
        retriever_mode="hybrid",
        k=10,
        fixed_llm_model="qwen2.5-7b-instruct",
        created_at="2026-05-04T00:00:00",
    )

    assert summary["evaluation_type"] == "embedding"
    assert summary["fixed_components"]["llm_called"] is False
    assert summary["fixed_components"]["fixed_llm_model"] == "qwen2.5-7b-instruct"
    assert summary["best_by_recall_at_k"] == run
    assert summary["best_by_mrr_at_k"] == run


def test_resolve_default_fixed_llm_model_uses_settings_value() -> None:
    resolved = runner.resolve_default_fixed_llm_model(
        settings_getter=lambda: SimpleNamespace(llm_model="qwen2.5-7b-instruct")
    )

    assert resolved == "qwen2.5-7b-instruct"


def test_resolve_default_fixed_llm_model_falls_back_to_demo_model() -> None:
    resolved = runner.resolve_default_fixed_llm_model(
        settings_getter=lambda: SimpleNamespace(llm_model="")
    )

    assert resolved == "qwen2.5-7b-instruct"


def test_explicit_fixed_llm_model_is_preserved_in_summary() -> None:
    summary = runner.build_summary(
        runs=[],
        gold_path="gold.jsonl",
        corpus_name="experimental",
        retriever_mode="hybrid",
        k=10,
        fixed_llm_model="explicit-model",
        created_at="2026-05-04T00:00:00",
    )

    assert summary["fixed_components"]["fixed_llm_model"] == "explicit-model"
    assert summary["fixed_components"]["llm_called"] is False


def test_result_row_contains_required_metrics_and_caps_ndcg() -> None:
    row = runner.build_embedding_result_row(
        config=runner.EmbeddingEvalConfig("model-a", "collection-a", 768),
        corpus_name="experimental",
        retriever_mode="hybrid",
        k=10,
        fixed_llm_model="qwen2.5-7b-instruct",
        metrics={
            "total_questions": 9,
            "evaluated_questions": 6,
            "unsupported_questions_count": 3,
            "skipped_todo_count": 0,
            "recall_at_k": 1.0,
            "mrr_at_k": 0.9,
            "ndcg_at_k": 1.3,
            "source_hit_at_k": 1.0,
            "page_hit_at_k": 1.0,
            "chunk_hit_at_k": 1.0,
        },
        retrieval_time_sec=3.0,
        created_at="2026-05-04T00:00:00",
    )

    for field in runner.REQUIRED_RESULT_FIELDS:
        assert field in row
    assert row["avg_retrieval_time_sec_per_question"] == 0.5
    assert row["avg_retrieval_time_sec_per_evaluated_question"] == 0.5
    assert row["ndcg_at_k"] == 1.0
    assert row["fixed_llm_model"] == "qwen2.5-7b-instruct"


def test_collection_from_embedding_config_is_passed_to_hybrid_dense_retriever(monkeypatch) -> None:
    calls = {}

    class FakeDenseRetriever:
        def __init__(self, corpus_name, collection_name=None):
            calls["corpus_name"] = corpus_name
            calls["collection_name"] = collection_name

    class FakeHybridRetriever:
        def __init__(self, dense_retriever=None, corpus_name=None, top_k_final=None):
            self.dense_retriever = dense_retriever
            self.corpus_name = corpus_name
            self.top_k_final = top_k_final

    monkeypatch.setattr(runner, "CorpusDenseRetriever", FakeDenseRetriever)
    monkeypatch.setattr(runner, "HybridRetriever", FakeHybridRetriever)

    retriever = runner.create_retriever_for_embedding_config(
        config=runner.EmbeddingEvalConfig(
            embedding_model="custom-model",
            qdrant_collection="custom_collection",
            embedding_dim=768,
        ),
        retriever_mode="hybrid",
        corpus_name="experimental",
        k=10,
    )

    assert calls["corpus_name"] == "experimental"
    assert calls["collection_name"] == "custom_collection"
    assert isinstance(retriever.dense_retriever, FakeDenseRetriever)
    assert retriever.corpus_name == "experimental"
    assert retriever.top_k_final == 10


def test_run_embedding_evaluation_writes_summary_jsonl_and_csv(tmp_path) -> None:
    run_dir = runner.run_embedding_evaluation(
        configs=[
            runner.EmbeddingEvalConfig(
                embedding_model="text-embedding-nomic-embed-text-v1.5",
                qdrant_collection="aroma_chunks",
                embedding_dim=768,
            )
        ],
        output_dir=tmp_path,
        evaluator=_fake_evaluator,
    )

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    jsonl_lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    csv_text = (run_dir / "results.csv").read_text(encoding="utf-8")

    assert summary["evaluation_type"] == "embedding"
    assert summary["runs"][0]["embedding_model"] == "text-embedding-nomic-embed-text-v1.5"
    assert summary["runs"][0]["qdrant_collection"] == "aroma_chunks"
    assert summary["runs"][0]["fixed_llm_model"] == "qwen2.5-7b-instruct"
    assert summary["fixed_components"]["llm_called"] is False
    assert 0.0 <= summary["runs"][0]["ndcg_at_k"] <= 1.0
    assert len(jsonl_lines) == 1
    assert "embedding_model" in csv_text
    assert "avg_retrieval_time_sec_per_evaluated_question" in csv_text
    assert "text-embedding-nomic-embed-text-v1.5" in csv_text
