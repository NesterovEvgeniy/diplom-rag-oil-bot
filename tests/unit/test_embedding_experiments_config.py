import json
from pathlib import Path

import pytest

from scripts.smoke_test_embedding_experiments_config import (
    EmbeddingExperimentsConfigError,
    count_jsonl_lines,
    validate_embedding_experiments_config,
)


def _write_gold(path: Path, count: int = 60) -> Path:
    path.write_text(
        "\n".join(json.dumps({"question_id": f"q{i}"}) for i in range(count)) + "\n",
        encoding="utf-8",
    )
    return path


def _valid_config(gold_path: Path) -> dict:
    return {
        "gold_path": str(gold_path),
        "corpus": "experimental",
        "retriever": "hybrid",
        "k": 10,
        "fixed_llm_model": "qwen2.5-7b-instruct",
        "runs": [
            {
                "run_id": "run_a",
                "embedding_model": "model-a",
                "embedding_dim": 768,
                "qdrant_collection": "collection_a",
                "status": "planned",
            },
            {
                "run_id": "run_b",
                "embedding_model": "model-b",
                "embedding_dim": 1024,
                "qdrant_collection": "collection_b",
                "status": "planned_dim_to_verify",
            },
        ],
    }


def test_valid_fake_config_passes(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))

    validate_embedding_experiments_config(config)


def test_duplicate_run_id_fails(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["runs"][1]["run_id"] = "run_a"

    with pytest.raises(EmbeddingExperimentsConfigError, match="duplicate run_id"):
        validate_embedding_experiments_config(config)


def test_duplicate_qdrant_collection_fails(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["runs"][1]["qdrant_collection"] = "collection_a"

    with pytest.raises(EmbeddingExperimentsConfigError, match="duplicate qdrant_collection"):
        validate_embedding_experiments_config(config)


def test_empty_embedding_model_fails(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["runs"][0]["embedding_model"] = ""

    with pytest.raises(EmbeddingExperimentsConfigError, match="embedding_model"):
        validate_embedding_experiments_config(config)


def test_non_positive_embedding_dim_fails(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["runs"][0]["embedding_dim"] = 0

    with pytest.raises(EmbeddingExperimentsConfigError, match="embedding_dim must be positive"):
        validate_embedding_experiments_config(config)


def test_production_collection_for_planned_run_fails(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["runs"][0]["qdrant_collection"] = "aroma_chunks"

    with pytest.raises(EmbeddingExperimentsConfigError, match="production collection"):
        validate_embedding_experiments_config(config)


def test_gold_v2_contains_60_questions() -> None:
    assert count_jsonl_lines("data/evaluation/gold/experimental_gold_questions_v2.jsonl") == 60
