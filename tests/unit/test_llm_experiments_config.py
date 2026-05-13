import json
from pathlib import Path

import pytest

from scripts.smoke_test_llm_experiments_config import (
    LlmExperimentsConfigError,
    count_jsonl_lines,
    validate_llm_experiments_config,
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
        "fixed_embedding_run_id": "bge_m3",
        "fixed_embedding_model": "text-embedding-bge-m3",
        "fixed_embedding_dim": 1024,
        "fixed_qdrant_collection": "aroma_chunks_bge_m3_v2",
        "llm_temperature": 0.1,
        "llm_max_tokens": 2048,
        "llm_timeout": 300,
        "runs": [
            {
                "run_id": "qwen2_5_7b_instruct_baseline",
                "llm_model": "qwen2.5-7b-instruct",
                "status": "passed_smoke",
            },
            {
                "run_id": "qwen3_5_9b",
                "llm_model": "qwen/qwen3.5-9b",
                "status": "failed_smoke",
            },
            {
                "run_id": "qwen3_8b_q4_k_m",
                "llm_model": "qwen/qwen3-8b",
                "status": "failed_smoke",
            },
            {
                "run_id": "mistral_nemo_12b_instruct_q4_k_m",
                "llm_model": "mistralai-mistral-nemo-instruct-2407",
                "status": "passed_smoke",
            },
            {
                "run_id": "llama_3_1_8b_instruct_q4_k_m",
                "llm_model": "meta-llama-3.1-8b-instruct",
                "status": "passed_smoke",
            },
            {
                "run_id": "optional_model",
                "llm_model": "optional/model",
                "status": "optional_planned",
            },
        ],
    }


def test_valid_fake_config_passes(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))

    validate_llm_experiments_config(config)


def test_duplicate_run_id_fails(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["runs"][1]["run_id"] = "qwen2_5_7b_instruct_baseline"

    with pytest.raises(LlmExperimentsConfigError, match="duplicate run_id"):
        validate_llm_experiments_config(config)


def test_missing_required_qwen_baseline_fails(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["runs"] = [run for run in config["runs"] if run["run_id"] != "qwen2_5_7b_instruct_baseline"]

    with pytest.raises(LlmExperimentsConfigError, match="qwen2_5_7b_instruct_baseline"):
        validate_llm_experiments_config(config)


def test_missing_required_qwen3_candidate_fails(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["runs"] = [run for run in config["runs"] if run["run_id"] != "qwen3_5_9b"]

    with pytest.raises(LlmExperimentsConfigError, match="qwen3_5_9b"):
        validate_llm_experiments_config(config)


def test_empty_llm_model_fails(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["runs"][0]["llm_model"] = ""

    with pytest.raises(LlmExperimentsConfigError, match="llm_model"):
        validate_llm_experiments_config(config)


def test_runtime_collection_is_forbidden(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["fixed_qdrant_collection"] = "aroma_chunks"

    with pytest.raises(LlmExperimentsConfigError, match="fixed_qdrant_collection"):
        validate_llm_experiments_config(config)


def test_wrong_fixed_embedding_dim_fails(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["fixed_embedding_dim"] = 768

    with pytest.raises(LlmExperimentsConfigError, match="fixed_embedding_dim"):
        validate_llm_experiments_config(config)


def test_gold_v2_contains_60_questions() -> None:
    assert count_jsonl_lines("data/evaluation/gold/experimental_gold_questions_v2.jsonl") == 60


def test_optional_models_do_not_block_validator(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))
    config["runs"] = [
        run for run in config["runs"] if run["status"] != "optional_planned"
    ]

    validate_llm_experiments_config(config)


def test_qwen3_8b_candidate_is_valid_failed_smoke_run(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))

    validate_llm_experiments_config(config)

    qwen3_8b_runs = [
        run for run in config["runs"] if run["run_id"] == "qwen3_8b_q4_k_m"
    ]
    assert qwen3_8b_runs == [
        {
            "run_id": "qwen3_8b_q4_k_m",
            "llm_model": "qwen/qwen3-8b",
            "status": "failed_smoke",
        }
    ]


def test_mistral_nemo_candidate_is_valid_passed_smoke_run(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))

    validate_llm_experiments_config(config)

    mistral_runs = [
        run for run in config["runs"] if run["run_id"] == "mistral_nemo_12b_instruct_q4_k_m"
    ]
    assert mistral_runs == [
        {
            "run_id": "mistral_nemo_12b_instruct_q4_k_m",
            "llm_model": "mistralai-mistral-nemo-instruct-2407",
            "status": "passed_smoke",
        }
    ]


def test_llama_3_1_candidate_is_valid_passed_smoke_run(tmp_path: Path) -> None:
    config = _valid_config(_write_gold(tmp_path / "gold.jsonl"))

    validate_llm_experiments_config(config)

    llama_runs = [
        run for run in config["runs"] if run["run_id"] == "llama_3_1_8b_instruct_q4_k_m"
    ]
    assert llama_runs == [
        {
            "run_id": "llama_3_1_8b_instruct_q4_k_m",
            "llm_model": "meta-llama-3.1-8b-instruct",
            "status": "passed_smoke",
        }
    ]
