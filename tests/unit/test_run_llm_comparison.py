import json
from pathlib import Path

import pytest

from scripts.run_llm_comparison import (
    LlmComparisonError,
    build_eval_command,
    make_output_dir,
    parse_runs,
    run_llm_comparison,
)


def _config(gold_path: str = "data/evaluation/gold/experimental_gold_questions_v2.jsonl") -> dict:
    return {
        "gold_path": gold_path,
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
                "run_id": "gemma_4_e4b",
                "llm_model": "google/gemma-4-e4b",
                "status": "passed_smoke",
            },
        ],
    }


def _write_config(path: Path, config: dict) -> Path:
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return path


def test_failed_smoke_models_are_excluded() -> None:
    runs = parse_runs(_config())

    assert [run.run_id for run in runs] == [
        "qwen2_5_7b_instruct_baseline",
        "gemma_4_e4b",
    ]


def test_passed_smoke_models_are_included() -> None:
    runs = parse_runs(_config())

    assert {run.status for run in runs} == {"passed_smoke"}
    assert {run.llm_model for run in runs} == {
        "qwen2.5-7b-instruct",
        "google/gemma-4-e4b",
    }


def test_run_id_filter_selects_one_passed_smoke_model() -> None:
    runs = parse_runs(_config(), run_id="gemma_4_e4b")

    assert len(runs) == 1
    assert runs[0].run_id == "gemma_4_e4b"


def test_run_id_filter_for_failed_smoke_model_selects_no_runs() -> None:
    with pytest.raises(LlmComparisonError, match="no passed_smoke runs selected"):
        parse_runs(_config(), run_id="qwen3_5_9b")


def test_build_command_uses_existing_llm_eval_runner(tmp_path: Path) -> None:
    config = _config()
    run = parse_runs(config, run_id="gemma_4_e4b")[0]

    command = build_eval_command(run, config, tmp_path / "batch")

    assert "python -m src.evaluation.run_llm_eval" in command
    assert "--gold data/evaluation/gold/experimental_gold_questions_v2.jsonl" in command
    assert "--embedding-model text-embedding-bge-m3" in command
    assert "--collection aroma_chunks_bge_m3_v2" in command
    assert "--llm-run model=google/gemma-4-e4b,temperature=0.1,max_tokens=2048,timeout=300" in command


def test_make_output_dir_uses_expected_prefix(tmp_path: Path) -> None:
    batch_dir = make_output_dir(tmp_path)

    assert batch_dir.exists()
    assert batch_dir.name.startswith("llm_comparison_")


def test_make_output_dir_avoids_same_second_collision(tmp_path: Path) -> None:
    first_dir = make_output_dir(tmp_path)
    second_dir = make_output_dir(tmp_path)

    assert first_dir != second_dir
    assert second_dir.exists()


def test_dry_run_does_not_call_live_evaluator(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path / "config.json", _config())

    def forbidden_evaluator(*args, **kwargs):
        raise AssertionError("live evaluator must not be called in dry-run")

    batch_dir = run_llm_comparison(
        config_path=config_path,
        output_dir=tmp_path / "out",
        dry_run=True,
        evaluator=forbidden_evaluator,
    )

    summary = json.loads((batch_dir / "summary.json").read_text(encoding="utf-8"))
    plan = json.loads((batch_dir / "plan.json").read_text(encoding="utf-8"))
    commands = (batch_dir / "commands.md").read_text(encoding="utf-8")

    assert summary["status"] == "dry_run"
    assert summary["live_evaluation_executed"] is False
    assert summary["total_runs"] == 2
    assert len(plan["runs"]) == 2
    assert "qwen3_5_9b" not in commands
    assert "$env:EMBED_MODEL" in commands


def test_dry_run_with_run_id_writes_single_model_plan(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path / "config.json", _config())

    batch_dir = run_llm_comparison(
        config_path=config_path,
        output_dir=tmp_path / "out",
        run_id="gemma_4_e4b",
        dry_run=True,
    )

    summary = json.loads((batch_dir / "summary.json").read_text(encoding="utf-8"))
    plan = json.loads((batch_dir / "plan.json").read_text(encoding="utf-8"))

    assert summary["run_ids"] == ["gemma_4_e4b"]
    assert [run["run_id"] for run in plan["runs"]] == ["gemma_4_e4b"]
