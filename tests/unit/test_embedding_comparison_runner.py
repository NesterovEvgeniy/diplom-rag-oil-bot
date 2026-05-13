import json
import subprocess
from pathlib import Path

import pytest

from scripts.run_embedding_comparison import (
    ComparisonRun,
    EmbeddingComparisonError,
    build_eval_command,
    build_per_run_env,
    parse_runs,
    run_subprocess_evaluator,
    run_embedding_comparison,
    select_best,
    validate_config,
)


def _config(gold_path: str = "gold.jsonl") -> dict:
    return {
        "gold_path": gold_path,
        "corpus": "experimental",
        "retriever": "hybrid",
        "k": 10,
        "fixed_llm_model": "qwen2.5-7b-instruct",
        "runs": [
            {
                "run_id": "ready_a",
                "embedding_model": "model-a",
                "embedding_dim": 768,
                "qdrant_collection": "collection_a",
                "status": "ready",
            },
            {
                "run_id": "planned_b",
                "embedding_model": "model-b",
                "embedding_dim": 1024,
                "qdrant_collection": "collection_b",
                "status": "planned",
            },
        ],
    }


def _write_config(path: Path, config: dict) -> Path:
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return path


def test_parse_config_filters_ready_runs() -> None:
    runs = parse_runs(_config(), only_ready=True)

    assert [run.run_id for run in runs] == ["ready_a"]


def test_run_id_filter_selects_single_run() -> None:
    config = _config()
    config["runs"][1]["status"] = "ready"

    runs = parse_runs(config, only_ready=True, run_id="planned_b")

    assert [run.run_id for run in runs] == ["planned_b"]


def test_validate_no_production_collection() -> None:
    config = _config()
    config["runs"][0]["qdrant_collection"] = "aroma_chunks"

    with pytest.raises(EmbeddingComparisonError, match="production collection"):
        parse_runs(config)


def test_missing_gold_path_fails(tmp_path: Path) -> None:
    config = _config(str(tmp_path / "missing.jsonl"))

    with pytest.raises(EmbeddingComparisonError, match="gold_path not found"):
        validate_config(config)


def test_build_command_contains_existing_runner_args(tmp_path: Path) -> None:
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text("{}\n", encoding="utf-8")
    config = _config(str(gold_path))
    run = parse_runs(config)[0]

    command = build_eval_command(run, config, tmp_path / "batch")

    assert "python -m src.evaluation.run_embedding_eval" in command
    assert "--gold" in command
    assert "--collection collection_a" in command
    assert "--embedding-model model-a" in command
    assert "--embedding-dim 768" in command


def test_build_per_run_env_sets_upper_and_lowercase_values() -> None:
    run = parse_runs(_config())[0]

    env = build_per_run_env(run, base_env={"KEEP": "1"})

    assert env["KEEP"] == "1"
    assert env["EMBED_MODEL"] == "model-a"
    assert env["embed_model"] == "model-a"
    assert env["EMBED_DIM"] == "768"
    assert env["embed_dim"] == "768"
    assert env["QDRANT_COLLECTION"] == "collection_a"
    assert env["qdrant_collection"] == "collection_a"


def test_select_best_tie_breaks_by_mrr_then_ndcg() -> None:
    rows = [
        {"run_id": "a", "status": "ok", "page_hit_at_k": 0.8, "mrr_at_k": 0.7, "ndcg_at_k": 0.9},
        {"run_id": "b", "status": "ok", "page_hit_at_k": 0.8, "mrr_at_k": 0.8, "ndcg_at_k": 0.1},
    ]

    assert select_best(rows, "page_hit_at_k")["run_id"] == "b"


def test_dry_run_does_not_call_evaluator(tmp_path: Path) -> None:
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text("{}\n", encoding="utf-8")
    config_path = _write_config(tmp_path / "config.json", _config(str(gold_path)))

    def forbidden_evaluator(*args, **kwargs):
        raise AssertionError("evaluator must not be called in dry-run")

    batch_dir = run_embedding_comparison(
        config_path=config_path,
        output_dir=tmp_path / "out",
        dry_run=True,
        evaluator=forbidden_evaluator,
    )

    summary = json.loads((batch_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "dry_run"
    assert (batch_dir / "plan.json").exists()
    assert (batch_dir / "commands.md").exists()


def test_aggregate_fake_summaries_and_failed_run(tmp_path: Path) -> None:
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text("{}\n", encoding="utf-8")
    config = _config(str(gold_path))
    config["runs"][1]["status"] = "ready"
    config_path = _write_config(tmp_path / "config.json", config)

    def fake_evaluator(run: ComparisonRun, config: dict, batch_dir: Path):
        if run.run_id == "planned_b":
            raise RuntimeError("failed")
        run_dir = batch_dir / run.run_id
        run_dir.mkdir(parents=True)
        return {
            "run_dir": run_dir,
            "eval_row": {
                "total_questions": 60,
                "evaluated_questions": 45,
                "unsupported_questions_count": 15,
                "page_hit_at_k": 0.6,
                "mrr_at_k": 0.5,
                "ndcg_at_k": 0.4,
            },
        }

    batch_dir = run_embedding_comparison(
        config_path=config_path,
        output_dir=tmp_path / "out",
        evaluator=fake_evaluator,
    )
    summary = json.loads((batch_dir / "summary.json").read_text(encoding="utf-8"))

    assert summary["status"] == "error"
    assert summary["completed_runs"] == 1
    assert summary["failed_runs"] == 1
    assert summary["best_by_page_hit_at_k"]["run_id"] == "ready_a"


def test_subprocess_receives_env_and_preserves_logs(tmp_path: Path) -> None:
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text("{}\n", encoding="utf-8")
    config = _config(str(gold_path))
    run = parse_runs(config)[0]
    captured = {}

    def fake_runner(args, **kwargs):
        captured["env"] = kwargs["env"]
        output_dir = Path(args[args.index("--output-dir") + 1])
        run_dir = output_dir / "embedding_eval_fake"
        run_dir.mkdir(parents=True)
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "runs": [
                        {
                            "total_questions": 60,
                            "evaluated_questions": 45,
                            "unsupported_questions_count": 15,
                            "page_hit_at_k": 0.7,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="ok", stderr="")

    result = run_subprocess_evaluator(
        run,
        config,
        tmp_path / "batch",
        subprocess_runner=fake_runner,
    )

    assert captured["env"]["EMBED_MODEL"] == "model-a"
    assert captured["env"]["embed_model"] == "model-a"
    assert captured["env"]["EMBED_DIM"] == "768"
    assert captured["env"]["QDRANT_COLLECTION"] == "collection_a"
    assert Path(result["stdout_path"]).read_text(encoding="utf-8") == "ok"
    assert result["return_code"] == 0


def test_failed_subprocess_preserves_stderr(tmp_path: Path) -> None:
    config = _config(str(tmp_path / "gold.jsonl"))
    Path(config["gold_path"]).write_text("{}\n", encoding="utf-8")
    run = parse_runs(config)[0]

    def fake_runner(args, **kwargs):
        return subprocess.CompletedProcess(args=args, returncode=2, stdout="", stderr="boom")

    with pytest.raises(EmbeddingComparisonError) as exc_info:
        run_subprocess_evaluator(
            run,
            config,
            tmp_path / "batch",
            subprocess_runner=fake_runner,
        )

    payload = json.loads(str(exc_info.value))
    assert payload["return_code"] == 2
    assert "boom" in payload["error"]
    assert Path(payload["stderr_path"]).read_text(encoding="utf-8") == "boom"


def test_missing_per_model_summary_has_clear_error(tmp_path: Path) -> None:
    config = _config(str(tmp_path / "gold.jsonl"))
    Path(config["gold_path"]).write_text("{}\n", encoding="utf-8")
    run = parse_runs(config)[0]

    def fake_runner(args, **kwargs):
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="ok", stderr="")

    with pytest.raises(EmbeddingComparisonError, match="per-model summary was not created"):
        run_subprocess_evaluator(
            run,
            config,
            tmp_path / "batch",
            subprocess_runner=fake_runner,
        )
