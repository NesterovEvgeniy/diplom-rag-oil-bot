import json
from pathlib import Path

from scripts.aggregate_llm_comparison_results import (
    build_comparison_row,
    build_comparison_summary,
    count_jsonl_lines,
    find_latest_llm_eval_dir,
    rank_by_metric,
)


def _summary(model: str = "model-a", generation_time: float = 1.0, total_time: float = 2.0) -> dict:
    return {
        "evaluation_type": "llm",
        "llm_runs": [
            {
                "llm_model": model,
                "total_questions": 60,
                "answerable_questions": 45,
                "unsupported_questions": 15,
                "success_count": 50,
                "no_answer_count": 10,
                "error_count": 0,
                "answer_generated_count": 45,
                "false_refusal_count": 0,
                "correct_refusal_count": 10,
                "unsupported_generation_count": 5,
                "refusal_accuracy": 0.66,
                "false_refusal_rate": 0.0,
                "unsupported_generation_rate": 0.33,
                "citation_presence_rate": 1.0,
                "citation_validity_rate": 1.0,
                "gold_page_citation_hit": 0.75,
                "gold_page_citation_hit_rate_answerable": 0.75,
                "gold_page_citation_hit_rate_success": 0.68,
                "avg_generation_time_sec": generation_time,
                "avg_total_time_sec": total_time,
            }
        ],
    }


def _write_eval_dir(path: Path, *, model: str = "model-a", generation_time: float = 1.0) -> Path:
    path.mkdir(parents=True)
    (path / "summary.json").write_text(
        json.dumps(_summary(model=model, generation_time=generation_time), ensure_ascii=False),
        encoding="utf-8",
    )
    (path / "answers.jsonl").write_text(
        "\n".join(json.dumps({"question_id": f"q{i}"}) for i in range(60)) + "\n",
        encoding="utf-8",
    )
    (path / "answers.csv").write_text("question_id\nq1\n", encoding="utf-8-sig")
    return path


def test_find_latest_llm_eval_dir(tmp_path: Path) -> None:
    old_dir = _write_eval_dir(tmp_path / "llm_eval_20260101_000000")
    latest_dir = _write_eval_dir(tmp_path / "llm_eval_20260102_000000")
    old_time = 1_700_000_000
    latest_time = 1_800_000_000
    old_dir.touch()
    latest_dir.touch()
    import os

    os.utime(old_dir, (old_time, old_time))
    os.utime(latest_dir, (latest_time, latest_time))

    assert find_latest_llm_eval_dir(tmp_path) == latest_dir


def test_count_jsonl_lines(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")

    assert count_jsonl_lines(path) == 2


def test_build_comparison_row_reads_summary_and_answers(tmp_path: Path) -> None:
    eval_dir = _write_eval_dir(tmp_path / "llm_eval_20260101_000000", model="model-a")

    row = build_comparison_row(run_id="run_a", eval_dir=eval_dir)

    assert row["run_id"] == "run_a"
    assert row["llm_model"] == "model-a"
    assert row["total_questions"] == 60
    assert row["answers_jsonl_lines"] == 60
    assert row["gold_page_citation_hit_rate"] == 0.75


def test_rank_by_speed_sorts_ascending() -> None:
    rows = [
        {"run_id": "slow", "avg_generation_time_sec": 10.0},
        {"run_id": "fast", "avg_generation_time_sec": 1.0},
    ]

    ranked = rank_by_metric(rows, "avg_generation_time_sec")

    assert [row["run_id"] for row in ranked] == ["fast", "slow"]


def test_build_summary_contains_speed_rankings() -> None:
    rows = [
        {
            "run_id": "slow",
            "llm_model": "slow-model",
            "avg_generation_time_sec": 10.0,
            "avg_total_time_sec": 11.0,
        },
        {
            "run_id": "fast",
            "llm_model": "fast-model",
            "avg_generation_time_sec": 1.0,
            "avg_total_time_sec": 2.0,
        },
    ]

    summary = build_comparison_summary(rows, "run-dir")

    assert summary["ranking_by_avg_generation_time_sec"][0]["run_id"] == "fast"
    assert summary["ranking_by_avg_total_time_sec"][0]["run_id"] == "fast"


def test_aggregator_helpers_do_not_import_live_llm_runner() -> None:
    import scripts.aggregate_llm_comparison_results as aggregator

    assert not hasattr(aggregator, "run_llm_evaluation")
