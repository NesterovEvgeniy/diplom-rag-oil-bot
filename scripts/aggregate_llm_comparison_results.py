from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any


EXPECTED_ANSWERS = 60
RESULT_FIELDS = (
    "run_id",
    "llm_model",
    "total_questions",
    "answerable_questions",
    "unsupported_questions",
    "success_count",
    "no_answer_count",
    "error_count",
    "answer_generated_count",
    "false_refusal_count",
    "correct_refusal_count",
    "unsupported_generation_count",
    "refusal_accuracy",
    "false_refusal_rate",
    "unsupported_generation_rate",
    "citation_presence_rate",
    "citation_validity_rate",
    "gold_page_citation_hit_rate",
    "gold_page_citation_hit_rate_answerable",
    "gold_page_citation_hit_rate_success",
    "avg_generation_time_sec",
    "avg_total_time_sec",
    "answers_jsonl_lines",
    "eval_dir",
)


class LlmComparisonAggregationError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="aggregate completed llm comparison results")
    parser.add_argument("--run-dir", required=True)
    return parser.parse_args()


def find_latest_llm_eval_dir(run_root: str | Path) -> Path:
    root = Path(run_root)
    eval_dirs = sorted(
        [item for item in root.glob("llm_eval_*") if item.is_dir() and (item / "summary.json").exists()],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not eval_dirs:
        raise LlmComparisonAggregationError(f"llm_eval_* with summary.json not found in {root}")
    return eval_dirs[0]


def count_jsonl_lines(path: str | Path) -> int:
    jsonl_path = Path(path)
    if not jsonl_path.exists():
        raise LlmComparisonAggregationError(f"answers.jsonl not found: {jsonl_path}")
    count = 0
    for line_number, line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            json.loads(line)
        except json.JSONDecodeError as exc:
            raise LlmComparisonAggregationError(f"{jsonl_path}:{line_number}: invalid json") from exc
        count += 1
    return count


def load_llm_summary(eval_dir: str | Path) -> dict[str, Any]:
    summary_path = Path(eval_dir) / "summary.json"
    if not summary_path.exists():
        raise LlmComparisonAggregationError(f"summary.json not found: {summary_path}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LlmComparisonAggregationError(f"summary.json is invalid: {summary_path}") from exc
    if not isinstance(summary, dict):
        raise LlmComparisonAggregationError(f"summary must be an object: {summary_path}")
    runs = summary.get("llm_runs")
    if not isinstance(runs, list) or not runs or not isinstance(runs[0], dict):
        raise LlmComparisonAggregationError(f"summary has no llm_runs row: {summary_path}")
    return summary


def build_comparison_row(*, run_id: str, eval_dir: str | Path) -> dict[str, Any]:
    eval_path = Path(eval_dir)
    summary = load_llm_summary(eval_path)
    answers_jsonl = eval_path / "answers.jsonl"
    answers_csv = eval_path / "answers.csv"
    if not answers_csv.exists():
        raise LlmComparisonAggregationError(f"answers.csv not found: {answers_csv}")
    answers_jsonl_lines = count_jsonl_lines(answers_jsonl)
    if answers_jsonl_lines != EXPECTED_ANSWERS:
        raise LlmComparisonAggregationError(
            f"{answers_jsonl}: expected {EXPECTED_ANSWERS} rows, got {answers_jsonl_lines}"
        )

    metrics = summary["llm_runs"][0]
    row = {
        "run_id": run_id,
        "llm_model": metrics.get("llm_model", ""),
        "gold_page_citation_hit_rate": metrics.get("gold_page_citation_hit", ""),
        "answers_jsonl_lines": answers_jsonl_lines,
        "eval_dir": str(eval_path),
    }
    for field in RESULT_FIELDS:
        row.setdefault(field, metrics.get(field, ""))
    row["gold_page_citation_hit_rate"] = metrics.get(
        "gold_page_citation_hit",
        metrics.get("gold_page_citation_hit_rate_answerable", ""),
    )
    return row


def collect_comparison_rows(run_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(run_dir)
    per_model_root = root / "per_model_runs"
    if not per_model_root.exists():
        raise LlmComparisonAggregationError(f"per_model_runs not found: {per_model_root}")
    rows: list[dict[str, Any]] = []
    for model_root in sorted(item for item in per_model_root.iterdir() if item.is_dir()):
        eval_dir = find_latest_llm_eval_dir(model_root)
        rows.append(build_comparison_row(run_id=model_root.name, eval_dir=eval_dir))
    if not rows:
        raise LlmComparisonAggregationError("no per-model runs found")
    return rows


def rank_by_metric(rows: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: float(row.get(metric, 0.0) or 0.0))


def build_comparison_summary(rows: list[dict[str, Any]], run_dir: str | Path) -> dict[str, Any]:
    return {
        "created_at": datetime.now().isoformat(),
        "evaluation_type": "llm_comparison_aggregate",
        "run_dir": str(run_dir),
        "total_runs": len(rows),
        "run_ids": [row["run_id"] for row in rows],
        "ranking_by_avg_generation_time_sec": [
            {
                "run_id": row["run_id"],
                "llm_model": row["llm_model"],
                "avg_generation_time_sec": row["avg_generation_time_sec"],
            }
            for row in rank_by_metric(rows, "avg_generation_time_sec")
        ],
        "ranking_by_avg_total_time_sec": [
            {
                "run_id": row["run_id"],
                "llm_model": row["llm_model"],
                "avg_total_time_sec": row["avg_total_time_sec"],
            }
            for row in rank_by_metric(rows, "avg_total_time_sec")
        ],
        "note": (
            "Automatic summary metrics are currently almost identical across models; "
            "manual review is required before final LLM selection."
        ),
    }


def _format_float(value: Any) -> str:
    if value == "":
        return ""
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return str(value)


def build_results_md(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    lines = [
        "# LLM Comparison Results",
        "",
        f"Run dir: `{summary['run_dir']}`",
        "",
        "## Metrics Table",
        "",
        "| run_id | llm_model | success | no_answer | errors | refusal_accuracy | unsupported_generation_rate | citation_validity_rate | gold_page_hit_answerable | avg_generation_sec | avg_total_sec |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {run_id} | {llm_model} | {success_count} | {no_answer_count} | {error_count} | "
            "{refusal_accuracy} | {unsupported_generation_rate} | {citation_validity_rate} | "
            "{gold_page_citation_hit_rate_answerable} | {avg_generation_time_sec} | {avg_total_time_sec} |".format(
                run_id=row["run_id"],
                llm_model=row["llm_model"],
                success_count=row["success_count"],
                no_answer_count=row["no_answer_count"],
                error_count=row["error_count"],
                refusal_accuracy=_format_float(row["refusal_accuracy"]),
                unsupported_generation_rate=_format_float(row["unsupported_generation_rate"]),
                citation_validity_rate=_format_float(row["citation_validity_rate"]),
                gold_page_citation_hit_rate_answerable=_format_float(
                    row["gold_page_citation_hit_rate_answerable"]
                ),
                avg_generation_time_sec=_format_float(row["avg_generation_time_sec"]),
                avg_total_time_sec=_format_float(row["avg_total_time_sec"]),
            )
        )

    lines.extend(["", "## Ranking By Avg Generation Time", ""])
    for index, row in enumerate(rank_by_metric(rows, "avg_generation_time_sec"), start=1):
        lines.append(
            f"{index}. `{row['run_id']}` - `{row['llm_model']}`: "
            f"{_format_float(row['avg_generation_time_sec'])} sec"
        )

    lines.extend(["", "## Ranking By Avg Total Time", ""])
    for index, row in enumerate(rank_by_metric(rows, "avg_total_time_sec"), start=1):
        lines.append(
            f"{index}. `{row['run_id']}` - `{row['llm_model']}`: "
            f"{_format_float(row['avg_total_time_sec'])} sec"
        )

    lines.extend(
        [
            "",
            "## Automatic Metrics Note",
            "",
            "Automatic metrics у моделей сейчас почти одинаковые: success/no_answer/error, refusal, unsupported generation и citation metrics совпадают или почти совпадают. Поэтому финальный выбор LLM нельзя делать только по `summary.json`.",
            "",
            "Следующий шаг - manual review по `answers.csv` / `answers.jsonl`: проверить смысловую корректность, полноту, верность источникам, качество русского ответа и типы ошибок.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(run_dir: str | Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    root = Path(run_dir)
    with (root / "comparison_results.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (root / "comparison_results.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(RESULT_FIELDS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (root / "comparison_results.md").write_text(build_results_md(rows, summary), encoding="utf-8")
    (root / "comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def aggregate_llm_comparison_results(run_dir: str | Path) -> Path:
    root = Path(run_dir)
    if not root.exists():
        raise LlmComparisonAggregationError(f"run_dir not found: {root}")
    rows = collect_comparison_rows(root)
    summary = build_comparison_summary(rows, root)
    write_outputs(root, rows, summary)
    return root


def main() -> int:
    args = parse_args()
    try:
        run_dir = aggregate_llm_comparison_results(args.run_dir)
    except LlmComparisonAggregationError as exc:
        print(f"llm comparison aggregation failed: {exc}")
        return 1
    print(f"llm comparison aggregation written to: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXPECTED_ANSWERS",
    "LlmComparisonAggregationError",
    "RESULT_FIELDS",
    "aggregate_llm_comparison_results",
    "build_comparison_row",
    "build_comparison_summary",
    "build_results_md",
    "collect_comparison_rows",
    "count_jsonl_lines",
    "find_latest_llm_eval_dir",
    "load_llm_summary",
    "rank_by_metric",
    "write_outputs",
]
