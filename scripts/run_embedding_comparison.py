from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


DEFAULT_CONFIG_PATH = Path("data/evaluation/configs/embedding_experiments_v1.json")
DEFAULT_OUTPUT_DIR = Path("data/evaluation/embedding_comparison_runs")
PRODUCTION_COLLECTION = "aroma_chunks"
CSV_FIELDS = (
    "run_id",
    "embedding_model",
    "embedding_dim",
    "qdrant_collection",
    "total_questions",
    "evaluated_questions",
    "unsupported_questions_count",
    "skipped_todo_count",
    "recall_at_k",
    "precision_at_k",
    "mrr_at_k",
    "ndcg_at_k",
    "source_hit_at_k",
    "page_hit_at_k",
    "chunk_hit_at_k",
    "pdf_page_hit_at_k",
    "page_label_hit_at_k",
    "doc_hit_at_k",
    "avg_retrieval_time_sec_per_question",
    "avg_retrieval_time_sec_per_evaluated_question",
    "run_dir",
    "status",
    "error_message",
    "return_code",
    "stdout_path",
    "stderr_path",
    "command",
    "env_embedding_model",
    "env_embedding_dim",
    "env_qdrant_collection",
)


class EmbeddingComparisonError(RuntimeError):
    pass


@dataclass(frozen=True)
class ComparisonRun:
    run_id: str
    embedding_model: str
    embedding_dim: int
    qdrant_collection: str
    status: str


EvaluationCallable = Callable[[ComparisonRun, dict[str, Any], Path], dict[str, Any]]
SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise EmbeddingComparisonError(f"config not found: {config_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise EmbeddingComparisonError(f"config is not valid utf-8: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise EmbeddingComparisonError(f"config is not valid json: {config_path}") from exc
    if not isinstance(config, dict):
        raise EmbeddingComparisonError("config must be an object")
    return config


def parse_runs(
    config: dict[str, Any],
    *,
    only_ready: bool = True,
    run_id: str | None = None,
) -> list[ComparisonRun]:
    selected_run_id = run_id
    raw_runs = config.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise EmbeddingComparisonError("config runs must be a non-empty list")
    runs: list[ComparisonRun] = []
    collections: set[str] = set()
    for index, raw_run in enumerate(raw_runs, start=1):
        if not isinstance(raw_run, dict):
            raise EmbeddingComparisonError(f"run {index}: must be an object")
        status = str(raw_run.get("status") or "").strip()
        if only_ready and status != "ready":
            continue
        if selected_run_id is not None and raw_run.get("run_id") != selected_run_id:
            continue
        current_run_id = str(raw_run.get("run_id") or "").strip()
        embedding_model = str(raw_run.get("embedding_model") or "").strip()
        qdrant_collection = str(raw_run.get("qdrant_collection") or "").strip()
        try:
            embedding_dim = int(raw_run.get("embedding_dim"))
        except Exception as exc:
            raise EmbeddingComparisonError(f"{current_run_id or index}: embedding_dim must be int") from exc
        if not current_run_id or not embedding_model or not qdrant_collection or embedding_dim <= 0:
            raise EmbeddingComparisonError(f"run {index}: incomplete run config")
        if qdrant_collection == PRODUCTION_COLLECTION:
            raise EmbeddingComparisonError(f"{current_run_id}: production collection is forbidden")
        if qdrant_collection in collections:
            raise EmbeddingComparisonError(f"duplicate collection: {qdrant_collection}")
        collections.add(qdrant_collection)
        runs.append(
            ComparisonRun(
                run_id=current_run_id,
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
                qdrant_collection=qdrant_collection,
                status=status,
            )
        )
    if not runs:
        raise EmbeddingComparisonError("no runs selected")
    return runs


def validate_config(config: dict[str, Any]) -> None:
    gold_path = Path(str(config.get("gold_path") or ""))
    if not gold_path.exists():
        raise EmbeddingComparisonError(f"gold_path not found: {gold_path}")
    if config.get("retriever") != "hybrid":
        raise EmbeddingComparisonError("retriever must be hybrid")
    if int(config.get("k") or 0) != 10:
        raise EmbeddingComparisonError("k must be 10")
    if config.get("corpus") != "experimental":
        raise EmbeddingComparisonError("corpus must be experimental")


def make_output_dir(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / f"embedding_comparison_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def per_model_output_root(batch_dir: str | Path, run: ComparisonRun) -> Path:
    path = Path(batch_dir) / "per_model_runs" / run.run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def per_model_logs_dir(batch_dir: str | Path) -> Path:
    path = Path(batch_dir) / "per_model_logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_eval_command_args(
    run: ComparisonRun,
    config: dict[str, Any],
    batch_dir: str | Path,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "src.evaluation.run_embedding_eval",
        "--gold",
        str(config["gold_path"]),
        "--retriever",
        str(config["retriever"]),
        "--k",
        str(config["k"]),
        "--corpus",
        str(config["corpus"]),
        "--embedding-model",
        run.embedding_model,
        "--collection",
        run.qdrant_collection,
        "--embedding-dim",
        str(run.embedding_dim),
        "--fixed-llm-model",
        str(config.get("fixed_llm_model") or "qwen2.5-7b-instruct"),
        "--output-dir",
        str(per_model_output_root(batch_dir, run)),
    ]


def build_eval_command(run: ComparisonRun, config: dict[str, Any], batch_dir: str | Path) -> str:
    return " ".join(build_eval_command_args(run, config, batch_dir)).replace(sys.executable, "python", 1)


def build_per_run_env(run: ComparisonRun, base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(base_env if base_env is not None else os.environ)
    env_updates = {
        "EMBED_MODEL": run.embedding_model,
        "embed_model": run.embedding_model,
        "EMBED_DIM": str(run.embedding_dim),
        "embed_dim": str(run.embedding_dim),
        "QDRANT_COLLECTION": run.qdrant_collection,
        "qdrant_collection": run.qdrant_collection,
    }
    env.update(env_updates)
    return env


def write_plan(batch_dir: Path, config: dict[str, Any], runs: list[ComparisonRun]) -> None:
    plan = {
        "created_at": datetime.now().isoformat(),
        "gold_path": config["gold_path"],
        "corpus": config["corpus"],
        "retriever": config["retriever"],
        "k": config["k"],
        "fixed_llm_model": config.get("fixed_llm_model"),
        "runs": [
            {
                "run_id": run.run_id,
                "embedding_model": run.embedding_model,
                "embedding_dim": run.embedding_dim,
                "qdrant_collection": run.qdrant_collection,
                "command": build_eval_command(run, config, batch_dir),
            }
            for run in runs
        ],
    }
    (batch_dir / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = ["# Embedding Comparison Commands", ""]
    for run_item in plan["runs"]:
        lines.extend(
            [
                f"## {run_item['run_id']}",
                "",
                "```powershell",
                run_item["command"],
                "```",
                "",
            ]
        )
    (batch_dir / "commands.md").write_text("\n".join(lines), encoding="utf-8")


def find_latest_eval_run_dir(output_root: str | Path) -> Path:
    root = Path(output_root)
    run_dirs = sorted(
        [item for item in root.glob("embedding_eval_*") if item.is_dir()],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not run_dirs:
        raise EmbeddingComparisonError(f"per-model summary was not created in {root}")
    return run_dirs[0]


def run_subprocess_evaluator(
    run: ComparisonRun,
    config: dict[str, Any],
    batch_dir: Path,
    *,
    subprocess_runner: SubprocessRunner = subprocess.run,
) -> dict[str, Any]:
    output_root = per_model_output_root(batch_dir, run)
    logs_dir = per_model_logs_dir(batch_dir)
    stdout_path = logs_dir / f"{run.run_id}.stdout.txt"
    stderr_path = logs_dir / f"{run.run_id}.stderr.txt"
    command_args = build_eval_command_args(run, config, batch_dir)
    env = build_per_run_env(run)
    completed = subprocess_runner(
        command_args,
        cwd=str(Path.cwd()),
        env=env,
        capture_output=True,
        text=True,
    )
    stdout_path.write_text(completed.stdout or "", encoding="utf-8")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8")

    metadata = {
        "return_code": completed.returncode,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "command": " ".join(command_args).replace(sys.executable, "python", 1),
        "env_embedding_model": env["EMBED_MODEL"],
        "env_embedding_dim": env["EMBED_DIM"],
        "env_qdrant_collection": env["QDRANT_COLLECTION"],
    }
    if completed.returncode != 0:
        error_message = (completed.stderr or completed.stdout or "").strip()
        if not error_message:
            error_message = f"evaluation subprocess failed with return_code={completed.returncode}"
        raise EmbeddingComparisonError(json.dumps({**metadata, "error": error_message}, ensure_ascii=False))

    run_dir = find_latest_eval_run_dir(output_root)
    row = load_embedding_eval_row(run_dir)
    return {"run_dir": run_dir, "eval_row": row, **metadata}


def default_evaluator(run: ComparisonRun, config: dict[str, Any], batch_dir: Path) -> dict[str, Any]:
    return run_subprocess_evaluator(run, config, batch_dir)


def load_embedding_eval_row(run_dir: str | Path) -> dict[str, Any]:
    summary_path = Path(run_dir) / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    runs = summary.get("runs")
    if not isinstance(runs, list) or not runs:
        raise EmbeddingComparisonError(f"run summary has no runs: {summary_path}")
    if not isinstance(runs[0], dict):
        raise EmbeddingComparisonError(f"run summary row is invalid: {summary_path}")
    return runs[0]


def result_row_from_eval(
    *,
    run: ComparisonRun,
    eval_row: dict[str, Any],
    run_dir: str | Path,
    status: str = "ok",
    error_message: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": run.run_id,
        "embedding_model": run.embedding_model,
        "embedding_dim": run.embedding_dim,
        "qdrant_collection": run.qdrant_collection,
        "run_dir": str(run_dir),
        "status": status,
        "error_message": error_message,
        "return_code": "",
        "stdout_path": "",
        "stderr_path": "",
        "command": "",
        "env_embedding_model": "",
        "env_embedding_dim": "",
        "env_qdrant_collection": "",
    }
    if metadata:
        normalized_metadata = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in metadata.items()
        }
        row.update({key: normalized_metadata.get(key, "") for key in row if key in normalized_metadata})
    for field in CSV_FIELDS:
        row.setdefault(field, eval_row.get(field, ""))
    row["embedding_dim"] = run.embedding_dim
    return row


def select_best(rows: list[dict[str, Any]], primary_metric: str) -> dict[str, Any] | None:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    if not ok_rows:
        return None
    return max(
        ok_rows,
        key=lambda row: (
            float(row.get(primary_metric, 0.0) or 0.0),
            float(row.get("mrr_at_k", 0.0) or 0.0),
            float(row.get("ndcg_at_k", 0.0) or 0.0),
        ),
    )


def build_summary(
    *,
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    status: str,
) -> dict[str, Any]:
    completed = sum(1 for row in rows if row.get("status") == "ok")
    failed = sum(1 for row in rows if row.get("status") == "error")
    failed_run_ids = [str(row.get("run_id")) for row in rows if row.get("status") == "error"]
    return {
        "created_at": datetime.now().isoformat(),
        "gold_path": config["gold_path"],
        "corpus": config["corpus"],
        "retriever": config["retriever"],
        "k": config["k"],
        "total_runs": len(rows),
        "completed_runs": completed,
        "failed_runs": failed,
        "failed_run_ids": failed_run_ids,
        "best_by_page_hit_at_k": select_best(rows, "page_hit_at_k"),
        "best_by_mrr_at_k": select_best(rows, "mrr_at_k"),
        "status": status,
    }


def write_results(batch_dir: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    (batch_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (batch_dir / "comparison_results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (batch_dir / "comparison_results.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    (batch_dir / "comparison_results.md").write_text(build_results_md(summary, rows), encoding="utf-8")


def build_results_md(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Embedding Comparison Results",
        "",
        f"Status: `{summary['status']}`",
        "",
        "| run_id | model | page_hit_at_k | mrr_at_k | ndcg_at_k | status |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {run_id} | {model} | {page} | {mrr} | {ndcg} | {status} |".format(
                run_id=row.get("run_id", ""),
                model=row.get("embedding_model", ""),
                page=row.get("page_hit_at_k", ""),
                mrr=row.get("mrr_at_k", ""),
                ndcg=row.get("ndcg_at_k", ""),
                status=row.get("status", ""),
            )
        )
    if summary["status"] == "dry_run":
        lines.extend(["", "Dry-run only: retrieval evaluation was not executed."])
    return "\n".join(lines) + "\n"


def run_embedding_comparison(
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    only_ready: bool = True,
    dry_run: bool = False,
    run_id: str | None = None,
    evaluator: EvaluationCallable | None = None,
) -> Path:
    config = load_config(config_path)
    validate_config(config)
    runs = parse_runs(config, only_ready=only_ready, run_id=run_id)
    batch_dir = make_output_dir(output_dir)
    write_plan(batch_dir, config, runs)

    rows: list[dict[str, Any]] = []
    if dry_run:
        for run in runs:
            rows.append(
                result_row_from_eval(
                    run=run,
                    eval_row={},
                    run_dir="",
                    status="dry_run",
                )
            )
        summary = build_summary(config=config, rows=rows, status="dry_run")
        write_results(batch_dir, summary, rows)
        return batch_dir

    resolved_evaluator = evaluator or default_evaluator
    for run in runs:
        try:
            eval_result = resolved_evaluator(run, config, batch_dir)
            rows.append(
                result_row_from_eval(
                    run=run,
                    eval_row=eval_result.get("eval_row", {}),
                    run_dir=eval_result.get("run_dir", ""),
                    metadata=eval_result,
                )
            )
        except Exception as exc:
            metadata: dict[str, Any] = {}
            error_text = str(exc)
            try:
                parsed = json.loads(error_text)
                if isinstance(parsed, dict):
                    metadata = parsed
                    error_text = str(parsed.get("error") or error_text)
            except json.JSONDecodeError:
                pass
            rows.append(
                result_row_from_eval(
                    run=run,
                    eval_row={},
                    run_dir="",
                    status="error",
                    error_message=error_text,
                    metadata=metadata,
                )
            )
    summary_status = "ok" if all(row["status"] == "ok" for row in rows) else "error"
    summary = build_summary(config=config, rows=rows, status=summary_status)
    write_results(batch_dir, summary, rows)
    return batch_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="run embedding comparison batch")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--only-ready", action="store_true", default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-id", default=None)
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    try:
        batch_dir = run_embedding_comparison(
            config_path=args.config,
            output_dir=args.output_dir,
            only_ready=args.only_ready,
            dry_run=args.dry_run,
            run_id=args.run_id,
        )
    except EmbeddingComparisonError as exc:
        print(f"embedding comparison failed: {exc}")
        return 1
    print(f"embedding comparison written to: {batch_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CSV_FIELDS",
    "ComparisonRun",
    "EmbeddingComparisonError",
    "build_eval_command_args",
    "build_eval_command",
    "build_per_run_env",
    "build_summary",
    "find_latest_eval_run_dir",
    "load_config",
    "parse_runs",
    "result_row_from_eval",
    "run_subprocess_evaluator",
    "run_embedding_comparison",
    "select_best",
    "validate_config",
]
