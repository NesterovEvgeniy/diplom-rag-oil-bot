from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from scripts.smoke_test_llm_experiments_config import (
    CONFIG_PATH as DEFAULT_CONFIG_PATH,
    LlmExperimentsConfigError,
    load_config,
    validate_llm_experiments_config,
)


DEFAULT_OUTPUT_DIR = Path("data/evaluation/llm_comparison_runs")
PASSED_SMOKE_STATUS = "passed_smoke"
LIVE_COMMAND_WARNING = (
    "F.3.1 prepares commands only. Run generated commands manually after explicit approval."
)


class LlmComparisonError(RuntimeError):
    pass


@dataclass(frozen=True)
class LlmComparisonRun:
    run_id: str
    llm_model: str
    status: str
    notes: str = ""


LiveEvaluator = Callable[[LlmComparisonRun, dict[str, Any], Path], dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="prepare llm comparison batch plan")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_runs(config: dict[str, Any], *, run_id: str = "") -> list[LlmComparisonRun]:
    validate_llm_experiments_config(config)
    requested_run_id = str(run_id or "").strip()
    raw_runs = config.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise LlmComparisonError("config runs must be a non-empty list")

    runs: list[LlmComparisonRun] = []
    for index, raw_run in enumerate(raw_runs, start=1):
        if not isinstance(raw_run, dict):
            raise LlmComparisonError(f"run {index}: must be an object")
        if requested_run_id and raw_run.get("run_id") != requested_run_id:
            continue
        status = str(raw_run.get("status") or "").strip()
        if status != PASSED_SMOKE_STATUS:
            continue
        current_run_id = str(raw_run.get("run_id") or "").strip()
        llm_model = str(raw_run.get("llm_model") or "").strip()
        if not current_run_id or not llm_model:
            raise LlmComparisonError(f"run {index}: incomplete llm run config")
        runs.append(
            LlmComparisonRun(
                run_id=current_run_id,
                llm_model=llm_model,
                status=status,
                notes=str(raw_run.get("notes") or ""),
            )
        )

    if requested_run_id and not any(raw_run.get("run_id") == requested_run_id for raw_run in raw_runs):
        raise LlmComparisonError(f"run_id not found: {requested_run_id}")
    if not runs:
        raise LlmComparisonError("no passed_smoke runs selected")
    return runs


def make_output_dir(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(output_dir)
    batch_dir = root / f"llm_comparison_{timestamp}"
    suffix = 1
    while batch_dir.exists():
        batch_dir = root / f"llm_comparison_{timestamp}_{suffix:02d}"
        suffix += 1
    batch_dir.mkdir(parents=True, exist_ok=False)
    return batch_dir


def per_model_output_root(batch_dir: str | Path, run: LlmComparisonRun) -> Path:
    return Path(batch_dir) / "per_model_runs" / run.run_id


def build_llm_run_arg(run: LlmComparisonRun, config: dict[str, Any]) -> str:
    return ",".join(
        [
            f"model={run.llm_model}",
            f"temperature={config['llm_temperature']}",
            f"max_tokens={config['llm_max_tokens']}",
            f"timeout={config['llm_timeout']}",
        ]
    )


def build_eval_command_args(run: LlmComparisonRun, config: dict[str, Any], batch_dir: str | Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "src.evaluation.run_llm_eval",
        "--gold",
        str(config["gold_path"]),
        "--corpus",
        str(config["corpus"]),
        "--retriever",
        str(config["retriever"]),
        "--k",
        str(config["k"]),
        "--embedding-model",
        str(config["fixed_embedding_model"]),
        "--collection",
        str(config["fixed_qdrant_collection"]),
        "--llm-run",
        build_llm_run_arg(run, config),
        "--output-dir",
        str(per_model_output_root(batch_dir, run)),
    ]


def build_eval_command(run: LlmComparisonRun, config: dict[str, Any], batch_dir: str | Path) -> str:
    return " ".join(build_eval_command_args(run, config, batch_dir)).replace(sys.executable, "python", 1)


def build_per_run_env(config: dict[str, Any]) -> dict[str, str]:
    return {
        "EMBED_MODEL": str(config["fixed_embedding_model"]),
        "embed_model": str(config["fixed_embedding_model"]),
        "EMBED_DIM": str(config["fixed_embedding_dim"]),
        "embed_dim": str(config["fixed_embedding_dim"]),
        "QDRANT_COLLECTION": str(config["fixed_qdrant_collection"]),
        "qdrant_collection": str(config["fixed_qdrant_collection"]),
    }


def build_plan(config: dict[str, Any], runs: list[LlmComparisonRun], batch_dir: Path) -> dict[str, Any]:
    per_run_env = build_per_run_env(config)
    return {
        "created_at": datetime.now().isoformat(),
        "evaluation_type": "llm_comparison",
        "gold_path": config["gold_path"],
        "corpus": config["corpus"],
        "retriever": config["retriever"],
        "k": config["k"],
        "fixed_embedding_run_id": config["fixed_embedding_run_id"],
        "fixed_embedding_model": config["fixed_embedding_model"],
        "fixed_embedding_dim": config["fixed_embedding_dim"],
        "fixed_qdrant_collection": config["fixed_qdrant_collection"],
        "llm_temperature": config["llm_temperature"],
        "llm_max_tokens": config["llm_max_tokens"],
        "llm_timeout": config["llm_timeout"],
        "selected_status": PASSED_SMOKE_STATUS,
        "per_run_env": per_run_env,
        "runs": [
            {
                "run_id": run.run_id,
                "llm_model": run.llm_model,
                "status": run.status,
                "notes": run.notes,
                "command": build_eval_command(run, config, batch_dir),
                "output_dir": str(per_model_output_root(batch_dir, run)),
            }
            for run in runs
        ],
    }


def write_plan_files(batch_dir: Path, plan: dict[str, Any], *, dry_run: bool) -> None:
    (batch_dir / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    env = plan["per_run_env"]
    lines = [
        "# LLM Comparison Commands",
        "",
        "These commands are prepared for a future approved live run.",
        "",
        "Fixed retrieval environment for PowerShell:",
        "",
        "```powershell",
        f"$env:EMBED_MODEL=\"{env['EMBED_MODEL']}\"",
        f"$env:embed_model=\"{env['embed_model']}\"",
        f"$env:EMBED_DIM=\"{env['EMBED_DIM']}\"",
        f"$env:embed_dim=\"{env['embed_dim']}\"",
        f"$env:QDRANT_COLLECTION=\"{env['QDRANT_COLLECTION']}\"",
        f"$env:qdrant_collection=\"{env['qdrant_collection']}\"",
        "```",
        "",
    ]
    for run in plan["runs"]:
        lines.extend(
            [
                f"## {run['run_id']}",
                "",
                "```powershell",
                run["command"],
                "```",
                "",
            ]
        )
    (batch_dir / "commands.md").write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "created_at": datetime.now().isoformat(),
        "evaluation_type": "llm_comparison",
        "status": "dry_run" if dry_run else "planned",
        "total_runs": len(plan["runs"]),
        "run_ids": [run["run_id"] for run in plan["runs"]],
        "fixed_embedding_model": plan["fixed_embedding_model"],
        "fixed_embedding_dim": plan["fixed_embedding_dim"],
        "fixed_qdrant_collection": plan["fixed_qdrant_collection"],
        "gold_path": plan["gold_path"],
        "live_evaluation_executed": False,
    }
    (batch_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_llm_comparison(
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    run_id: str = "",
    dry_run: bool = False,
    evaluator: LiveEvaluator | None = None,
) -> Path:
    config = load_config(config_path)
    runs = parse_runs(config, run_id=run_id)
    batch_dir = make_output_dir(output_dir)
    plan = build_plan(config, runs, batch_dir)
    write_plan_files(batch_dir, plan, dry_run=dry_run)
    if dry_run:
        return batch_dir
    if evaluator is None:
        raise LlmComparisonError(LIVE_COMMAND_WARNING)
    for run in runs:
        evaluator(run, config, batch_dir)
    return batch_dir


def main() -> int:
    args = parse_args()
    try:
        batch_dir = run_llm_comparison(
            config_path=args.config,
            output_dir=args.output_dir,
            run_id=args.run_id,
            dry_run=args.dry_run,
        )
    except (LlmComparisonError, LlmExperimentsConfigError) as exc:
        print(f"llm comparison failed: {exc}")
        return 1
    print(f"llm comparison written to: {batch_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_OUTPUT_DIR",
    "LIVE_COMMAND_WARNING",
    "LlmComparisonError",
    "LlmComparisonRun",
    "PASSED_SMOKE_STATUS",
    "build_eval_command",
    "build_eval_command_args",
    "build_per_run_env",
    "build_plan",
    "build_llm_run_arg",
    "load_config",
    "make_output_dir",
    "parse_runs",
    "per_model_output_root",
    "run_llm_comparison",
]
