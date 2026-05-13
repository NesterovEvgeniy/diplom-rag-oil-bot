from __future__ import annotations

import json
from pathlib import Path
from typing import Any


CONFIG_PATH = Path("data/evaluation/configs/llm_experiments_v1.json")
EXPECTED_GOLD_QUESTIONS = 60
PRODUCTION_COLLECTION = "aroma_chunks"
REQUIRED_RUN_IDS = {
    "qwen2_5_7b_instruct_baseline",
    "qwen3_5_9b",
}
ALLOWED_STATUSES = {
    "planned",
    "optional_planned",
    "ready",
    "skipped",
    "selected",
    "passed_smoke",
    "failed_smoke",
}


class LlmExperimentsConfigError(RuntimeError):
    pass


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise LlmExperimentsConfigError(f"config file not found: {config_path}")
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise LlmExperimentsConfigError(f"config is not valid utf-8: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise LlmExperimentsConfigError(f"config is not valid json: {config_path}") from exc
    if not isinstance(data, dict):
        raise LlmExperimentsConfigError("config must be an object")
    return data


def count_jsonl_lines(path: str | Path) -> int:
    gold_path = Path(path)
    if not gold_path.exists():
        raise LlmExperimentsConfigError(f"gold_path does not exist: {gold_path}")
    try:
        lines = gold_path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise LlmExperimentsConfigError(f"gold_path is not valid utf-8: {gold_path}") from exc

    count = 0
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            json.loads(line)
        except json.JSONDecodeError as exc:
            raise LlmExperimentsConfigError(f"{gold_path}:{line_number}: invalid json") from exc
        count += 1
    return count


def _require_equal(config: dict[str, Any], key: str, expected: Any) -> None:
    if config.get(key) != expected:
        raise LlmExperimentsConfigError(f"{key} must be {expected}")


def _require_number(config: dict[str, Any], key: str) -> None:
    value = config.get(key)
    if value is None:
        raise LlmExperimentsConfigError(f"{key} must be set")
    if not isinstance(value, int | float):
        raise LlmExperimentsConfigError(f"{key} must be numeric")
    if value <= 0:
        raise LlmExperimentsConfigError(f"{key} must be positive")


def validate_llm_experiments_config(
    config: dict[str, Any],
    *,
    require_gold_exists: bool = True,
    production_collection: str = PRODUCTION_COLLECTION,
) -> None:
    gold_path = str(config.get("gold_path") or "")
    if not gold_path:
        raise LlmExperimentsConfigError("gold_path must not be empty")
    if require_gold_exists and count_jsonl_lines(gold_path) != EXPECTED_GOLD_QUESTIONS:
        raise LlmExperimentsConfigError(
            f"gold_path must contain {EXPECTED_GOLD_QUESTIONS} questions"
        )

    _require_equal(config, "corpus", "experimental")
    _require_equal(config, "retriever", "hybrid")
    _require_equal(config, "k", 10)
    _require_equal(config, "fixed_embedding_run_id", "bge_m3")
    _require_equal(config, "fixed_embedding_model", "text-embedding-bge-m3")
    _require_equal(config, "fixed_embedding_dim", 1024)
    _require_equal(config, "fixed_qdrant_collection", "aroma_chunks_bge_m3_v2")
    if config.get("fixed_qdrant_collection") == production_collection:
        raise LlmExperimentsConfigError(
            f"fixed_qdrant_collection must not be {production_collection}"
        )

    _require_number(config, "llm_temperature")
    _require_number(config, "llm_max_tokens")
    _require_number(config, "llm_timeout")

    runs = config.get("runs")
    if not isinstance(runs, list) or not runs:
        raise LlmExperimentsConfigError("runs must be a non-empty list")

    run_ids: set[str] = set()
    for index, run in enumerate(runs, start=1):
        if not isinstance(run, dict):
            raise LlmExperimentsConfigError(f"run {index}: must be an object")
        run_id = str(run.get("run_id") or "").strip()
        if not run_id:
            raise LlmExperimentsConfigError(f"run {index}: run_id must not be empty")
        if run_id in run_ids:
            raise LlmExperimentsConfigError(f"duplicate run_id: {run_id}")
        run_ids.add(run_id)

        llm_model = str(run.get("llm_model") or "").strip()
        if not llm_model:
            raise LlmExperimentsConfigError(f"{run_id}: llm_model must not be empty")

        status = str(run.get("status") or "").strip()
        if status not in ALLOWED_STATUSES:
            raise LlmExperimentsConfigError(f"{run_id}: unsupported status: {status}")

    missing_required = sorted(REQUIRED_RUN_IDS - run_ids)
    if missing_required:
        raise LlmExperimentsConfigError(
            f"missing required run_id: {', '.join(missing_required)}"
        )


def run_llm_experiments_config_smoke(*, printer=print) -> int:
    config = load_config(CONFIG_PATH)
    validate_llm_experiments_config(config)
    runs = config["runs"]
    printer("llm experiments config smoke ok")
    printer(f"gold_path: {config['gold_path']}")
    printer(f"fixed_embedding_model: {config['fixed_embedding_model']}")
    printer(f"fixed_qdrant_collection: {config['fixed_qdrant_collection']}")
    printer(f"runs: {len(runs)}")
    printer("llm_models:")
    for run in runs:
        printer(f"- {run['run_id']}: {run['llm_model']} ({run['status']})")
    return 0


def main() -> int:
    try:
        return run_llm_experiments_config_smoke()
    except LlmExperimentsConfigError as exc:
        print(f"llm experiments config smoke failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ALLOWED_STATUSES",
    "CONFIG_PATH",
    "EXPECTED_GOLD_QUESTIONS",
    "LlmExperimentsConfigError",
    "PRODUCTION_COLLECTION",
    "REQUIRED_RUN_IDS",
    "count_jsonl_lines",
    "load_config",
    "run_llm_experiments_config_smoke",
    "validate_llm_experiments_config",
]
