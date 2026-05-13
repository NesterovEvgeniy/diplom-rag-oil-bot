from __future__ import annotations

import json
from pathlib import Path
from typing import Any


CONFIG_PATH = Path("data/evaluation/configs/embedding_experiments_v1.json")
PRODUCTION_COLLECTION = "aroma_chunks"
EXPECTED_GOLD_QUESTIONS = 60
ALLOWED_STATUSES = {
    "planned",
    "planned_dim_to_verify",
    "optional_dim_to_verify",
    "ready",
    "skipped",
}
PLANNED_STATUSES = {
    "planned",
    "planned_dim_to_verify",
    "optional_dim_to_verify",
    "ready",
}


class EmbeddingExperimentsConfigError(RuntimeError):
    pass


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise EmbeddingExperimentsConfigError(f"config file not found: {config_path}")
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise EmbeddingExperimentsConfigError(f"config is not valid utf-8: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise EmbeddingExperimentsConfigError(f"config is not valid json: {config_path}") from exc
    if not isinstance(data, dict):
        raise EmbeddingExperimentsConfigError("config must be an object")
    return data


def count_jsonl_lines(path: str | Path) -> int:
    gold_path = Path(path)
    if not gold_path.exists():
        raise EmbeddingExperimentsConfigError(f"gold_path does not exist: {gold_path}")
    try:
        lines = gold_path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise EmbeddingExperimentsConfigError(f"gold_path is not valid utf-8: {gold_path}") from exc
    count = 0
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            json.loads(line)
        except json.JSONDecodeError as exc:
            raise EmbeddingExperimentsConfigError(f"{gold_path}:{line_number}: invalid json") from exc
        count += 1
    return count


def validate_embedding_experiments_config(
    config: dict[str, Any],
    *,
    require_gold_exists: bool = True,
    production_collection: str = PRODUCTION_COLLECTION,
) -> None:
    gold_path = str(config.get("gold_path") or "")
    if not gold_path:
        raise EmbeddingExperimentsConfigError("gold_path must not be empty")
    if require_gold_exists and count_jsonl_lines(gold_path) != EXPECTED_GOLD_QUESTIONS:
        raise EmbeddingExperimentsConfigError(
            f"gold_path must contain {EXPECTED_GOLD_QUESTIONS} questions"
        )
    if config.get("corpus") != "experimental":
        raise EmbeddingExperimentsConfigError("corpus must be experimental")
    if config.get("retriever") != "hybrid":
        raise EmbeddingExperimentsConfigError("retriever must be hybrid")
    if int(config.get("k") or 0) <= 0:
        raise EmbeddingExperimentsConfigError("k must be positive")
    if config.get("fixed_llm_model") != "qwen2.5-7b-instruct":
        raise EmbeddingExperimentsConfigError("fixed_llm_model must be qwen2.5-7b-instruct")

    runs = config.get("runs")
    if not isinstance(runs, list) or not runs:
        raise EmbeddingExperimentsConfigError("runs must be a non-empty list")

    run_ids: set[str] = set()
    collections: set[str] = set()
    for index, run in enumerate(runs, start=1):
        if not isinstance(run, dict):
            raise EmbeddingExperimentsConfigError(f"run {index}: must be an object")
        run_id = str(run.get("run_id") or "").strip()
        if not run_id:
            raise EmbeddingExperimentsConfigError(f"run {index}: run_id must not be empty")
        if run_id in run_ids:
            raise EmbeddingExperimentsConfigError(f"duplicate run_id: {run_id}")
        run_ids.add(run_id)

        embedding_model = str(run.get("embedding_model") or "").strip()
        if not embedding_model:
            raise EmbeddingExperimentsConfigError(f"{run_id}: embedding_model must not be empty")
        try:
            embedding_dim = int(run.get("embedding_dim"))
        except Exception as exc:
            raise EmbeddingExperimentsConfigError(f"{run_id}: embedding_dim must be an integer") from exc
        if embedding_dim <= 0:
            raise EmbeddingExperimentsConfigError(f"{run_id}: embedding_dim must be positive")

        collection = str(run.get("qdrant_collection") or "").strip()
        if not collection:
            raise EmbeddingExperimentsConfigError(f"{run_id}: qdrant_collection must not be empty")
        if collection in collections:
            raise EmbeddingExperimentsConfigError(f"duplicate qdrant_collection: {collection}")
        collections.add(collection)

        status = str(run.get("status") or "").strip()
        if status not in ALLOWED_STATUSES:
            raise EmbeddingExperimentsConfigError(f"{run_id}: unsupported status: {status}")
        if status in PLANNED_STATUSES and collection == production_collection:
            raise EmbeddingExperimentsConfigError(
                f"{run_id}: production collection {production_collection} is forbidden for planned runs"
            )


def run_embedding_experiments_config_smoke(*, printer=print) -> int:
    config = load_config(CONFIG_PATH)
    validate_embedding_experiments_config(config)
    runs = config["runs"]
    printer("embedding experiments config smoke ok")
    printer(f"gold_path: {config['gold_path']}")
    printer(f"runs: {len(runs)}")
    printer("qdrant_collections:")
    for run in runs:
        printer(f"- {run['run_id']}: {run['qdrant_collection']}")
    return 0


def main() -> int:
    try:
        return run_embedding_experiments_config_smoke()
    except EmbeddingExperimentsConfigError as exc:
        print(f"embedding experiments config smoke failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ALLOWED_STATUSES",
    "CONFIG_PATH",
    "EmbeddingExperimentsConfigError",
    "PRODUCTION_COLLECTION",
    "count_jsonl_lines",
    "load_config",
    "run_embedding_experiments_config_smoke",
    "validate_embedding_experiments_config",
]
