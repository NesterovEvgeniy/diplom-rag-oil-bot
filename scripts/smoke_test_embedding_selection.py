from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


CONFIG_PATH = Path("data/evaluation/configs/embedding_experiments_v1.json")
COMPARISON_DIR = Path("data/evaluation/embedding_comparison_runs/embedding_comparison_20260505_224706")
COMPARISON_CSV = COMPARISON_DIR / "comparison_results.csv"
SELECTION_SUMMARY = COMPARISON_DIR / "selection_summary.json"
PRODUCTION_COLLECTION = "aroma_chunks"
REQUIRED_SELECTED_METRICS = (
    "recall_at_k",
    "precision_at_k",
    "mrr_at_k",
    "ndcg_at_k",
    "source_hit_at_k",
    "page_hit_at_k",
    "chunk_hit_at_k",
    "avg_retrieval_time_sec_per_question",
)


class EmbeddingSelectionError(RuntimeError):
    pass


def load_json(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise EmbeddingSelectionError(f"json must be object: {path}")
    return data


def load_comparison_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise EmbeddingSelectionError("comparison csv has no rows")
    return rows


def select_best_by_page_hit(rows: list[dict[str, str]]) -> dict[str, str]:
    return max(
        rows,
        key=lambda row: (
            float(row.get("page_hit_at_k") or 0.0),
            float(row.get("mrr_at_k") or 0.0),
            float(row.get("ndcg_at_k") or 0.0),
        ),
    )


def validate_selection(
    *,
    config: dict[str, Any],
    selection_summary: dict[str, Any],
    comparison_rows: list[dict[str, str]],
    production_collection: str = PRODUCTION_COLLECTION,
) -> None:
    selected_run_id = config.get("selected_run_id")
    if selected_run_id != "bge_m3":
        raise EmbeddingSelectionError("selected_run_id must be bge_m3")
    if config.get("selected_embedding_model") != "text-embedding-bge-m3":
        raise EmbeddingSelectionError("selected embedding model is not text-embedding-bge-m3")
    if config.get("selected_qdrant_collection") != "aroma_chunks_bge_m3_v2":
        raise EmbeddingSelectionError("selected collection is not aroma_chunks_bge_m3_v2")
    if config.get("selected_qdrant_collection") == production_collection:
        raise EmbeddingSelectionError("selected collection must not be production collection")

    runs = config.get("runs")
    if not isinstance(runs, list):
        raise EmbeddingSelectionError("config runs must be a list")
    selected_run = next((run for run in runs if run.get("run_id") == selected_run_id), None)
    if selected_run is None:
        raise EmbeddingSelectionError("selected run does not exist in config")

    metrics = selection_summary.get("selected_metrics")
    if not isinstance(metrics, dict):
        raise EmbeddingSelectionError("selected_metrics must be an object")
    missing_metrics = [name for name in REQUIRED_SELECTED_METRICS if name not in metrics]
    if missing_metrics:
        raise EmbeddingSelectionError(f"missing selected metrics: {', '.join(missing_metrics)}")
    if selection_summary.get("selected_run_id") != selected_run_id:
        raise EmbeddingSelectionError("selection_summary selected_run_id mismatch")

    best = select_best_by_page_hit(comparison_rows)
    if best.get("run_id") != selected_run_id:
        raise EmbeddingSelectionError(
            f"selected run is not best by page_hit_at_k: {best.get('run_id')}"
        )


def run_smoke() -> int:
    config = load_json(CONFIG_PATH)
    selection_summary = load_json(SELECTION_SUMMARY)
    comparison_rows = load_comparison_rows(COMPARISON_CSV)
    validate_selection(
        config=config,
        selection_summary=selection_summary,
        comparison_rows=comparison_rows,
    )
    print("embedding selection smoke ok")
    print(f"selected_run_id: {config['selected_run_id']}")
    print(f"selected_embedding_model: {config['selected_embedding_model']}")
    print(f"selected_qdrant_collection: {config['selected_qdrant_collection']}")
    return 0


def main() -> int:
    try:
        return run_smoke()
    except EmbeddingSelectionError as exc:
        print(f"embedding selection smoke failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EmbeddingSelectionError",
    "REQUIRED_SELECTED_METRICS",
    "select_best_by_page_hit",
    "validate_selection",
]
