import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from scripts.evaluate_experimental_retrieval import evaluate_questions
from src.evaluation.gold_dataset import (
    DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH,
    GoldQuestion,
    load_and_validate_gold_questions,
)
from src.rag.retrieval.bm25 import build_bm25_index
from src.rag.retrieval.dense import CorpusDenseRetriever
from src.rag.retrieval.hybrid import HybridRetriever
from src.settings import get_settings


DEFAULT_RUNS_DIR = Path("data/evaluation/runs")
DEFAULT_CORPUS_NAME = "experimental"
DEFAULT_RETRIEVER = "hybrid"
DEFAULT_K = 10
DEFAULT_COLLECTION = "aroma_chunks"
DEFAULT_EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"
DEFAULT_FIXED_LLM_MODEL = "qwen2.5-7b-instruct"
SUPPORTED_RETRIEVERS = {"dense", "bm25", "hybrid"}

REQUIRED_RESULT_FIELDS = (
    "recall_at_k",
    "mrr_at_k",
    "source_hit_at_k",
    "page_hit_at_k",
    "chunk_hit_at_k",
    "retrieval_time_sec",
)
ADDITIONAL_RESULT_FIELDS = (
    "precision_at_k",
    "ndcg_at_k",
    "pdf_page_hit_at_k",
    "page_label_hit_at_k",
    "doc_hit_at_k",
)
COUNT_FIELDS = (
    "total_questions",
    "evaluated_questions",
    "unsupported_questions_count",
    "skipped_todo_count",
)
CSV_FIELDS = (
    "embedding_model",
    "embedding_dim",
    "qdrant_collection",
    "corpus_name",
    "retriever",
    "k",
    "fixed_llm_model",
    *COUNT_FIELDS,
    *REQUIRED_RESULT_FIELDS,
    "avg_retrieval_time_sec_per_question",
    "avg_retrieval_time_sec_per_evaluated_question",
    *ADDITIONAL_RESULT_FIELDS,
    "created_at",
)


class EmbeddingEvalError(RuntimeError):
    pass


@dataclass(frozen=True)
class EmbeddingEvalConfig:
    embedding_model: str
    qdrant_collection: str
    embedding_dim: int | None = None


EmbeddingRunEvaluator = Callable[
    [EmbeddingEvalConfig, list[GoldQuestion], str, int, str, str],
    dict[str, Any],
]


def default_embedding_config() -> EmbeddingEvalConfig:
    settings = get_settings()
    return EmbeddingEvalConfig(
        embedding_model=settings.embed_model or DEFAULT_EMBEDDING_MODEL,
        qdrant_collection=settings.qdrant_collection or DEFAULT_COLLECTION,
        embedding_dim=settings.embed_dim,
    )


def resolve_default_fixed_llm_model(settings_getter: Callable[[], Any] = get_settings) -> str:
    try:
        configured_model = str(getattr(settings_getter(), "llm_model", "") or "").strip()
    except Exception:
        return DEFAULT_FIXED_LLM_MODEL
    return configured_model or DEFAULT_FIXED_LLM_MODEL


def parse_embedding_run(value: str) -> EmbeddingEvalConfig:
    if not value or not value.strip():
        raise EmbeddingEvalError("embedding-run must not be empty")
    parts: dict[str, str] = {}
    for raw_part in value.split(","):
        if "=" not in raw_part:
            raise EmbeddingEvalError(f"invalid embedding-run part: {raw_part}")
        key, raw_value = raw_part.split("=", 1)
        parts[key.strip()] = raw_value.strip()

    model = parts.get("model") or parts.get("embedding_model")
    collection = parts.get("collection") or parts.get("qdrant_collection")
    if not model:
        raise EmbeddingEvalError("embedding-run requires model")
    if not collection:
        raise EmbeddingEvalError("embedding-run requires collection")

    dim: int | None = None
    if parts.get("dim"):
        try:
            dim = int(parts["dim"])
        except ValueError as exc:
            raise EmbeddingEvalError("embedding-run dim must be an integer") from exc
    return EmbeddingEvalConfig(
        embedding_model=model,
        qdrant_collection=collection,
        embedding_dim=dim,
    )


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Compare embedding models by retrieval metrics on the experimental gold dataset."
    )
    parser.add_argument("--gold", default=str(DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH))
    parser.add_argument("--retriever", choices=sorted(SUPPORTED_RETRIEVERS), default=DEFAULT_RETRIEVER)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS_NAME)
    parser.add_argument("--embedding-model", default=settings.embed_model or DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--collection", default=settings.qdrant_collection or DEFAULT_COLLECTION)
    parser.add_argument("--embedding-dim", type=int, default=settings.embed_dim)
    parser.add_argument("--fixed-llm-model", default=resolve_default_fixed_llm_model())
    parser.add_argument("--output-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument(
        "--embedding-run",
        action="append",
        default=[],
        help="Repeatable config: model=<id>,collection=<qdrant_collection>,dim=<int>",
    )
    return parser.parse_args()


def configs_from_args(args: argparse.Namespace) -> list[EmbeddingEvalConfig]:
    if args.embedding_run:
        return [parse_embedding_run(value) for value in args.embedding_run]
    return [
        EmbeddingEvalConfig(
            embedding_model=args.embedding_model,
            qdrant_collection=args.collection,
            embedding_dim=args.embedding_dim,
        )
    ]


def make_embedding_eval_run_dir(output_dir: str | Path = DEFAULT_RUNS_DIR) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / f"embedding_eval_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def create_retriever_for_embedding_config(
    *,
    config: EmbeddingEvalConfig,
    retriever_mode: str,
    corpus_name: str,
    k: int,
):
    if retriever_mode == "dense":
        return CorpusDenseRetriever(corpus_name, collection_name=config.qdrant_collection)
    if retriever_mode == "bm25":
        return build_bm25_index(corpus_name=corpus_name)
    if retriever_mode == "hybrid":
        dense_retriever = CorpusDenseRetriever(
            corpus_name,
            collection_name=config.qdrant_collection,
        )
        return HybridRetriever(
            dense_retriever=dense_retriever,
            corpus_name=corpus_name,
            top_k_final=k,
        )
    raise EmbeddingEvalError(f"unsupported retriever: {retriever_mode}")


def evaluate_embedding_run(
    config: EmbeddingEvalConfig,
    questions: list[GoldQuestion],
    corpus_name: str,
    retriever_mode: str,
    k: int,
    fixed_llm_model: str,
) -> dict[str, Any]:
    start_time = perf_counter()
    retriever = create_retriever_for_embedding_config(
        config=config,
        retriever_mode=retriever_mode,
        corpus_name=corpus_name,
        k=k,
    )
    _, metrics = evaluate_questions(
        questions=questions,
        retriever=retriever,
        retriever_mode=retriever_mode,
        k=k,
    )
    retrieval_time_sec = perf_counter() - start_time
    return build_embedding_result_row(
        config=config,
        corpus_name=corpus_name,
        retriever_mode=retriever_mode,
        k=k,
        fixed_llm_model=fixed_llm_model,
        metrics=metrics,
        retrieval_time_sec=retrieval_time_sec,
    )


def build_embedding_result_row(
    *,
    config: EmbeddingEvalConfig,
    corpus_name: str,
    retriever_mode: str,
    k: int,
    fixed_llm_model: str,
    metrics: dict[str, Any],
    retrieval_time_sec: float,
    created_at: str | None = None,
) -> dict[str, Any]:
    evaluated_questions = int(metrics.get("evaluated_questions", 0) or 0)
    avg_time = retrieval_time_sec / evaluated_questions if evaluated_questions else 0.0
    row: dict[str, Any] = {
        "embedding_model": config.embedding_model,
        "embedding_dim": config.embedding_dim,
        "qdrant_collection": config.qdrant_collection,
        "corpus_name": corpus_name,
        "retriever": retriever_mode,
        "k": k,
        "fixed_llm_model": fixed_llm_model,
        "retrieval_time_sec": retrieval_time_sec,
        "avg_retrieval_time_sec_per_question": avg_time,
        "avg_retrieval_time_sec_per_evaluated_question": avg_time,
        "created_at": created_at or datetime.now().isoformat(),
    }
    for field in (*COUNT_FIELDS, *REQUIRED_RESULT_FIELDS, *ADDITIONAL_RESULT_FIELDS):
        if field == "retrieval_time_sec":
            continue
        row[field] = metrics.get(field, 0.0)
    row["ndcg_at_k"] = max(0.0, min(1.0, float(row.get("ndcg_at_k", 0.0) or 0.0)))
    return row


def select_best_run(runs: list[dict[str, Any]], metric_name: str) -> dict[str, Any] | None:
    if not runs:
        return None
    return max(runs, key=lambda item: float(item.get(metric_name, 0.0) or 0.0))


def build_summary(
    *,
    runs: list[dict[str, Any]],
    gold_path: str | Path,
    corpus_name: str,
    retriever_mode: str,
    k: int,
    fixed_llm_model: str,
    created_at: str | None = None,
) -> dict[str, Any]:
    return {
        "evaluation_type": "embedding",
        "corpus_name": corpus_name,
        "retriever": retriever_mode,
        "k": k,
        "gold_path": str(gold_path),
        "fixed_components": {
            "corpus": corpus_name,
            "preprocessing": "experimental_corpus",
            "chunking": "sentence-aware page-local chunks",
            "bm25": "fixed",
            "hybrid_retrieval_parameters": "settings/default runtime parameters",
            "top_k": k,
            "prompts": "not used in retrieval evaluation",
            "fixed_llm_model": fixed_llm_model,
            "llm_called": False,
        },
        "runs": runs,
        "best_by_recall_at_k": select_best_run(runs, "recall_at_k"),
        "best_by_mrr_at_k": select_best_run(runs, "mrr_at_k"),
        "created_at": created_at or datetime.now().isoformat(),
    }


def write_embedding_eval_outputs(
    *,
    run_dir: Path,
    summary: dict[str, Any],
    runs: list[dict[str, Any]],
) -> None:
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as file:
        for item in runs:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (run_dir / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(CSV_FIELDS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)


def run_embedding_evaluation(
    *,
    gold_path: str | Path = DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH,
    retriever_mode: str = DEFAULT_RETRIEVER,
    k: int = DEFAULT_K,
    corpus_name: str = DEFAULT_CORPUS_NAME,
    configs: list[EmbeddingEvalConfig] | None = None,
    fixed_llm_model: str = DEFAULT_FIXED_LLM_MODEL,
    output_dir: str | Path = DEFAULT_RUNS_DIR,
    evaluator: EmbeddingRunEvaluator | None = None,
) -> Path:
    if k <= 0:
        raise EmbeddingEvalError("k must be positive")
    if retriever_mode not in SUPPORTED_RETRIEVERS:
        raise EmbeddingEvalError(f"unsupported retriever: {retriever_mode}")

    resolved_configs = configs if configs is not None else [default_embedding_config()]
    if not resolved_configs:
        raise EmbeddingEvalError("at least one embedding config is required")

    questions = load_and_validate_gold_questions(gold_path)
    resolved_evaluator = evaluator or evaluate_embedding_run
    runs = [
        resolved_evaluator(
            config,
            questions,
            corpus_name,
            retriever_mode,
            k,
            fixed_llm_model,
        )
        for config in resolved_configs
    ]
    run_dir = make_embedding_eval_run_dir(output_dir)
    summary = build_summary(
        runs=runs,
        gold_path=gold_path,
        corpus_name=corpus_name,
        retriever_mode=retriever_mode,
        k=k,
        fixed_llm_model=fixed_llm_model,
    )
    write_embedding_eval_outputs(run_dir=run_dir, summary=summary, runs=runs)
    return run_dir


def main() -> None:
    args = parse_args()
    run_dir = run_embedding_evaluation(
        gold_path=args.gold,
        retriever_mode=args.retriever,
        k=args.k,
        corpus_name=args.corpus,
        configs=configs_from_args(args),
        fixed_llm_model=args.fixed_llm_model,
        output_dir=args.output_dir,
    )
    print(f"embedding evaluation written to: {run_dir}")


if __name__ == "__main__":
    main()


__all__ = [
    "ADDITIONAL_RESULT_FIELDS",
    "COUNT_FIELDS",
    "CSV_FIELDS",
    "DEFAULT_COLLECTION",
    "DEFAULT_CORPUS_NAME",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_FIXED_LLM_MODEL",
    "DEFAULT_K",
    "DEFAULT_RETRIEVER",
    "DEFAULT_RUNS_DIR",
    "EmbeddingEvalConfig",
    "EmbeddingEvalError",
    "REQUIRED_RESULT_FIELDS",
    "SUPPORTED_RETRIEVERS",
    "build_embedding_result_row",
    "build_summary",
    "configs_from_args",
    "create_retriever_for_embedding_config",
    "default_embedding_config",
    "evaluate_embedding_run",
    "main",
    "make_embedding_eval_run_dir",
    "parse_args",
    "parse_embedding_run",
    "resolve_default_fixed_llm_model",
    "run_embedding_evaluation",
    "select_best_run",
    "write_embedding_eval_outputs",
]
