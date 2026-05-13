import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.evaluation.gold_dataset import (
    DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH,
    GoldQuestion,
    load_and_validate_gold_questions,
)
from src.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    compute_retrieval_metrics_for_question,
    question_has_todo,
)
from src.rag.retrieval.bm25 import build_bm25_index
from src.rag.retrieval.dense import CorpusDenseRetriever
from src.rag.retrieval.hybrid import HybridRetriever
from src.schemas import RetrievedChunk


DEFAULT_RUNS_DIR = Path("data/evaluation/runs")
CORPUS_NAME = "experimental"
SUPPORTED_RETRIEVERS = {"dense", "bm25", "hybrid"}


class RetrievalEvaluationError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate experimental retrieval against gold JSONL.")
    parser.add_argument("--gold", default=str(DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH))
    parser.add_argument("--retriever", choices=sorted(SUPPORTED_RETRIEVERS), default="hybrid")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def create_retriever(mode: str, k: int, collection_name: str | None = None):
    if mode == "dense":
        return CorpusDenseRetriever(CORPUS_NAME, collection_name=collection_name)
    if mode == "bm25":
        return build_bm25_index(corpus_name=CORPUS_NAME)
    if mode == "hybrid":
        dense_retriever = (
            CorpusDenseRetriever(CORPUS_NAME, collection_name=collection_name)
            if collection_name
            else None
        )
        return HybridRetriever(
            dense_retriever=dense_retriever,
            corpus_name=CORPUS_NAME,
            top_k_final=k,
        )
    raise RetrievalEvaluationError(f"unsupported retriever: {mode}")


def search_with_retriever(retriever, mode: str, question: str, k: int) -> list[RetrievedChunk]:
    if mode == "hybrid":
        return retriever.search(question, top_k_final=k)
    return retriever.search(question, limit=k)


def make_run_dir(base_dir: str | Path | None = None) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(base_dir) if base_dir is not None else DEFAULT_RUNS_DIR
    run_dir = root / f"retrieval_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def retrieved_chunk_to_dict(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "source_filename": chunk.source_filename,
        "display_title": chunk.display_title,
        "doc_id": chunk.doc_id,
        "page": chunk.page,
        "page_label": chunk.page_label,
        "chunk_id": chunk.chunk_id,
        "score": chunk.final_score,
        "dense_score": chunk.dense_score,
        "bm25_score": chunk.bm25_score,
    }


def expected_sources_to_dict(question: GoldQuestion) -> list[dict[str, Any]]:
    return [source.model_dump(mode="json") for source in question.expected_sources]


def evaluate_questions(
    *,
    questions: list[GoldQuestion],
    retriever,
    retriever_mode: str,
    k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for question in questions:
        retrieved_chunks: list[RetrievedChunk] = []
        if question.should_answer and not question_has_todo(question):
            retrieved_chunks = search_with_retriever(retriever, retriever_mode, question.question, k)
        metrics = compute_retrieval_metrics_for_question(question, retrieved_chunks, k)
        results.append(
            {
                "question_id": question.question_id,
                "question": question.question,
                "expected_sources": expected_sources_to_dict(question),
                "retrieved_sources": [
                    retrieved_chunk_to_dict(chunk)
                    for chunk in retrieved_chunks[:k]
                ],
                "metrics": metrics,
            }
        )
    summary = aggregate_retrieval_metrics([result["metrics"] for result in results])
    return results, summary


def write_evaluation_outputs(
    *,
    run_dir: Path,
    summary: dict[str, Any],
    per_question: list[dict[str, Any]],
) -> None:
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (run_dir / "per_question.jsonl").open("w", encoding="utf-8") as file:
        for item in per_question:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")


def run_retrieval_evaluation(
    *,
    gold_path: str | Path = DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH,
    retriever_mode: str = "hybrid",
    k: int = 10,
    collection_name: str | None = None,
    output_dir: str | Path | None = None,
) -> Path:
    if k <= 0:
        raise RetrievalEvaluationError("k must be positive")
    questions = load_and_validate_gold_questions(gold_path)
    retriever = create_retriever(retriever_mode, k, collection_name=collection_name)
    per_question, aggregate = evaluate_questions(
        questions=questions,
        retriever=retriever,
        retriever_mode=retriever_mode,
        k=k,
    )
    run_dir = make_run_dir(output_dir)
    summary = {
        "corpus_name": CORPUS_NAME,
        "retriever": retriever_mode,
        "k": k,
        "created_at": datetime.now().isoformat(),
        **aggregate,
    }
    write_evaluation_outputs(run_dir=run_dir, summary=summary, per_question=per_question)
    return run_dir


def main() -> None:
    args = parse_args()
    run_dir = run_retrieval_evaluation(
        gold_path=args.gold,
        retriever_mode=args.retriever,
        k=args.k,
        collection_name=args.collection,
        output_dir=args.output_dir,
    )
    print(f"retrieval evaluation written to: {run_dir}")


if __name__ == "__main__":
    main()


__all__ = [
    "CORPUS_NAME",
    "RetrievalEvaluationError",
    "SUPPORTED_RETRIEVERS",
    "create_retriever",
    "evaluate_questions",
    "main",
    "make_run_dir",
    "retrieved_chunk_to_dict",
    "run_retrieval_evaluation",
    "search_with_retriever",
    "write_evaluation_outputs",
]
