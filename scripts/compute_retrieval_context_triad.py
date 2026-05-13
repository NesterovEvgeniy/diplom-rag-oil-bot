from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from src.evaluation.gold_dataset import GoldQuestion, load_and_validate_gold_questions
from src.rag.clients.embeddings_client import EmbeddingsClient
from src.rag.retrieval.dense import CorpusDenseRetriever
from src.rag.retrieval.hybrid import HybridRetriever
from src.schemas import RetrievedChunk
from src.storage.qdrant_client import QdrantStorageClient


DEFAULT_CORPUS = "experimental"
RESULT_FIELDS = (
    "question_id",
    "question",
    "expected_references_count",
    "retrieved_count",
    "context_precision_at_k",
    "context_recall_at_k",
    "source_hit_at_k",
    "page_hit_at_k",
    "chunk_hit_at_k",
    "retrieval_time_sec",
    "warning",
)
SUMMARY_METRICS = (
    "context_precision_at_k",
    "context_recall_at_k",
    "source_hit_at_k",
    "page_hit_at_k",
)


class RetrievalContextTriadError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="compute retrieval-only source-aware triad metrics")
    parser.add_argument("--gold", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    return parser.parse_args()


def infer_embedding_dim(embedding_model: str) -> int | None:
    normalized = embedding_model.lower()
    if "bge-m3" in normalized:
        return 1024
    if "multilingual-e5-large" in normalized:
        return 1024
    if "jina-embeddings-v3" in normalized:
        return 1024
    if "nomic-embed-text-v1.5" in normalized:
        return 768
    return None


def reference_pairs(question: GoldQuestion) -> set[tuple[str, int]]:
    pairs: set[tuple[str, int]] = set()
    for source in question.expected_sources + question.alternative_sources:
        for page in source.pdf_pages:
            pairs.add((source.source_filename, int(page)))
    return pairs


def reference_sources(question: GoldQuestion) -> set[str]:
    return {source for source, _page in reference_pairs(question)}


def retrieved_pair(chunk: RetrievedChunk | Any) -> tuple[str, int] | None:
    source = str(getattr(chunk, "source_filename", "") or "")
    page = getattr(chunk, "page", None)
    if not source or page in {None, ""}:
        return None
    try:
        return source, int(page)
    except (TypeError, ValueError):
        return None


def retrieved_source(chunk: RetrievedChunk | Any) -> str:
    return str(getattr(chunk, "source_filename", "") or "")


def compute_question_metrics(
    *,
    question: GoldQuestion,
    retrieved_chunks: list[RetrievedChunk | Any],
    k: int,
    retrieval_time_sec: float = 0.0,
) -> dict[str, Any]:
    expected_pairs = reference_pairs(question)
    expected_sources = reference_sources(question)
    top_chunks = retrieved_chunks[:k]
    top_pairs = [pair for chunk in top_chunks if (pair := retrieved_pair(chunk)) is not None]
    top_sources = {source for chunk in top_chunks if (source := retrieved_source(chunk))}

    warning = ""
    if not top_chunks:
        warning = "no retrieval results"

    relevant_count = sum(1 for pair in top_pairs if pair in expected_pairs)
    covered_pairs = expected_pairs & set(top_pairs)

    chunk_hit = None
    expected_chunk_ids = {
        str(getattr(source, "chunk_id", "") or "")
        for source in question.expected_sources + question.alternative_sources
        if getattr(source, "chunk_id", "")
    }
    if expected_chunk_ids:
        retrieved_chunk_ids = {
            str(getattr(chunk, "chunk_id", "") or "") for chunk in top_chunks if getattr(chunk, "chunk_id", "")
        }
        chunk_hit = 1.0 if expected_chunk_ids & retrieved_chunk_ids else 0.0

    return {
        "question_id": question.question_id,
        "question": question.question,
        "expected_references_count": len(expected_pairs),
        "retrieved_count": len(top_chunks),
        "context_precision_at_k": relevant_count / len(top_chunks) if top_chunks else 0.0,
        "context_recall_at_k": len(covered_pairs) / len(expected_pairs) if expected_pairs else 0.0,
        "source_hit_at_k": 1.0 if expected_sources & top_sources else 0.0,
        "page_hit_at_k": 1.0 if covered_pairs else 0.0,
        "chunk_hit_at_k": chunk_hit,
        "retrieval_time_sec": retrieval_time_sec,
        "warning": warning,
    }


def chunk_to_snapshot(chunk: RetrievedChunk | Any, rank: int) -> dict[str, Any]:
    text = str(getattr(chunk, "text", "") or "")
    return {
        "rank": rank,
        "chunk_id": str(getattr(chunk, "chunk_id", "") or ""),
        "doc_id": str(getattr(chunk, "doc_id", "") or ""),
        "source_filename": str(getattr(chunk, "source_filename", "") or ""),
        "page": getattr(chunk, "page", None),
        "page_label": str(getattr(chunk, "page_label", "") or ""),
        "final_score": getattr(chunk, "final_score", None),
        "dense_score": getattr(chunk, "dense_score", None),
        "bm25_score": getattr(chunk, "bm25_score", None),
        "text_preview": text[:300].replace("\n", " "),
    }


def create_hybrid_retriever(
    *,
    corpus: str,
    collection: str,
    embedding_model: str,
    k: int,
) -> HybridRetriever:
    embed_dim = infer_embedding_dim(embedding_model)
    embeddings_client = EmbeddingsClient(model=embedding_model, embed_dim=embed_dim)
    qdrant_client = QdrantStorageClient(collection_name=collection, vector_size=embed_dim)
    dense_retriever = CorpusDenseRetriever(
        corpus,
        embeddings_client=embeddings_client,
        qdrant_client=qdrant_client,
        collection_name=collection,
    )
    return HybridRetriever(
        dense_retriever=dense_retriever,
        corpus_name=corpus,
        top_k_final=k,
    )


def average(values: list[Any]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def aggregate_summary(
    *,
    rows: list[dict[str, Any]],
    questions_total: int,
    strict_questions: int,
    output_dir: str | Path,
    gold: str | Path,
    collection: str,
    embedding_model: str,
    k: int,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "created_at": datetime.now().isoformat(),
        "evaluation_type": "retrieval_context_triad_snapshot",
        "gold": str(gold),
        "collection": collection,
        "embedding_model": embedding_model,
        "retriever": "hybrid",
        "k": k,
        "output_dir": str(output_dir),
        "total_questions": questions_total,
        "answerable_questions": len(rows),
        "strict_questions_skipped": strict_questions,
        "warning_count": sum(1 for row in rows if row.get("warning")),
        "live_llm_executed": False,
        "qdrant_write_executed": False,
    }
    for metric_name in SUMMARY_METRICS:
        summary[metric_name] = average([row.get(metric_name) for row in rows])
    summary["chunk_hit_at_k"] = average([row.get("chunk_hit_at_k") for row in rows])
    summary["avg_retrieval_time_sec"] = average([row.get("retrieval_time_sec") for row in rows])
    return summary


def build_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Retrieval Context Triad Snapshot",
        "",
        f"Gold: `{summary['gold']}`",
        f"Collection: `{summary['collection']}`",
        f"Embedding model: `{summary['embedding_model']}`",
        f"Retriever: `{summary['retriever']}`",
        f"k: `{summary['k']}`",
        "",
        "## Summary",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for metric_name in (
        "answerable_questions",
        "strict_questions_skipped",
        "context_precision_at_k",
        "context_recall_at_k",
        "source_hit_at_k",
        "page_hit_at_k",
        "chunk_hit_at_k",
        "avg_retrieval_time_sec",
        "warning_count",
    ):
        value = summary.get(metric_name)
        lines.append(f"| {metric_name} | {'null' if value is None else value} |")
    lines.extend(
        [
            "",
            "## Per-question Preview",
            "",
            "| question_id | precision | recall | source_hit | page_hit | retrieved | warning |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        lines.append(
            "| {question_id} | {precision} | {recall} | {source_hit} | {page_hit} | {retrieved} | {warning} |".format(
                question_id=row["question_id"],
                precision=row["context_precision_at_k"],
                recall=row["context_recall_at_k"],
                source_hit=row["source_hit_at_k"],
                page_hit=row["page_hit_at_k"],
                retrieved=row["retrieved_count"],
                warning=row["warning"],
            )
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "This is retrieval-only, source-aware automatic measurement. It does not call an LLM and does not evaluate semantic answer faithfulness.",
            "",
        ]
    )
    return "\n".join(lines)


def write_snapshot_outputs(
    *,
    output_dir: str | Path,
    context_records: list[dict[str, Any]],
    metric_rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "retrieval_contexts.jsonl").open("w", encoding="utf-8") as file:
        for record in context_records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (out / "retrieval_context_metrics.jsonl").open("w", encoding="utf-8") as file:
        for row in metric_rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out / "retrieval_context_metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(RESULT_FIELDS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metric_rows)
    (out / "retrieval_context_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "retrieval_context_report.md").write_text(
        build_report(summary, metric_rows),
        encoding="utf-8",
    )


def write_final_rag_triad_summary(*, output_dir: str | Path, retrieval_summary: dict[str, Any]) -> Path:
    out = Path(output_dir)
    rag_triad_dir = out.parent
    existing_summary_path = rag_triad_dir / "rag_triad_summary.json"
    existing_summary: dict[str, Any] = {}
    if existing_summary_path.exists():
        existing_summary = json.loads(existing_summary_path.read_text(encoding="utf-8"))

    final_summary = {
        "created_at": datetime.now().isoformat(),
        "summary_type": "rag_triad_final_summary",
        "retrieval_context_snapshot": retrieval_summary,
        "faithfulness_proxy_summary": existing_summary,
        "combined_metrics": {
            "context_precision_at_k": retrieval_summary.get("context_precision_at_k"),
            "context_recall_at_k": retrieval_summary.get("context_recall_at_k"),
            "source_hit_at_k": retrieval_summary.get("source_hit_at_k"),
            "page_hit_at_k": retrieval_summary.get("page_hit_at_k"),
            "faithfulness_proxy_source": "rag_triad_results.jsonl",
        },
        "limitations": (
            "context metrics are retrieval-only automatic proxies; faithfulness proxy is source-aware "
            "and not semantic RAGAS; manual review or judge-LLM remains postponed"
        ),
        "live_llm_executed": False,
    }
    final_path = rag_triad_dir / "rag_triad_final_summary.json"
    final_path.write_text(json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return final_path


def compute_retrieval_context_triad(
    *,
    gold: str | Path,
    collection: str,
    embedding_model: str,
    k: int,
    output_dir: str | Path,
    corpus: str = DEFAULT_CORPUS,
    retriever: Any | None = None,
) -> Path:
    if k <= 0:
        raise RetrievalContextTriadError("k must be positive")
    questions = load_and_validate_gold_questions(gold, strict_no_todo=True)
    answerable_questions = [question for question in questions if question.should_answer]
    strict_questions = [question for question in questions if not question.should_answer]
    resolved_retriever = retriever or create_hybrid_retriever(
        corpus=corpus,
        collection=collection,
        embedding_model=embedding_model,
        k=k,
    )

    context_records: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for question in answerable_questions:
        start = perf_counter()
        retrieved_chunks = resolved_retriever.search(question.question, top_k_final=k)
        retrieval_time_sec = perf_counter() - start
        top_chunks = list(retrieved_chunks[:k])
        metric_rows.append(
            compute_question_metrics(
                question=question,
                retrieved_chunks=top_chunks,
                k=k,
                retrieval_time_sec=retrieval_time_sec,
            )
        )
        for rank, chunk in enumerate(top_chunks, start=1):
            context_records.append(
                {
                    "question_id": question.question_id,
                    **chunk_to_snapshot(chunk, rank),
                }
            )

    summary = aggregate_summary(
        rows=metric_rows,
        questions_total=len(questions),
        strict_questions=len(strict_questions),
        output_dir=output_dir,
        gold=gold,
        collection=collection,
        embedding_model=embedding_model,
        k=k,
    )
    write_snapshot_outputs(
        output_dir=output_dir,
        context_records=context_records,
        metric_rows=metric_rows,
        summary=summary,
    )
    write_final_rag_triad_summary(output_dir=output_dir, retrieval_summary=summary)
    return Path(output_dir)


def main() -> int:
    args = parse_args()
    try:
        output_dir = compute_retrieval_context_triad(
            gold=args.gold,
            collection=args.collection,
            embedding_model=args.embedding_model,
            k=args.k,
            output_dir=args.output_dir,
            corpus=args.corpus,
        )
    except Exception as exc:
        print(f"retrieval context triad failed: {exc}")
        return 1
    print(f"retrieval context triad written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "RetrievalContextTriadError",
    "aggregate_summary",
    "average",
    "chunk_to_snapshot",
    "compute_question_metrics",
    "compute_retrieval_context_triad",
    "create_hybrid_retriever",
    "infer_embedding_dim",
    "reference_pairs",
    "retrieved_pair",
]
