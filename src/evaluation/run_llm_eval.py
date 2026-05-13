import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from src.evaluation.gold_dataset import (
    DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH,
    GoldQuestion,
    load_and_validate_gold_questions,
)
from src.rag.citations.validators import validate_rag_answer
from src.rag.clients.llm_client import LLMClient
from src.rag.generation.answer_generator import AnswerGenerator
from src.rag.question_processor import process_question
from src.rag.retrieval.bm25 import build_bm25_index
from src.rag.retrieval.dense import CorpusDenseRetriever
from src.rag.retrieval.hybrid import HybridRetriever
from src.rag.service import RagService, RagServiceError, RagServiceResult
from src.schemas import Citation, RagAnswer
from src.settings import get_settings


DEFAULT_RUNS_DIR = Path("data/evaluation/runs")
DEFAULT_CORPUS_NAME = "experimental"
DEFAULT_RETRIEVER = "hybrid"
DEFAULT_K = 10
DEFAULT_COLLECTION = "aroma_chunks"
DEFAULT_EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"
DEFAULT_LLM_MODEL = "qwen2.5-7b-instruct"
SUPPORTED_RETRIEVERS = {"dense", "bm25", "hybrid"}

MANUAL_FIELDS = (
    "manual_answer_correctness",
    "manual_answer_relevancy",
    "manual_faithfulness",
    "manual_completeness",
    "manual_conciseness",
    "manual_error_type",
    "manual_comment",
)
DIAGNOSTIC_FIELDS = (
    "validation_result",
    "validation_reason",
    "status_reason",
    "retrieval_context_count",
    "retrieved_chunks_count",
    "top_final_score",
    "top_source_filename",
    "top_page",
    "top_page_label",
)
CSV_FIELDS = (
    "llm_model",
    "question_id",
    "question",
    "should_answer",
    "status",
    "model_answer",
    "expected_answer",
    "generation_time_sec",
    "total_time_sec",
    "error_message_safe",
    "citation_count",
    "cited_sources",
    "cited_pages",
    "cited_page_labels",
    "gold_page_hit",
    *DIAGNOSTIC_FIELDS,
    *MANUAL_FIELDS,
)


class LlmEvalError(RuntimeError):
    pass


@dataclass(frozen=True)
class LlmEvalConfig:
    llm_model: str
    llm_base_url: str = ""
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: int | float | None = None


@dataclass
class TimingRetriever:
    retriever: Any
    retrieval_time_sec: float = 0.0

    def search(self, *args, **kwargs):
        start = perf_counter()
        try:
            return self.retriever.search(*args, **kwargs)
        finally:
            self.retrieval_time_sec += perf_counter() - start


@dataclass
class TimingAnswerGenerator:
    generator: AnswerGenerator
    generation_time_sec: float = 0.0

    def generate(self, *args, **kwargs):
        start = perf_counter()
        try:
            return self.generator.generate(*args, **kwargs)
        finally:
            self.generation_time_sec += perf_counter() - start


LlmRunEvaluator = Callable[
    [LlmEvalConfig, list[GoldQuestion], str, str, int, str, str],
    tuple[list[dict[str, Any]], dict[str, Any]],
]


def resolve_default_llm_model(settings_getter: Callable[[], Any] = get_settings) -> str:
    try:
        configured_model = str(getattr(settings_getter(), "llm_model", "") or "").strip()
    except Exception:
        return DEFAULT_LLM_MODEL
    return configured_model or DEFAULT_LLM_MODEL


def default_llm_config() -> LlmEvalConfig:
    settings = get_settings()
    return LlmEvalConfig(
        llm_model=resolve_default_llm_model(),
        llm_base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
    )


def parse_llm_run(value: str) -> LlmEvalConfig:
    if not value or not value.strip():
        raise LlmEvalError("llm-run must not be empty")
    parts: dict[str, str] = {}
    for raw_part in value.split(","):
        if "=" not in raw_part:
            raise LlmEvalError(f"invalid llm-run part: {raw_part}")
        key, raw_value = raw_part.split("=", 1)
        parts[key.strip()] = raw_value.strip()

    model = parts.get("model") or parts.get("llm_model")
    if not model:
        raise LlmEvalError("llm-run requires model")

    return LlmEvalConfig(
        llm_model=model,
        llm_base_url=parts.get("base_url", ""),
        temperature=float(parts["temperature"]) if parts.get("temperature") else None,
        max_tokens=int(parts["max_tokens"]) if parts.get("max_tokens") else None,
        timeout=float(parts["timeout"]) if parts.get("timeout") else None,
    )


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate LLM answers with fixed retrieval.")
    parser.add_argument("--gold", default=str(DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH))
    parser.add_argument("--corpus", default=DEFAULT_CORPUS_NAME)
    parser.add_argument("--retriever", choices=sorted(SUPPORTED_RETRIEVERS), default=DEFAULT_RETRIEVER)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--embedding-model", default=settings.embed_model or DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--collection", default=settings.qdrant_collection or DEFAULT_COLLECTION)
    parser.add_argument("--llm-model", default=resolve_default_llm_model())
    parser.add_argument("--output-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument(
        "--llm-run",
        action="append",
        default=[],
        help="Repeatable config: model=<id>,temperature=<float>,max_tokens=<int>,timeout=<sec>",
    )
    return parser.parse_args()


def configs_from_args(args: argparse.Namespace) -> list[LlmEvalConfig]:
    if args.llm_run:
        return [parse_llm_run(value) for value in args.llm_run]
    settings = get_settings()
    return [
        LlmEvalConfig(
            llm_model=args.llm_model,
            llm_base_url=settings.llm_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout,
        )
    ]


def make_llm_eval_run_dir(output_dir: str | Path = DEFAULT_RUNS_DIR) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / f"llm_eval_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def create_retriever(
    *,
    retriever_mode: str,
    corpus_name: str,
    collection_name: str,
    k: int,
):
    if retriever_mode == "dense":
        return CorpusDenseRetriever(corpus_name, collection_name=collection_name)
    if retriever_mode == "bm25":
        return build_bm25_index(corpus_name=corpus_name)
    if retriever_mode == "hybrid":
        dense_retriever = CorpusDenseRetriever(corpus_name, collection_name=collection_name)
        return HybridRetriever(
            dense_retriever=dense_retriever,
            corpus_name=corpus_name,
            top_k_final=k,
        )
    raise LlmEvalError(f"unsupported retriever: {retriever_mode}")


def create_answer_generator(config: LlmEvalConfig) -> AnswerGenerator:
    llm_client = LLMClient(
        base_url=config.llm_base_url or None,
        model=config.llm_model,
        timeout=config.timeout,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
    return AnswerGenerator(llm_client=llm_client)


def expected_page_keys(question: GoldQuestion) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    for source in question.expected_sources + question.alternative_sources:
        for page in source.pdf_pages:
            for source_key in (source.source_filename,):
                keys.add((source_key, int(page)))
    return keys


def citation_matches_gold_page(citation: Citation, question: GoldQuestion) -> bool:
    if not question.should_answer:
        return False
    expected = expected_page_keys(question)
    return (citation.source_filename, citation.page) in expected or (
        citation.doc_id,
        citation.page,
    ) in expected


def citations_match_gold_page(citations: list[Citation], question: GoldQuestion) -> bool:
    return any(citation_matches_gold_page(citation, question) for citation in citations)


def build_validation_diagnostics(question_text: str) -> dict[str, Any]:
    try:
        result = process_question(question_text)
    except Exception:
        return {
            "validation_result": None,
            "validation_reason": None,
            "status_reason": None,
        }
    return {
        "validation_result": result.status,
        "validation_reason": result.reason or None,
        "status_reason": result.reason or None,
    }


def build_retrieval_diagnostics(result: RagServiceResult | None) -> dict[str, Any]:
    retrieved_chunks = result.retrieved_chunks if result and result.retrieved_chunks else []
    context_chunks = (
        result.context_result.used_chunks
        if result and result.context_result is not None
        else []
    )
    top_chunk = retrieved_chunks[0] if retrieved_chunks else None
    return {
        "retrieval_context_count": len(context_chunks),
        "retrieved_chunks_count": len(retrieved_chunks),
        "top_final_score": top_chunk.final_score if top_chunk is not None else None,
        "top_source_filename": top_chunk.source_filename if top_chunk is not None else None,
        "top_page": top_chunk.page if top_chunk is not None else None,
        "top_page_label": top_chunk.page_label if top_chunk is not None else None,
    }


def safe_status_for_exception(exc: Exception) -> str:
    if isinstance(exc, ValueError):
        return "error"
    if isinstance(exc, RagServiceError):
        return "error"
    return "error"


def build_answer_record(
    *,
    config: LlmEvalConfig,
    question: GoldQuestion,
    answer: RagAnswer,
    retrieval_time_sec: float,
    generation_time_sec: float,
    total_time_sec: float,
    error_message_safe: str = "",
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    citations = answer.citations
    cited_sources = [citation.source_filename for citation in citations]
    cited_pages = [citation.page for citation in citations]
    cited_page_labels = [citation.page_label for citation in citations]
    record: dict[str, Any] = {
        "llm_model": config.llm_model,
        "question_id": question.question_id,
        "question": question.question,
        "should_answer": question.should_answer,
        "expected_answer": question.expected_answer,
        "expected_sources": [source.model_dump(mode="json") for source in question.expected_sources],
        "status": answer.status,
        "model_answer": answer.answer,
        "citations": [citation.model_dump(mode="json") for citation in citations],
        "cited_sources": cited_sources,
        "cited_pages": cited_pages,
        "cited_page_labels": cited_page_labels,
        "retrieval_time_sec": retrieval_time_sec,
        "generation_time_sec": generation_time_sec,
        "total_time_sec": total_time_sec,
        "error_message_safe": error_message_safe or answer.error_message_safe,
        "citation_count": len(citations),
        "citation_valid": validate_rag_answer(answer).is_valid if answer.status == "success" else None,
        "gold_page_hit": citations_match_gold_page(citations, question),
    }
    resolved_diagnostics = diagnostics or {}
    for field in DIAGNOSTIC_FIELDS:
        record[field] = resolved_diagnostics.get(field)
    for field in MANUAL_FIELDS:
        record[field] = None
    return record


def build_error_record(
    *,
    config: LlmEvalConfig,
    question: GoldQuestion,
    total_time_sec: float,
    error_message_safe: str,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return build_answer_record(
        config=config,
        question=question,
        answer=RagAnswer(status="error", answer="", citations=[], error_message_safe=error_message_safe),
        retrieval_time_sec=0.0,
        generation_time_sec=0.0,
        total_time_sec=total_time_sec,
        error_message_safe=error_message_safe,
        diagnostics=diagnostics,
    )


def evaluate_question_with_rag_service(
    *,
    config: LlmEvalConfig,
    question: GoldQuestion,
    corpus_name: str,
    retriever_mode: str,
    k: int,
    collection_name: str,
) -> dict[str, Any]:
    total_start = perf_counter()
    diagnostics = build_validation_diagnostics(question.question)
    timing_retriever = TimingRetriever(
        create_retriever(
            retriever_mode=retriever_mode,
            corpus_name=corpus_name,
            collection_name=collection_name,
            k=k,
        )
    )
    timing_generator = TimingAnswerGenerator(create_answer_generator(config))
    service = RagService(
        retriever=timing_retriever,
        answer_generator=timing_generator,
        corpus_name=corpus_name,
    )
    try:
        result: RagServiceResult = service.answer_question(question.question, top_k_final=k)
        total_time_sec = perf_counter() - total_start
        diagnostics = {
            **diagnostics,
            **build_retrieval_diagnostics(result),
        }
        if not diagnostics.get("status_reason"):
            diagnostics["status_reason"] = result.answer.error_message_safe or None
        return build_answer_record(
            config=config,
            question=question,
            answer=result.answer,
            retrieval_time_sec=timing_retriever.retrieval_time_sec,
            generation_time_sec=timing_generator.generation_time_sec,
            total_time_sec=total_time_sec,
            diagnostics=diagnostics,
        )
    except Exception as exc:
        total_time_sec = perf_counter() - total_start
        return build_error_record(
            config=config,
            question=question,
            total_time_sec=total_time_sec,
            error_message_safe=safe_status_for_exception(exc),
            diagnostics={
                **diagnostics,
                **build_retrieval_diagnostics(None),
                "status_reason": safe_status_for_exception(exc),
            },
        )


def is_refusal_status(status: str) -> bool:
    return status in {"no_answer", "out_of_domain", "rejected", "clarification_required"}


def is_successful_generation(record: dict[str, Any]) -> bool:
    return record.get("status") == "success" and bool(str(record.get("model_answer", "")).strip())


def summarize_llm_run(config: LlmEvalConfig, records: list[dict[str, Any]]) -> dict[str, Any]:
    total_questions = len(records)
    answerable = [record for record in records if record.get("should_answer") is True]
    unsupported = [record for record in records if record.get("should_answer") is False]
    success_records = [record for record in records if record.get("status") == "success"]
    no_answer_records = [record for record in records if record.get("status") == "no_answer"]
    error_records = [record for record in records if record.get("status") == "error"]
    false_refusals = [record for record in answerable if is_refusal_status(str(record.get("status")))]
    correct_refusals = [record for record in unsupported if is_refusal_status(str(record.get("status")))]
    unsupported_generations = [record for record in unsupported if is_successful_generation(record)]
    generated_answerable = [record for record in answerable if is_successful_generation(record)]
    valid_citation_records = [
        record for record in success_records if record.get("citation_valid") is True
    ]
    citation_present_records = [
        record for record in success_records if int(record.get("citation_count", 0) or 0) > 0
    ]
    gold_page_hits = [record for record in answerable if record.get("gold_page_hit") is True]
    success_gold_page_hits = [
        record for record in success_records if record.get("gold_page_hit") is True
    ]

    def rate(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    return {
        "llm_model": config.llm_model,
        "llm_base_url": config.llm_base_url,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "timeout": config.timeout,
        "total_questions": total_questions,
        "answerable_questions": len(answerable),
        "unsupported_questions": len(unsupported),
        "success_count": len(success_records),
        "no_answer_count": len(no_answer_records),
        "error_count": len(error_records),
        "answer_generated_count": len(generated_answerable),
        "false_refusal_count": len(false_refusals),
        "correct_refusal_count": len(correct_refusals),
        "unsupported_generation_count": len(unsupported_generations),
        "refusal_accuracy": rate(len(correct_refusals), len(unsupported)),
        "false_refusal_rate": rate(len(false_refusals), len(answerable)),
        "unsupported_generation_rate": rate(len(unsupported_generations), len(unsupported)),
        "citation_presence_rate": rate(len(citation_present_records), len(success_records)),
        "citation_validity_rate": rate(len(valid_citation_records), len(success_records)),
        "gold_page_citation_hit": rate(len(gold_page_hits), len(answerable)),
        "gold_page_citation_hit_rate_answerable": rate(len(gold_page_hits), len(answerable)),
        "gold_page_citation_hit_rate_success": rate(len(success_gold_page_hits), len(success_records)),
        "avg_generation_time_sec": (
            sum(float(record.get("generation_time_sec", 0.0) or 0.0) for record in records)
            / total_questions
            if total_questions
            else 0.0
        ),
        "avg_total_time_sec": (
            sum(float(record.get("total_time_sec", 0.0) or 0.0) for record in records)
            / total_questions
            if total_questions
            else 0.0
        ),
    }


def evaluate_llm_run(
    config: LlmEvalConfig,
    questions: list[GoldQuestion],
    corpus_name: str,
    retriever_mode: str,
    k: int,
    collection_name: str,
    embedding_model: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = [
        {
            **evaluate_question_with_rag_service(
                config=config,
                question=question,
                corpus_name=corpus_name,
                retriever_mode=retriever_mode,
                k=k,
                collection_name=collection_name,
            ),
            "embedding_model": embedding_model,
            "qdrant_collection": collection_name,
            "retriever": retriever_mode,
            "k": k,
        }
        for question in questions
    ]
    return records, summarize_llm_run(config, records)


def build_summary(
    *,
    llm_runs: list[dict[str, Any]],
    gold_path: str | Path,
    corpus_name: str,
    retriever_mode: str,
    k: int,
    embedding_model: str,
    collection_name: str,
    created_at: str | None = None,
) -> dict[str, Any]:
    return {
        "evaluation_type": "llm",
        "corpus_name": corpus_name,
        "gold_path": str(gold_path),
        "retriever": retriever_mode,
        "k": k,
        "embedding_model": embedding_model,
        "qdrant_collection": collection_name,
        "fixed_retrieval": True,
        "llm_runs": llm_runs,
        "created_at": created_at or datetime.now().isoformat(),
    }


def write_llm_eval_outputs(
    *,
    run_dir: Path,
    summary: dict[str, Any],
    answers: list[dict[str, Any]],
) -> None:
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (run_dir / "answers.jsonl").open("w", encoding="utf-8") as file:
        for record in answers:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (run_dir / "answers.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(CSV_FIELDS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(answers)


def run_llm_evaluation(
    *,
    gold_path: str | Path = DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH,
    corpus_name: str = DEFAULT_CORPUS_NAME,
    retriever_mode: str = DEFAULT_RETRIEVER,
    k: int = DEFAULT_K,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION,
    configs: list[LlmEvalConfig] | None = None,
    output_dir: str | Path = DEFAULT_RUNS_DIR,
    evaluator: LlmRunEvaluator | None = None,
) -> Path:
    if k <= 0:
        raise LlmEvalError("k must be positive")
    if retriever_mode not in SUPPORTED_RETRIEVERS:
        raise LlmEvalError(f"unsupported retriever: {retriever_mode}")

    questions = load_and_validate_gold_questions(gold_path)
    resolved_configs = configs if configs is not None else [default_llm_config()]
    if not resolved_configs:
        raise LlmEvalError("at least one llm config is required")

    resolved_evaluator = evaluator or evaluate_llm_run
    all_answers: list[dict[str, Any]] = []
    llm_run_summaries: list[dict[str, Any]] = []
    for config in resolved_configs:
        answers, run_summary = resolved_evaluator(
            config,
            questions,
            corpus_name,
            retriever_mode,
            k,
            collection_name,
            embedding_model,
        )
        all_answers.extend(answers)
        llm_run_summaries.append(run_summary)

    run_dir = make_llm_eval_run_dir(output_dir)
    summary = build_summary(
        llm_runs=llm_run_summaries,
        gold_path=gold_path,
        corpus_name=corpus_name,
        retriever_mode=retriever_mode,
        k=k,
        embedding_model=embedding_model,
        collection_name=collection_name,
    )
    write_llm_eval_outputs(run_dir=run_dir, summary=summary, answers=all_answers)
    return run_dir


def main() -> None:
    args = parse_args()
    run_dir = run_llm_evaluation(
        gold_path=args.gold,
        corpus_name=args.corpus,
        retriever_mode=args.retriever,
        k=args.k,
        embedding_model=args.embedding_model,
        collection_name=args.collection,
        configs=configs_from_args(args),
        output_dir=args.output_dir,
    )
    print(f"llm evaluation written to: {run_dir}")


if __name__ == "__main__":
    main()


__all__ = [
    "CSV_FIELDS",
    "DEFAULT_COLLECTION",
    "DEFAULT_CORPUS_NAME",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_K",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_RETRIEVER",
    "DEFAULT_RUNS_DIR",
    "DIAGNOSTIC_FIELDS",
    "LlmEvalConfig",
    "LlmEvalError",
    "MANUAL_FIELDS",
    "SUPPORTED_RETRIEVERS",
    "build_answer_record",
    "build_error_record",
    "build_summary",
    "build_retrieval_diagnostics",
    "build_validation_diagnostics",
    "citation_matches_gold_page",
    "citations_match_gold_page",
    "configs_from_args",
    "create_answer_generator",
    "create_retriever",
    "default_llm_config",
    "evaluate_llm_run",
    "evaluate_question_with_rag_service",
    "expected_page_keys",
    "is_refusal_status",
    "is_successful_generation",
    "main",
    "make_llm_eval_run_dir",
    "parse_args",
    "parse_llm_run",
    "resolve_default_llm_model",
    "run_llm_evaluation",
    "safe_status_for_exception",
    "summarize_llm_run",
    "write_llm_eval_outputs",
]
