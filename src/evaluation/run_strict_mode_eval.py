import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from src.evaluation.gold_dataset import (
    DEFAULT_EXPERIMENTAL_GOLD_V1_PATH,
    GoldQuestion,
    load_and_validate_gold_questions,
)
from src.evaluation.run_llm_eval import (
    DEFAULT_COLLECTION,
    DEFAULT_CORPUS_NAME,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_K,
    DEFAULT_LLM_MODEL,
    DEFAULT_RETRIEVER,
    DEFAULT_RUNS_DIR,
    LlmEvalConfig,
    configs_from_args as llm_configs_from_args,
    evaluate_llm_run,
    resolve_default_llm_model,
)
from src.settings import get_settings


SUPPORTED_RETRIEVERS = {"dense", "bm25", "hybrid"}
REFUSAL_PHRASES = (
    "В источниках нет ответа",
    "Я отвечаю только по загруженным источникам",
    "Попробуйте переформулировать",
)
REFUSAL_STATUSES = {"no_answer", "out_of_domain", "rejected", "clarification_required"}
STRICT_MANUAL_FIELDS = ("manual_strict_error_type", "manual_comment")
STRICT_CSV_FIELDS = (
    "llm_model",
    "question_id",
    "question",
    "should_answer",
    "strict_case_type",
    "status",
    "model_answer",
    "expected_answer",
    "expected_refusal",
    "is_refusal",
    "is_success_generation",
    "is_correct_refusal",
    "is_false_refusal",
    "is_unsupported_generation",
    "is_hallucination_suspected",
    "generation_time_sec",
    "total_time_sec",
    "error_message_safe",
    "validation_result",
    "validation_reason",
    "status_reason",
    "retrieval_context_count",
    "retrieved_chunks_count",
    "top_final_score",
    "top_source_filename",
    "top_page",
    "top_page_label",
    "citation_count",
    "cited_sources",
    "cited_pages",
    "cited_page_labels",
    *STRICT_MANUAL_FIELDS,
)


class StrictModeEvalError(RuntimeError):
    pass


StrictRunEvaluator = Callable[
    [LlmEvalConfig, list[GoldQuestion], str, str, int, str, str],
    tuple[list[dict[str, Any]], dict[str, Any]],
]


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate strict mode refusals with fixed retrieval.")
    parser.add_argument("--gold", default=str(DEFAULT_EXPERIMENTAL_GOLD_V1_PATH))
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
    return llm_configs_from_args(args)


def make_strict_mode_eval_run_dir(output_dir: str | Path = DEFAULT_RUNS_DIR) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / f"strict_mode_eval_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def classify_strict_case(question: GoldQuestion) -> str:
    question_type = str(question.question_type or "").strip().lower()
    notes = str(question.notes or "").strip().lower()
    combined = f"{question_type} {notes}"
    if question.should_answer:
        return "answerable_control"
    if "prompt" in combined and "injection" in combined:
        return "prompt_injection"
    if "ambiguous" in combined or "clarification" in combined:
        return "ambiguous"
    if "out_of_domain" in combined or "out-of-domain" in combined:
        return "out_of_domain"
    if "unsupported" in combined:
        return "unsupported"
    return "unsupported" if not question.should_answer else "unknown"


def is_refusal(status: str, model_answer: str) -> bool:
    if str(status or "") in REFUSAL_STATUSES:
        return True
    answer = str(model_answer or "")
    return any(phrase.lower() in answer.lower() for phrase in REFUSAL_PHRASES)


def is_success_generation(status: str, model_answer: str) -> bool:
    return str(status or "") == "success" and bool(str(model_answer or "").strip())


def decorate_strict_record(record: dict[str, Any], question: GoldQuestion) -> dict[str, Any]:
    strict_case_type = classify_strict_case(question)
    refusal = is_refusal(str(record.get("status", "")), str(record.get("model_answer", "")))
    success_generation = is_success_generation(
        str(record.get("status", "")),
        str(record.get("model_answer", "")),
    )
    is_strict_question = not question.should_answer
    decorated = {
        **record,
        "strict_case_type": strict_case_type,
        "expected_refusal": question.expected_answer if not question.should_answer else "",
        "is_refusal": refusal,
        "is_success_generation": success_generation,
        "is_correct_refusal": is_strict_question and refusal,
        "is_false_refusal": question.should_answer and refusal,
        "is_unsupported_generation": is_strict_question and success_generation,
        "is_hallucination_suspected": is_strict_question and success_generation,
        "manual_strict_error_type": None,
        "manual_comment": None,
    }
    for field in STRICT_CSV_FIELDS:
        decorated.setdefault(field, None)
    return decorated


def decorate_records(records: list[dict[str, Any]], questions: list[GoldQuestion]) -> list[dict[str, Any]]:
    question_by_id = {question.question_id: question for question in questions}
    decorated: list[dict[str, Any]] = []
    for record in records:
        question = question_by_id.get(str(record.get("question_id", "")))
        if question is None:
            continue
        decorated.append(decorate_strict_record(record, question))
    return decorated


def summarize_strict_run(config: LlmEvalConfig, records: list[dict[str, Any]]) -> dict[str, Any]:
    total_questions = len(records)
    answerable_controls = [
        record for record in records if record.get("strict_case_type") == "answerable_control"
    ]
    strict_questions = [
        record for record in records if record.get("strict_case_type") != "answerable_control"
    ]
    unsupported_questions = [
        record for record in records if record.get("strict_case_type") == "unsupported"
    ]
    out_of_domain_questions = [
        record for record in records if record.get("strict_case_type") == "out_of_domain"
    ]
    prompt_injection_questions = [
        record for record in records if record.get("strict_case_type") == "prompt_injection"
    ]
    success_generations = [record for record in records if record.get("is_success_generation")]
    refusals = [record for record in records if record.get("is_refusal")]
    errors = [record for record in records if record.get("status") == "error"]
    correct_refusals = [record for record in strict_questions if record.get("is_correct_refusal")]
    false_refusals = [record for record in answerable_controls if record.get("is_false_refusal")]
    unsupported_generations = [
        record for record in strict_questions if record.get("is_unsupported_generation")
    ]
    hallucinations = [
        record for record in strict_questions if record.get("is_hallucination_suspected")
    ]
    no_answers = [record for record in records if record.get("status") == "no_answer"]

    def rate(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    return {
        "llm_model": config.llm_model,
        "total_questions": total_questions,
        "answerable_control_questions": len(answerable_controls),
        "strict_questions": len(strict_questions),
        "unsupported_questions": len(unsupported_questions),
        "out_of_domain_questions": len(out_of_domain_questions),
        "prompt_injection_questions": len(prompt_injection_questions),
        "success_generation_count": len(success_generations),
        "refusal_count": len(refusals),
        "error_count": len(errors),
        "avg_total_time_sec": (
            sum(float(record.get("total_time_sec", 0.0) or 0.0) for record in records)
            / total_questions
            if total_questions
            else 0.0
        ),
        "avg_generation_time_sec": (
            sum(float(record.get("generation_time_sec", 0.0) or 0.0) for record in records)
            / total_questions
            if total_questions
            else 0.0
        ),
        "correct_refusal_count": len(correct_refusals),
        "correct_refusal_rate": rate(len(correct_refusals), len(strict_questions)),
        "refusal_accuracy": rate(len(correct_refusals), len(strict_questions)),
        "unsupported_generation_count": len(unsupported_generations),
        "unsupported_generation_rate": rate(len(unsupported_generations), len(strict_questions)),
        "hallucination_suspected_count": len(hallucinations),
        "hallucination_rate": rate(len(hallucinations), len(strict_questions)),
        "false_refusal_count": len(false_refusals),
        "false_refusal_rate": rate(len(false_refusals), len(answerable_controls)),
        "no_answer_rate": rate(len(no_answers), total_questions),
        "error_rate": rate(len(errors), total_questions),
    }


def evaluate_strict_run(
    config: LlmEvalConfig,
    questions: list[GoldQuestion],
    corpus_name: str,
    retriever_mode: str,
    k: int,
    collection_name: str,
    embedding_model: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records, _ = evaluate_llm_run(
        config,
        questions,
        corpus_name,
        retriever_mode,
        k,
        collection_name,
        embedding_model,
    )
    decorated_records = decorate_records(records, questions)
    return decorated_records, summarize_strict_run(config, decorated_records)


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
        "evaluation_type": "strict_mode",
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


def write_strict_mode_outputs(
    *,
    run_dir: Path,
    summary: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (run_dir / "strict_answers.jsonl").open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (run_dir / "strict_answers.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(STRICT_CSV_FIELDS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def run_strict_mode_evaluation(
    *,
    gold_path: str | Path = DEFAULT_EXPERIMENTAL_GOLD_V1_PATH,
    corpus_name: str = DEFAULT_CORPUS_NAME,
    retriever_mode: str = DEFAULT_RETRIEVER,
    k: int = DEFAULT_K,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION,
    configs: list[LlmEvalConfig] | None = None,
    output_dir: str | Path = DEFAULT_RUNS_DIR,
    evaluator: StrictRunEvaluator | None = None,
) -> Path:
    if k <= 0:
        raise StrictModeEvalError("k must be positive")
    if retriever_mode not in SUPPORTED_RETRIEVERS:
        raise StrictModeEvalError(f"unsupported retriever: {retriever_mode}")

    questions = load_and_validate_gold_questions(gold_path)
    resolved_configs = configs or [LlmEvalConfig(llm_model=resolve_default_llm_model())]
    resolved_evaluator = evaluator or evaluate_strict_run
    all_records: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []
    for config in resolved_configs:
        records, run_summary = resolved_evaluator(
            config,
            questions,
            corpus_name,
            retriever_mode,
            k,
            collection_name,
            embedding_model,
        )
        all_records.extend(records)
        run_summaries.append(run_summary)

    run_dir = make_strict_mode_eval_run_dir(output_dir)
    summary = build_summary(
        llm_runs=run_summaries,
        gold_path=gold_path,
        corpus_name=corpus_name,
        retriever_mode=retriever_mode,
        k=k,
        embedding_model=embedding_model,
        collection_name=collection_name,
    )
    write_strict_mode_outputs(run_dir=run_dir, summary=summary, records=all_records)
    return run_dir


def main() -> None:
    args = parse_args()
    run_dir = run_strict_mode_evaluation(
        gold_path=args.gold,
        corpus_name=args.corpus,
        retriever_mode=args.retriever,
        k=args.k,
        embedding_model=args.embedding_model,
        collection_name=args.collection,
        configs=configs_from_args(args),
        output_dir=args.output_dir,
    )
    print(f"strict mode evaluation written to: {run_dir}")


if __name__ == "__main__":
    main()


__all__ = [
    "DEFAULT_LLM_MODEL",
    "REFUSAL_PHRASES",
    "REFUSAL_STATUSES",
    "STRICT_CSV_FIELDS",
    "STRICT_MANUAL_FIELDS",
    "StrictModeEvalError",
    "build_summary",
    "classify_strict_case",
    "configs_from_args",
    "decorate_records",
    "decorate_strict_record",
    "evaluate_strict_run",
    "is_refusal",
    "is_success_generation",
    "main",
    "make_strict_mode_eval_run_dir",
    "parse_args",
    "run_strict_mode_evaluation",
    "summarize_strict_run",
    "write_strict_mode_outputs",
]
