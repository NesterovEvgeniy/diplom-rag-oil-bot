from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any


OUTPUT_DIR_NAME = "rag_triad"
RESULT_FIELDS = (
    "run_id",
    "llm_model",
    "total_questions",
    "answerable_questions",
    "strict_questions",
    "context_precision_at_k",
    "context_recall_at_k",
    "faithfulness_proxy",
    "source_hit_rate",
    "page_hit_rate",
    "citation_support_proxy",
    "evaluated_questions_count",
    "null_metric_count",
    "warning_count",
    "eval_dir",
)


class RagTriadMetricsError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="compute source-aware rag triad proxy metrics")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--k", type=int, default=10)
    return parser.parse_args()


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RagTriadMetricsError(f"{path}: invalid json line {line_number}") from exc
        if not isinstance(item, dict):
            raise RagTriadMetricsError(f"{path}: line {line_number} is not an object")
        records.append(item)
    return records


def find_latest_llm_eval_dir(run_root: str | Path) -> Path:
    root = Path(run_root)
    eval_dirs = sorted(
        [item for item in root.glob("llm_eval_*") if item.is_dir() and (item / "answers.jsonl").exists()],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not eval_dirs:
        raise RagTriadMetricsError(f"llm_eval_* with answers.jsonl not found in {root}")
    return eval_dirs[0]


def discover_eval_dirs(run_dir: str | Path) -> dict[str, Path]:
    per_model_root = Path(run_dir) / "per_model_runs"
    if not per_model_root.exists():
        raise RagTriadMetricsError(f"per_model_runs not found: {per_model_root}")
    eval_dirs: dict[str, Path] = {}
    for model_root in sorted(item for item in per_model_root.iterdir() if item.is_dir()):
        eval_dirs[model_root.name] = find_latest_llm_eval_dir(model_root)
    if not eval_dirs:
        raise RagTriadMetricsError("no per-model eval dirs found")
    return eval_dirs


def gold_reference_pairs(gold_record: dict[str, Any]) -> set[tuple[str, int]]:
    pairs: set[tuple[str, int]] = set()
    for source in (gold_record.get("expected_sources") or []) + (gold_record.get("alternative_sources") or []):
        if not isinstance(source, dict):
            continue
        source_filename = str(source.get("source_filename") or "")
        for page in source.get("pdf_pages") or []:
            if source_filename:
                pairs.add((source_filename, int(page)))
    return pairs


def load_gold_references(gold_path: str | Path) -> dict[str, dict[str, Any]]:
    gold_index: dict[str, dict[str, Any]] = {}
    for record in load_jsonl(gold_path):
        question_id = str(record.get("question_id") or "")
        if not question_id:
            raise RagTriadMetricsError("gold question_id must not be empty")
        gold_index[question_id] = {
            "question_id": question_id,
            "should_answer": record.get("should_answer"),
            "references": gold_reference_pairs(record),
        }
    return gold_index


def context_pair(item: dict[str, Any]) -> tuple[str, int] | None:
    source = str(item.get("source_filename") or item.get("top_source_filename") or "")
    page = item.get("page", item.get("top_page"))
    if not source or page in {None, ""}:
        return None
    try:
        return (source, int(page))
    except (TypeError, ValueError):
        return None


def extract_retrieved_context_pairs(answer: dict[str, Any], *, k: int) -> list[tuple[str, int]]:
    raw_contexts = answer.get("retrieved_chunks")
    if not isinstance(raw_contexts, list) or not raw_contexts:
        return []
    pairs: list[tuple[str, int]] = []
    for item in raw_contexts[:k]:
        if not isinstance(item, dict):
            continue
        pair = context_pair(item)
        if pair:
            pairs.append(pair)
    return pairs


def extract_citation_pairs(answer: dict[str, Any]) -> list[tuple[str, int]]:
    citations = answer.get("citations")
    if isinstance(citations, list) and citations:
        pairs: list[tuple[str, int]] = []
        for citation in citations:
            if not isinstance(citation, dict):
                continue
            pair = context_pair(citation)
            if pair:
                pairs.append(pair)
        return pairs
    sources = answer.get("cited_sources") or []
    pages = answer.get("cited_pages") or []
    pairs = []
    for source, page in zip(sources, pages, strict=False):
        try:
            pairs.append((str(source), int(page)))
        except (TypeError, ValueError):
            continue
    return pairs


def context_metrics(
    *,
    answer: dict[str, Any],
    gold_refs: set[tuple[str, int]],
    k: int,
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    context_pairs = extract_retrieved_context_pairs(answer, k=k)
    if not context_pairs:
        warnings.append("retrieved contexts are absent in answers.jsonl")
        return {
            "context_precision": None,
            "context_recall": None,
            "source_hit": None,
            "page_hit": None,
            "context_pairs": [],
        }, warnings
    relevant_count = sum(1 for pair in context_pairs if pair in gold_refs)
    covered_refs = {ref for ref in gold_refs if ref in set(context_pairs)}
    gold_sources = {source for source, _page in gold_refs}
    context_sources = {source for source, _page in context_pairs}
    return {
        "context_precision": relevant_count / len(context_pairs) if context_pairs else None,
        "context_recall": len(covered_refs) / len(gold_refs) if gold_refs else None,
        "source_hit": 1.0 if gold_sources & context_sources else 0.0,
        "page_hit": 1.0 if covered_refs else 0.0,
        "context_pairs": context_pairs,
    }, warnings


def citation_support_proxy(answer: dict[str, Any]) -> int | None:
    if answer.get("status") != "success":
        return None
    return 1 if answer.get("citation_valid") is True and extract_citation_pairs(answer) else 0


def faithfulness_proxy(answer: dict[str, Any], gold_record: dict[str, Any], *, k: int) -> tuple[int | None, list[str]]:
    warnings: list[str] = []
    should_answer = gold_record.get("should_answer") is True
    status = str(answer.get("status") or "")
    if not should_answer and status == "no_answer":
        return 1, warnings
    if not should_answer and status == "success":
        return 0, warnings
    if should_answer and status == "no_answer":
        return 0, warnings
    if status != "success":
        warnings.append(f"faithfulness proxy cannot evaluate status={status}")
        return None, warnings
    citations = extract_citation_pairs(answer)
    context_pairs = extract_retrieved_context_pairs(answer, k=k)
    if not citations:
        return 0, warnings
    if answer.get("citation_valid") is not True:
        return 0, warnings
    if not context_pairs:
        warnings.append("faithfulness proxy cannot confirm citation support without retrieved contexts")
        return None, warnings
    return 1 if set(citations).issubset(set(context_pairs)) else 0, warnings


def average(values: list[float | int | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def compute_run_metrics(
    *,
    run_id: str,
    eval_dir: str | Path,
    gold_index: dict[str, dict[str, Any]],
    k: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    answers = load_jsonl(Path(eval_dir) / "answers.jsonl")
    precision_values: list[float | None] = []
    recall_values: list[float | None] = []
    source_hit_values: list[float | None] = []
    page_hit_values: list[float | None] = []
    faithfulness_values: list[int | None] = []
    citation_support_values: list[int | None] = []
    warnings: list[dict[str, Any]] = []
    answerable_count = 0
    strict_count = 0
    llm_model = ""

    for answer in answers:
        question_id = str(answer.get("question_id") or "")
        gold_record = gold_index.get(question_id)
        if not gold_record:
            warnings.append({"run_id": run_id, "question_id": question_id, "warning": "missing gold record"})
            continue
        llm_model = llm_model or str(answer.get("llm_model") or "")
        if gold_record.get("should_answer") is True:
            answerable_count += 1
            metrics, metric_warnings = context_metrics(
                answer=answer,
                gold_refs=gold_record["references"],
                k=k,
            )
            precision_values.append(metrics["context_precision"])
            recall_values.append(metrics["context_recall"])
            source_hit_values.append(metrics["source_hit"])
            page_hit_values.append(metrics["page_hit"])
            for warning in metric_warnings:
                warnings.append({"run_id": run_id, "question_id": question_id, "warning": warning})
        else:
            strict_count += 1
        faithfulness, faithfulness_warnings = faithfulness_proxy(answer, gold_record, k=k)
        faithfulness_values.append(faithfulness)
        citation_support_values.append(citation_support_proxy(answer))
        for warning in faithfulness_warnings:
            warnings.append({"run_id": run_id, "question_id": question_id, "warning": warning})

    null_metric_count = sum(
        1
        for values in (
            precision_values,
            recall_values,
            source_hit_values,
            page_hit_values,
            faithfulness_values,
            citation_support_values,
        )
        for value in values
        if value is None
    )
    row = {
        "run_id": run_id,
        "llm_model": llm_model,
        "total_questions": len(answers),
        "answerable_questions": answerable_count,
        "strict_questions": strict_count,
        "context_precision_at_k": average(precision_values),
        "context_recall_at_k": average(recall_values),
        "faithfulness_proxy": average(faithfulness_values),
        "source_hit_rate": average(source_hit_values),
        "page_hit_rate": average(page_hit_values),
        "citation_support_proxy": average(citation_support_values),
        "evaluated_questions_count": len(answers),
        "null_metric_count": null_metric_count,
        "warning_count": len(warnings),
        "eval_dir": str(eval_dir),
    }
    return row, warnings


def rank_rows(rows: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (-1.0 if row.get(metric) is None else float(row.get(metric))),
        reverse=True,
    )


def format_metric(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def build_markdown(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    lines = [
        "# RAG Triad Automatic Proxy Metrics",
        "",
        f"Run dir: `{summary['run_dir']}`",
        "",
        "| run_id | llm_model | context_precision_at_k | context_recall_at_k | faithfulness_proxy | source_hit_rate | page_hit_rate | warnings |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {run_id} | {llm_model} | {precision} | {recall} | {faithfulness} | {source_hit} | {page_hit} | {warnings} |".format(
                run_id=row["run_id"],
                llm_model=row["llm_model"],
                precision=format_metric(row["context_precision_at_k"]),
                recall=format_metric(row["context_recall_at_k"]),
                faithfulness=format_metric(row["faithfulness_proxy"]),
                source_hit=format_metric(row["source_hit_rate"]),
                page_hit=format_metric(row["page_hit_rate"]),
                warnings=row["warning_count"],
            )
        )
    for metric in ("context_precision_at_k", "context_recall_at_k", "faithfulness_proxy"):
        lines.extend(["", f"## Ranking By {metric}", ""])
        available_rows = [row for row in rank_rows(rows, metric) if row.get(metric) is not None]
        if not available_rows:
            lines.append("No available values. The required source-aware fields are absent in `answers.jsonl`.")
            continue
        for index, row in enumerate(available_rows, start=1):
            lines.append(f"{index}. `{row['run_id']}` - `{row['llm_model']}`: `{format_metric(row[metric])}`")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "These metrics are automatic source-aware proxies, not full semantic RAGAS. Full semantic faithfulness requires manual review or a judge-LLM, which is postponed and not run here.",
            "",
            "If `retrieved_chunks` are absent in `answers.jsonl`, context precision/recall are reported as `null` with warnings instead of being guessed from citations.",
            "",
            "`faithfulness_proxy` is averaged over evaluable records only. In this run, answerable success records cannot be source-support-checked against retrieved chunks, so their per-question faithfulness proxy is `null`; correct strict refusals remain evaluable.",
            "",
        ]
    )
    return "\n".join(lines)


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    return value


def write_outputs(
    *,
    run_dir: str | Path,
    rows: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    summary: dict[str, Any],
) -> Path:
    output_dir = Path(run_dir) / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "rag_triad_results.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output_dir / "rag_triad_results.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(RESULT_FIELDS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field)) for field in RESULT_FIELDS})
    (output_dir / "rag_triad_results.md").write_text(build_markdown(rows, summary), encoding="utf-8")
    (output_dir / "rag_triad_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "rag_triad_warnings.jsonl").open("w", encoding="utf-8") as file:
        for warning in warnings:
            file.write(json.dumps(warning, ensure_ascii=False) + "\n")
    return output_dir


def compute_rag_triad_metrics(*, run_dir: str | Path, gold_path: str | Path, k: int) -> Path:
    eval_dirs = discover_eval_dirs(run_dir)
    gold_index = load_gold_references(gold_path)
    rows: list[dict[str, Any]] = []
    all_warnings: list[dict[str, Any]] = []
    for run_id, eval_dir in eval_dirs.items():
        row, warnings = compute_run_metrics(
            run_id=run_id,
            eval_dir=eval_dir,
            gold_index=gold_index,
            k=k,
        )
        rows.append(row)
        all_warnings.extend(warnings)
    summary = {
        "created_at": datetime.now().isoformat(),
        "run_dir": str(run_dir),
        "gold_path": str(gold_path),
        "k": k,
        "total_runs": len(rows),
        "warning_count": len(all_warnings),
        "limitations": "automatic source-aware proxy metrics; semantic faithfulness requires manual review or judge-LLM",
        "live_evaluation_executed": False,
    }
    return write_outputs(run_dir=run_dir, rows=rows, warnings=all_warnings, summary=summary)


def main() -> int:
    args = parse_args()
    try:
        output_dir = compute_rag_triad_metrics(run_dir=args.run_dir, gold_path=args.gold, k=args.k)
    except RagTriadMetricsError as exc:
        print(f"rag triad metrics failed: {exc}")
        return 1
    print(f"rag triad metrics written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "RagTriadMetricsError",
    "average",
    "citation_support_proxy",
    "compute_rag_triad_metrics",
    "compute_run_metrics",
    "context_metrics",
    "extract_citation_pairs",
    "extract_retrieved_context_pairs",
    "faithfulness_proxy",
    "format_metric",
    "gold_reference_pairs",
    "load_gold_references",
    "rank_rows",
]
