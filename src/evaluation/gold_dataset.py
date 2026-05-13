import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.storage.page_map import resolve_page_label
from src.storage.source_catalog import build_source_title_lookup


DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH = Path(
    "data/evaluation/gold/experimental_gold_questions_template.jsonl"
)
DEFAULT_EXPERIMENTAL_GOLD_V1_PATH = Path(
    "data/evaluation/gold/experimental_gold_questions_v1.jsonl"
)
EXPECTED_EXPERIMENTAL_SOURCES = {
    "festi_aromatherapy_family_health_2017.pdf",
    "hill_doterra_essential_oils_chemistry.pdf",
    "nikolaevsky_aromatherapy_reference_2000.pdf",
}


class GoldDatasetValidationError(RuntimeError):
    pass


class GoldExpectedSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_filename: str
    display_title: str = ""
    pdf_pages: list[int] = Field(default_factory=list)
    page_labels: list[str] = Field(default_factory=list)


class GoldQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: str
    question: str
    expected_answer: str
    question_type: str
    difficulty: str
    expected_sources: list[GoldExpectedSource] = Field(default_factory=list)
    alternative_sources: list[GoldExpectedSource] = Field(default_factory=list)
    should_answer: bool
    notes: str = ""


def _contains_todo(value: Any) -> bool:
    if isinstance(value, str):
        return "TODO" in value.upper()
    if isinstance(value, list):
        return any(_contains_todo(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_todo(item) for item in value.values())
    return False


def gold_question_has_todo(question: GoldQuestion) -> bool:
    return _contains_todo(question.model_dump(mode="json"))


def load_gold_questions(path: str | Path = DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH) -> list[GoldQuestion]:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise GoldDatasetValidationError(f"gold dataset not found: {dataset_path}")

    questions: list[GoldQuestion] = []
    for line_number, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw_item: Any = json.loads(line)
            questions.append(GoldQuestion.model_validate(raw_item))
        except json.JSONDecodeError as exc:
            raise GoldDatasetValidationError(f"line {line_number}: invalid json") from exc
        except ValidationError as exc:
            first_error = exc.errors()[0] if exc.errors() else {}
            location = ".".join(str(part) for part in first_error.get("loc", []))
            raise GoldDatasetValidationError(f"line {line_number}: invalid schema at {location}") from exc
    return questions


def _validate_required_text(question: GoldQuestion) -> None:
    required_fields = (
        "question_id",
        "question",
        "expected_answer",
        "question_type",
        "difficulty",
    )
    for field_name in required_fields:
        if not str(getattr(question, field_name, "")).strip():
            raise GoldDatasetValidationError(
                f"{question.question_id or '<empty>'}: {field_name} must not be empty"
            )


def _validate_source(
    *,
    question_id: str,
    source: GoldExpectedSource,
    title_lookup: dict[str, str],
) -> None:
    if source.source_filename not in EXPECTED_EXPERIMENTAL_SOURCES:
        raise GoldDatasetValidationError(
            f"{question_id}: unknown experimental source {source.source_filename}"
        )
    expected_title = title_lookup.get(source.source_filename)
    if expected_title and source.display_title != expected_title:
        raise GoldDatasetValidationError(
            f"{question_id}: display_title mismatch for {source.source_filename}"
        )
    if not source.pdf_pages:
        raise GoldDatasetValidationError(f"{question_id}: pdf_pages must not be empty")
    if len(source.pdf_pages) != len(source.page_labels):
        raise GoldDatasetValidationError(
            f"{question_id}: pdf_pages and page_labels length mismatch"
        )

    for pdf_page, page_label in zip(source.pdf_pages, source.page_labels, strict=True):
        if int(pdf_page) < 1:
            raise GoldDatasetValidationError(f"{question_id}: pdf_page must be >= 1")
        if not isinstance(page_label, str) or not page_label.strip():
            raise GoldDatasetValidationError(f"{question_id}: page_label must be a non-empty string")
        expected_page_label = resolve_page_label(source.source_filename, int(pdf_page))
        if page_label != expected_page_label:
            raise GoldDatasetValidationError(
                f"{question_id}: page_label mismatch for {source.source_filename} page {pdf_page}"
            )


def validate_gold_questions(
    questions: list[GoldQuestion],
    *,
    strict_no_todo: bool = False,
) -> list[GoldQuestion]:
    if not questions:
        raise GoldDatasetValidationError("gold dataset is empty")

    seen_ids: set[str] = set()
    title_lookup = build_source_title_lookup()
    for question in questions:
        _validate_required_text(question)
        if strict_no_todo and gold_question_has_todo(question):
            raise GoldDatasetValidationError(
                f"{question.question_id or '<empty>'}: TODO is not allowed in strict mode"
            )
        if question.question_id in seen_ids:
            raise GoldDatasetValidationError(f"duplicate question_id: {question.question_id}")
        seen_ids.add(question.question_id)

        if question.should_answer and not question.expected_sources:
            raise GoldDatasetValidationError(
                f"{question.question_id}: should_answer=true requires expected_sources"
            )
        if not question.should_answer and question.expected_sources:
            raise GoldDatasetValidationError(
                f"{question.question_id}: should_answer=false requires empty expected_sources"
            )

        for source in question.expected_sources + question.alternative_sources:
            _validate_source(
                question_id=question.question_id,
                source=source,
                title_lookup=title_lookup,
            )
    return questions


def load_and_validate_gold_questions(
    path: str | Path = DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH,
    *,
    strict_no_todo: bool = False,
) -> list[GoldQuestion]:
    return validate_gold_questions(
        load_gold_questions(path),
        strict_no_todo=strict_no_todo,
    )


__all__ = [
    "DEFAULT_EXPERIMENTAL_GOLD_DATASET_PATH",
    "DEFAULT_EXPERIMENTAL_GOLD_V1_PATH",
    "EXPECTED_EXPERIMENTAL_SOURCES",
    "GoldDatasetValidationError",
    "GoldExpectedSource",
    "GoldQuestion",
    "gold_question_has_todo",
    "load_and_validate_gold_questions",
    "load_gold_questions",
    "validate_gold_questions",
]
