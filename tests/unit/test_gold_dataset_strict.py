import json
from pathlib import Path

import pytest

from src.evaluation.gold_dataset import (
    DEFAULT_EXPERIMENTAL_GOLD_V1_PATH,
    GoldDatasetValidationError,
    load_and_validate_gold_questions,
)


TITLE = "Дэвид К. Хилл. doTERRA. Руководство по химии эфирных масел"


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        encoding="utf-8",
    )
    return path


def _row(**updates) -> dict:
    row = {
        "question_id": "q1",
        "question": "TODO: draft question",
        "expected_answer": "TODO",
        "question_type": "fact",
        "difficulty": "easy",
        "expected_sources": [
            {
                "source_filename": "hill_doterra_essential_oils_chemistry.pdf",
                "display_title": TITLE,
                "pdf_pages": [10],
                "page_labels": ["1"],
            }
        ],
        "alternative_sources": [],
        "should_answer": True,
        "notes": "TODO: fill manually",
    }
    row.update(updates)
    return row


def test_non_strict_mode_allows_todo(tmp_path) -> None:
    path = _write_jsonl(tmp_path / "gold.jsonl", [_row()])

    questions = load_and_validate_gold_questions(path, strict_no_todo=False)

    assert questions[0].question_id == "q1"


def test_strict_no_todo_rejects_todo(tmp_path) -> None:
    path = _write_jsonl(tmp_path / "gold.jsonl", [_row()])

    with pytest.raises(GoldDatasetValidationError, match="TODO is not allowed"):
        load_and_validate_gold_questions(path, strict_no_todo=True)


def test_strict_no_todo_passes_without_todo(tmp_path) -> None:
    path = _write_jsonl(
        tmp_path / "gold.jsonl",
        [
            _row(
                question="что говорится о химии эфирных масел?",
                expected_answer="В источнике описана химия эфирных масел.",
                notes="checked manually",
            )
        ],
    )

    questions = load_and_validate_gold_questions(path, strict_no_todo=True)

    assert len(questions) == 1


def test_v1_file_schema_is_valid_as_draft() -> None:
    questions = load_and_validate_gold_questions(DEFAULT_EXPERIMENTAL_GOLD_V1_PATH)

    assert questions
