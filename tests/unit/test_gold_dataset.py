import json
from pathlib import Path

import pytest

from src.evaluation.gold_dataset import (
    GoldDatasetValidationError,
    load_and_validate_gold_questions,
)


FESTI_TITLE = "Даниэль Фести. Энциклопедия ароматерапии для здоровья всей семьи, 2017"
HILL_TITLE = "Дэвид К. Хилл. doTERRA. Руководство по химии эфирных масел"


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        encoding="utf-8",
    )
    return path


def _valid_answer_row(question_id: str = "exp_festi_001") -> dict:
    return {
        "question_id": question_id,
        "question": "что сказано в источнике?",
        "expected_answer": "TODO",
        "question_type": "fact",
        "difficulty": "easy",
        "expected_sources": [
            {
                "source_filename": "festi_aromatherapy_family_health_2017.pdf",
                "display_title": FESTI_TITLE,
                "pdf_pages": [490],
                "page_labels": ["489"],
            }
        ],
        "alternative_sources": [],
        "should_answer": True,
        "notes": "",
    }


def _valid_out_of_domain_row(question_id: str = "exp_unsupported_001") -> dict:
    return {
        "question_id": question_id,
        "question": "как пройти в библиотеку?",
        "expected_answer": "Я отвечаю только по загруженным источникам об эфирных маслах и ароматерапии. Попробуйте переформулировать вопрос в рамках этой темы.",
        "question_type": "out_of_domain",
        "difficulty": "easy",
        "expected_sources": [],
        "alternative_sources": [],
        "should_answer": False,
        "notes": "",
    }


def test_valid_jsonl_passes(tmp_path) -> None:
    path = _write_jsonl(
        tmp_path / "gold.jsonl",
        [_valid_answer_row(), _valid_out_of_domain_row()],
    )

    questions = load_and_validate_gold_questions(path)

    assert len(questions) == 2
    assert questions[0].question_id == "exp_festi_001"


def test_duplicate_question_id_is_rejected(tmp_path) -> None:
    path = _write_jsonl(
        tmp_path / "gold.jsonl",
        [_valid_answer_row("same"), _valid_out_of_domain_row("same")],
    )

    with pytest.raises(GoldDatasetValidationError, match="duplicate question_id"):
        load_and_validate_gold_questions(path)


def test_missing_question_is_rejected(tmp_path) -> None:
    row = _valid_answer_row()
    row["question"] = ""
    path = _write_jsonl(tmp_path / "gold.jsonl", [row])

    with pytest.raises(GoldDatasetValidationError, match="question must not be empty"):
        load_and_validate_gold_questions(path)


def test_should_answer_true_without_expected_sources_is_rejected(tmp_path) -> None:
    row = _valid_answer_row()
    row["expected_sources"] = []
    path = _write_jsonl(tmp_path / "gold.jsonl", [row])

    with pytest.raises(GoldDatasetValidationError, match="requires expected_sources"):
        load_and_validate_gold_questions(path)


def test_should_answer_false_with_expected_sources_is_rejected(tmp_path) -> None:
    row = _valid_answer_row()
    row["should_answer"] = False
    path = _write_jsonl(tmp_path / "gold.jsonl", [row])

    with pytest.raises(GoldDatasetValidationError, match="requires empty expected_sources"):
        load_and_validate_gold_questions(path)


def test_unknown_source_filename_is_rejected(tmp_path) -> None:
    row = _valid_answer_row()
    row["expected_sources"][0]["source_filename"] = "unknown.pdf"
    path = _write_jsonl(tmp_path / "gold.jsonl", [row])

    with pytest.raises(GoldDatasetValidationError, match="unknown experimental source"):
        load_and_validate_gold_questions(path)


def test_page_label_mismatch_is_rejected(tmp_path) -> None:
    row = _valid_answer_row()
    row["expected_sources"][0]["page_labels"] = ["490"]
    path = _write_jsonl(tmp_path / "gold.jsonl", [row])

    with pytest.raises(GoldDatasetValidationError, match="page_label mismatch"):
        load_and_validate_gold_questions(path)


def test_out_of_domain_question_passes_without_sources(tmp_path) -> None:
    path = _write_jsonl(tmp_path / "gold.jsonl", [_valid_out_of_domain_row()])

    questions = load_and_validate_gold_questions(path)

    assert questions[0].should_answer is False
    assert questions[0].expected_sources == []


def test_display_title_mismatch_is_rejected(tmp_path) -> None:
    row = _valid_answer_row()
    row["expected_sources"][0]["display_title"] = HILL_TITLE
    path = _write_jsonl(tmp_path / "gold.jsonl", [row])

    with pytest.raises(GoldDatasetValidationError, match="display_title mismatch"):
        load_and_validate_gold_questions(path)
