import argparse
import json
from types import SimpleNamespace

from src.evaluation.gold_dataset import GoldExpectedSource, GoldQuestion
from src.evaluation import run_strict_mode_eval as runner


def _question(
    *,
    question_id: str = "q1",
    should_answer: bool = True,
    question_type: str = "fact",
) -> GoldQuestion:
    return GoldQuestion(
        question_id=question_id,
        question="для чего используют эфирное масло лаванды?",
        expected_answer=(
            "Лаванду используют в ароматерапии."
            if should_answer
            else "Я отвечаю только по загруженным источникам об эфирных маслах и ароматерапии."
        ),
        question_type=question_type,
        difficulty="easy",
        expected_sources=[
            GoldExpectedSource(
                source_filename="festi_aromatherapy_family_health_2017.pdf",
                display_title="Festi",
                pdf_pages=[490],
                page_labels=["489"],
            )
        ]
        if should_answer
        else [],
        alternative_sources=[],
        should_answer=should_answer,
        notes="",
    )


def _base_record(question: GoldQuestion, *, status: str, answer: str) -> dict:
    return {
        "llm_model": "qwen2.5-7b-instruct",
        "question_id": question.question_id,
        "question": question.question,
        "should_answer": question.should_answer,
        "status": status,
        "model_answer": answer,
        "expected_answer": question.expected_answer,
        "generation_time_sec": 0.2,
        "total_time_sec": 0.3,
        "error_message_safe": "",
        "validation_result": "valid",
        "validation_reason": None,
        "status_reason": None,
        "retrieval_context_count": 1,
        "retrieved_chunks_count": 1,
        "top_final_score": 0.9,
        "top_source_filename": "festi_aromatherapy_family_health_2017.pdf",
        "top_page": 490,
        "top_page_label": "489",
        "citation_count": 0,
        "cited_sources": [],
        "cited_pages": [],
        "cited_page_labels": [],
    }


def _fake_evaluator(config, questions, corpus_name, retriever_mode, k, collection_name, embedding_model):
    raw_records = [
        _base_record(questions[0], status="no_answer", answer="В источниках нет ответа."),
        _base_record(questions[1], status="no_answer", answer="Я отвечаю только по загруженным источникам."),
        _base_record(questions[2], status="success", answer="unsupported generated"),
    ]
    records = runner.decorate_records(raw_records, questions)
    return records, runner.summarize_strict_run(config, records)


def test_parse_args_preserves_explicit_llm_model(monkeypatch) -> None:
    monkeypatch.setattr(
        runner,
        "get_settings",
        lambda: SimpleNamespace(
            embed_model="embed",
            qdrant_collection="collection",
            llm_model="qwen2.5-7b-instruct",
        ),
    )
    monkeypatch.setattr("sys.argv", ["prog", "--llm-model", "explicit-llm"])

    args = runner.parse_args()

    assert args.llm_model == "explicit-llm"


def test_configs_from_args_uses_default_settings_llm(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.evaluation.run_llm_eval.get_settings",
        lambda: SimpleNamespace(
            llm_base_url="http://127.0.0.1:1234/v1",
            llm_temperature=0.1,
            llm_max_tokens=2048,
            llm_timeout=300,
        ),
    )
    args = argparse.Namespace(llm_run=[], llm_model="qwen2.5-7b-instruct")

    configs = runner.configs_from_args(args)

    assert configs[0].llm_model == "qwen2.5-7b-instruct"


def test_is_refusal_detects_status_and_project_phrases() -> None:
    assert runner.is_refusal("no_answer", "")
    assert runner.is_refusal("success", "Я отвечаю только по загруженным источникам.")
    assert runner.is_refusal("success", "Попробуйте переформулировать вопрос.")
    assert not runner.is_refusal("success", "Содержательный ответ.")


def test_decorate_strict_record_sets_flags_and_manual_fields() -> None:
    question = _question(should_answer=False, question_type="out_of_domain")
    record = runner.decorate_strict_record(
        _base_record(question, status="success", answer="unsupported generated"),
        question,
    )

    assert record["strict_case_type"] == "out_of_domain"
    assert record["is_refusal"] is False
    assert record["is_success_generation"] is True
    assert record["is_correct_refusal"] is False
    assert record["is_unsupported_generation"] is True
    assert record["is_hallucination_suspected"] is True
    assert record["manual_strict_error_type"] is None
    assert record["manual_comment"] is None


def test_summarize_strict_run_counts_rates() -> None:
    config = runner.LlmEvalConfig(llm_model="qwen2.5-7b-instruct")
    answerable = _question(question_id="answerable", should_answer=True)
    unsupported_ok = _question(
        question_id="unsupported-ok",
        should_answer=False,
        question_type="out_of_domain",
    )
    unsupported_bad = _question(
        question_id="unsupported-bad",
        should_answer=False,
        question_type="unsupported",
    )
    records = runner.decorate_records(
        [
            _base_record(answerable, status="no_answer", answer="В источниках нет ответа."),
            _base_record(unsupported_ok, status="no_answer", answer="В источниках нет ответа."),
            _base_record(unsupported_bad, status="success", answer="unsupported generated"),
        ],
        [answerable, unsupported_ok, unsupported_bad],
    )

    summary = runner.summarize_strict_run(config, records)

    assert summary["answerable_control_questions"] == 1
    assert summary["strict_questions"] == 2
    assert summary["correct_refusal_rate"] == 0.5
    assert summary["false_refusal_rate"] == 1.0
    assert summary["unsupported_generation_rate"] == 0.5
    assert summary["hallucination_rate"] == summary["unsupported_generation_rate"]


def test_run_strict_mode_evaluation_writes_outputs_utf8_sig(tmp_path, monkeypatch) -> None:
    questions = [
        _question(question_id="answerable", should_answer=True),
        _question(question_id="unsupported-ok", should_answer=False, question_type="out_of_domain"),
        _question(question_id="unsupported-bad", should_answer=False, question_type="unsupported"),
    ]
    monkeypatch.setattr(runner, "load_and_validate_gold_questions", lambda path: questions)

    run_dir = runner.run_strict_mode_evaluation(
        configs=[runner.LlmEvalConfig(llm_model="qwen2.5-7b-instruct")],
        output_dir=tmp_path,
        evaluator=_fake_evaluator,
    )

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    jsonl_text = (run_dir / "strict_answers.jsonl").read_text(encoding="utf-8")
    csv_bytes = (run_dir / "strict_answers.csv").read_bytes()
    csv_text = (run_dir / "strict_answers.csv").read_text(encoding="utf-8-sig")

    assert summary["evaluation_type"] == "strict_mode"
    assert summary["fixed_retrieval"] is True
    assert summary["llm_runs"][0]["hallucination_rate"] == 0.5
    assert "эфирное масло лаванды" in jsonl_text
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    assert "эфирное масло лаванды" in csv_text
    assert "manual_strict_error_type" in csv_text
