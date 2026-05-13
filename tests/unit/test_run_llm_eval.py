import argparse
import json
from types import SimpleNamespace

from src.evaluation.gold_dataset import GoldExpectedSource, GoldQuestion
from src.evaluation import run_llm_eval as runner
from src.schemas import Citation, RagAnswer


def _question(
    *,
    question_id: str = "q1",
    should_answer: bool = True,
) -> GoldQuestion:
    return GoldQuestion(
        question_id=question_id,
        question="для чего используют эфирное масло лаванды?",
        expected_answer="Лаванду используют в ароматерапии.",
        question_type="fact" if should_answer else "out_of_domain",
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


def _citation() -> Citation:
    return Citation(
        source_index=1,
        doc_id="doc1",
        source_filename="festi_aromatherapy_family_health_2017.pdf",
        display_title="Festi",
        corpus_name="experimental",
        page=490,
        page_label="489",
        chunk_id="c1",
        viewer_url="https://example.test/viewer?doc_id=doc1&page=490",
    )


def _fake_evaluator(config, questions, corpus_name, retriever_mode, k, collection_name, embedding_model):
    records = [
        runner.build_answer_record(
            config=config,
            question=questions[0],
            answer=RagAnswer(
                status="success",
                answer="Лаванду используют в ароматерапии. [1]",
                citations=[_citation()],
            ),
            retrieval_time_sec=0.1,
            generation_time_sec=0.2,
            total_time_sec=0.3,
        ),
        runner.build_answer_record(
            config=config,
            question=questions[1],
            answer=RagAnswer(status="no_answer", answer="refusal", citations=[]),
            retrieval_time_sec=0.0,
            generation_time_sec=0.0,
            total_time_sec=0.01,
        ),
        runner.build_answer_record(
            config=config,
            question=questions[2],
            answer=RagAnswer(status="success", answer="unsupported generated", citations=[]),
            retrieval_time_sec=0.1,
            generation_time_sec=0.2,
            total_time_sec=0.3,
        ),
    ]
    for record in records:
        record["embedding_model"] = embedding_model
        record["qdrant_collection"] = collection_name
        record["retriever"] = retriever_mode
        record["k"] = k
    return records, runner.summarize_llm_run(config, records)


def test_resolve_default_llm_model_uses_settings_value() -> None:
    resolved = runner.resolve_default_llm_model(
        settings_getter=lambda: SimpleNamespace(llm_model="qwen2.5-7b-instruct")
    )

    assert resolved == "qwen2.5-7b-instruct"


def test_parse_args_preserves_explicit_llm_model(monkeypatch) -> None:
    monkeypatch.setattr(
        runner,
        "get_settings",
        lambda: SimpleNamespace(
            embed_model="embed",
            qdrant_collection="collection",
            llm_model="qwen2.5-7b-instruct",
            llm_base_url="http://127.0.0.1:1234/v1",
            llm_temperature=0.1,
            llm_max_tokens=2048,
            llm_timeout=300,
        ),
    )
    monkeypatch.setattr("sys.argv", ["prog", "--llm-model", "explicit-llm"])

    args = runner.parse_args()

    assert args.llm_model == "explicit-llm"


def test_configs_from_args_uses_llm_model_and_settings(monkeypatch) -> None:
    monkeypatch.setattr(
        runner,
        "get_settings",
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
    assert configs[0].max_tokens == 2048


def test_build_answer_record_adds_manual_null_fields() -> None:
    record = runner.build_answer_record(
        config=runner.LlmEvalConfig(llm_model="qwen2.5-7b-instruct"),
        question=_question(),
        answer=RagAnswer(
            status="success",
            answer="Лаванду используют в ароматерапии. [1]",
            citations=[_citation()],
        ),
        retrieval_time_sec=0.1,
        generation_time_sec=0.2,
        total_time_sec=0.3,
    )

    for field in runner.MANUAL_FIELDS:
        assert field in record
        assert record[field] is None
    for field in runner.DIAGNOSTIC_FIELDS:
        assert field in record
    assert record["gold_page_hit"] is True


def test_build_answer_record_preserves_diagnostic_fields() -> None:
    record = runner.build_answer_record(
        config=runner.LlmEvalConfig(llm_model="qwen2.5-7b-instruct"),
        question=_question(),
        answer=RagAnswer(status="no_answer", answer="refusal", citations=[]),
        retrieval_time_sec=0.0,
        generation_time_sec=0.0,
        total_time_sec=0.1,
        diagnostics={
            "validation_result": "valid",
            "validation_reason": "ok",
            "status_reason": "empty_context",
            "retrieval_context_count": 0,
            "retrieved_chunks_count": 2,
            "top_final_score": 0.75,
            "top_source_filename": "festi_aromatherapy_family_health_2017.pdf",
            "top_page": 490,
            "top_page_label": "489",
        },
    )

    assert record["validation_result"] == "valid"
    assert record["validation_reason"] == "ok"
    assert record["status_reason"] == "empty_context"
    assert record["retrieved_chunks_count"] == 2
    assert record["top_final_score"] == 0.75
    assert record["top_page_label"] == "489"


def test_summarize_llm_run_counts_refusal_rates() -> None:
    config = runner.LlmEvalConfig(llm_model="qwen2.5-7b-instruct")
    records = [
        runner.build_answer_record(
            config=config,
            question=_question(question_id="answerable"),
            answer=RagAnswer(status="no_answer", answer="refusal", citations=[]),
            retrieval_time_sec=0.0,
            generation_time_sec=0.0,
            total_time_sec=0.1,
        ),
        runner.build_answer_record(
            config=config,
            question=_question(question_id="unsupported-ok", should_answer=False),
            answer=RagAnswer(status="no_answer", answer="refusal", citations=[]),
            retrieval_time_sec=0.0,
            generation_time_sec=0.0,
            total_time_sec=0.1,
        ),
        runner.build_answer_record(
            config=config,
            question=_question(question_id="unsupported-bad", should_answer=False),
            answer=RagAnswer(status="success", answer="generated", citations=[]),
            retrieval_time_sec=0.0,
            generation_time_sec=0.0,
            total_time_sec=0.1,
        ),
    ]

    summary = runner.summarize_llm_run(config, records)

    assert summary["answerable_questions"] == 1
    assert summary["unsupported_questions"] == 2
    assert summary["false_refusal_rate"] == 1.0
    assert summary["refusal_accuracy"] == 0.5
    assert summary["unsupported_generation_rate"] == 0.5
    assert summary["gold_page_citation_hit"] == 0.0
    assert summary["gold_page_citation_hit_rate_answerable"] == 0.0
    assert summary["gold_page_citation_hit_rate_success"] == 0.0


def test_gold_page_citation_hit_aliases_are_explicit() -> None:
    config = runner.LlmEvalConfig(llm_model="qwen2.5-7b-instruct")
    records = [
        runner.build_answer_record(
            config=config,
            question=_question(question_id="answerable-hit"),
            answer=RagAnswer(
                status="success",
                answer="Лаванду используют в ароматерапии. [1]",
                citations=[_citation()],
            ),
            retrieval_time_sec=0.0,
            generation_time_sec=0.1,
            total_time_sec=0.1,
        ),
        runner.build_answer_record(
            config=config,
            question=_question(question_id="answerable-miss"),
            answer=RagAnswer(status="success", answer="Ответ без страницы.", citations=[]),
            retrieval_time_sec=0.0,
            generation_time_sec=0.1,
            total_time_sec=0.1,
        ),
    ]

    summary = runner.summarize_llm_run(config, records)

    assert summary["gold_page_citation_hit"] == 0.5
    assert summary["gold_page_citation_hit_rate_answerable"] == 0.5
    assert summary["gold_page_citation_hit_rate_success"] == 0.5


def test_run_llm_evaluation_writes_summary_answers_jsonl_and_csv(tmp_path, monkeypatch) -> None:
    questions = [
        _question(question_id="answerable"),
        _question(question_id="unsupported-ok", should_answer=False),
        _question(question_id="unsupported-bad", should_answer=False),
    ]
    monkeypatch.setattr(runner, "load_and_validate_gold_questions", lambda path: questions)

    run_dir = runner.run_llm_evaluation(
        configs=[runner.LlmEvalConfig(llm_model="qwen2.5-7b-instruct")],
        output_dir=tmp_path,
        evaluator=_fake_evaluator,
    )

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    answers = (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    csv_bytes = (run_dir / "answers.csv").read_bytes()
    csv_text = (run_dir / "answers.csv").read_text(encoding="utf-8-sig")

    assert summary["evaluation_type"] == "llm"
    assert summary["fixed_retrieval"] is True
    assert summary["llm_runs"][0]["llm_model"] == "qwen2.5-7b-instruct"
    assert summary["llm_runs"][0]["unsupported_generation_rate"] == 0.5
    assert len(answers) == 3
    assert "manual_answer_correctness" in csv_text
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    assert "validation_result" in csv_text
    assert "retrieved_chunks_count" in csv_text


def test_write_outputs_preserves_russian_text_in_jsonl_and_csv(tmp_path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    russian_text = "Лаванду используют в ароматерапии."
    record = runner.build_answer_record(
        config=runner.LlmEvalConfig(llm_model="qwen2.5-7b-instruct"),
        question=_question(),
        answer=RagAnswer(status="success", answer=russian_text, citations=[]),
        retrieval_time_sec=0.0,
        generation_time_sec=0.1,
        total_time_sec=0.1,
    )

    runner.write_llm_eval_outputs(
        run_dir=run_dir,
        summary={"evaluation_type": "llm"},
        answers=[record],
    )

    jsonl_text = (run_dir / "answers.jsonl").read_text(encoding="utf-8")
    csv_text = (run_dir / "answers.csv").read_text(encoding="utf-8-sig")

    assert russian_text in jsonl_text
    assert russian_text in csv_text
