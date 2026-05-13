import json

from scripts import evaluate_experimental_retrieval as runner
from src.evaluation.gold_dataset import GoldExpectedSource, GoldQuestion
from src.schemas import RetrievedChunk


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.queries: list[str] = []

    def search(self, query: str, limit: int = 10):
        self.queries.append(query)
        return self.chunks[:limit]


def _question(
    *,
    question_id: str = "q1",
    question: str = "что говорится о химии эфирных масел?",
    should_answer: bool = True,
) -> GoldQuestion:
    return GoldQuestion(
        question_id=question_id,
        question=question,
        expected_answer="answer",
        question_type="fact",
        difficulty="easy",
        expected_sources=[
            GoldExpectedSource(
                source_filename="hill_doterra_essential_oils_chemistry.pdf",
                display_title="Hill",
                pdf_pages=[10],
                page_labels=["1"],
            )
        ]
        if should_answer
        else [],
        alternative_sources=[],
        should_answer=should_answer,
        notes="",
    )


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="hill-c1",
        doc_id="hill-doc",
        source_filename="hill_doterra_essential_oils_chemistry.pdf",
        display_title="Hill",
        page=10,
        page_label="1",
        text="text",
        final_score=0.8,
    )


def test_evaluate_questions_skips_unsupported_and_todo_entries() -> None:
    retriever = FakeRetriever([_chunk()])
    questions = [
        _question(question_id="answer"),
        _question(question_id="todo", question="TODO"),
        _question(question_id="unsupported", should_answer=False),
    ]

    per_question, summary = runner.evaluate_questions(
        questions=questions,
        retriever=retriever,
        retriever_mode="bm25",
        k=10,
    )

    assert len(per_question) == 3
    assert retriever.queries == ["что говорится о химии эфирных масел?"]
    assert summary["evaluated_questions"] == 1
    assert summary["skipped_todo_count"] == 1
    assert summary["unsupported_questions_count"] == 1
    assert summary["recall_at_k"] == 1.0
    assert summary["ndcg_at_k"] == 1.0
    assert summary["page_hit_at_k"] == 1.0


def test_output_schema_contains_page_and_page_label(tmp_path) -> None:
    retriever = FakeRetriever([_chunk()])
    per_question, summary = runner.evaluate_questions(
        questions=[_question()],
        retriever=retriever,
        retriever_mode="bm25",
        k=10,
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    runner.write_evaluation_outputs(
        run_dir=run_dir,
        summary={"corpus_name": "experimental", "retriever": "bm25", "k": 10, **summary},
        per_question=per_question,
    )

    summary_data = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    record = json.loads((run_dir / "per_question.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert summary_data["corpus_name"] == "experimental"
    assert "ndcg_at_k" in summary_data
    assert "page_hit_at_k" in summary_data
    chunk = record["retrieved_sources"][0]
    assert chunk["page"] == 10
    assert chunk["page_label"] == "1"
    assert chunk["source_filename"] == "hill_doterra_essential_oils_chemistry.pdf"


def test_retrieved_chunk_to_dict_uses_final_score() -> None:
    data = runner.retrieved_chunk_to_dict(_chunk())

    assert data["score"] == 0.8
    assert data["page"] == 10
    assert data["page_label"] == "1"
