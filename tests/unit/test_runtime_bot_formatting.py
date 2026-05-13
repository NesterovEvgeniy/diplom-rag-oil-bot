from src.bot.formatters import format_rag_answer_for_telegram, normalize_refusal_rag_answer
from src.schemas import Citation, RagAnswer


def test_bot_formatting_shows_sources_with_display_title_and_page_label():
    citation = Citation(
        source_index=1,
        doc_id="doc-1",
        source_filename="book.pdf",
        display_title="Русское название",
        page=17,
        page_label="16",
        viewer_url="https://viewer.example/viewer?doc_id=doc-1&page=17",
    )
    answer = RagAnswer(status="success", answer="Короткий ответ [1]", citations=[citation])

    formatted = format_rag_answer_for_telegram(answer)

    assert "Русское название" in formatted
    assert "16" in formatted
    assert "17" not in formatted.split("Русское название", maxsplit=1)[1]


def test_refusal_answer_drops_sources():
    answer = RagAnswer(
        status="no_answer",
        answer="anything [1]",
        citations=[
            Citation(
                source_index=1,
                doc_id="doc-1",
                source_filename="book.pdf",
                page=1,
                viewer_url="https://viewer.example/viewer?doc_id=doc-1&page=1",
            )
        ],
    )

    normalized = normalize_refusal_rag_answer(answer)

    assert normalized.status == "no_answer"
    assert normalized.citations == []
    assert normalized.sources == []
