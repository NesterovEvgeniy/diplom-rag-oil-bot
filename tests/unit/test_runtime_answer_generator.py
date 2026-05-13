from src.rag.generation.answer_generator import (
    AnswerGenerator,
    NO_ANSWER_TEXT,
    build_supported_fallback_answer,
)
from src.schemas import RagContext, RetrievedChunk


class FailingLLMClient:
    def complete(self, **kwargs):
        raise AssertionError("LLM must not be called for empty context")


def test_answer_generator_returns_refusal_without_context_or_llm_call():
    generator = AnswerGenerator(llm_client=FailingLLMClient())
    context = RagContext(question="lavender", chunks=[], context_text="")

    result = generator.generate_with_metadata(context)

    assert result.answer.status == "no_answer"
    assert result.answer.answer == NO_ANSWER_TEXT
    assert result.token_usage == {}


def test_supported_fallback_uses_only_context_text():
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        doc_id="doc-1",
        source_filename="book.pdf",
        page=1,
        text="Lavender oil supports calm evening routines. Citrus oil is described elsewhere.",
    )
    context = RagContext(
        question="lavender calm routines",
        chunks=[chunk],
        context_text=chunk.text,
    )

    assert build_supported_fallback_answer(context) == "Lavender oil supports calm evening routines."
