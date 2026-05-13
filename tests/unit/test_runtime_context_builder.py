from src.rag import context_builder
from src.schemas import RetrievedChunk


def _chunk(**overrides):
    data = {
        "chunk_id": "chunk-1",
        "doc_id": "doc-1",
        "source_filename": "book.pdf",
        "display_title": "book slug",
        "corpus_name": "extended",
        "page": 17,
        "page_label": "",
        "text": "Lavender oil is described in this synthetic chunk.",
        "final_score": 1.0,
    }
    data.update(overrides)
    return RetrievedChunk(**data)


def test_context_builder_preserves_sources_and_citations_metadata(monkeypatch):
    monkeypatch.setattr(context_builder, "get_display_title", lambda source_filename: "Русское название")
    monkeypatch.setattr(
        context_builder,
        "resolve_page_label",
        lambda source_filename, page, existing_page_label=None: "16",
    )

    result = context_builder.build_rag_context(
        question="What is said about lavender?",
        retrieved_chunks=[_chunk()],
        max_context_chars=1000,
        max_sources=1,
    )

    assert len(result.sources) == 1
    assert result.sources[0].display_title == "Русское название"
    assert result.sources[0].page == 17
    assert result.sources[0].page_label == "16"
    assert result.context.chunks == result.used_chunks
    assert result.source_index_by_chunk["chunk-1"] == 1
