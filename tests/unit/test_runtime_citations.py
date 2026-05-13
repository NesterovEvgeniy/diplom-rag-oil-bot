from src.rag.citations.builder import build_citations_from_context
from src.rag.context_builder import ContextBuildResult
from src.schemas import RagContext, RetrievedChunk, SourceLink


def test_citation_builder_skips_indexes_without_existing_source():
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        doc_id="doc-1",
        source_filename="book.pdf",
        page=5,
        text="Synthetic supported text about lavender.",
    )
    source = SourceLink(
        doc_id="doc-1",
        source_filename="book.pdf",
        display_title="Book",
        page=5,
        page_label="5",
        viewer_url="https://viewer.example/viewer?doc_id=doc-1&page=5",
    )
    context_result = ContextBuildResult(
        context=RagContext(question="lavender", chunks=[chunk], context_text=chunk.text),
        sources=[source],
        used_chunks=[chunk],
        source_index_by_chunk={"chunk-1": 2},
    )

    assert build_citations_from_context(context_result) == []


def test_citation_builder_uses_source_display_title_and_page_label():
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        doc_id="doc-1",
        source_filename="book.pdf",
        page=5,
        page_label="printed-5",
        text="Synthetic supported text about lavender.",
    )
    source = SourceLink(
        doc_id="doc-1",
        source_filename="book.pdf",
        display_title="Русское название",
        page=5,
        page_label="printed-5",
        viewer_url="https://viewer.example/viewer?doc_id=doc-1&page=5",
    )
    context_result = ContextBuildResult(
        context=RagContext(question="lavender", chunks=[chunk], context_text=chunk.text),
        sources=[source],
        used_chunks=[chunk],
        source_index_by_chunk={"chunk-1": 1},
    )

    citations = build_citations_from_context(context_result)

    assert len(citations) == 1
    assert citations[0].display_title == "Русское название"
    assert citations[0].page == 5
    assert citations[0].page_label == "printed-5"
