from src.rag.retrieval.bm25 import BM25Index
from src.schemas import Chunk


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        source_filename=f"{chunk_id}.pdf",
        page=1,
        chunk_index=0,
        text=text,
    )


def test_bm25_searches_synthetic_local_chunks():
    index = BM25Index(
        [
            _chunk("lavender", "Lavender oil supports calm sleep routines."),
            _chunk("citrus", "Citrus peel oil has a bright aroma."),
        ]
    )

    results = index.search("lavender sleep", limit=1)

    assert len(results) == 1
    assert results[0].chunk_id == "lavender"
    assert results[0].bm25_score > 0


def test_bm25_rejects_empty_query():
    index = BM25Index([_chunk("lavender", "Lavender oil.")])

    try:
        index.search("", limit=1)
    except ValueError as exc:
        assert "query" in str(exc)
    else:
        raise AssertionError("empty query must be rejected")
