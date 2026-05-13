import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from scripts.chunk_sources import load_chunks
from scripts.index_chunks import iter_chunk_files
from scripts.chunk_sources import resolve_corpus_scoped_dir
from src.schemas import Chunk, RetrievedChunk
from src.storage.metadata_store import MetadataStore
from src.storage.page_map import resolve_page_label


RUSSIAN_SUFFIXES = (
    "иями",
    "ями",
    "ами",
    "ого",
    "ему",
    "ыми",
    "ими",
    "ой",
    "ей",
    "ом",
    "ем",
    "ах",
    "ях",
    "ую",
    "юю",
    "ая",
    "яя",
    "ое",
    "ее",
    "ые",
    "ие",
    "ый",
    "ий",
    "а",
    "я",
    "ы",
    "и",
    "у",
    "ю",
    "е",
    "о",
)


def normalize_token(token: str) -> str:
    normalized = token.lower().replace("ё", "е")
    for suffix in RUSSIAN_SUFFIXES:
        if len(normalized) - len(suffix) >= 3 and normalized.endswith(suffix):
            return normalized[: -len(suffix)]
    return normalized


def tokenize_text(text: str | None) -> list[str]:
    if not text:
        return []
    tokens = re.findall(r"[a-zа-яё0-9]+", text.lower())
    return [normalize_token(token) for token in tokens]


def load_chunks_from_dir(chunks_dir: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    path = Path(chunks_dir)
    child_dirs = sorted(item for item in path.iterdir() if item.is_dir()) if path.exists() else []
    chunk_files = []
    if child_dirs:
        for child_dir in child_dirs:
            chunk_files.extend(iter_chunk_files(child_dir))
    else:
        chunk_files.extend(iter_chunk_files(path))
    for chunk_file in sorted(set(chunk_files)):
        chunks.extend(load_chunks(chunk_file))
    return chunks


class BM25Index:
    def __init__(
        self,
        chunks: list[Chunk],
        metadata_store: MetadataStore | None = None,
    ) -> None:
        self.metadata_store = metadata_store
        chunks = self._enrich_chunks(chunks)
        self.chunks = chunks
        self.tokenized_corpus = [tokenize_text(chunk.text) for chunk in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if chunks else None

    def _enrich_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        if self.metadata_store is None:
            return chunks
        documents = self.metadata_store.load_documents()
        by_doc_id = {document.doc_id: document for document in documents if document.doc_id}
        by_source_filename = {
            document.source_filename: document
            for document in documents
            if document.source_filename
        }
        enriched: list[Chunk] = []
        for chunk in chunks:
            document = by_doc_id.get(chunk.doc_id) or by_source_filename.get(chunk.source_filename)
            if document is None:
                enriched.append(chunk)
                continue
            updates = {}
            if not chunk.object_key and document.object_key:
                updates["object_key"] = document.object_key
            if not chunk.display_title and document.display_title:
                updates["display_title"] = document.display_title
            if not chunk.corpus_name and document.corpus_name:
                updates["corpus_name"] = document.corpus_name
            if not chunk.sha256 and document.sha256:
                updates["sha256"] = document.sha256
            if not chunk.page_label:
                updates["page_label"] = resolve_page_label(chunk.source_filename, chunk.page)
            enriched.append(chunk.model_copy(update=updates) if updates else chunk)
        return enriched

    def search(self, query: str, limit: int = 10) -> list[RetrievedChunk]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")
        if limit <= 0:
            raise ValueError("limit must be positive")
        if self.bm25 is None:
            return []

        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        if not any(float(score) > 0 for score in scores):
            query_token_set = set(query_tokens)
            scores = [
                float(len(query_token_set & set(corpus_tokens)))
                for corpus_tokens in self.tokenized_corpus
            ]
        ranked = sorted(
            enumerate(scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        results: list[RetrievedChunk] = []
        for chunk_index, score in ranked:
            score_value = float(score)
            if score_value <= 0:
                continue
            chunk = self.chunks[chunk_index]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    source_filename=chunk.source_filename,
                    display_title=chunk.display_title,
                    corpus_name=chunk.corpus_name,
                    page=chunk.page,
                    page_label=resolve_page_label(
                        chunk.source_filename,
                        chunk.page,
                        chunk.page_label,
                    ),
                    text=chunk.text,
                    object_key=chunk.object_key,
                    sha256=chunk.sha256,
                    dense_score=0.0,
                    bm25_score=score_value,
                    final_score=score_value,
                    rank=len(results) + 1,
                    metadata={
                        "chunk_index": chunk.chunk_index,
                        "page_label": resolve_page_label(
                            chunk.source_filename,
                            chunk.page,
                            chunk.page_label,
                        ),
                        "display_title": chunk.display_title,
                        "corpus_name": chunk.corpus_name,
                        "text_hash": chunk.text_hash,
                        "char_start": chunk.char_start,
                        "char_end": chunk.char_end,
                        "embedding_model": chunk.embedding_model,
                    },
                )
            )
            if len(results) >= limit:
                break
        return results


def build_bm25_index(
    chunks_dir: str | Path = "data/processed/chunks",
    corpus_name: str | None = None,
    metadata_store: MetadataStore | None = None,
    metadata_dir: str | Path = "data/metadata",
) -> BM25Index:
    input_dir = (
        resolve_corpus_scoped_dir(chunks_dir, corpus=corpus_name)
        if corpus_name is not None
        else Path(chunks_dir)
    )
    resolved_metadata_store = (
        metadata_store
        if metadata_store is not None
        else MetadataStore(metadata_dir)
        if corpus_name is not None
        else None
    )
    return BM25Index(load_chunks_from_dir(input_dir), metadata_store=resolved_metadata_store)


def search_bm25(
    query: str,
    chunks_dir: str | Path = "data/processed/chunks",
    limit: int = 10,
    corpus_name: str | None = None,
    metadata_store: MetadataStore | None = None,
    metadata_dir: str | Path = "data/metadata",
) -> list[RetrievedChunk]:
    index = build_bm25_index(
        chunks_dir,
        corpus_name=corpus_name,
        metadata_store=metadata_store,
        metadata_dir=metadata_dir,
    )
    return index.search(query, limit=limit)


Bm25Index = BM25Index


__all__ = [
    "BM25Index",
    "Bm25Index",
    "build_bm25_index",
    "load_chunks_from_dir",
    "normalize_token",
    "search_bm25",
    "tokenize_text",
]
