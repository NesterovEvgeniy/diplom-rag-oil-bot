from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from scripts.chunk_sources import load_chunks, resolve_corpus_scoped_dir
from src.schemas import Chunk, DocumentMetadata
from src.storage.metadata_store import MetadataStore
from src.storage.page_map import get_page_label

EXPECTED_EXPERIMENTAL_CHUNK_COUNTS = {
    "festi_aromatherapy_family_health_2017.pdf": 1418,
    "hill_doterra_essential_oils_chemistry.pdf": 133,
    "nikolaevsky_aromatherapy_reference_2000.pdf": 962,
}
EXPECTED_EXPERIMENTAL_TOTAL_CHUNKS = 2513
TEST_SOURCE_FILENAME = "test_aroma_source.pdf"
DEFAULT_CHUNKS_DIR = resolve_corpus_scoped_dir(
    Path("data/processed/chunks"),
    corpus="experimental",
)
DEFAULT_METADATA_DIR = Path("data/metadata")


class ExperimentalPreindexError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExperimentalPreindexResult:
    chunks_dir: Path
    metadata_file: Path
    chunk_counts: dict[str, int]
    total_chunks: int


def load_experimental_chunks(chunks_dir: str | Path = DEFAULT_CHUNKS_DIR) -> list[Chunk]:
    path = Path(chunks_dir)
    if not path.exists():
        raise ExperimentalPreindexError(f"chunks directory not found: {path}")

    chunks: list[Chunk] = []
    for chunk_file in sorted(path.glob("*.jsonl")):
        if chunk_file.is_file():
            chunks.extend(load_chunks(chunk_file))
    return chunks


def load_metadata_documents(
    metadata_store: MetadataStore | None = None,
    metadata_dir: str | Path = DEFAULT_METADATA_DIR,
) -> list[DocumentMetadata]:
    if metadata_store is not None:
        documents = metadata_store.load_documents()
    else:
        documents_path = Path(metadata_dir) / "documents.jsonl"
        if not documents_path.exists():
            documents = []
        else:
            documents = []
            with documents_path.open("r", encoding="utf-8") as file:
                for line in file:
                    stripped = line.strip()
                    if stripped:
                        documents.append(DocumentMetadata.model_validate(json.loads(stripped)))
    if not documents:
        raise ExperimentalPreindexError("metadata documents not found")
    return documents


def _metadata_lookup(
    documents: list[DocumentMetadata],
) -> tuple[dict[str, DocumentMetadata], dict[str, DocumentMetadata]]:
    by_doc_id = {document.doc_id: document for document in documents if document.doc_id}
    by_source_filename = {
        document.source_filename: document
        for document in documents
        if document.source_filename
    }
    return by_doc_id, by_source_filename


def find_metadata_for_chunk(
    chunk: Chunk,
    documents: list[DocumentMetadata],
) -> DocumentMetadata:
    by_doc_id, by_source_filename = _metadata_lookup(documents)
    document = by_doc_id.get(chunk.doc_id) or by_source_filename.get(chunk.source_filename)
    if document is None:
        raise ExperimentalPreindexError(f"metadata not found for chunk: {chunk.chunk_id}")
    return document


def build_index_payload(chunk: Chunk, document: DocumentMetadata) -> dict:
    object_key = chunk.object_key or document.object_key
    if not object_key:
        raise ExperimentalPreindexError(f"object_key not found for chunk: {chunk.chunk_id}")
    return {
        "doc_id": chunk.doc_id,
        "source_filename": chunk.source_filename,
        "display_title": chunk.display_title or document.display_title,
        "corpus_name": chunk.corpus_name or document.corpus_name,
        "page": chunk.page,
        "page_label": chunk.page_label or get_page_label(chunk.source_filename, chunk.page),
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "sha256": chunk.sha256 or document.sha256,
        "object_key": object_key,
    }


def validate_chunk_for_preindex(
    chunk: Chunk,
    document: DocumentMetadata,
    expected_sources: set[str],
) -> dict:
    if chunk.source_filename == TEST_SOURCE_FILENAME:
        raise ExperimentalPreindexError("test corpus source found in experimental chunks")
    if chunk.source_filename not in expected_sources:
        raise ExperimentalPreindexError(
            f"unexpected source_filename in experimental chunks: {chunk.source_filename}"
        )
    if not chunk.doc_id or not chunk.source_filename or not chunk.chunk_id:
        raise ExperimentalPreindexError("chunk has missing required identifiers")
    if chunk.page < 1:
        raise ExperimentalPreindexError("chunk page must be >= 1")
    if not chunk.text.strip():
        raise ExperimentalPreindexError(f"chunk text is empty: {chunk.chunk_id}")
    if not chunk.text_hash:
        raise ExperimentalPreindexError(f"chunk text_hash is empty: {chunk.chunk_id}")
    if not chunk.sha256:
        raise ExperimentalPreindexError(f"chunk sha256 is empty: {chunk.chunk_id}")
    if not chunk.corpus_name:
        raise ExperimentalPreindexError(f"chunk corpus_name is empty: {chunk.chunk_id}")
    if not chunk.display_title:
        raise ExperimentalPreindexError(f"chunk display_title is empty: {chunk.chunk_id}")
    if chunk.char_end < chunk.char_start:
        raise ExperimentalPreindexError(f"chunk char span is invalid: {chunk.chunk_id}")

    if not document.object_key:
        raise ExperimentalPreindexError(f"metadata object_key is empty: {document.source_filename}")
    if not document.sha256:
        raise ExperimentalPreindexError(f"metadata sha256 is empty: {document.source_filename}")
    if document.page_count <= 0:
        raise ExperimentalPreindexError(f"metadata page_count is invalid: {document.source_filename}")
    if not document.display_title:
        raise ExperimentalPreindexError(f"metadata display_title is empty: {document.source_filename}")
    if document.corpus_name != "experimental":
        raise ExperimentalPreindexError(
            f"metadata corpus_name is not experimental: {document.source_filename}"
        )
    if chunk.sha256 and document.sha256 and chunk.sha256 != document.sha256:
        raise ExperimentalPreindexError(f"chunk sha256 does not match metadata: {chunk.chunk_id}")

    payload = build_index_payload(chunk, document)
    for key in (
        "doc_id",
        "source_filename",
        "display_title",
        "corpus_name",
        "page",
        "chunk_id",
        "text",
        "sha256",
        "object_key",
    ):
        if not payload.get(key):
            raise ExperimentalPreindexError(f"payload field is empty: {key}")
    return payload


def validate_experimental_preindex(
    chunks_dir: str | Path = DEFAULT_CHUNKS_DIR,
    metadata_store: MetadataStore | None = None,
    metadata_dir: str | Path = DEFAULT_METADATA_DIR,
    expected_chunk_counts: dict[str, int] | None = None,
) -> ExperimentalPreindexResult:
    expected_counts = expected_chunk_counts or EXPECTED_EXPERIMENTAL_CHUNK_COUNTS
    expected_sources = set(expected_counts)
    chunks = load_experimental_chunks(chunks_dir)
    documents = load_metadata_documents(metadata_store, metadata_dir=metadata_dir)

    chunk_counts: dict[str, int] = defaultdict(int)
    seen_chunk_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen_chunk_ids:
            raise ExperimentalPreindexError(f"duplicate chunk_id: {chunk.chunk_id}")
        seen_chunk_ids.add(chunk.chunk_id)
        document = find_metadata_for_chunk(chunk, documents)
        validate_chunk_for_preindex(chunk, document, expected_sources)
        chunk_counts[chunk.source_filename] += 1

    normalized_counts = dict(chunk_counts)
    if set(normalized_counts) != expected_sources:
        missing = expected_sources - set(normalized_counts)
        unexpected = set(normalized_counts) - expected_sources
        details = []
        if missing:
            details.append("missing: " + ", ".join(sorted(missing)))
        if unexpected:
            details.append("unexpected: " + ", ".join(sorted(unexpected)))
        raise ExperimentalPreindexError("experimental chunk sources mismatch: " + "; ".join(details))

    for source_filename, expected_count in expected_counts.items():
        actual_count = normalized_counts.get(source_filename, 0)
        if actual_count != expected_count:
            raise ExperimentalPreindexError(
                f"{source_filename} expected {expected_count} chunks, found {actual_count}"
            )

    total_chunks = sum(normalized_counts.values())
    expected_total = sum(expected_counts.values())
    if total_chunks != expected_total:
        raise ExperimentalPreindexError(
            f"expected {expected_total} total chunks, found {total_chunks}"
        )

    metadata_file = (
        metadata_store.documents_path
        if metadata_store is not None
        else Path(metadata_dir) / "documents.jsonl"
    )
    return ExperimentalPreindexResult(
        chunks_dir=Path(chunks_dir),
        metadata_file=metadata_file,
        chunk_counts=normalized_counts,
        total_chunks=total_chunks,
    )


__all__ = [
    "DEFAULT_CHUNKS_DIR",
    "DEFAULT_METADATA_DIR",
    "EXPECTED_EXPERIMENTAL_CHUNK_COUNTS",
    "EXPECTED_EXPERIMENTAL_TOTAL_CHUNKS",
    "ExperimentalPreindexError",
    "ExperimentalPreindexResult",
    "TEST_SOURCE_FILENAME",
    "build_index_payload",
    "find_metadata_for_chunk",
    "load_experimental_chunks",
    "load_metadata_documents",
    "validate_chunk_for_preindex",
    "validate_experimental_preindex",
]
