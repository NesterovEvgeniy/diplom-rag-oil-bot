import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.schemas import Chunk, RetrievedChunk
from src.settings import get_settings
from src.storage.page_map import resolve_page_label


class QdrantStorageError(RuntimeError):
    pass


def chunk_to_payload(chunk: Chunk) -> dict[str, Any]:
    data = chunk.model_dump(mode="json")
    return {
        "chunk_id": data["chunk_id"],
        "doc_id": data["doc_id"],
        "source_filename": data["source_filename"],
        "display_title": data["display_title"],
        "corpus_name": data["corpus_name"],
        "page": data["page"],
        "page_label": data["page_label"],
        "chunk_index": data["chunk_index"],
        "text": data["text"],
        "text_hash": data["text_hash"],
        "sha256": data["sha256"],
        "object_key": data["object_key"],
        "char_start": data["char_start"],
        "char_end": data["char_end"],
        "embedding_model": data["embedding_model"],
        "created_at": data["created_at"],
    }


def build_chunk_point_id(chunk: Chunk) -> str:
    if not chunk.chunk_id:
        raise ValueError("chunk_id must not be empty")
    stable_key = f"{chunk.corpus_name}:{chunk.doc_id}:{chunk.chunk_id}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, stable_key))


class QdrantStorageClient:
    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str | None = None,
        vector_size: int | None = None,
        timeout: int | float | None = None,
    ) -> None:
        settings = get_settings()
        self.url = url if url is not None else settings.qdrant_url
        resolved_api_key = api_key if api_key is not None else settings.qdrant_api_key
        self.collection_name = (
            collection_name if collection_name is not None else settings.qdrant_collection
        )
        self.vector_size = vector_size if vector_size is not None else settings.embed_dim
        self.timeout = timeout if timeout is not None else settings.qdrant_timeout
        self.client = QdrantClient(
            url=self.url,
            api_key=resolved_api_key or None,
            timeout=self.timeout,
        )

    def collection_exists(self, collection_name: str | None = None) -> bool:
        resolved_collection = collection_name or self.collection_name
        try:
            if hasattr(self.client, "collection_exists"):
                return bool(self.client.collection_exists(resolved_collection))
            collections = self.client.get_collections().collections
            return any(collection.name == resolved_collection for collection in collections)
        except Exception as exc:
            raise QdrantStorageError("failed to check qdrant collection") from exc

    def create_collection(
        self,
        collection_name: str | None = None,
        vector_size: int | None = None,
        recreate: bool = False,
    ) -> None:
        resolved_collection = collection_name or self.collection_name
        resolved_vector_size = vector_size or self.vector_size
        try:
            exists = self.collection_exists(resolved_collection)
            if exists and recreate:
                self.client.delete_collection(collection_name=resolved_collection)
                exists = False
            if exists:
                return
            self.client.create_collection(
                collection_name=resolved_collection,
                vectors_config=models.VectorParams(
                    size=resolved_vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
        except QdrantStorageError:
            raise
        except Exception as exc:
            raise QdrantStorageError("failed to create qdrant collection") from exc

    def delete_collection(self, collection_name: str | None = None) -> None:
        resolved_collection = collection_name or self.collection_name
        try:
            if self.collection_exists(resolved_collection):
                self.client.delete_collection(collection_name=resolved_collection)
        except QdrantStorageError:
            raise
        except Exception as exc:
            raise QdrantStorageError("failed to delete qdrant collection") from exc

    def delete_points_by_source_filename(
        self,
        source_filename: str,
        collection_name: str | None = None,
    ) -> None:
        if not source_filename or not source_filename.strip():
            raise ValueError("source_filename must not be empty")

        resolved_collection = collection_name or self.collection_name
        source_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="source_filename",
                    match=models.MatchValue(value=source_filename.strip()),
                )
            ]
        )
        try:
            self.client.delete(
                collection_name=resolved_collection,
                points_selector=models.FilterSelector(filter=source_filter),
            )
        except Exception as exc:
            raise QdrantStorageError("failed to delete qdrant points") from exc

    def count_points_by_corpus(
        self,
        corpus_name: str,
        collection_name: str | None = None,
    ) -> int:
        if not corpus_name or not corpus_name.strip():
            raise ValueError("corpus_name must not be empty")

        resolved_collection = collection_name or self.collection_name
        corpus_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="corpus_name",
                    match=models.MatchValue(value=corpus_name.strip()),
                )
            ]
        )
        try:
            result = self.client.count(
                collection_name=resolved_collection,
                count_filter=corpus_filter,
                exact=True,
            )
        except Exception as exc:
            raise QdrantStorageError("failed to count qdrant points") from exc
        return int(result.count)

    def scroll_payloads_by_corpus(
        self,
        corpus_name: str,
        collection_name: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        if not corpus_name or not corpus_name.strip():
            raise ValueError("corpus_name must not be empty")
        if limit <= 0:
            raise ValueError("limit must be positive")

        resolved_collection = collection_name or self.collection_name
        corpus_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="corpus_name",
                    match=models.MatchValue(value=corpus_name.strip()),
                )
            ]
        )
        try:
            points, _ = self.client.scroll(
                collection_name=resolved_collection,
                scroll_filter=corpus_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise QdrantStorageError("failed to scroll qdrant points") from exc
        return [dict(point.payload or {}) for point in points]

    def search_by_corpus(
        self,
        query_vector: list[float],
        corpus_name: str,
        collection_name: str | None = None,
        limit: int = 10,
    ) -> list[RetrievedChunk]:
        if not corpus_name or not corpus_name.strip():
            raise ValueError("corpus_name must not be empty")
        if len(query_vector) != self.vector_size:
            raise ValueError("query vector dimension does not match vector size")
        if limit <= 0:
            raise ValueError("limit must be positive")

        resolved_collection = collection_name or self.collection_name
        corpus_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="corpus_name",
                    match=models.MatchValue(value=corpus_name.strip()),
                )
            ]
        )
        try:
            if hasattr(self.client, "query_points"):
                response = self.client.query_points(
                    collection_name=resolved_collection,
                    query=query_vector,
                    query_filter=corpus_filter,
                    limit=limit,
                    with_payload=True,
                )
                hits = response.points
            else:
                hits = self.client.search(
                    collection_name=resolved_collection,
                    query_vector=query_vector,
                    query_filter=corpus_filter,
                    limit=limit,
                    with_payload=True,
                )
        except Exception as exc:
            raise QdrantStorageError("failed to search qdrant points") from exc

        results: list[RetrievedChunk] = []
        for rank, hit in enumerate(hits, start=1):
            payload = dict(hit.payload or {})
            score = float(hit.score)
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", "")),
                    doc_id=str(payload.get("doc_id", "")),
                    source_filename=str(payload.get("source_filename", "")),
                    display_title=str(payload.get("display_title", "")),
                    corpus_name=str(payload.get("corpus_name", "")),
                    page=int(payload.get("page") or 1),
                    page_label=str(
                        payload.get("page_label")
                        or resolve_page_label(
                            str(payload.get("source_filename", "")),
                            int(payload.get("page") or 1),
                        )
                    ),
                    text=str(payload.get("text", "")),
                    object_key=str(payload.get("object_key", "")),
                    sha256=str(payload.get("sha256", "")),
                    dense_score=score,
                    bm25_score=0.0,
                    final_score=score,
                    rank=rank,
                    metadata=payload,
                )
            )
        return results

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        collection_name: str | None = None,
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings count must match")

        points: list[models.PointStruct] = []
        for chunk, embedding in zip(chunks, embeddings):
            if len(embedding) != self.vector_size:
                raise ValueError("embedding dimension does not match vector size")
            points.append(
                models.PointStruct(
                    id=build_chunk_point_id(chunk),
                    vector=[float(value) for value in embedding],
                    payload=chunk_to_payload(chunk),
                )
            )

        resolved_collection = collection_name or self.collection_name
        try:
            self.client.upsert(collection_name=resolved_collection, points=points)
        except Exception as exc:
            raise QdrantStorageError("failed to upsert qdrant points") from exc

    def search(
        self,
        query_vector: list[float],
        collection_name: str | None = None,
        limit: int = 10,
    ) -> list[RetrievedChunk]:
        if len(query_vector) != self.vector_size:
            raise ValueError("query vector dimension does not match vector size")
        if limit <= 0:
            raise ValueError("limit must be positive")

        resolved_collection = collection_name or self.collection_name
        try:
            if hasattr(self.client, "query_points"):
                response = self.client.query_points(
                    collection_name=resolved_collection,
                    query=query_vector,
                    limit=limit,
                    with_payload=True,
                )
                hits = response.points
            else:
                hits = self.client.search(
                    collection_name=resolved_collection,
                    query_vector=query_vector,
                    limit=limit,
                    with_payload=True,
                )
        except Exception as exc:
            raise QdrantStorageError("failed to search qdrant points") from exc

        results: list[RetrievedChunk] = []
        for rank, hit in enumerate(hits, start=1):
            payload = dict(hit.payload or {})
            score = float(hit.score)
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", "")),
                    doc_id=str(payload.get("doc_id", "")),
                    source_filename=str(payload.get("source_filename", "")),
                    display_title=str(payload.get("display_title", "")),
                    corpus_name=str(payload.get("corpus_name", "")),
                    page=int(payload.get("page") or 1),
                    page_label=str(
                        payload.get("page_label")
                        or resolve_page_label(
                            str(payload.get("source_filename", "")),
                            int(payload.get("page") or 1),
                        )
                    ),
                    text=str(payload.get("text", "")),
                    object_key=str(payload.get("object_key", "")),
                    sha256=str(payload.get("sha256", "")),
                    dense_score=score,
                    bm25_score=0.0,
                    final_score=score,
                    rank=rank,
                    metadata=payload,
                )
            )
        return results


def get_qdrant_storage_client() -> QdrantStorageClient:
    return QdrantStorageClient()


__all__ = [
    "QdrantStorageClient",
    "QdrantStorageError",
    "build_chunk_point_id",
    "chunk_to_payload",
    "get_qdrant_storage_client",
]
