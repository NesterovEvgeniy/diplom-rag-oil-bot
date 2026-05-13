from src.rag.clients.embeddings_client import EmbeddingsClient, get_embeddings_client
from src.schemas import RetrievedChunk
from src.storage.qdrant_client import QdrantStorageClient, get_qdrant_storage_client


class DenseRetrievalError(RuntimeError):
    pass


class DenseRetriever:
    def __init__(
        self,
        embeddings_client: EmbeddingsClient | None = None,
        qdrant_client: QdrantStorageClient | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.embeddings_client = (
            embeddings_client if embeddings_client is not None else get_embeddings_client()
        )
        self.qdrant_client = qdrant_client if qdrant_client is not None else get_qdrant_storage_client()
        self.collection_name = collection_name or self.qdrant_client.collection_name

    def search(self, query: str, limit: int = 10) -> list[RetrievedChunk]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")
        if limit <= 0:
            raise ValueError("limit must be positive")

        try:
            query_vector = self.embeddings_client.embed_text(query)
            return self.qdrant_client.search(
                query_vector=query_vector,
                collection_name=self.collection_name,
                limit=limit,
            )
        except Exception as exc:
            raise DenseRetrievalError("dense retrieval failed") from exc


def search_dense(
    query: str,
    limit: int = 10,
    embeddings_client: EmbeddingsClient | None = None,
    qdrant_client: QdrantStorageClient | None = None,
    collection_name: str | None = None,
) -> list[RetrievedChunk]:
    retriever = DenseRetriever(
        embeddings_client=embeddings_client,
        qdrant_client=qdrant_client,
        collection_name=collection_name,
    )
    return retriever.search(query, limit=limit)


DenseSearch = DenseRetriever


class CorpusDenseRetriever(DenseRetriever):
    def __init__(
        self,
        corpus_name: str,
        embeddings_client: EmbeddingsClient | None = None,
        qdrant_client: QdrantStorageClient | None = None,
        collection_name: str | None = None,
    ) -> None:
        super().__init__(
            embeddings_client=embeddings_client,
            qdrant_client=qdrant_client,
            collection_name=collection_name,
        )
        if not corpus_name or not corpus_name.strip():
            raise ValueError("corpus_name must not be empty")
        self.corpus_name = corpus_name.strip()

    def search(self, query: str, limit: int = 10) -> list[RetrievedChunk]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")
        if limit <= 0:
            raise ValueError("limit must be positive")
        try:
            query_vector = self.embeddings_client.embed_text(query)
            return self.qdrant_client.search_by_corpus(
                query_vector=query_vector,
                corpus_name=self.corpus_name,
                collection_name=self.collection_name,
                limit=limit,
            )
        except Exception as exc:
            raise DenseRetrievalError("dense retrieval failed") from exc


__all__ = [
    "CorpusDenseRetriever",
    "DenseRetriever",
    "DenseRetrievalError",
    "DenseSearch",
    "search_dense",
]
