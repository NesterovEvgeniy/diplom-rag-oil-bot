from pathlib import Path

from src.rag.retrieval.bm25 import BM25Index, build_bm25_index
from src.rag.retrieval.dense import CorpusDenseRetriever, DenseRetriever
from src.rag.retrieval.fusion import rrf_fusion
from src.schemas import RetrievedChunk
from src.settings import get_settings


class HybridRetrievalError(RuntimeError):
    pass


class HybridRetriever:
    def __init__(
        self,
        dense_retriever: DenseRetriever | None = None,
        bm25_index: BM25Index | None = None,
        chunks_dir: str | Path = "data/processed/chunks",
        top_k_dense: int | None = None,
        top_k_bm25: int | None = None,
        top_k_final: int | None = None,
        rrf_k: int | None = None,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        corpus_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self.corpus_name = corpus_name
        self.dense_retriever = (
            dense_retriever
            if dense_retriever is not None
            else CorpusDenseRetriever(corpus_name)
            if corpus_name
            else DenseRetriever()
        )
        self.bm25_index = bm25_index
        self.chunks_dir = Path(chunks_dir)
        self.top_k_dense = top_k_dense if top_k_dense is not None else settings.rag_top_k_dense
        self.top_k_bm25 = top_k_bm25 if top_k_bm25 is not None else settings.rag_top_k_bm25
        self.top_k_final = top_k_final if top_k_final is not None else settings.rag_top_k_final
        self.rrf_k = rrf_k if rrf_k is not None else settings.rag_rrf_k
        self.dense_weight = dense_weight if dense_weight is not None else settings.rag_dense_weight
        self.bm25_weight = bm25_weight if bm25_weight is not None else settings.rag_bm25_weight

    def _get_bm25_index(self) -> BM25Index:
        if self.bm25_index is None:
            self.bm25_index = build_bm25_index(self.chunks_dir, corpus_name=self.corpus_name)
        return self.bm25_index

    def search(
        self,
        query: str,
        top_k_dense: int | None = None,
        top_k_bm25: int | None = None,
        top_k_final: int | None = None,
    ) -> list[RetrievedChunk]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")

        resolved_top_k_dense = top_k_dense if top_k_dense is not None else self.top_k_dense
        resolved_top_k_bm25 = top_k_bm25 if top_k_bm25 is not None else self.top_k_bm25
        resolved_top_k_final = top_k_final if top_k_final is not None else self.top_k_final
        if resolved_top_k_dense <= 0:
            raise ValueError("top_k_dense must be positive")
        if resolved_top_k_bm25 <= 0:
            raise ValueError("top_k_bm25 must be positive")
        if resolved_top_k_final <= 0:
            raise ValueError("top_k_final must be positive")

        try:
            dense_results = self.dense_retriever.search(query, limit=resolved_top_k_dense)
            bm25_results = self._get_bm25_index().search(query, limit=resolved_top_k_bm25)
            return rrf_fusion(
                dense_results=dense_results,
                bm25_results=bm25_results,
                top_k=resolved_top_k_final,
                rrf_k=self.rrf_k,
                dense_weight=self.dense_weight,
                bm25_weight=self.bm25_weight,
            )
        except ValueError:
            raise
        except Exception as exc:
            raise HybridRetrievalError("hybrid retrieval failed") from exc


def search_hybrid(
    query: str,
    chunks_dir: str | Path = "data/processed/chunks",
    dense_retriever: DenseRetriever | None = None,
    bm25_index: BM25Index | None = None,
    top_k_dense: int | None = None,
    top_k_bm25: int | None = None,
    top_k_final: int | None = None,
    corpus_name: str | None = None,
) -> list[RetrievedChunk]:
    retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        bm25_index=bm25_index,
        chunks_dir=chunks_dir,
        corpus_name=corpus_name,
    )
    return retriever.search(
        query,
        top_k_dense=top_k_dense,
        top_k_bm25=top_k_bm25,
        top_k_final=top_k_final,
    )


HybridSearch = HybridRetriever


__all__ = [
    "HybridRetriever",
    "HybridRetrievalError",
    "HybridSearch",
    "search_hybrid",
]
