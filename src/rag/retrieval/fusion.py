from src.schemas import RetrievedChunk


def _result_key(result: RetrievedChunk) -> str:
    if result.chunk_id:
        return result.chunk_id
    return f"{result.doc_id}:{result.page}:{result.text[:80]}"


def _prefer_non_empty(existing: RetrievedChunk, incoming: RetrievedChunk) -> None:
    updates = {}
    for field in (
        "doc_id",
        "source_filename",
        "display_title",
        "corpus_name",
        "object_key",
        "sha256",
        "text",
        "page_label",
    ):
        if not getattr(existing, field) and getattr(incoming, field):
            updates[field] = getattr(incoming, field)
    if (not existing.page or existing.page < 1) and incoming.page >= 1:
        updates["page"] = incoming.page
    if updates:
        updated = existing.model_copy(update=updates)
        for field, value in updated.model_dump().items():
            setattr(existing, field, value)


def reciprocal_rank_score(rank: int, k: int = 60) -> float:
    if rank < 1:
        raise ValueError("rank must be greater than or equal to 1")
    if k <= 0:
        raise ValueError("k must be positive")
    return 1.0 / (k + rank)


def rrf_fusion(
    dense_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    top_k: int = 5,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[RetrievedChunk]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if dense_weight < 0:
        raise ValueError("dense_weight must not be negative")
    if bm25_weight < 0:
        raise ValueError("bm25_weight must not be negative")
    if dense_weight == 0 and bm25_weight == 0:
        raise ValueError("at least one fusion weight must be positive")

    fused: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    def add_result(result: RetrievedChunk, contribution: float, source: str) -> None:
        key = _result_key(result)
        if key not in fused:
            fused[key] = result.model_copy()
            if source == "dense":
                fused[key].bm25_score = 0.0
            else:
                fused[key].dense_score = 0.0
            scores[key] = 0.0
        else:
            existing = fused[key]
            _prefer_non_empty(existing, result)
            if source == "dense":
                existing.dense_score = result.dense_score
            else:
                existing.bm25_score = result.bm25_score
            existing.metadata = {**result.metadata, **existing.metadata}
        scores[key] += contribution

    for index, result in enumerate(dense_results, start=1):
        add_result(
            result,
            dense_weight * reciprocal_rank_score(index, rrf_k),
            source="dense",
        )

    for index, result in enumerate(bm25_results, start=1):
        add_result(
            result,
            bm25_weight * reciprocal_rank_score(index, rrf_k),
            source="bm25",
        )

    results: list[RetrievedChunk] = []
    for key, result in fused.items():
        result.final_score = scores[key]
        results.append(result)

    results.sort(
        key=lambda item: (item.final_score, item.bm25_score, item.dense_score),
        reverse=True,
    )
    for rank, result in enumerate(results, start=1):
        result.rank = rank
    return results[:top_k]


fuse_results = rrf_fusion


__all__ = ["fuse_results", "reciprocal_rank_score", "rrf_fusion"]
