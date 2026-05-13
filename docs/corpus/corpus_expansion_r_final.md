# R.final Corpus Expansion Final Report

- status: `completed`
- block: `R_corpus_expansion`
- final_decision: `keep_current_runtime_expanded_research_only`
- current_runtime_collection: `aroma_chunks_bge_m3_v2`
- expanded_collection: `aroma_chunks_bge_m3_extended_v1`

## Corpus Expansion

- new_pdfs_registered_count: `37`
- excluded_from_chunking_count: `5`
- newly_processed_documents_count: `32`
- current_runtime_collection_points: `2513`
- expanded_collection_points: `9728`

## Retrieval Result

- R.12b current page_hit_rate: `0.844444`
- R.12b expanded page_hit_rate: `0.711111`
- R.12b current top1_page_hit_rate: `0.488889`
- R.12b expanded top1_page_hit_rate: `0.333333`
- R.12b expanded worsened_count: `18`

## Best Research Strategy

- best_strategy_id: `expanded_dense_top50_to_top10_rerank`
- page_hit_rate: `0.822222`
- top1_page_hit_rate: `0.511111`
- page_mrr: `0.609101`
- worsened_count: `11`

## Manual Review

- accept_best_strategy_improvement: `9`
- valid_new_alternative: `2`
- reject_best_strategy_regression: `5`
- acceptable_tradeoff: `2`
- needs_real_reranker: `3`
- needs_source_balancing: `1`

## Final Decision

The current runtime collection remains active. The expanded collection is preserved as research-only.
The expanded corpus is not rejected, but runtime switch remains forbidden and lightweight rerank is not recommended for production.
Future work may evaluate a real reranker/cross-encoder or source-aware reranking as a separate block.

## Safety

- Qdrant was not called.
- No runtime, retrieval logic, gold, source data, prompt, Telegram, LLM generation, or full evaluation changes were made.
