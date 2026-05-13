# R.13.8 Expanded Corpus Final Decision

- status: `completed`
- decision: `keep_current_runtime_expanded_research_only`
- current_runtime_collection: `aroma_chunks_bge_m3_v2`
- expanded_collection: `aroma_chunks_bge_m3_extended_v1`
- best_strategy_id: `expanded_dense_top50_to_top10_rerank`

## Decision

Keep the current runtime collection active. Keep the expanded collection as research-only.
Runtime switch to the expanded collection remains forbidden, and the lightweight R.13.5 rerank strategy is not recommended for production.

## Evidence

R.13.5 showed that the best lightweight strategy improved the expanded dense baseline, but it still remained below the current runtime on page hit rate and MRR.
R.13.7 manual review confirmed remaining rejected regressions and future mitigation needs.

## R.13.7 Decision Counts

- accept_best_strategy_improvement: `9`
- valid_new_alternative: `2`
- reject_best_strategy_regression: `5`
- acceptable_tradeoff: `2`
- needs_real_reranker: `3`
- needs_source_balancing: `1`

## Future Work

- Consider a real reranker/cross-encoder in a separate future block.
- Consider source-aware reranking in a separate future block.
- Do not switch runtime automatically without a separate manual decision.

## Safety

- Qdrant was not called.
- No runtime, retrieval logic, gold, source data, prompt, Telegram, LLM generation, or full evaluation changes were made.
