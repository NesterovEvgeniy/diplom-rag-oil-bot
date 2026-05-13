# R.12b Gold V3 Retrieval Evaluation

## Goal

R.12b re-evaluates the current runtime collection and the expanded collection on
`data/evaluation/gold/experimental_gold_questions_v3_expanded.jsonl`.

The goal is to measure the expanded collection after the manual gold v3 update, where accepted
alternative references are counted as valid evidence. Gold is used only after retrieval, for metrics.

## Scope

The script:

- compares `aroma_chunks_bge_m3_v2` and `aroma_chunks_bge_m3_extended_v1`;
- computes primary-only and primary-or-alternative metrics;
- counts accepted alternative hits and alternative-only hits;
- includes `dense200_bm25200_rrf_plus_lightweight_rerank` as the best previous safe diagnostic strategy when no gold leakage is detected;
- does not use `score_aware_gold_safe_candidate` as a runtime strategy.

## Outputs

```powershell
data/evaluation/corpus_expansion_r12b/expanded_retrieval_gold_v3_summary.json
data/evaluation/corpus_expansion_r12b/expanded_retrieval_gold_v3_report.md
data/evaluation/corpus_expansion_r12b/expanded_retrieval_gold_v3_results.csv
data/evaluation/corpus_expansion_r12b/expanded_retrieval_gold_v3_results.jsonl
data/evaluation/corpus_expansion_r12b/expanded_retrieval_gold_v3_issues.jsonl
```

## Command

```powershell
python -m scripts.evaluate_expanded_retrieval_gold_v3_r12b
python -m pytest tests/unit/test_expanded_retrieval_gold_v3_r12b.py -q
```

## Safety

R.12b does not change `.env`, runtime collection, production runtime logic, Telegram, Qdrant
collections, `documents.jsonl`, source PDFs, page_texts, chunks, embeddings, prompt, strict guard,
medical disclaimer, or user-facing answer text.

Qdrant is used only for read-only `search/count`. LLM generation and full evaluation are not run.

## Next Step

If expanded primary-or-alternative retrieval still has regressions, continue retrieval mitigation
before any runtime switch. If it has no regressions, manually review a runtime switch plan separately.
