# R.13.6 Best Strategy Manual Review

## Goal

R.13.6 prepares a manual-review table for the best R.13.5 candidate strategy:
`expanded_dense_top50_to_top10_rerank`.

This step does not fix retrieval, does not implement a reranker, does not call Qdrant, and does not
change runtime. It only packages changed cases for expert review.

## Inputs

```text
data/evaluation/corpus_expansion_r13_5/expanded_retrieval_mitigation_experiments_summary.json
data/evaluation/corpus_expansion_r13_5/expanded_retrieval_mitigation_experiments_results.jsonl
data/evaluation/gold/experimental_gold_questions_v3_expanded.jsonl
```

## Outputs

```text
data/evaluation/corpus_expansion_r13_6/best_mitigation_manual_review.csv
data/evaluation/corpus_expansion_r13_6/best_mitigation_manual_review.jsonl
data/evaluation/corpus_expansion_r13_6/best_mitigation_manual_review.md
data/evaluation/corpus_expansion_r13_6/best_mitigation_manual_review_summary.json
```

## Manual Decisions

- `accept_best_strategy_improvement`
- `reject_best_strategy_regression`
- `acceptable_tradeoff`
- `valid_new_alternative`
- `gold_needs_update`
- `needs_real_reranker`
- `needs_source_balancing`
- `keep_current_runtime`
- `unclear`

## Command

```powershell
python -m scripts.prepare_best_mitigation_manual_review_r13_6
python -m pytest tests/unit/test_best_mitigation_manual_review_r13_6.py -q
```

## Safety

Qdrant is not called. `.env`, runtime collection, production runtime logic, retrieval logic,
`documents.jsonl`, source PDFs, page_texts, chunks, embeddings, prompt, strict guard, medical
disclaimer, user-facing answer text, and gold dataset are not changed. LLM generation, full
evaluation, and Telegram are not run.
