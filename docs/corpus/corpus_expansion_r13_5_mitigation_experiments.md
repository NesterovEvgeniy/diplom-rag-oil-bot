# R.13.5 Expanded Retrieval Mitigation Experiments

## Goal

R.13.5 runs read-only retrieval mitigation experiments from the R.13.4 plan against gold v3.
The step checks whether expanded retrieval can be improved without gold leakage and without
changing production runtime logic.

## Strategies

- `current_runtime_baseline`
- `expanded_dense_baseline`
- `expanded_dense_top50_to_top10_rerank`
- `expanded_dense_top100_to_top10_rerank`
- `expanded_dense_top200_to_top10_rerank`
- `expanded_source_balanced_top100_to_top10`
- `expanded_old_source_protection_diagnostic`
- `expanded_gold_update_review_only`

The old-source protection strategy is diagnostic-only and cannot be recommended for runtime without
a separate manual decision. The gold-update review strategy does not modify gold.

## Outputs

```text
data/evaluation/corpus_expansion_r13_5/expanded_retrieval_mitigation_experiments_summary.json
data/evaluation/corpus_expansion_r13_5/expanded_retrieval_mitigation_experiments_results.csv
data/evaluation/corpus_expansion_r13_5/expanded_retrieval_mitigation_experiments_results.jsonl
data/evaluation/corpus_expansion_r13_5/expanded_retrieval_mitigation_experiments_report.md
```

## Command

```powershell
python -m scripts.run_expanded_retrieval_mitigation_experiments_r13_5
python -m pytest tests/unit/test_expanded_retrieval_mitigation_experiments_r13_5.py -q
```

## Acceptance Criteria

- no gold leakage in ranking;
- expanded `page_hit_rate` should move toward current baseline;
- `top1_page_hit_rate` must not worsen versus expanded baseline;
- `worsened_count` must decrease versus 18;
- no automatic runtime switch approval.

## Safety

Qdrant is used only for read-only search/count. The step does not change `.env`, runtime collection,
production runtime logic, retrieval logic, `documents.jsonl`, source PDFs, page_texts, chunks,
embeddings, prompt, strict guard, medical disclaimer, user-facing answer text, or gold dataset. It
does not run Telegram, LLM generation, or full LLM evaluation.
