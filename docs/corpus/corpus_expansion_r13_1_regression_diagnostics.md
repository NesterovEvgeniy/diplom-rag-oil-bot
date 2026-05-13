# R.13.1 Expanded Retrieval Regression Diagnostics

## Goal

R.13.1 is a read-only diagnostic step for the 18 still problematic questions from R.12b.
It compares current top-k and expanded top-k retrieval and records what appears to displace the
expected primary or accepted alternative pages in the expanded collection.

## Inputs

```text
data/evaluation/corpus_expansion_r12b/expanded_retrieval_gold_v3_summary.json
data/evaluation/gold/experimental_gold_questions_v3_expanded.jsonl
```

## Outputs

```text
data/evaluation/corpus_expansion_r13_1/expanded_retrieval_regression_diagnostics_summary.json
data/evaluation/corpus_expansion_r13_1/expanded_retrieval_regression_diagnostics.csv
data/evaluation/corpus_expansion_r13_1/expanded_retrieval_regression_diagnostics.jsonl
```

## Command

```powershell
python -m scripts.diagnose_expanded_retrieval_regressions_r13
python -m pytest tests/unit/test_expanded_retrieval_regressions_r13.py -q
```

## Reason Categories

- `new_docs_noise`
- `same_source_wrong_page`
- `expected_page_present_but_lower_rank`
- `expected_page_missing_from_top10_but_present_deeper`
- `expected_page_missing_even_deep`
- `possible_gold_gap`
- `chunk_or_page_mapping_suspicion`
- `unknown`

## Safety

This step does not change `.env`, runtime collection, production runtime logic, Telegram,
`documents.jsonl`, source PDFs, page_texts, chunks, embeddings, prompt, strict guard, medical
disclaimer, or user-facing answer text.

Qdrant is used only for read-only search. No Qdrant write/create/delete/upsert, LLM generation, or
full evaluation is executed.
