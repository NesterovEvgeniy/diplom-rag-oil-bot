# R.10 Expanded Retrieval Evaluation

## Purpose

R.10 compares retrieval quality between the current demo-ready runtime collection and the expanded collection before any runtime switch.

This is a retrieval-only regression check. It does not generate answers and does not call the LLM.

## Why R.9 Is Not Enough

R.9 is a small smoke test with self-retrieval queries. It proves that the expanded collection can retrieve known chunks, but it does not measure regression on the project gold dataset.

R.10 uses the documented gold dataset and compares current versus expanded retrieval for the same questions.

## Gold Dataset

The evaluation uses:

`data/evaluation/gold/experimental_gold_questions_v2.jsonl`

Only answerable questions with expected source/page references are included.

## Compared Collections

- current runtime collection: `aroma_chunks_bge_m3_v2`
- expanded collection: `aroma_chunks_bge_m3_extended_v1`

The selected runtime collection is not changed.

## Metrics

For each answerable question, R.10 computes:

- source hit at `top_k`;
- page hit at `top_k`;
- top1 source hit;
- top1 page hit;
- first expected source rank;
- first expected page rank;
- page MRR.

It then classifies each question as:

- `improved`
- `worsened`
- `unchanged`

## Interpreting Worsened Cases

Any worsened question must be manually reviewed before a runtime switch plan. A worsened case means the expanded collection changed retrieval ranking or removed a hit compared with the current runtime collection.

## Why Runtime Is Not Switched

The expanded collection is still under validation. Runtime remains on the current demo-ready collection until a separate manual switch approval.

## What Was Not Changed

- `.env`
- selected runtime collection
- `data/metadata/documents.jsonl`
- source PDFs
- page text artifacts
- chunk artifacts
- embedding artifacts
- Qdrant collections or points
- production runtime logic
- retrieval/reranking production config
- answer generation prompt
- strict guard
- medical disclaimer
- user-facing answer text
- Telegram

## Commands

```powershell
python -m scripts.evaluate_expanded_retrieval_r10
python -m pytest tests/unit/test_expanded_retrieval_eval_r10.py -q
```

## Next Step

R.11 should either prepare a runtime switch plan if no regressions are found, or review worsened retrieval cases before any switch:

`manual_approve_runtime_switch_plan_for_expanded_collection`
