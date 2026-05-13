# RAG Triad Metrics F.6

Дата подготовки: 2026-05-06.

## Цель

F.6 добавляет automatic source-aware RAG triad proxy metrics по готовым `answers.jsonl` после LLM comparison. Live LLM, judge-LLM и manual review на этом шаге не запускаются.

## Context Precision

`context_precision_at_k` показывает, какая доля retrieved contexts из top-k совпадает с gold source/page.

Relevant context считается найденным, если `source_filename` и physical `page` совпадают с primary reference или alternative reference из gold dataset.

Если в `answers.jsonl` нет полного списка retrieved contexts/chunks, metric не вычисляется и записывается как `null` с warning. Скрипт не подменяет retrieved contexts цитатами, потому что это были бы разные сущности.

## Context Recall

`context_recall_at_k` показывает, какая доля gold references покрыта retrieved contexts.

Для answerable-вопросов:

- если retrieved context содержит хотя бы одну expected source/page, это даёт page hit;
- если совпадает только source без page, это учитывается как source hit;
- если expected references несколько, recall считается как доля покрытых expected source/page pairs.

## Faithfulness Proxy

`faithfulness_proxy` - automatic source-aware proxy, not semantic faithfulness.

Правила:

- success + valid citations + cited pages/sources присутствуют в retrieved context -> `1`;
- success без citations / с невалидными citations / без support в retrieved context -> `0`;
- `should_answer=false` + `no_answer` -> `1` как correct refusal;
- `should_answer=false` + `success` -> `0` как unsupported generation;
- `should_answer=true` + `no_answer` -> `0` как false refusal;
- если нужных полей нет, metric -> `null` и warning.

## Difference From Semantic Faithfulness

Этот proxy проверяет источник/страницу/цитирование и поведение отказов, но не понимает смысл ответа. Он не может подтвердить, что каждое утверждение в ответе семантически следует из источника.

Полная semantic faithfulness требует:

- manual review;
- или judge-LLM;
- или отдельную экспертную разметку утверждений.

На F.6 judge-LLM и manual semantic review не запускаются.

## Command

```powershell
python -m scripts.compute_rag_triad_metrics --run-dir data\evaluation\llm_comparison_runs\llm_comparison_strict_guard_v1 --gold data\evaluation\gold\experimental_gold_questions_v2.jsonl --k 10
```

Outputs:

```text
data/evaluation/llm_comparison_runs/llm_comparison_strict_guard_v1/rag_triad/
```

Files:

- `rag_triad_results.jsonl`;
- `rag_triad_results.csv`;
- `rag_triad_results.md`;
- `rag_triad_summary.json`;
- `rag_triad_warnings.jsonl`.

## F.6.2 Retrieval Context Snapshot

F.6.1 showed that completed LLM `answers.jsonl` files do not contain full `retrieved_chunks`.
Because of that, `context_precision_at_k` and `context_recall_at_k` cannot be reconstructed
from answer files without guessing.

F.6.2 adds a retrieval-only snapshot for the selected BGE-M3 configuration:

```text
embedding_model = text-embedding-bge-m3
embedding_dim = 1024
qdrant_collection = aroma_chunks_bge_m3_v2
retriever = hybrid
k = 10
gold = data/evaluation/gold/experimental_gold_questions_v2.jsonl
```

This step calls only embedding + read-only retrieval. It does not call LLM generation,
does not run Telegram, and does not write to Qdrant.

Outputs:

```text
data/evaluation/llm_comparison_runs/llm_comparison_strict_guard_v1/rag_triad/retrieval_context_snapshot/
```

Files:

- `retrieval_contexts.jsonl`;
- `retrieval_context_metrics.csv`;
- `retrieval_context_metrics.jsonl`;
- `retrieval_context_summary.json`;
- `retrieval_context_report.md`.

The combined final summary is written to:

```text
data/evaluation/llm_comparison_runs/llm_comparison_strict_guard_v1/rag_triad/rag_triad_final_summary.json
```

Observed retrieval-only context metrics:

```text
context_precision_at_k = 0.12444444444444445
context_recall_at_k = 0.9111111111111111
source_hit_at_k = 1.0
page_hit_at_k = 0.9111111111111111
chunk_hit_at_k = null
avg_retrieval_time_sec = 0.08863409555310177
```

`chunk_hit_at_k` is `null` because gold v2 stores source/page references, not expected chunk ids.

F.6 remains an automatic source-aware proxy. It is not semantic RAGAS and does not replace
manual review or judge-LLM faithfulness.
