# Q Final. Production Logging / Token Usage / Runtime Analytics

## Цель блока Q

Блок Q довёл runtime observability до состояния, пригодного для дипломного описания и будущего production deploy:

- проверить существующее SQLite logging;
- улучшить заполнение runtime fields;
- добавить безопасный JSONL/CSV export и analytics report;
- прокинуть token usage и split timings;
- проверить end-to-end analytics pipeline на temp SQLite;
- сохранить strict safety constraints: без изменения ответов, retrieval/reranking, prompt, `.env`, Qdrant и Telegram runtime.

## Q.1 Audit

Q.1 выполнил read-only аудит текущего runtime logging.

Найдено:

- SQLite DB: `data/runtime/runtime.sqlite3`;
- tables: `request_logs`, `retrieved_chunks`, `citations`, `feedback`;
- JSONL export: `src/observability/export_logs.py`, `scripts/export_logs_to_jsonl.py`;
- schema-level поля для request/status/chunks/citations/scores/timings/token usage/errors/feedback уже в целом присутствовали.

Главный gap Q.1: schema была богаче, чем фактическое заполнение из `src/bot/handlers/question.py`. Многие поля оставались default/empty.

Artifacts:

```text
scripts/audit_runtime_logging_q1.py
docs/runtime/runtime_logging_q1.md
data/evaluation/runtime_logging_q1/runtime_logging_audit_summary.json
data/evaluation/runtime_logging_q1/runtime_logging_audit_report.md
tests/unit/test_runtime_logging_q1.py
```

## Q.2 Logging Fields Enrichment

Q.2 улучшил заполнение runtime logs без изменения RAG behavior.

Добавлено:

- `src/observability/redaction.py`;
- `src/observability/request_logging.py`;
- `scripts/smoke_test_runtime_logging_q2.py`;
- `tests/unit/test_runtime_logging_q2.py`.

Теперь новые request logs могут заполнять:

- `telegram_user_id`;
- `chat_id`;
- `original_question`;
- `normalized_question`;
- `normalized_question_changed`;
- answer status;
- selected `llm_model`;
- selected `embedding_model`;
- `retrieval_config.qdrant_collection`;
- RAG top-k/config fields;
- `total_time`;
- safe `error_type`;
- redacted `error_message_safe`;
- retrieved chunk ids/pages/scores;
- citations doc/page/source/viewer URL.

Secret redaction поддерживает secret-like patterns и исключает `token_usage` из secret-like field names.

## Q.3 JSONL Export / Analytics Report

Q.3 добавил read-only analytics/export script:

```text
scripts/analyze_runtime_logs_q3.py
```

Outputs:

```text
data/evaluation/runtime_logging_q3/runtime_logs_export.jsonl
data/evaluation/runtime_logging_q3/runtime_logs_export.csv
data/evaluation/runtime_logging_q3/runtime_analytics_summary.json
data/evaluation/runtime_logging_q3/runtime_analytics_report.md
```

Q.3 analytics для текущей historical SQLite DB:

```text
total_requests = 75
success_count = 59
no_answer_count = 16
error_count = 0
no_answer_rate = 0.21333333333333335
error_rate = 0.0
avg_retrieved_chunks_per_request = 2.6533333333333333
avg_citations_per_request = 1.56
feedback_count = 10
positive_feedback_count = 7
negative_feedback_count = 3
rows_with_token_usage = 0
```

Warnings для historical rows:

```text
token_usage_empty_or_not_populated
retrieval_time_split_empty_or_not_populated
generation_time_split_empty_or_not_populated
```

Эти warnings ожидаемы: многие строки были созданы до Q.2/Q.4 enrichment.

## Q.4 Token Usage and Split Timings

Q.4 добавил observability support для:

- `retrieval_time`;
- `generation_time`;
- `total_time`;
- `token_usage.prompt_tokens`;
- `token_usage.completion_tokens`;
- `token_usage.total_tokens`.

Изменения:

- `AnswerGenerator.generate_with_metadata()` возвращает `AnswerGenerationResult`;
- старый `AnswerGenerator.generate()` сохранил прежний contract и возвращает `RagAnswer`;
- `RagServiceResult` получил optional telemetry fields;
- `build_request_log()` переносит telemetry в `RequestLog`;
- strict/rejected cases остаются без retrieval/generation/token usage.

Q.4 не менял prompt, answer text, strict guard, medical disclaimer или retrieval/reranking.

## Q.5 End-to-End Analytics Smoke

Q.5 проверил путь:

```text
request logging -> temp sqlite -> q3 export -> analytics summary
```

Fake cases:

- success with chunks/citation/split timings/token usage;
- no_answer/refusal without token usage;
- error with redacted fake secret.

Q.5 smoke summary:

```text
total_requests = 3
success_count = 1
no_answer_count = 1
error_count = 1
rows_with_token_usage = 1
prompt_tokens_total = 100
completion_tokens_total = 25
total_tokens_total = 125
avg_total_time = 0.13333333333333333
p50_total_time = 0.03
p95_total_time = 0.35
avg_retrieved_chunks_per_request = 0.6666666666666666
avg_citations_per_request = 0.3333333333333333
warnings = []
```

## Runtime Logging Tables

Используются таблицы:

- `request_logs` - основной request-level log;
- `retrieved_chunks` - retrieved context chunks with scores;
- `citations` - selected citation/source metadata;
- `feedback` - user feedback events.

## Supported Fields

Теперь logging/storage/export/analytics поддерживают:

- request id and timestamp;
- Telegram user/chat ids;
- original and normalized question;
- answer status;
- validation fields at schema level;
- selected model/config fields;
- retrieved chunks with dense/BM25/final scores;
- citations and viewer URLs;
- final answer;
- total/split timings;
- token usage, when provider returns usage;
- safe error type/message;
- feedback.

## Analytics Metrics

Q.3/Q.5 считают:

- total requests;
- status counts;
- success/no_answer/error counts;
- no_answer/error rates;
- average, p50, p95 total time;
- average retrieved chunks per request;
- average citations per request;
- feedback counts;
- positive/negative feedback counts;
- token usage totals/averages;
- top Qdrant collections;
- top LLM models;
- top embedding models;
- warnings for missing token usage or split timings.

## Added Scripts and Tests

Scripts:

```text
scripts/audit_runtime_logging_q1.py
scripts/smoke_test_runtime_logging_q2.py
scripts/analyze_runtime_logs_q3.py
scripts/smoke_test_runtime_logging_q4.py
scripts/smoke_test_runtime_analytics_q5.py
```

Tests:

```text
tests/unit/test_runtime_logging_q1.py
tests/unit/test_runtime_logging_q2.py
tests/unit/test_runtime_analytics_q3.py
tests/unit/test_runtime_logging_q4.py
tests/unit/test_runtime_analytics_q5.py
tests/unit/test_runtime_logging_q_final.py
```

## Checks

Recommended checks:

```powershell
python -m pytest tests/unit/test_runtime_logging_q1.py tests/unit/test_runtime_logging_q2.py tests/unit/test_runtime_logging_q4.py tests/unit/test_runtime_analytics_q3.py tests/unit/test_runtime_analytics_q5.py tests/unit/test_runtime_logging_q_final.py
```

Broader Q/RAG regression set:

```powershell
python -m pytest tests/unit/test_runtime_logging_q1.py tests/unit/test_runtime_logging_q2.py tests/unit/test_runtime_logging_q4.py tests/unit/test_runtime_analytics_q3.py tests/unit/test_runtime_analytics_q5.py tests/unit/test_smoke_test_runtime_logging.py tests/unit/test_bot_question_logging.py tests/unit/test_bot_feedback.py tests/unit/test_rag_service.py tests/unit/test_answer_generation_over_refusal.py
```

Smoke:

```powershell
python -m scripts.smoke_test_runtime_logging_q4
python -m scripts.smoke_test_runtime_analytics_q5
```

## What Was Not Changed

- `.env` was not changed.
- Qdrant data was not changed; no writes.
- Ingestion/indexing was not run.
- Full evaluation was not run.
- Telegram was not launched.
- Retrieval/reranking was not changed.
- P.10 reranker was not implemented.
- Selected models were not changed.
- Answer generation prompt was not changed.
- Strict guard was not changed.
- Medical disclaimer was not changed.
- User-facing answer text/behavior was not changed.

## Remaining Limitations

- Historical runtime rows created before Q.2/Q.4 remain sparse.
- Live Telegram runtime was not launched in Q block, so new telemetry was validated through unit tests and temp SQLite smokes.
- Token usage is stored only if the OpenAI-compatible provider returns usage fields.
- Validation result/reason fields are present in schema but still need a future diagnostics step for richer population.
- Analytics report is operational telemetry, not semantic quality evaluation.

## Diploma Description

В дипломе блок Q можно описать как подсистему observability для RAG-бота: каждый запрос получает `request_id`, сохраняется в SQLite вместе с retrieved chunks, citations, статусом ответа, конфигурацией моделей, timing metrics, optional token usage и feedback. Для анализа подготовлен read-only export в JSONL/CSV и агрегированный Markdown/JSON report. Отдельно реализована защита от утечки секретов в error/export fields. Проверка выполнена на temp SQLite end-to-end pipeline без запуска Telegram и без изменения поведения RAG.
