# Manual Review Table 10.6

Шаг 10.6 готовит таблицу для ручной оценки ответов на основе результатов `llm_eval` и, опционально, `strict_mode_eval`.

Команда:

```powershell
python -m scripts.prepare_manual_review_table --llm-run-dir data/evaluation/runs/llm_eval_20260504_230433 --strict-run-dir data/evaluation/runs/strict_mode_eval_20260504_231422 --output-dir data/evaluation/manual_review --output-name manual_review_v1
```

`--strict-run-dir` опционален. Если передан только `--llm-run-dir`, таблица создается по `answers.jsonl`.

Если `--llm-run-dir` не передан, скрипт выбирает последний `llm_eval_*` из `data/evaluation/runs` и печатает выбранный путь.

## Входные данные

Основной источник:

- `answers.jsonl` из `llm_eval`.

Дополнительный источник:

- `strict_answers.jsonl` из `strict_mode_eval`.

Если есть оба источника, записи объединяются по `question_id` и `llm_model`.

Таблица содержит колонку `llm_model`, чтобы при сравнении нескольких моделей можно было различать ответы. Если старый `answers.jsonl` не содержит `llm_model`, скрипт пытается взять fallback из `summary.json -> llm_runs[0].llm_model`.

## Output

Скрипт создает папку:

`data/evaluation/manual_review/manual_review_v1_<timestamp>/`

Внутри:

- `manual_review.csv`;
- `manual_review.jsonl`;
- `manual_review_summary.json`.

CSV пишется в `utf-8-sig`, чтобы русские тексты корректно открывались в Windows, Excel и PowerShell.

JSON/JSONL пишутся в `utf-8` с `ensure_ascii=false`.

## Ручные поля

Поля для ручного заполнения остаются пустыми:

- `manual_answer_correctness`;
- `manual_answer_relevancy`;
- `manual_faithfulness`;
- `manual_completeness`;
- `manual_conciseness`;
- `manual_error_type`;
- `manual_comment`.

Рекомендуемые значения `manual_error_type`:

- `correct`;
- `false_refusal`;
- `wrong_page_same_doc`;
- `wrong_doc`;
- `unsupported_generation`;
- `incomplete_answer`;
- `irrelevant_answer`;
- `citation_error`;
- `hallucination`;
- `other`.

## Suggested Error Type

`suggested_error_type` заполняется автоматически только как подсказка:

- `false_refusal`: `should_answer=true` и status является отказом;
- `unsupported_generation`: `should_answer=false` и status=`success`;
- `wrong_page_same_doc_or_wrong_doc`: `should_answer=true`, status=`success`, но `auto_page_hit=false`;
- `error`: status=`error`.

`manual_error_type` не заполняется автоматически и предназначен для итоговой ручной оценки.

## Ограничения

Gold dataset v1 является pilot dataset. Для финального дипломного анализа желательно расширить dataset до v2.

Обнаруженные false refusal по Фести нужно учитывать как отдельную проблему validation logic, а не как ошибку скрипта подготовки таблицы.
