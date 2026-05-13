# Retrieval Evaluation 10.2-final

Официальный шаг 10.2 закрывает retrieval evaluation для `experimental_corpus` на gold dataset:

`data/evaluation/gold/experimental_gold_questions_v1.jsonl`

Проверяемый retriever для последнего live run: `hybrid`, `k=10`.

## Обязательные метрики по ТЗ

В новых retrieval summary создаются обязательные retrieval-метрики по ТЗ:

- `recall_at_k`
- `mrr_at_k`
- `source_hit_at_k`
- `page_hit_at_k`
- `chunk_hit_at_k`

`page_hit_at_k` считается по physical PDF page. Это официальное поле для попадания в страницу источника.

## Расширенные метрики

Дополнительные/расширенные метрики, реализованные для полноты официального шага 10.2:

- `precision_at_k`
- `ndcg_at_k`
- `pdf_page_hit_at_k`
- `page_label_hit_at_k`
- `doc_hit_at_k`

`pdf_page_hit_at_k` оставлен как явное проектное имя для physical PDF page hit и эквивалентен `page_hit_at_k`.

`page_label_hit_at_k` не заменяет `page_hit_at_k`, потому что в проекте разделены physical PDF page и printed page label.

## Правила оценки

Unsupported/out-of-domain вопросы не входят в retrieval quality metrics по answerable-вопросам. Они учитываются отдельным счетчиком `unsupported_questions_count`.

Записи с `TODO` пропускаются и учитываются в `skipped_todo_count`.

## Последний известный live run

Результат:

`data/evaluation/runs/retrieval_20260504_204205/summary.json`

- `evaluated_questions`: 6
- `unsupported_questions_count`: 3
- `recall_at_k`: 1.0
- `precision_at_k`: 0.1
- `mrr_at_k`: 0.9166666666666666
- `source_hit_at_k`: 1.0
- `pdf_page_hit_at_k`: 1.0
- `page_label_hit_at_k`: 1.0
- `doc_hit_at_k`: 1.0
- `chunk_hit_at_k`: 1.0

`ndcg_at_k` и `page_hit_at_k` добавлены в 10.2-final и появляются в новых retrieval runs. После исправления `ndcg_at_k` нормализован и должен находиться в диапазоне `0.0..1.0`.

## Команда нового запуска

```powershell
python -m scripts.evaluate_experimental_retrieval --gold data/evaluation/gold/experimental_gold_questions_v1.jsonl --retriever hybrid --k 10
```
