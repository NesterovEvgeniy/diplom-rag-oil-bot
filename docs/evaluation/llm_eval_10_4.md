# LLM Evaluation 10.4

Шаг 10.4 добавляет runner для оценки качества LLM-ответов при фиксированном retrieval.

Команда baseline-запуска:

```powershell
python -m src.evaluation.run_llm_eval --gold data/evaluation/gold/experimental_gold_questions_v1.jsonl --corpus experimental --retriever hybrid --k 10 --embedding-model text-embedding-nomic-embed-text-v1.5 --collection aroma_chunks --llm-model qwen2.5-7b-instruct --output-dir data/evaluation/runs
```

## Что фиксируется

Retrieval фиксирован:

- corpus: `experimental`;
- retriever: `hybrid`;
- embedding model: `text-embedding-nomic-embed-text-v1.5`;
- Qdrant collection: `aroma_chunks`;
- `k=10`;
- preprocessing/chunking/index не меняются.

Меняется только LLM configuration. Текущий baseline использует `qwen2.5-7b-instruct`.

`qwen3.5-9b` остается экспериментальным кандидатом, но не baseline для live-demo: ранее она могла возвращать пустой `content` на RAG-промпте.

## Автоматические метрики

Runner считает:

- `total_questions`;
- `answerable_questions`;
- `unsupported_questions`;
- `success_count`;
- `no_answer_count`;
- `error_count`;
- `answer_generated_count`;
- `false_refusal_count`;
- `correct_refusal_count`;
- `unsupported_generation_count`;
- `refusal_accuracy`;
- `false_refusal_rate`;
- `unsupported_generation_rate`;
- `citation_presence_rate`;
- `citation_validity_rate`;
- `gold_page_citation_hit`;
- `gold_page_citation_hit_rate_answerable`;
- `gold_page_citation_hit_rate_success`;
- `avg_generation_time_sec`;
- `avg_total_time_sec`.

`gold_page_citation_hit` оставлен для совместимости и означает hit-rate по answerable-вопросам. Его явный alias: `gold_page_citation_hit_rate_answerable`.

`gold_page_citation_hit_rate_success` считает попадание в gold physical page только среди success-ответов.

## Диагностика false refusal

`false_refusal_count` показывает answerable-вопросы, где система отказалась отвечать (`no_answer`, `out_of_domain`, `clarification_required` или `rejected`).

На live-проверке v1 `false_refusal_count=2`: это обнаружило два проблемных answerable-вопроса по Фести. Это не блокирует runner, но показывает качество текущей RAG/validation логики и требует анализа перед финальными выводами.

В `answers.jsonl` и `answers.csv` добавлены диагностические поля:

- `validation_result`;
- `validation_reason`;
- `status_reason`;
- `retrieval_context_count`;
- `retrieved_chunks_count`;
- `top_final_score`;
- `top_source_filename`;
- `top_page`;
- `top_page_label`.

Если поле недоступно, оно заполняется `null`, чтобы schema оставалась стабильной.

## Поля для ручной проверки

Без LLM-judge runner не пытается автоматически оценивать смысловое качество ответа. В `answers.jsonl` и `answers.csv` добавляются поля со значением `null`:

- `manual_answer_correctness`;
- `manual_answer_relevancy`;
- `manual_faithfulness`;
- `manual_completeness`;
- `manual_conciseness`;
- `manual_error_type`;
- `manual_comment`.

Эти поля подготовлены для ручной таблицы анализа, но шаг 10.6 здесь не выполняется.

## Output

Каждый запуск создает папку:

`data/evaluation/runs/llm_eval_<timestamp>/`

Внутри:

- `summary.json`;
- `answers.jsonl`;
- `answers.csv`.

`summary.json` и `answers.jsonl` пишутся в `utf-8` с `ensure_ascii=False`.

`answers.csv` пишется в `utf-8-sig`, чтобы русские тексты корректно открывались в Windows, Excel и PowerShell.

## Ограничения

Gold dataset v1 является pilot dataset. Для финальных дипломных выводов желательно расширить его до v2.

Strict mode evaluation будет отдельным runner на шаге 10.5 и здесь не реализуется.
