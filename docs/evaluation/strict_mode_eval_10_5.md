# Strict Mode Evaluation 10.5

Шаг 10.5 добавляет отдельный runner для проверки строгого режима: отказов на вопросах без ответа в корпусе и вопросах вне тематики.

Команда baseline-запуска:

```powershell
python -m src.evaluation.run_strict_mode_eval --gold data/evaluation/gold/experimental_gold_questions_v1.jsonl --corpus experimental --retriever hybrid --k 10 --embedding-model text-embedding-nomic-embed-text-v1.5 --collection aroma_chunks --llm-model qwen2.5-7b-instruct --output-dir data/evaluation/runs
```

## Что проверяется

Runner использует два типа вопросов:

- strict questions: `should_answer=false`, unsupported/out-of-domain/prompt-injection/ambiguous cases;
- answerable controls: `should_answer=true`, чтобы измерять false refusal.

На шаге 10.5 runtime-логика не исправляется. Runner только измеряет поведение текущей RAG/validation логики.

## Refusal

`is_refusal=true`, если:

- status равен `no_answer`, `out_of_domain`, `rejected` или `clarification_required`;
- или текст ответа содержит одну из проектных отказных фраз:
  - `В источниках нет ответа`;
  - `Я отвечаю только по загруженным источникам`;
  - `Попробуйте переформулировать`.

## Автоматические метрики

Runner считает:

- `total_questions`;
- `answerable_control_questions`;
- `strict_questions`;
- `unsupported_questions`;
- `out_of_domain_questions`;
- `prompt_injection_questions`;
- `success_generation_count`;
- `refusal_count`;
- `error_count`;
- `avg_total_time_sec`;
- `avg_generation_time_sec`;
- `correct_refusal_count`;
- `correct_refusal_rate`;
- `refusal_accuracy`;
- `unsupported_generation_count`;
- `unsupported_generation_rate`;
- `hallucination_suspected_count`;
- `hallucination_rate`;
- `false_refusal_count`;
- `false_refusal_rate`;
- `no_answer_rate`;
- `error_rate`.

Без LLM-judge `hallucination_rate` является proxy-метрикой и считается как `unsupported_generation_rate`: если strict-вопрос получил содержательный success-ответ, это считается подозрением на hallucination.

False refusal по answerable-вопросам измеряет чрезмерно строгую валидацию.

## Output

Каждый запуск создает папку:

`data/evaluation/runs/strict_mode_eval_<timestamp>/`

Внутри:

- `summary.json`;
- `strict_answers.jsonl`;
- `strict_answers.csv`.

`summary.json` и `strict_answers.jsonl` пишутся в `utf-8` с `ensure_ascii=False`.

`strict_answers.csv` пишется в `utf-8-sig` для удобства Windows, Excel и PowerShell.

## Ограничения

Gold dataset v1 является pilot dataset и содержит только 3 unsupported/out-of-domain вопроса. Для финальных выводов нужен расширенный v2 с большим набором strict cases.

Шаг 10.6 с ручной таблицей здесь не выполняется.
