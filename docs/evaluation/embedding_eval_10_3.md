# Embedding Evaluation 10.3

Шаг 10.3 добавляет runner для оценки embedding-модели по retrieval-метрикам на `experimental_corpus`.

Это retrieval/embedding evaluation: LLM не вызывается.

Текущая реализация закрывает baseline-run для одной embedding-модели. Это еще не полноценное сравнение нескольких embedding-моделей.

## Baseline

Текущая baseline embedding-модель:

- embedding model: `text-embedding-nomic-embed-text-v1.5`
- Qdrant collection: `aroma_chunks`
- corpus: `experimental`
- retriever: `hybrid`

Команда baseline-запуска:

```powershell
python -m src.evaluation.run_embedding_eval --gold data/evaluation/gold/experimental_gold_questions_v1.jsonl --retriever hybrid --k 10 --corpus experimental --embedding-model text-embedding-nomic-embed-text-v1.5 --collection aroma_chunks --fixed-llm-model qwen2.5-7b-instruct --output-dir data/evaluation/runs
```

`--collection` должен соответствовать индексу, построенному именно той embedding-моделью, которая указана в `--embedding-model`.

## Что фиксируется

Для embedding-сравнения фиксируются:

- corpus;
- preprocessing;
- chunking;
- BM25;
- параметры hybrid retrieval;
- `top-k`;
- prompts не используются, потому что это retrieval evaluation;
- LLM не вызывается.

Меняется только embedding configuration: модель, размерность и Qdrant collection.

Runner не вызывает LLM. Поле `fixed_llm_model` сохраняется только как metadata экспериментального дизайна.

Для текущего demo-runtime используется `qwen2.5-7b-instruct`.

`qwen3.5-9b` рассматривался как современный кандидат, но для live-demo не используется из-за нестабильного пустого `content` на RAG-промпте. Перед использованием экспериментальной LLM нужно запускать compatibility smoke.

## Метрики

Обязательные метрики для embedding-сравнения:

- `recall_at_k`
- `mrr_at_k`
- `source_hit_at_k`
- `page_hit_at_k`
- `chunk_hit_at_k`
- `retrieval_time_sec`

Дополнительные метрики:

- `precision_at_k`
- `ndcg_at_k`
- `pdf_page_hit_at_k`
- `page_label_hit_at_k`
- `doc_hit_at_k`
- `avg_retrieval_time_sec_per_question`
- `avg_retrieval_time_sec_per_evaluated_question`

## Output

Каждый запуск создает папку:

`data/evaluation/runs/embedding_eval_<timestamp>/`

Внутри:

- `summary.json`
- `results.jsonl`
- `results.csv`

## Будущее сравнение нескольких моделей

Для реального сравнения нескольких embedding-моделей нужны отдельные Qdrant collections или переиндексация корпуса под каждую embedding-модель.

Runner уже поддерживает повторяемый аргумент:

```powershell
python -m src.evaluation.run_embedding_eval --embedding-run model=text-embedding-nomic-embed-text-v1.5,collection=aroma_chunks,dim=768
```

На шаге 10.3 переиндексация автоматически не запускается.
