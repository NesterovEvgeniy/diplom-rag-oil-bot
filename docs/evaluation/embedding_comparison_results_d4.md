# Embedding Comparison Results D.4

Дата фиксации: 2026-05-05.

## Цель Эксперимента

Цель D.4 - выбрать embedding-модель для дальнейшего runtime-подключения на основании retrieval evaluation по gold v2.

Эксперимент сравнивает только retrieval quality. LLM generation не используется.

## Dataset

Использован gold dataset:

```text
data/evaluation/gold/experimental_gold_questions_v2.jsonl
```

Состав:

- 60 вопросов всего;
- 45 answerable;
- 15 strict/unsupported/out-of-domain/prompt-injection/ambiguous.

Strict-вопросы не участвуют в source/page/chunk retrieval-hit метриках, потому что у них `should_answer=false` и `expected_sources=[]`. Для сравнения retrieval качества нужны вопросы, где ожидаемый источник и страницы заданы явно.

## Fixed Setup

- corpus = `experimental`;
- retriever = `hybrid`;
- k = `10`;
- BM25/RRF/chunking/preprocessing фиксированы;
- runtime collection `aroma_chunks` не использовалась;
- каждая embedding-модель индексировалась в отдельную Qdrant collection.

## Collections

| run_id | embedding_model | dim | qdrant_collection |
|---|---|---:|---|
| nomic_v15_baseline | text-embedding-nomic-embed-text-v1.5 | 768 | aroma_chunks_nomic_v15_v2 |
| bge_m3 | text-embedding-bge-m3 | 1024 | aroma_chunks_bge_m3_v2 |
| multilingual_e5_large_instruct | text-embedding-multilingual-e5-large-instruct | 1024 | aroma_chunks_multilingual_e5_large_instruct_v2 |
| jina_embeddings_v3 | jina-embeddings-v3 | 1024 | aroma_chunks_jina_embeddings_v3_v2 |

## Results

| run_id | recall_at_k | precision_at_k | mrr_at_k | ndcg_at_k | source_hit_at_k | page_hit_at_k | page_label_hit_at_k | doc_hit_at_k | chunk_hit_at_k | avg_time_sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nomic_v15_baseline | 0.7222222222222222 | 0.07333333333333338 | 0.5260493827160494 | 0.5744571796960699 | 0.9555555555555556 | 0.7333333333333333 | 0.7333333333333333 | 0.9555555555555556 | 1.0 | 0.07326426888919539 |
| bge_m3 | 0.9111111111111111 | 0.09333333333333335 | 0.6781481481481481 | 0.7364797050966705 | 1.0 | 0.9111111111111111 | 0.5333333333333333 | 1.0 | 1.0 | 0.1688104644469503 |
| multilingual_e5_large_instruct | 0.8 | 0.08222222222222227 | 0.5887037037037037 | 0.643190169181114 | 0.9777777777777777 | 0.8 | 0.4444444444444444 | 0.9777777777777777 | 1.0 | 0.16245480666661427 |
| jina_embeddings_v3 | 0.8 | 0.08222222222222227 | 0.5887037037037037 | 0.643190169181114 | 0.9777777777777777 | 0.8 | 0.4444444444444444 | 0.9777777777777777 | 1.0 | 0.085409257778277 |

## Selection

Выбрана embedding-модель:

```text
text-embedding-bge-m3
```

Выбрана Qdrant collection:

```text
aroma_chunks_bge_m3_v2
```

Обоснование:

- лучший `page_hit_at_k = 0.9111111111111111`;
- лучший `recall_at_k = 0.9111111111111111`;
- лучший `mrr_at_k = 0.6781481481481481`;
- лучший `ndcg_at_k = 0.7364797050966705`;
- `source_hit_at_k = 1.0`;
- `doc_hit_at_k = 1.0`.

## Why Page Hit Matters More Than Page Label Hit

В проекте retrieval должен вернуть правильный physical PDF page, потому что viewer-ссылка строится по `doc_id` и physical `page`. `page_label` полезен для отображения пользователю и manual review, но в PDF-viewer и source button критичнее совпадение с physical page.

Поэтому `page_hit_at_k` является главным retrieval-критерием, а `page_label_hit_at_k` рассматривается как дополнительный диагностический сигнал.

## Why Speed Was Not The Main Criterion

`text-embedding-bge-m3` медленнее, чем `nomic` и `jina` на среднем retrieval-запросе, но разница принята как допустимая, потому что качество page-level retrieval заметно выше.

Скорость остаётся важной runtime-характеристикой, но финальная embedding-модель выбиралась прежде всего по точности попадания в источник и страницу.

## Next Step

Следующий шаг - отдельное runtime-переключение RAG/Telegram bot на выбранную embedding-модель и collection.

На этом шаге `.env`, Telegram runtime и production/demo collection `aroma_chunks` не переключались.
