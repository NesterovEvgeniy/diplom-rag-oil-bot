# Transfer Manifest: RAG Architecture Benchmark из `diplom-rag`

Дата подготовки: 2026-05-13

Источник переноса:

```text
C:\projects\diplom-rag
```

Новый проект:

```text
C:\projects\diplom-rag-oil-bot
```

Тема переноса: первая экспериментальная часть диплома - выбор RAG-архитектуры через сравнение `Naive RAG`, `Graph RAG` и `Hybrid RAG` на pilot benchmark из 27 вопросов.

Важно: этот manifest ничего не копирует и не удаляет. Он только описывает, что переносить, что не переносить и какие команды можно выполнить позже вручную.

## 1. Использованные audit-источники

Audit-файлы были найдены в новом проекте:

```text
docs/experiments/rag_architecture_benchmark/audit/candidate_files.csv
docs/experiments/rag_architecture_benchmark/audit/content_matches.csv
```

По указанному абсолютному пути в старом проекте:

```text
C:\projects\diplom-rag\docs\experiments\rag_architecture_benchmark\audit
```

папка audit не найдена. Поэтому manifest составлен по audit CSV из нового проекта и дополнительной read-only проверке файлов в `C:\projects\diplom-rag`.

## 2. Что это за эксперимент

Эксперимент сравнивает три архитектуры RAG на одном benchmark-наборе:

| Архитектура | Смысл |
|---|---|
| Naive RAG | Dense retrieval из Qdrant, сбор контекста, LLM-ответ, citations. |
| Hybrid RAG | Dense retrieval + sparse/BM25 retrieval + fusion/RRF. |
| Graph RAG | Dense seed retrieval + расширение найденных chunks через граф связей. |

Benchmark:

- 27 вопросов;
- корпус из трех книг по ароматерапии;
- строгие gold references;
- проверяются не только ответы, но и источники/страницы.

Ключевой вывод по найденным summary:

| Run | Answerability accuracy | Gold source match | Page hit | Exact cited pages |
|---|---:|---:|---:|---:|
| Naive RAG `baseline_naive_rag_gold_questions_v3_pilot27_20260405_161404` | 0.6667 | 0.5417 | 0.2083 | 0.2083 |
| Hybrid RAG BM25 `hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417` | 0.9630 | 0.9583 | 0.7500 | 0.5833 |
| Graph RAG `graph_rag_gold_questions_v3_pilot27_strict_20260413_032509` | 0.5185 | 0.2500 | 0.0833 | 0.0833 |

По этим данным именно Hybrid RAG/BM25 является лучшим кандидатом для финального направления.

## 3. Итоговые результаты эксперимента

Эти файлы стоит переносить как итоговые результаты или как evidence для диплома.

### 3.1 Финальный сравнительный отчет

| Файл | Назначение | Решение |
|---|---|---|
| `reports\rag_compare_gold_questions_v3_pilot27.xlsx` | Табличное сравнение результатов по 27 вопросам. | Переносить. Это удобный итоговый артефакт для анализа и преподавателя. |

### 3.2 Selected Naive RAG run

Рекомендуемый итоговый Naive run:

```text
data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27_20260405_161404.jsonl
data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27_20260405_161404.summary.json
```

Причина выбора:

- использует `gold_questions_v3_pilot27_strict.jsonl`;
- полный прогон на 27 вопросах;
- поздний повтор Naive-сценария;
- summary содержит метрики для сравнения.

Дополнительно можно перенести CSV/MD близкого analyzed результата, если нужна человекочитаемая таблица:

```text
data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27_20260405_142852_20260405_143442.csv
```

Если нужен только минимальный перенос, достаточно `.jsonl` + `.summary.json`.

### 3.3 Selected Hybrid RAG run

Рекомендуемый итоговый Hybrid run:

```text
data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417.jsonl
data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417.summary.json
data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417_20260413_010445.csv
data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417_20260413_011918.csv
```

Причина выбора:

- BM25 backend;
- лучший найденный результат;
- полный прогон на 27 вопросах;
- есть JSONL с подробностями и CSV для анализа.

### 3.4 Selected Graph RAG run

Рекомендуемый итоговый Graph run:

```text
data\evaluation\runs\graph_rag_gold_questions_v3_pilot27_strict_20260413_032509.jsonl
data\evaluation\runs\graph_rag_gold_questions_v3_pilot27_strict_20260413_032509.summary.json
data\evaluation\runs\graph_rag_gold_questions_v3_pilot27_strict_20260413_032509_20260413_034111.csv
```

Причина выбора:

- поздний Graph RAG прогон;
- использует strict benchmark;
- показывает, что текущий Graph RAG уступил Hybrid RAG;
- полезен для обоснования отказа от Graph RAG в финальном runtime.

Ограничение:

- в summary есть `cli_error: 1`, поэтому при описании результата нужно честно указать, что прогон не идеально чистый.

## 4. Gold dataset / benchmark-вопросы

Эти файлы являются benchmark-основой эксперимента и должны переноситься.

| Файл | Назначение | Решение |
|---|---|---|
| `data\evaluation\questions_gold\gold_questions_v3_pilot27_strict.jsonl` | Основной strict benchmark из 27 вопросов. | Переносить обязательно. |
| `data\evaluation\questions_gold\gold_questions_v3_pilot27_strict.pretty.json` | Человекочитаемая pretty-версия benchmark. | Переносить. Удобно для проверки и диплома. |
| `data\evaluation\questions_gold\gold_questions_v3_pilot27_strict_README.md` | Подробное описание benchmark. | Переносить обязательно. |
| `data\evaluation\questions_gold\gold_questions_v2_pilot27.jsonl` | Более ранняя версия benchmark. | Переносить опционально как history. |
| `data\evaluation\questions_gold\gold_questions_v2_pilot27_strict_README.md` | README к старой версии. | Переносить опционально как history. |

Рекомендуемая политика:

- `v3 strict` - переносить в основной набор;
- `v2` - переносить только в подпапку `legacy/`, если нужна история развития benchmark.

## 5. Скрипты запуска экспериментов

Эти файлы отвечали за запуск архитектурных сравнений.

| Файл | Архитектура | Назначение | Решение |
|---|---|---|---|
| `scripts\eval_baseline.py` | Naive RAG | Запуск evaluation для baseline/naive RAG. | Переносить как original evidence. |
| `scripts\hybrid\eval_hybrid.py` | Hybrid RAG | Запуск Hybrid RAG evaluation. | Переносить. |
| `scripts\graph\eval_graph.py` | Graph RAG | Запуск Graph RAG evaluation. | Переносить. |
| `scripts\graph\build_chunk_graph.py` | Graph RAG | Построение графа связей между chunks. | Переносить, если переносится Graph RAG evidence. |

Важно: эти скрипты не нужно сразу подключать к runtime нового проекта. Их лучше хранить как оригинальные материалы эксперимента.

## 6. Скрипты анализа результатов

| Файл | Назначение | Решение |
|---|---|---|
| `scripts\analyze_baseline_run.py` | Постобработка JSONL-run в CSV/MD и расчет ошибок. | Переносить. |

Отдельного универсального `compare_*` скрипта в найденных кандидатах не подтверждено. Итоговое сравнение, вероятно, отражено в:

```text
reports\rag_compare_gold_questions_v3_pilot27.xlsx
```

## 7. Конфиги и prompts

| Файл | Назначение | Решение |
|---|---|---|
| `configs\prompts\rag_system.txt` | System prompt для RAG-ответов. | Переносить как historical config. |
| `configs\prompts\rag_force_citations.txt` | Prompt/инструкция на citations. | Переносить как historical config. |
| `pyproject.toml` | Зависимости старого проекта. | Не переносить как рабочий config; можно перенести только как reference, если нужно воспроизводить старый код. |
| `.env` | Локальные секреты и endpoints. | Не переносить. |

Рекомендация:

- prompts переносить;
- `.env` не переносить;
- `pyproject.toml` не смешивать с новым проектом, чтобы не сломать зависимости. Если нужен reference, копировать в `original_from_diplom_rag/pyproject.toml` только вручную после проверки.

## 8. Код реализаций RAG-архитектур

Если цель - сохранить эксперимент как воспроизводимый artifact, стоит перенести исходные реализации в `original_from_diplom_rag/`.

### Naive RAG

```text
src\rag\naive_rag\context.py
src\rag\naive_rag\generation.py
src\rag\naive_rag\ingestion.py
src\rag\naive_rag\pipeline.py
src\rag\naive_rag\retrieval.py
```

### Hybrid RAG

```text
src\rag\hybrid_rag\bm25.py
src\rag\hybrid_rag\fusion.py
src\rag\hybrid_rag\pipeline.py
src\rag\hybrid_rag\retrieval.py
src\rag\hybrid_rag\sparse_index.py
```

### Graph RAG

```text
src\rag\graph_rag\graph_store.py
src\rag\graph_rag\pipeline.py
src\rag\graph_rag\retrieval.py
```

### Общие модули, от которых зависел эксперимент

```text
src\rag\rag_settings.py
src\rag\common\citations.py
src\rag\common\embeddings.py
src\rag\common\llm.py
src\rag\common\logging.py
src\rag\common\prompts.py
src\rag\common\refusals.py
src\rag\common\text_utils.py
src\storage\source_links.py
```

### CLI-команды для запуска вариантов

```text
src\apps\cli\main.py
src\apps\cli\commands\ask.py
src\apps\cli\commands\search.py
src\apps\cli\commands\graph\ask_graph.py
src\apps\cli\commands\graph\search_graph.py
src\apps\cli\commands\hybrid\ask_hybrid.py
src\apps\cli\commands\hybrid\search_hybrid.py
```

Рекомендация:

- переносить в `original_from_diplom_rag/` как исторический код;
- не подключать напрямую к `src/` нового проекта;
- не перезаписывать одноименные новые модули.

## 9. Файлы, которые переносить не нужно

### 9.1 Секреты и локальное окружение

Не переносить:

```text
.env
.venv\
.git\
```

Причина:

- могут содержать токены, endpoints, ключи;
- не нужны для дипломного evidence;
- могут сломать новый проект или утечь в GitHub.

### 9.2 Python/cache/runtime мусор

Не переносить:

```text
__pycache__\
*.pyc
.pytest_cache\
```

Причина:

- генерируемый cache;
- не нужен для воспроизводимости;
- засоряет GitHub.

### 9.3 Qdrant storage, runtime sqlite, приватные logs

Не переносить:

```text
qdrant storage
runtime sqlite
private logs
data\manual_runs
```

Причина:

- могут быть тяжелыми;
- могут содержать локальные данные;
- не являются чистым экспериментальным отчетом.

### 9.4 Исходные PDF и processed corpus

По умолчанию не переносить:

```text
data\sources_raw\
data\processed\page_texts\
data\processed\chunks\
```

Причина:

- тяжелые файлы;
- потенциальные вопросы прав;
- новый проект уже имеет свою структуру corpus/runtime.

Исключение:

- для Graph RAG можно опционально перенести только компактные graph artifacts, если они нужны для воспроизводимости.

### 9.5 Большинство промежуточных runs

Не переносить все подряд:

```text
data\evaluation\runs\baseline_naive_rag_v1_*
data\evaluation\runs\baseline_naive_rag_v2_*
data\evaluation\runs\baseline_naive_rag_gold_questions_v2_*
data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27_20260404_*
data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_lexical_*
data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260412_*
data\evaluation\runs\graph_rag_gold_questions_v3_pilot27_strict_20260413_025113*
```

Причина:

- это промежуточные повторы;
- затрудняют чтение;
- достаточно selected final runs + summary.

Исключение:

- если нужно доказать эволюцию эксперимента, можно перенести их в `legacy_runs/`, но не смешивать с итоговыми.

## 10. Предлагаемая структура в новом проекте

Все переносимые файлы сначала складывать сюда:

```text
docs\experiments\rag_architecture_benchmark\original_from_diplom_rag\
```

С сохранением относительных путей из старого проекта:

```text
docs\experiments\rag_architecture_benchmark\
  audit\
    transfer_manifest.md
    candidate_files.csv
    content_matches.csv
  original_from_diplom_rag\
    README.md
    configs\
      prompts\
    data\
      evaluation\
        questions_gold\
        runs\
    reports\
    scripts\
      graph\
      hybrid\
    src\
      apps\
      rag\
      storage\
```

Почему так:

- не перезаписываются рабочие файлы нового проекта;
- понятно, что это архив из старого проекта;
- можно ссылаться на материалы в дипломе;
- позже можно вручную разобрать и интегрировать только нужные части.

## 11. Minimal recommended transfer set

Если нужен компактный перенос только для дипломного evidence:

```text
README.md
configs\prompts\rag_system.txt
configs\prompts\rag_force_citations.txt
data\evaluation\questions_gold\gold_questions_v3_pilot27_strict.jsonl
data\evaluation\questions_gold\gold_questions_v3_pilot27_strict.pretty.json
data\evaluation\questions_gold\gold_questions_v3_pilot27_strict_README.md
data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27_20260405_161404.jsonl
data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27_20260405_161404.summary.json
data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417.jsonl
data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417.summary.json
data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417_20260413_010445.csv
data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417_20260413_011918.csv
data\evaluation\runs\graph_rag_gold_questions_v3_pilot27_strict_20260413_032509.jsonl
data\evaluation\runs\graph_rag_gold_questions_v3_pilot27_strict_20260413_032509.summary.json
data\evaluation\runs\graph_rag_gold_questions_v3_pilot27_strict_20260413_032509_20260413_034111.csv
reports\rag_compare_gold_questions_v3_pilot27.xlsx
scripts\eval_baseline.py
scripts\hybrid\eval_hybrid.py
scripts\graph\eval_graph.py
scripts\graph\build_chunk_graph.py
scripts\analyze_baseline_run.py
```

## 12. Extended reproducibility transfer set

Если нужно сохранить больше кода для воспроизводимости старого эксперимента, дополнительно перенести:

```text
src\rag\naive_rag\context.py
src\rag\naive_rag\generation.py
src\rag\naive_rag\ingestion.py
src\rag\naive_rag\pipeline.py
src\rag\naive_rag\retrieval.py
src\rag\hybrid_rag\bm25.py
src\rag\hybrid_rag\fusion.py
src\rag\hybrid_rag\pipeline.py
src\rag\hybrid_rag\retrieval.py
src\rag\hybrid_rag\sparse_index.py
src\rag\graph_rag\graph_store.py
src\rag\graph_rag\pipeline.py
src\rag\graph_rag\retrieval.py
src\rag\common\citations.py
src\rag\common\embeddings.py
src\rag\common\llm.py
src\rag\common\logging.py
src\rag\common\prompts.py
src\rag\common\refusals.py
src\rag\common\text_utils.py
src\rag\rag_settings.py
src\storage\source_links.py
src\apps\cli\main.py
src\apps\cli\commands\ask.py
src\apps\cli\commands\search.py
src\apps\cli\commands\graph\ask_graph.py
src\apps\cli\commands\graph\search_graph.py
src\apps\cli\commands\hybrid\ask_hybrid.py
src\apps\cli\commands\hybrid\search_hybrid.py
```

## 13. Optional legacy/history files

Переносить только если нужно показать эволюцию benchmark:

```text
data\evaluation\questions_gold\gold_questions_v2_pilot27.jsonl
data\evaluation\questions_gold\gold_questions_v2_pilot27_strict_README.md
```

Переносить только если нужно показать ранние ошибки baseline:

```text
data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27.csv
data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27.jsonl
data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27.md
data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27.summary.json
```

## 14. PowerShell-команды для безопасного копирования

Не выполнять автоматически. Это команды-план.

### 14.1 Minimal transfer set

```powershell
$src_root = "C:\projects\diplom-rag"
$dst_root = "C:\projects\diplom-rag-oil-bot\docs\experiments\rag_architecture_benchmark\original_from_diplom_rag"

$files = @(
  "README.md",
  "configs\prompts\rag_system.txt",
  "configs\prompts\rag_force_citations.txt",
  "data\evaluation\questions_gold\gold_questions_v3_pilot27_strict.jsonl",
  "data\evaluation\questions_gold\gold_questions_v3_pilot27_strict.pretty.json",
  "data\evaluation\questions_gold\gold_questions_v3_pilot27_strict_README.md",
  "data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27_20260405_161404.jsonl",
  "data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27_20260405_161404.summary.json",
  "data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417.jsonl",
  "data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417.summary.json",
  "data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417_20260413_010445.csv",
  "data\evaluation\runs\hybrid_rag_gold_questions_v3_pilot27_bm25_20260413_004417_20260413_011918.csv",
  "data\evaluation\runs\graph_rag_gold_questions_v3_pilot27_strict_20260413_032509.jsonl",
  "data\evaluation\runs\graph_rag_gold_questions_v3_pilot27_strict_20260413_032509.summary.json",
  "data\evaluation\runs\graph_rag_gold_questions_v3_pilot27_strict_20260413_032509_20260413_034111.csv",
  "reports\rag_compare_gold_questions_v3_pilot27.xlsx",
  "scripts\eval_baseline.py",
  "scripts\hybrid\eval_hybrid.py",
  "scripts\graph\eval_graph.py",
  "scripts\graph\build_chunk_graph.py",
  "scripts\analyze_baseline_run.py"
)

foreach ($rel in $files) {
  $src = Join-Path $src_root $rel
  $dst = Join-Path $dst_root $rel
  if (-not (Test-Path -LiteralPath $src)) {
    Write-Warning "Missing source: $src"
    continue
  }
  if (Test-Path -LiteralPath $dst) {
    Write-Warning "Skip existing destination: $dst"
    continue
  }
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
  Copy-Item -LiteralPath $src -Destination $dst
}
```

### 14.2 Extended reproducibility set

```powershell
$src_root = "C:\projects\diplom-rag"
$dst_root = "C:\projects\diplom-rag-oil-bot\docs\experiments\rag_architecture_benchmark\original_from_diplom_rag"

$files = @(
  "src\rag\naive_rag\context.py",
  "src\rag\naive_rag\generation.py",
  "src\rag\naive_rag\ingestion.py",
  "src\rag\naive_rag\pipeline.py",
  "src\rag\naive_rag\retrieval.py",
  "src\rag\hybrid_rag\bm25.py",
  "src\rag\hybrid_rag\fusion.py",
  "src\rag\hybrid_rag\pipeline.py",
  "src\rag\hybrid_rag\retrieval.py",
  "src\rag\hybrid_rag\sparse_index.py",
  "src\rag\graph_rag\graph_store.py",
  "src\rag\graph_rag\pipeline.py",
  "src\rag\graph_rag\retrieval.py",
  "src\rag\common\citations.py",
  "src\rag\common\embeddings.py",
  "src\rag\common\llm.py",
  "src\rag\common\logging.py",
  "src\rag\common\prompts.py",
  "src\rag\common\refusals.py",
  "src\rag\common\text_utils.py",
  "src\rag\rag_settings.py",
  "src\storage\source_links.py",
  "src\apps\cli\main.py",
  "src\apps\cli\commands\ask.py",
  "src\apps\cli\commands\search.py",
  "src\apps\cli\commands\graph\ask_graph.py",
  "src\apps\cli\commands\graph\search_graph.py",
  "src\apps\cli\commands\hybrid\ask_hybrid.py",
  "src\apps\cli\commands\hybrid\search_hybrid.py"
)

foreach ($rel in $files) {
  $src = Join-Path $src_root $rel
  $dst = Join-Path $dst_root $rel
  if (-not (Test-Path -LiteralPath $src)) {
    Write-Warning "Missing source: $src"
    continue
  }
  if (Test-Path -LiteralPath $dst) {
    Write-Warning "Skip existing destination: $dst"
    continue
  }
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
  Copy-Item -LiteralPath $src -Destination $dst
}
```

### 14.3 Optional legacy benchmark history

```powershell
$src_root = "C:\projects\diplom-rag"
$dst_root = "C:\projects\diplom-rag-oil-bot\docs\experiments\rag_architecture_benchmark\original_from_diplom_rag"

$files = @(
  "data\evaluation\questions_gold\gold_questions_v2_pilot27.jsonl",
  "data\evaluation\questions_gold\gold_questions_v2_pilot27_strict_README.md",
  "data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27.csv",
  "data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27.jsonl",
  "data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27.md",
  "data\evaluation\runs\baseline_naive_rag_gold_questions_v3_pilot27.summary.json"
)

foreach ($rel in $files) {
  $src = Join-Path $src_root $rel
  $dst = Join-Path $dst_root $rel
  if (-not (Test-Path -LiteralPath $src)) {
    Write-Warning "Missing source: $src"
    continue
  }
  if (Test-Path -LiteralPath $dst) {
    Write-Warning "Skip existing destination: $dst"
    continue
  }
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
  Copy-Item -LiteralPath $src -Destination $dst
}
```

## 15. Что проверить перед фактическим копированием

Перед запуском copy-команд вручную:

```powershell
Test-Path "C:\projects\diplom-rag"
Test-Path "C:\projects\diplom-rag-oil-bot\docs\experiments\rag_architecture_benchmark"
```

После копирования:

```powershell
Get-ChildItem -Recurse "C:\projects\diplom-rag-oil-bot\docs\experiments\rag_architecture_benchmark\original_from_diplom_rag" | Measure-Object
git status --short
git add --dry-run .
```

В `git add --dry-run .` не должны появляться:

```text
.env
.venv
.git
__pycache__
*.pyc
qdrant storage
runtime sqlite
private logs
raw PDF
```

## 16. Рекомендация по GitHub

Для первого аккуратного переноса в GitHub лучше коммитить:

- этот `transfer_manifest.md`;
- audit CSV;
- minimal transfer set после ручного копирования;
- возможно selected source code из extended reproducibility set, если он нужен для объяснения архитектур.

Не коммитить:

- старый `.env`;
- старую `.venv`;
- старый `.git`;
- cache;
- raw PDF;
- qdrant/storage/runtime;
- все промежуточные runs без отбора.

## 17. Итоговое решение

Рекомендуемый подход:

1. Сначала перенести только minimal transfer set в `original_from_diplom_rag/`.
2. Проверить `git add --dry-run .`.
3. Если преподавателю нужна воспроизводимость кода Naive/Hybrid/Graph, отдельно перенести extended reproducibility set.
4. Не смешивать старые реализации со свежим `src/` нового проекта.
5. В дипломе использовать этот эксперимент как обоснование выбора Hybrid RAG для финального бота.
