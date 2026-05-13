# Source Storage Pipeline Audit

Дата аудита: 2026-05-05.

## Scope

Этот документ фиксирует локальный preflight PDF / metadata / Yandex Object Storage / viewer pipeline без live-upload, ingestion, индексации, очистки Qdrant, запуска Telegram-бота или FastAPI viewer.

## Найденные файлы pipeline

- Исходные PDF experimental corpus: `data/sources_raw/experimental_corpus/`
- Source catalog: `data/source_catalog.json`
- Documents metadata: `data/metadata/documents.jsonl`
- Page maps: `data/page_maps/experimental_corpus_page_maps.json`
- Page-level тексты: `data/processed/page_texts/experimental_corpus/<doc_id>.jsonl`
- Chunks: `data/processed/chunks/experimental_corpus/<doc_id>.jsonl`
- Upload script: `scripts/upload_sources_to_storage.py`
- Preprocess script: `scripts/preprocess_sources.py`
- Ingestion script: `scripts/ingest_sources.py`
- Chunking script: `scripts/chunk_sources.py`
- Storage code: `src/storage/metadata_store.py`, `src/storage/object_storage.py`, `src/storage/page_map.py`, `src/storage/source_catalog.py`, `src/storage/viewer_links.py`
- Web viewer code: `src/web/app.py`, `src/web/routes/viewer.py`, `src/web/templates/viewer.html`

Отдельные пути `src/viewer/` и `src/apps/viewer/` не найдены. Viewer реализован внутри `src/web/`.

Файл `scripts/preprocess_pdf_pages.py` не найден. Page-level extraction реализован в `scripts/preprocess_sources.py`.

## Experimental PDF Sources

В `data/sources_raw/experimental_corpus/` найдены три PDF:

- `festi_aromatherapy_family_health_2017.pdf`
- `hill_doterra_essential_oils_chemistry.pdf`
- `nikolaevsky_aromatherapy_reference_2000.pdf`

Эти же три файла присутствуют в `data/source_catalog.json` с `source_filename`, `display_title`, `author`, `year`, `corpus_type`, `is_test_source`.

## Metadata

`data/metadata/documents.jsonl` содержит записи experimental corpus для всех трёх PDF.

Поля metadata:

- `doc_id`
- `source_filename`
- `display_title`
- `corpus_name`
- `sha256`
- `object_key`
- `page_count`
- `created_at`

Для experimental corpus зафиксированы `doc_id`:

- `c71923d8227752a5` для `festi_aromatherapy_family_health_2017.pdf`
- `765f8ae79a2136b7` для `hill_doterra_essential_oils_chemistry.pdf`
- `33c57af28918be92` для `nikolaevsky_aromatherapy_reference_2000.pdf`

`object_key` в metadata присутствует и не пустой для всех трёх PDF. Это подтверждает локальную согласованность metadata, но не подтверждает, что объекты реально доступны в Yandex Object Storage.

## Page Maps And Page Texts

Page map находится в:

```text
data/page_maps/experimental_corpus_page_maps.json
```

Он задаёт правила physical PDF page -> printed/display page label:

- Фести: physical page 6 -> printed page 5
- Хилл: physical page 10 -> printed page 1
- Николаевский: physical page 1 -> printed page 1

Page-level тексты находятся в:

```text
data/processed/page_texts/experimental_corpus/
```

Файлы названы по `doc_id`:

- `c71923d8227752a5.jsonl`
- `765f8ae79a2136b7.jsonl`
- `33c57af28918be92.jsonl`

## Viewer URL

Telegram source buttons должны использовать viewer URL по `doc_id` и physical PDF page:

```text
/viewer?doc_id=<doc_id>&page=<page>
```

Локальная функция `src/storage/viewer_links.py::build_viewer_url` строит URL вида:

```text
<SOURCE_VIEWER_BASE_URL>/viewer?doc_id=<doc_id>&page=<page>
```

В `src/web/routes/viewer.py` route `/viewer`:

- получает `doc_id` и `page`;
- ищет документ в `data/metadata/documents.jsonl`;
- проверяет диапазон страниц по `page_count`;
- требует непустой `object_key`;
- строит PDF endpoint `/viewer/pdf?doc_id=<doc_id>`.

Route `/viewer/pdf` получает PDF bytes через `ObjectStorageClient.get_object_bytes(document.object_key)`.

## Yandex Object Storage Configuration

В `.env.example` уже есть storage-переменные, которые реально используются `src/settings.py`:

- `S3_ENDPOINT`
- `S3_ACCESS_KEY`
- `S3_SECRET_KEY`
- `S3_REGION`
- `S3_BUCKET_SOURCES`
- `S3_PUBLIC_BASE_URL`
- `S3_FORCE_PATH_STYLE`
- `S3_PRESIGN_EXPIRES_SECONDS`
- `S3_SOURCES_PREFIX`
- `SOURCE_VIEWER_BASE_URL`

В запросе на аудит перечислены альтернативные имена: `S3_ENDPOINT_URL`, `STORAGE_ENDPOINT_URL`, `S3_BUCKET`, `STORAGE_BUCKET`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `PUBLIC_VIEWER_BASE_URL`. Они в `.env.example` не используются текущим `Settings`. Если потребуется унификация с внешней документацией, лучше отдельно решить, добавлять ли алиасы в settings или оставить текущую схему переменных.

`.env` с реальными секретами на этом шаге не изменялся.

## What Is Implemented

- PDF-only upload в S3-compatible storage через `scripts/upload_sources_to_storage.py`.
- Object key формируется как `sources/raw/<corpus_dir>/<sha256>/<filename>`.
- `doc_id` формируется как первые 16 символов SHA-256.
- Metadata сохраняется в `data/metadata/documents.jsonl`.
- Page extraction из PDF реализован в `scripts/preprocess_sources.py`.
- Page labels для experimental corpus берутся из `data/page_maps/experimental_corpus_page_maps.json`.
- Viewer route получает PDF из object storage по `object_key`.
- Source links строятся как `/viewer?doc_id=<doc_id>&page=<page>`.

## Not Live-Verified

- Фактическое наличие объектов в Yandex Object Storage по `object_key`.
- Корректность credentials и bucket permissions.
- Доступность `/viewer/pdf` при реальном запросе к S3.
- Публичная доступность viewer URL извне Telegram.
- End-to-end Telegram source button -> viewer -> PDF bytes.

## Risks

- Metadata может содержать `object_key`, но объект может отсутствовать в bucket.
- Viewer зависит от S3 credentials на runtime.
- `.env.example` использует текущие имена `S3_ENDPOINT`, `S3_BUCKET_SOURCES`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`; внешние инструкции с другими именами могут запутать запуск.
- `SOURCE_VIEWER_BASE_URL` должен быть публичным URL для Telegram, если бот используется вне локальной машины.
- Проверка storage без live-upload не доказывает сетевую доступность Yandex Object Storage.

## DOCX Handling

Конвертация DOCX -> PDF в текущем demo-runtime не реализована.

В `scripts/preprocess_sources.py` есть явное ограничение:

```text
docx page-level extraction is not implemented yet; convert docx to pdf before ingestion
```

Текущая версия pipeline поддерживает PDF как основной формат. DOCX должен быть предварительно конвертирован в PDF до ingestion/preprocessing. `.doc` не поддерживается. Это ограничение нужно указать в финальном README.

## C.2 Live Object Availability Check

Для безопасной live-проверки доступности PDF-объектов по существующим `object_key` добавлен диагностический скрипт:

```powershell
python -m scripts.check_storage_objects
```

Скрипт:

- читает `data/metadata/documents.jsonl`;
- берёт документы `experimental` corpus;
- проверяет, что `object_key` не пустой;
- проверяет наличие объекта через `ObjectStorageClient.object_exists`, который использует S3 `head_object`;
- при `--download-first-bytes 512` читает только первые байты через S3 Range GET и проверяет PDF-сигнатуру `%PDF`;
- не загружает PDF заново;
- не удаляет объекты;
- не меняет metadata;
- не печатает access key или secret key.

Для работы нужны реальные переменные Yandex Object Storage / S3-compatible storage в `.env`:

```text
S3_ENDPOINT
S3_ACCESS_KEY
S3_SECRET_KEY
S3_REGION
S3_BUCKET_SOURCES
S3_FORCE_PATH_STYLE
S3_SOURCES_PREFIX
```

Успешная проверка подтверждает, что текущие `object_key` из metadata реально доступны в bucket и что первые байты объектов похожи на PDF. Она не запускает viewer и не проверяет публичный Telegram URL end-to-end.

## C.3 Viewer Route Check

Локальная проверка FastAPI viewer routes:

```powershell
python -m scripts.smoke_test_viewer_routes
```

Smoke использует FastAPI `TestClient` без запуска внешнего сервера и проверяет:

- импорт `src.web.app`;
- `/health`;
- `/viewer?doc_id=<doc_id>&page=<page>` для валидного документа;
- наличие признаков viewer HTML;
- `/viewer/pdf?doc_id=<doc_id>`;
- `content-type: application/pdf`;
- PDF-сигнатуру `%PDF`;
- ошибки для `page=0`, страницы вне диапазона и неизвестного `doc_id`.

Маршруты viewer:

- `/viewer` - HTML-страница просмотра PDF по `doc_id` и physical page;
- `/viewer/pdf` - отдача PDF bytes через `ObjectStorageClient.get_object_bytes(document.object_key)`;
- `/health` - healthcheck FastAPI app.

Успешный smoke подтверждает локальную связку viewer route + metadata + `object_key` + получение PDF bytes из storage. Он не проверяет Telegram-кнопки, публичный tunnel, домен `SOURCE_VIEWER_BASE_URL` и доступность viewer извне.

Для ручного локального запуска сервера:

```powershell
python -m uvicorn src.web.app:app --host 127.0.0.1 --port 8000
```

## C.6 Android Inline PDF Behavior

На Android некоторые браузеры могут предлагать скачать PDF, если endpoint отдаёт PDF как `attachment` или без явного `content-disposition`.

Endpoint `/viewer/pdf?doc_id=<doc_id>` должен отдавать PDF как inline-документ:

```text
content-type: application/pdf
content-disposition: inline; filename="<safe_filename>.pdf"
x-content-type-options: nosniff
cache-control: no-store
```

`filename` должен быть безопасным: без путей, path traversal и спецсимволов. URL при этом не меняется:

```text
/viewer?doc_id=<doc_id>&page=<page>
/viewer/pdf?doc_id=<doc_id>
```

Это снижает вероятность download prompt на Android, но отдельные Android-браузеры всё равно могут показывать системное предложение в зависимости от настроек браузера, PDF viewer и политики загрузок устройства.
