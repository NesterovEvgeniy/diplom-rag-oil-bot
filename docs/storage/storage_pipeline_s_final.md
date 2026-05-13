# S. Final Storage / Yandex Object Storage / Admin Pipeline Checkpoint

## Purpose

Block S prepares the closed-corpus source storage and admin-only document pipeline for the diploma
project. The goal is to prove that source PDFs, metadata, processed chunks, viewer links, and future
Yandex Object Storage steps are documented and locally validated before any live upload or indexing.

This final checkpoint is report-only. It does not change production runtime logic, does not upload
files, does not call real Yandex/S3 APIs, does not write Qdrant, and does not run ingestion,
indexing, full evaluation, or Telegram.

## S.1 Storage / Admin Pipeline Audit

S.1 mapped the existing local storage and admin pipeline:

- source directories under `data/sources_raw`;
- processed page texts and chunks under `data/processed`;
- document metadata in `data/metadata/documents.jsonl`;
- viewer routing through `src/web/routes/viewer.py`;
- storage helpers and scripts for object storage, metadata, source catalog, page maps, and viewer links;
- admin pipeline entrypoints for preprocess, upload, chunk, and index steps.

S.1 found 4 source PDFs in metadata: 3 experimental runtime PDFs plus 1 test source PDF. It also
found 2515 total processed chunks, where the selected experimental runtime corpus remains 2513
chunks.

## S.2 Dry-Run Storage Readiness

S.2 added a read-only consistency check for local metadata and processed artifacts. It verified that:

- `documents.jsonl` exists and contains 4 documents;
- all 4 documents have non-empty `object_key`;
- all 4 source files are present locally;
- all 4 local checksums match metadata;
- experimental page texts and chunks are present;
- chunks reference known documents and contain page/object metadata;
- sample viewer URLs can be built as `/viewer?doc_id=<doc_id>&page=<physical_pdf_page>`.

Current status:

```text
storage_readiness_status = passed
documents_count = 4
source_files_found = 4
source_files_missing = 0
checksum_mismatch_count = 0
total_chunks_checked = 2515
```

## S.3 Dry-Run Upload Plan

S.3 prepared a no-write upload plan for future Yandex Object Storage use. It maps each local PDF to
its expected `object_key`, checks local SHA-256 against metadata, verifies object-key uniqueness, and
records storage config key presence with secret-like values redacted.

The plan confirmed:

```text
upload_plan_status = passed
planned_upload_count = 4
api_calls_made = false
upload_executed = false
documents_modified = false
```

No bucket was contacted and no object was uploaded.

## S.4 Mock Storage Validation

S.4 validated upload/check helpers against an in-memory fake storage client. It exercised the helper
paths without creating a boto3 client and without any real network/API call.

The mock smoke proved that:

- `upload_source_pdf()` can write PDF bytes to a storage-like client;
- the generated/preserved `object_key` is used consistently;
- object existence checks can detect present and missing objects;
- checksum mismatch detection works against corrupted fake bytes;
- generated output does not contain secret-like test values.

Current status:

```text
mock_validation_status = passed
api_calls_made = false
real_upload_executed = false
```

## S.5 Admin Pipeline Dry-Run Plan

S.5 prepared the future admin pipeline runbook as a report-only plan. It defines 11 ordered steps
from source discovery to Telegram manual smoke and separates read-only/dry-run steps from future
write steps.

Current status:

```text
admin_pipeline_plan_status = prepared
planned_steps_count = 11
read_only_steps_count = 4
dry_run_steps_count = 1
future_write_steps_count = 6
write_steps_count = 6
missing_scripts = []
```

Future write steps are explicitly marked as requiring manual approval.

## Source PDFs, Documents, And Chunks

Current metadata and local source files contain 4 documents:

```text
test_aroma_source.pdf
festi_aromatherapy_family_health_2017.pdf
hill_doterra_essential_oils_chemistry.pdf
nikolaevsky_aromatherapy_reference_2000.pdf
```

The active experimental runtime corpus contains 3 PDFs:

```text
festi_aromatherapy_family_health_2017.pdf
hill_doterra_essential_oils_chemistry.pdf
nikolaevsky_aromatherapy_reference_2000.pdf
```

Chunk counts:

```text
experimental_runtime_chunks = 2513
total_chunks_checked = 2515
```

The `2515` total includes the test source. Runtime still uses the selected experimental collection
and was not changed by block S.

## documents.jsonl

`data/metadata/documents.jsonl` is the local document registry for source identity and viewer
resolution. Each record stores:

- `doc_id`;
- `source_filename`;
- `display_title`;
- `corpus_name`;
- `sha256`;
- `object_key`;
- `page_count`;
- `created_at`.

The viewer and storage readiness checks use this file to resolve a `doc_id` to source metadata,
including the storage `object_key` and valid page count. Block S did not modify `documents.jsonl`.

## object_key

`object_key` is the storage-side path for a source PDF. Current keys follow the intended raw source
layout, for example:

```text
sources/raw/<corpus>/<sha256>/<filename.pdf>
```

It is used as the bridge between local metadata and future Yandex Object Storage objects. S.2 and
S.3 verified that every document has a non-empty unique `object_key`, and S.4 proved the helper
logic can preserve and check it in mock storage.

Block S did not verify live remote object existence. That remains a future approved check.

## Viewer Linkage

Viewer links use physical PDF pages:

```text
/viewer?doc_id=<doc_id>&page=<physical_pdf_page>
```

The current flow is:

1. citations carry document/page/chunk metadata;
2. source buttons build viewer URLs with `doc_id` and physical `page`;
3. `/viewer` loads document metadata from `data/metadata/documents.jsonl`;
4. the route validates the physical page against `page_count`;
5. `/viewer/pdf?doc_id=<doc_id>` fetches PDF bytes through `ObjectStorageClient` using
   `document.object_key`;
6. `page_label` is display metadata, while `page` is the physical PDF page in the URL.

S.1 found no local PDF fallback in the viewer route, so live viewer PDF loading depends on object
storage availability when that path is used.

## Existing Storage / Yandex / S3 Scripts

Existing storage/admin scripts detected across block S:

```text
scripts/ingest_sources.py
scripts/preprocess_sources.py
scripts/upload_sources_to_storage.py
scripts/check_storage_objects.py
scripts/chunk_sources.py
scripts/index_chunks.py
scripts/check_storage_readiness_s2.py
scripts/prepare_storage_upload_plan_s3.py
scripts/smoke_test_storage_mock_s4.py
scripts/prepare_admin_pipeline_plan_s5.py
```

Related smoke scripts detected by S.5:

```text
scripts/smoke_test_experimental_retrieval.py
scripts/smoke_test_experimental_rag.py
scripts/smoke_test_experimental_viewer.py
scripts/smoke_test_telegram_layer.py
scripts/smoke_test_experimental_telegram_layer.py
scripts/smoke_test_viewer_routes.py
```

Related storage modules:

```text
src/storage/object_storage.py
src/storage/metadata_store.py
src/storage/source_catalog.py
src/storage/viewer_links.py
src/storage/page_map.py
src/web/routes/viewer.py
```

## Steps Requiring Separate Manual Approval

The following future steps must not be run without separate manual approval:

- `s5_03_storage_upload_check`;
- `s5_04_preprocessing_page_texts`;
- `s5_05_chunking`;
- `s5_06_embeddings`;
- `s5_07_qdrant_indexing`;
- `s5_11_telegram_manual_smoke`.

These include Yandex/S3 upload/check in write or live mode, preprocessing, chunking, embedding
generation, Qdrant indexing, and Telegram manual smoke.

## What Was Not Changed

- `.env` was not changed.
- No Yandex/S3 upload was executed.
- No real Yandex/S3 API call was made.
- Qdrant was not changed and no Qdrant write was executed.
- Ingestion/indexing was not run.
- Full evaluation was not run.
- Telegram was not launched.
- Production runtime logic was not changed.
- Retrieval/reranking was not changed.
- P.10 reranker was not implemented.
- Selected models were not changed.
- Answer generation prompt was not changed.
- Strict guard was not changed.
- Medical disclaimer was not changed.
- User-facing answer text was not changed.
- Secrets, API keys and tokens were not logged.

## Remaining Limitations

- Local checks do not prove that remote objects exist in Yandex Object Storage.
- Local checks do not validate live credentials, bucket permissions, endpoint settings, or public URL
  behavior.
- The viewer PDF route depends on `object_key` and object storage availability; no local fallback was
  detected in the audited route.
- Future write steps still need explicit approval and should be executed one at a time.
- The test source is included in total storage checks, while the selected runtime corpus remains the
  3 experimental PDFs.
- Block S does not change or re-evaluate answer quality, retrieval quality, or runtime behavior.

## Verification Commands

Run only safe read-only/report tests unless a future step receives explicit approval:

```powershell
python -m pytest tests/unit/test_storage_pipeline_s1.py tests/unit/test_storage_readiness_s2.py tests/unit/test_storage_upload_plan_s3.py tests/unit/test_storage_mock_s4.py tests/unit/test_admin_pipeline_plan_s5.py tests/unit/test_storage_pipeline_s_final.py
```

Optional report-only checks:

```powershell
python -m scripts.check_storage_readiness_s2
python -m scripts.prepare_storage_upload_plan_s3
python -m scripts.smoke_test_storage_mock_s4
python -m scripts.prepare_admin_pipeline_plan_s5
```

Do not run live upload, ingestion/indexing, Qdrant write, full evaluation, or Telegram commands
without separate approval.

## Diploma Description

In the diploma, block S can be described as the storage and admin pipeline readiness stage for a
closed-corpus RAG system. The project uses `documents.jsonl` as the source registry and `object_key`
as the stable link between local metadata, future Yandex Object Storage objects, and the PDF viewer.
The implemented checks validate local source integrity, checksum consistency, chunk metadata,
viewer URL construction, and the planned admin pipeline boundaries. All validations in block S were
performed in read-only, dry-run, or mock mode, so the production RAG runtime and Qdrant collection
were not modified.

Final status:

```text
block = s_storage_yandex_admin_pipeline
status = completed_dry_run_only
```
