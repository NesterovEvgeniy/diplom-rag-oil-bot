import re
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates

from src.storage.metadata_store import MetadataStore
from src.storage.object_storage import ObjectStorageClient
from src.storage.page_map import resolve_page_label
from src.storage.source_catalog import get_display_title


router = APIRouter()
templates = Jinja2Templates(directory="src/web/templates")
LOCAL_SOURCES_ROOT = Path("data/sources_raw")


def get_metadata_store() -> MetadataStore:
    return MetadataStore()


def get_object_storage_client() -> ObjectStorageClient:
    return ObjectStorageClient()


def _validate_viewer_doc_id(doc_id: str) -> None:
    if not doc_id:
        raise ValueError("doc_id must not be empty")
    if doc_id.startswith(("http:", "https:")):
        raise ValueError("doc_id must not be a URL")
    if "://" in doc_id or "/" in doc_id or "\\" in doc_id or ".." in doc_id:
        raise ValueError("doc_id contains unsafe characters")


def _get_document_or_404(doc_id: str, metadata_store: MetadataStore):
    try:
        _validate_viewer_doc_id(doc_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid doc_id") from exc

    document = metadata_store.get_document(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    return document


def _safe_pdf_filename(source_filename: str, doc_id: str) -> str:
    candidate = Path(source_filename or "").name or f"{doc_id}.pdf"
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate).strip("._")
    if not safe_name:
        safe_name = f"{doc_id}.pdf"
    if not safe_name.lower().endswith(".pdf"):
        safe_name = f"{safe_name}.pdf"
    return safe_name


def _fallback_display_title(source_filename: str) -> str:
    stem = Path(source_filename or "").stem
    return re.sub(r"\s+", " ", stem.replace("_", " ")).strip() or source_filename


def resolve_viewer_display_title(source_filename: str, metadata_display_title: str = "") -> str:
    catalog_title = get_display_title(source_filename)
    if catalog_title and catalog_title != source_filename:
        return catalog_title
    if metadata_display_title:
        return metadata_display_title
    return _fallback_display_title(source_filename)


def _corpus_source_dir(corpus_name: str) -> str:
    normalized = (corpus_name or "").strip().lower()
    if not normalized:
        return ""
    return normalized if normalized.endswith("_corpus") else f"{normalized}_corpus"


def find_local_pdf_path(document, sources_root: Path | None = None) -> Path | None:
    safe_filename = Path(document.source_filename or "").name
    if not safe_filename:
        return None

    root = Path(sources_root) if sources_root is not None else LOCAL_SOURCES_ROOT
    candidates: list[Path] = []
    corpus_dir = _corpus_source_dir(document.corpus_name)
    if corpus_dir:
        candidates.append(root / corpus_dir / safe_filename)
    candidates.extend(
        [
            root / safe_filename,
            root / "experimental_corpus" / safe_filename,
            root / "extended_corpus" / safe_filename,
            root / "test_corpus" / safe_filename,
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


@router.get("/viewer", response_class=HTMLResponse)
def viewer_page(
    request: Request,
    doc_id: str = Query(...),
    page: int = Query(...),
    metadata_store: MetadataStore = Depends(get_metadata_store),
) -> HTMLResponse:
    if page < 1:
        raise HTTPException(status_code=400, detail="invalid page")

    document = _get_document_or_404(doc_id, metadata_store)

    if document.page_count > 0 and page > document.page_count:
        raise HTTPException(status_code=400, detail="page is out of range")

    local_pdf_path = find_local_pdf_path(document)
    if not document.object_key and local_pdf_path is None:
        raise HTTPException(status_code=404, detail="document object is missing")

    display_title = resolve_viewer_display_title(
        document.source_filename,
        document.display_title,
    )
    page_label = resolve_page_label(document.source_filename, page)
    pdf_url = f"/viewer/pdf?doc_id={doc_id}"
    pdf_fallback_url = f"{pdf_url}#page={page}&zoom=page-width"
    prev_page = page - 1 if page > 1 else None
    next_page = page + 1 if not document.page_count or page < document.page_count else None
    prev_viewer_url = f"/viewer?doc_id={doc_id}&page={prev_page}" if prev_page is not None else ""
    next_viewer_url = f"/viewer?doc_id={doc_id}&page={next_page}" if next_page is not None else ""

    return templates.TemplateResponse(
        request,
        "viewer.html",
        context={
            "request": request,
            "document": document,
            "doc_id": doc_id,
            "page": page,
            "pdf_url": pdf_url,
            "pdf_fallback_url": pdf_fallback_url,
            "source_filename": document.source_filename,
            "display_title": display_title,
            "page_count": document.page_count,
            "page_label": page_label,
            "prev_page": prev_page,
            "next_page": next_page,
            "prev_viewer_url": prev_viewer_url,
            "next_viewer_url": next_viewer_url,
        },
    )


@router.get("/viewer/pdf")
def viewer_pdf(
    doc_id: str = Query(...),
    metadata_store: MetadataStore = Depends(get_metadata_store),
    storage_client: ObjectStorageClient = Depends(get_object_storage_client),
) -> Response:
    document = _get_document_or_404(doc_id, metadata_store)
    local_pdf_path = find_local_pdf_path(document)
    if not document.object_key and local_pdf_path is None:
        raise HTTPException(status_code=404, detail="document object is missing")

    if document.object_key:
        try:
            pdf_bytes = storage_client.get_object_bytes(document.object_key)
        except Exception:
            if local_pdf_path is None:
                raise HTTPException(status_code=404, detail="document object is unavailable")
        else:
            return _pdf_response(pdf_bytes, document.source_filename, doc_id)

    if local_pdf_path is None:
        raise HTTPException(status_code=404, detail="document object is unavailable")
    return _pdf_response(local_pdf_path.read_bytes(), document.source_filename, doc_id)


def _pdf_response(pdf_bytes: bytes, source_filename: str, doc_id: str) -> Response:
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "content-disposition": (
                f'inline; filename="{_safe_pdf_filename(source_filename, doc_id)}"'
            ),
            "cache-control": "no-store",
            "x-content-type-options": "nosniff",
        },
    )


__all__ = [
    "router",
    "get_metadata_store",
    "get_object_storage_client",
    "find_local_pdf_path",
    "resolve_viewer_display_title",
]
