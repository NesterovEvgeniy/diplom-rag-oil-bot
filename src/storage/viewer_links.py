from urllib.parse import urlencode

from src.schemas import SourceLink
from src.settings import get_settings
from src.storage.page_map import resolve_page_label
from src.storage.source_catalog import get_display_title


def _validate_doc_id(doc_id: str) -> None:
    if not doc_id:
        raise ValueError("doc_id must not be empty")
    if doc_id.startswith(("http:", "https:")):
        raise ValueError("doc_id must not be a URL")
    if "://" in doc_id or "/" in doc_id or "\\" in doc_id or ".." in doc_id:
        raise ValueError("doc_id contains unsafe characters")


def _validate_page(page: int) -> None:
    if not isinstance(page, int):
        raise ValueError("page must be an integer")
    if page < 1:
        raise ValueError("page must be greater than or equal to 1")


def build_viewer_url(
    doc_id: str,
    page: int,
    base_url: str | None = None,
) -> str:
    _validate_doc_id(doc_id)
    _validate_page(page)
    resolved_base_url = base_url if base_url is not None else get_settings().source_viewer_base_url
    query = urlencode({"doc_id": doc_id, "page": page})
    return f"{resolved_base_url.rstrip('/')}/viewer?{query}"


def build_source_link(
    doc_id: str,
    source_filename: str,
    page: int,
    base_url: str | None = None,
    display_title: str | None = None,
    corpus_name: str = "",
    chunk_id: str = "",
    object_key: str = "",
    page_label: str = "",
) -> SourceLink:
    viewer_url = build_viewer_url(doc_id=doc_id, page=page, base_url=base_url)
    return SourceLink(
        doc_id=doc_id,
        source_filename=source_filename,
        display_title=(
            display_title
            if display_title is not None
            else get_display_title(source_filename)
        ),
        corpus_name=corpus_name,
        page=page,
        page_label=resolve_page_label(source_filename, page, page_label),
        chunk_id=chunk_id,
        object_key=object_key,
        viewer_url=viewer_url,
    )


__all__ = ["build_viewer_url", "build_source_link"]
