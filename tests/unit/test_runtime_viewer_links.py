from urllib.parse import parse_qs, urlparse

import pytest

from src.storage.viewer_links import build_source_link, build_viewer_url


def test_viewer_link_keeps_physical_page_in_url_and_display_page_label():
    source = build_source_link(
        doc_id="doc-1",
        source_filename="book.pdf",
        page=10,
        page_label="1",
        display_title="Русское название",
        base_url="https://viewer.example",
    )

    parsed = urlparse(source.viewer_url)
    query = parse_qs(parsed.query)

    assert source.page == 10
    assert source.page_label == "1"
    assert source.display_title == "Русское название"
    assert query["doc_id"] == ["doc-1"]
    assert query["page"] == ["10"]


def test_viewer_url_rejects_unsafe_doc_id():
    with pytest.raises(ValueError):
        build_viewer_url("../secret", 1, base_url="https://viewer.example")
