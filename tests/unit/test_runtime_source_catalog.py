import json

from src.storage.source_catalog import get_display_title, load_source_catalog


def test_source_catalog_returns_russian_display_title(tmp_path):
    catalog_path = tmp_path / "source_catalog.json"
    catalog_path.write_text(
        json.dumps(
            [
                {
                    "source_filename": "doterra_efirnye_masla_i_deti.pdf",
                    "display_title": "doTERRA. Эфирные масла и дети",
                    "author": None,
                    "year": None,
                    "corpus_type": "real_extended",
                    "is_test_source": False,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    entries = load_source_catalog(catalog_path)

    assert len(entries) == 1
    assert (
        get_display_title("doterra_efirnye_masla_i_deti.pdf", catalog_path)
        == "doTERRA. Эфирные масла и дети"
    )


def test_source_catalog_falls_back_to_filename_for_unknown_source(tmp_path):
    catalog_path = tmp_path / "source_catalog.json"
    catalog_path.write_text("[]", encoding="utf-8")

    assert get_display_title("unknown_book.pdf", catalog_path) == "unknown_book.pdf"
