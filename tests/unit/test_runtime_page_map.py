import json

from src.storage.page_map import PageMap, get_page_label


def test_page_map_converts_physical_page_to_printed_label(tmp_path):
    page_map_path = tmp_path / "page_maps.json"
    page_map_path.write_text(
        json.dumps(
            {
                "festi_aromatherapy_family_health_2017.pdf": {
                    "rules": [{"pdf_page_start": 6, "printed_page_start": 5}]
                },
                "hill_doterra_essential_oils_chemistry.pdf": {
                    "rules": [{"pdf_page_start": 10, "printed_page_start": 1}]
                },
            }
        ),
        encoding="utf-8",
    )
    page_map = PageMap.load(page_map_path)

    assert get_page_label("festi_aromatherapy_family_health_2017.pdf", 17, page_map) == "16"
    assert get_page_label("hill_doterra_essential_oils_chemistry.pdf", 10, page_map) == "1"


def test_page_map_uses_last_matching_rule_and_falls_back_to_physical_page(tmp_path):
    page_map_path = tmp_path / "page_maps.json"
    page_map_path.write_text(
        json.dumps(
            {
                "book.pdf": {
                    "rules": [
                        {"pdf_page_start": 1, "printed_page_start": 1},
                        {"pdf_page_start": 10, "printed_page_start": 100},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    page_map = PageMap.load(page_map_path)

    assert get_page_label("book.pdf", 12, page_map) == "102"
    assert get_page_label("book_without_rule.pdf", 12, page_map) == "12"
