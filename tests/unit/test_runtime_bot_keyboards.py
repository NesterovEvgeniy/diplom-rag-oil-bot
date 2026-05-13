from src.bot.keyboards.sources import build_sources_keyboard
from src.schemas import Citation


def test_source_keyboard_text_uses_page_label_but_url_uses_physical_page():
    citation = Citation(
        source_index=1,
        doc_id="doc-1",
        source_filename="book.pdf",
        display_title="Book",
        page=17,
        page_label="16",
        viewer_url="https://viewer.example/viewer?doc_id=doc-1&page=17",
    )

    keyboard = build_sources_keyboard([citation])

    assert keyboard is not None
    button = keyboard.inline_keyboard[0][0]
    assert "[1]" in button.text
    assert "16" in button.text
    assert button.url.endswith("page=17")
