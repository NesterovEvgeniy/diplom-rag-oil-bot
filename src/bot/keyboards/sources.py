from typing import Any

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from src.rag.citations.dedup import deduplicate_citations
from src.storage.page_map import resolve_page_label


MAX_SOURCE_BUTTONS = 3


def build_sources_keyboard(citations: list[Any] | None = None) -> InlineKeyboardMarkup | None:
    if not citations:
        return None

    citations = deduplicate_citations(
        list(citations),
        max_citations=MAX_SOURCE_BUTTONS,
    ).citations
    buttons: list[list[InlineKeyboardButton]] = []
    for citation in citations[:MAX_SOURCE_BUTTONS]:
        viewer_url = getattr(citation, "viewer_url", "")
        if not viewer_url:
            continue
        source_index = getattr(citation, "source_index", "")
        physical_page = getattr(citation, "page", "")
        page = resolve_page_label(
            getattr(citation, "source_filename", ""),
            physical_page,
            getattr(citation, "page_label", ""),
        )
        buttons.append(
            [
                InlineKeyboardButton(
                    text=f"Открыть источник [{source_index}] — стр. {page}",
                    url=viewer_url,
                )
            ]
        )

    if not buttons:
        return None
    return InlineKeyboardMarkup(inline_keyboard=buttons)


__all__ = ["MAX_SOURCE_BUTTONS", "build_sources_keyboard"]
