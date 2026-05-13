from typing import Any

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from src.bot.keyboards.sources import build_sources_keyboard


FEEDBACK_PREFIX = "feedback"
FEEDBACK_USEFUL = "useful"
FEEDBACK_NOT_USEFUL = "not_useful"
MAX_CALLBACK_DATA_LENGTH = 64


def _feedback_callback_data(value: str, request_id: str) -> str:
    return f"{FEEDBACK_PREFIX}:{value}:{request_id}"


def build_feedback_keyboard(request_id: str) -> InlineKeyboardMarkup | None:
    if not request_id:
        return None

    useful_data = _feedback_callback_data(FEEDBACK_USEFUL, request_id)
    not_useful_data = _feedback_callback_data(FEEDBACK_NOT_USEFUL, request_id)
    if (
        len(useful_data) > MAX_CALLBACK_DATA_LENGTH
        or len(not_useful_data) > MAX_CALLBACK_DATA_LENGTH
    ):
        return None

    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="👍 Полезно", callback_data=useful_data),
                InlineKeyboardButton(text="👎 Не помогло", callback_data=not_useful_data),
            ]
        ]
    )


def parse_feedback_callback_data(callback_data: str) -> tuple[str, str] | None:
    if not isinstance(callback_data, str):
        return None
    parts = callback_data.split(":", maxsplit=2)
    if len(parts) != 3:
        return None
    prefix, value, request_id = parts
    if prefix != FEEDBACK_PREFIX:
        return None
    if value not in {FEEDBACK_USEFUL, FEEDBACK_NOT_USEFUL}:
        return None
    if not request_id:
        return None
    return request_id, value


def build_answer_keyboard(
    citations: list[Any] | None = None,
    request_id: str = "",
    answer_status: str = "success",
) -> InlineKeyboardMarkup | None:
    if answer_status != "success":
        return None

    rows: list[list[InlineKeyboardButton]] = []

    sources_keyboard = build_sources_keyboard(citations)
    if sources_keyboard is not None:
        rows.extend(sources_keyboard.inline_keyboard)

    feedback_keyboard = build_feedback_keyboard(request_id)
    if feedback_keyboard is not None:
        rows.extend(feedback_keyboard.inline_keyboard)

    if not rows:
        return None
    return InlineKeyboardMarkup(inline_keyboard=rows)


__all__ = [
    "FEEDBACK_NOT_USEFUL",
    "FEEDBACK_PREFIX",
    "FEEDBACK_USEFUL",
    "build_answer_keyboard",
    "build_feedback_keyboard",
    "parse_feedback_callback_data",
]
