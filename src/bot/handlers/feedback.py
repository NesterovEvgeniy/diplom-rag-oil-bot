from aiogram import F, Router
from aiogram.types import CallbackQuery

from src.bot.keyboards.feedback import (
    FEEDBACK_NOT_USEFUL,
    FEEDBACK_PREFIX,
    FEEDBACK_USEFUL,
    parse_feedback_callback_data,
)
from src.observability.runtime_db import RuntimeDB
from src.schemas import UserFeedback
from src.settings import get_settings


FEEDBACK_SAVE_ERROR_MESSAGE = "Не удалось сохранить оценку."
FEEDBACK_USEFUL_MESSAGE = "Спасибо за оценку: полезно."
FEEDBACK_NOT_USEFUL_MESSAGE = "Спасибо за оценку: не полезно."

router = Router()


def create_runtime_db():
    try:
        return RuntimeDB(get_settings().sqlite_db_path)
    except Exception:
        return None


def save_feedback_result(
    *,
    runtime_db,
    request_id: str,
    value: str,
    telegram_user_id: int | None = None,
    chat_id: int | None = None,
) -> bool:
    if runtime_db is None:
        return False
    try:
        runtime_db.save_feedback(
            UserFeedback(
                request_id=request_id,
                telegram_user_id=telegram_user_id,
                chat_id=chat_id,
                feedback=value,
            )
        )
    except Exception:
        return False
    return True


@router.callback_query(F.data.startswith(f"{FEEDBACK_PREFIX}:"))
async def handle_feedback(callback: CallbackQuery) -> None:
    parsed = parse_feedback_callback_data(callback.data or "")
    if parsed is None:
        await callback.answer(FEEDBACK_SAVE_ERROR_MESSAGE, show_alert=False)
        return

    request_id, value = parsed
    telegram_user_id = getattr(getattr(callback, "from_user", None), "id", None)
    chat_id = getattr(getattr(getattr(callback, "message", None), "chat", None), "id", None)
    saved = save_feedback_result(
        runtime_db=create_runtime_db(),
        request_id=request_id,
        value=value,
        telegram_user_id=telegram_user_id,
        chat_id=chat_id,
    )
    if not saved:
        await callback.answer(FEEDBACK_SAVE_ERROR_MESSAGE, show_alert=False)
        return

    if value == FEEDBACK_USEFUL:
        await callback.answer(FEEDBACK_USEFUL_MESSAGE, show_alert=False)
    elif value == FEEDBACK_NOT_USEFUL:
        await callback.answer(FEEDBACK_NOT_USEFUL_MESSAGE, show_alert=False)
    else:
        await callback.answer(FEEDBACK_SAVE_ERROR_MESSAGE, show_alert=False)


__all__ = [
    "FEEDBACK_NOT_USEFUL_MESSAGE",
    "FEEDBACK_SAVE_ERROR_MESSAGE",
    "FEEDBACK_USEFUL_MESSAGE",
    "create_runtime_db",
    "handle_feedback",
    "router",
    "save_feedback_result",
]
