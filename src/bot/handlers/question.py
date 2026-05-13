from dataclasses import dataclass
from time import perf_counter

from aiogram import F, Router
from aiogram.types import Message

from src.bot.formatters import format_rag_answer_for_telegram, normalize_refusal_rag_answer
from src.bot.keyboards.feedback import build_answer_keyboard
from src.bot.messages import ERROR_MESSAGE, HELP_MESSAGE
from src.observability.request_logging import build_request_log
from src.observability.request_id import generate_request_id
from src.observability.runtime_db import RuntimeDB
from src.rag.service import RagService
from src.schemas import RagAnswer
from src.settings import get_settings


router = Router()


@dataclass
class QuestionResponseResult:
    text: str
    keyboard: object | None = None
    request_id: str = ""
    answer_status: str = ""


def split_telegram_message(text: str, max_chars: int = 3900) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not text:
        return [""]
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    current = ""
    paragraphs = text.splitlines(keepends=True)
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                parts.append(current)
                current = ""
            for start in range(0, len(paragraph), max_chars):
                parts.append(paragraph[start : start + max_chars])
            continue

        if len(current) + len(paragraph) <= max_chars:
            current += paragraph
        else:
            if current:
                parts.append(current)
            current = paragraph

    if current:
        parts.append(current)
    return parts or [""]


def create_rag_service() -> RagService:
    settings = get_settings()
    corpus_name = settings.rag_default_corpus or None
    return RagService(corpus_name=corpus_name)


def log_question_result(
    *,
    runtime_db,
    request_id: str,
    question: str,
    rag_result,
    answer: RagAnswer,
    original_question: str | None = None,
    telegram_user_id: int | None = None,
    chat_id: int | None = None,
    started_at: float | None = None,
    error: BaseException | None = None,
) -> None:
    if runtime_db is None:
        return
    try:
        runtime_db.save_request_log(
            build_request_log(
                request_id=request_id,
                original_question=original_question if original_question is not None else question,
                normalized_question=question,
                rag_result=rag_result,
                answer=answer,
                telegram_user_id=telegram_user_id,
                chat_id=chat_id,
                started_at=started_at,
                error=error,
            )
        )
    except Exception:
        return


async def build_question_response_result(
    question: str,
    service=None,
    runtime_db=None,
    telegram_user_id: int | None = None,
    chat_id: int | None = None,
) -> QuestionResponseResult:
    if not isinstance(question, str):
        return QuestionResponseResult(text=ERROR_MESSAGE, keyboard=None)
    original_question = question
    normalized_question = question.strip()
    if not normalized_question:
        return QuestionResponseResult(text=HELP_MESSAGE, keyboard=None)

    request_id = generate_request_id()
    resolved_service = service if service is not None else create_rag_service()
    started_at = perf_counter()
    try:
        result = resolved_service.answer_question(normalized_question)
    except Exception as exc:
        error_answer = RagAnswer(status="error", answer=ERROR_MESSAGE, citations=[])
        log_question_result(
            runtime_db=runtime_db,
            request_id=request_id,
            question=normalized_question,
            rag_result=None,
            answer=error_answer,
            original_question=original_question,
            telegram_user_id=telegram_user_id,
            chat_id=chat_id,
            started_at=started_at,
            error=exc,
        )
        return QuestionResponseResult(
            text=ERROR_MESSAGE,
            keyboard=None,
            request_id=request_id,
            answer_status="error",
        )

    answer = normalize_refusal_rag_answer(result.answer)
    if answer.status == "success":
        text = format_rag_answer_for_telegram(answer)
        keyboard = build_answer_keyboard(
            answer.citations,
            request_id=request_id,
            answer_status=answer.status,
        )
    elif answer.status in {"no_answer", "clarification_required", "out_of_scope", "unsupported"}:
        text = format_rag_answer_for_telegram(answer)
        keyboard = None
    elif answer.status == "error":
        text = format_rag_answer_for_telegram(answer)
        keyboard = None
    else:
        text = ERROR_MESSAGE
        keyboard = None

    log_question_result(
        runtime_db=runtime_db,
        request_id=request_id,
        question=normalized_question,
        rag_result=result,
        answer=answer,
        original_question=original_question,
        telegram_user_id=telegram_user_id,
        chat_id=chat_id,
        started_at=started_at,
    )
    return QuestionResponseResult(
        text=text,
        keyboard=keyboard,
        request_id=request_id,
        answer_status=answer.status,
    )


async def build_question_response(
    question: str,
    service=None,
) -> tuple[str, object | None]:
    result = await build_question_response_result(question, service=service, runtime_db=None)
    return result.text, result.keyboard


def create_runtime_db():
    try:
        return RuntimeDB(get_settings().sqlite_db_path)
    except Exception:
        return None


@router.message(F.text)
async def handle_question(message: Message) -> None:
    text = message.text or ""
    if text.startswith("/"):
        return

    result = await build_question_response_result(
        text,
        runtime_db=create_runtime_db(),
        telegram_user_id=message.from_user.id if message.from_user else None,
        chat_id=message.chat.id if message.chat else None,
    )
    parts = split_telegram_message(result.text)
    for index, part in enumerate(parts):
        reply_markup = result.keyboard if index == len(parts) - 1 else None
        await message.answer(part, reply_markup=reply_markup)


__all__ = [
    "build_question_response",
    "build_question_response_result",
    "create_rag_service",
    "create_runtime_db",
    "handle_question",
    "log_question_result",
    "QuestionResponseResult",
    "router",
    "split_telegram_message",
]
