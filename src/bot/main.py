import asyncio

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties

from src.bot.handlers import feedback
from src.bot.handlers import help as help_handler
from src.bot.handlers import question, start
from src.settings import get_settings


def create_dispatcher() -> Dispatcher:
    dispatcher = Dispatcher()
    dispatcher.include_router(start.router)
    dispatcher.include_router(help_handler.router)
    dispatcher.include_router(feedback.router)
    dispatcher.include_router(question.router)
    return dispatcher


def create_bot(token: str | None = None) -> Bot:
    settings = get_settings()
    resolved_token = token if token is not None else settings.telegram_bot_token
    return Bot(
        token=resolved_token,
        default=DefaultBotProperties(parse_mode=settings.telegram_parse_mode),
    )


async def run_bot() -> None:
    settings = get_settings()
    bot = create_bot(settings.telegram_bot_token)
    dispatcher = create_dispatcher()
    await dispatcher.start_polling(bot)


def main() -> None:
    settings = get_settings()
    if not settings.telegram_bot_token:
        print("telegram bot token is not configured")
        return
    asyncio.run(run_bot())


if __name__ == "__main__":
    main()


__all__ = ["create_bot", "create_dispatcher", "main", "run_bot"]
