from aiogram import Router
from aiogram.filters import CommandStart
from aiogram.types import Message

from src.bot.messages import START_MESSAGE


router = Router()


@router.message(CommandStart())
async def handle_start(message: Message) -> None:
    await message.answer(START_MESSAGE)


__all__ = ["handle_start", "router"]
