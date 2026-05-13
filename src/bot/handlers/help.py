from aiogram import Router
from aiogram.filters import Command
from aiogram.types import Message

from src.bot.messages import HELP_MESSAGE


router = Router()


@router.message(Command("help"))
async def handle_help(message: Message) -> None:
    await message.answer(HELP_MESSAGE)


__all__ = ["handle_help", "router"]
