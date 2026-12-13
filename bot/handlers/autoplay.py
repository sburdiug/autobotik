from aiogram import Router
from aiogram.filters import Command
from aiogram.types import Message

from bot.autoplay import DryAutoplay
from bot.services import BotServices


def create_router(svc: BotServices, autoplay: DryAutoplay) -> Router:
    router = Router()

    @router.message(Command("autoplay_test_on"))
    async def start_test(message: Message) -> None:
        user = await svc.require_ready_message_user(message, require_channel_allowed=True)
        if user is None:
            return
        await autoplay.start(user)
        await message.answer("Тестовый автоплей запущен. Бот оценивает окна, не отправляя реплики в Twitch.")

    @router.message(Command("autoplay_on"))
    async def start_active(message: Message) -> None:
        user = await svc.require_ready_message_user(message, require_channel_allowed=True)
        if user is None:
            return
        await autoplay.start(user, active=True)
        settings = await svc.get_parse_settings(user.telegram_user_id)
        if settings is not None and not settings.confirm_before_send:
            await message.answer("Активный автоплей включён. Подходящие реплики отправляются автоматически.")
        else:
            await message.answer("Активный автоплей включён. Подходящие черновики придут на подтверждение.")

    @router.message(Command("autoplay_test_status"))
    @router.message(Command("autoplay_status"))
    async def test_status(message: Message) -> None:
        user = await svc.require_ready_message_user(message)
        if user is None:
            return
        status = autoplay.status(user.telegram_user_id)
        action = {"wait": "подождать", "skip": "пропустить", "respond": "ответить"}[status["action"]]
        window = status.get("unanswered_window")
        lookback = f"\nПоиск открытых вопросов: последние {window} сообщений." if window else ""
        await message.answer(
            f"{status['reason']}\nПоследнее решение: {action}. "
            f"Подходящих окон: {status['eligible']}/{status['checks']}.{lookback}"
        )

    @router.message(Command("autoplay_test_off"))
    @router.message(Command("autoplay_off"))
    async def stop_test(message: Message) -> None:
        user = await svc.require_ready_message_user(message)
        if user is None:
            return
        await autoplay.stop(user.telegram_user_id)
        await message.answer("Тестовый автоплей выключен.")

    return router
