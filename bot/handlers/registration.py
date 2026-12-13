from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from bot.core_defs import (
    RegisterStates,
    USERNAME_RE,
    menu_keyboard,
    _format_tg_username,
    VOICE_STT_BACKEND_FASTWHISPER,
)
from bot.services import BotServices


def create_router(svc: BotServices) -> Router:
    router = Router()

    @router.message(CommandStart())
    async def start_handler(message: Message, state: FSMContext) -> None:
        if message.from_user is None:
            return

        await state.clear()
        user = await svc.get_user_synced(message)
        if user is None or not svc.is_user_ready(user):
            await state.set_state(RegisterStates.waiting_twitch_username)
            await message.answer("Введи Twitch username (логин, без @ и #):")
            return
        if not user.openapi_key:
            await state.update_data(openapi_flow="update")
            await state.set_state(RegisterStates.waiting_openapi_key)
            await message.answer("Введи OpenAPI key:")
            return
        if await svc.is_channel_blocked_for_non_mod(user, user.target_channel):
            svc.bot_state.activated_users.add(user.telegram_user_id)
            await message.answer(
                f"Текущий канал {user.target_channel} заблокирован для не-mod пользователей.\n"
                "Смени канал кнопкой `Смена канала`.",
                reply_markup=menu_keyboard(user.target_channel),
            )
            return
        await svc.ensure_primary_api_key(user)
        svc.bot_state.activated_users.add(user.telegram_user_id)
        await svc.sync_runtime_clients(user)

        await message.answer(
            f"Ты уже зарегистрирован.\n"
            f"Твой TG ник: {_format_tg_username(user.telegram_username)}\n"
            f"Twitch username: {user.twitch_username}\n"
            f"Текущий канал: {user.target_channel}\n\n"
            "Отправь текст, и я переадресую его в Twitch-чат.",
            reply_markup=menu_keyboard(user.target_channel),
        )

    @router.message(Command("offline"))
    async def offline_handler(message: Message, state: FSMContext) -> None:
        if message.from_user is None:
            return
        await state.clear()

        user = await svc.get_user_synced(message)
        if user is None or not svc.is_user_ready(user):
            await message.answer("Ты уже офлайн. Для запуска отправь /start.")
            return

        await svc.disconnect_user(user.telegram_user_id)
        await message.answer(
            "Отключено для этого пользователя. Чтобы включить снова, отправь /start.",
            reply_markup=menu_keyboard(user.target_channel),
        )

    @router.message(RegisterStates.waiting_twitch_username, F.text)
    async def register_username_handler(message: Message, state: FSMContext) -> None:
        username = (message.text or "").strip().lower()
        if not USERNAME_RE.fullmatch(username):
            await message.answer("Некорректный username. Пример: my_twitch_name")
            return

        await state.update_data(twitch_username=username)
        await state.set_state(RegisterStates.waiting_twitch_token)
        await message.answer("Теперь введи TWITCH_TOKEN (OAuth token, можно с префиксом oauth:)")

    @router.message(RegisterStates.waiting_twitch_token, F.text)
    async def register_token_handler(message: Message, state: FSMContext) -> None:
        if message.from_user is None:
            return

        token = (message.text or "").strip()
        if len(token) < 10:
            await message.answer("Похоже, токен слишком короткий. Попробуй еще раз.")
            return

        data = await state.get_data()
        username = data.get("twitch_username")
        if not username:
            await state.set_state(RegisterStates.waiting_twitch_username)
            await message.answer("Сначала введи Twitch username:")
            return
        await state.update_data(twitch_oauth_token=token, openapi_flow="register")
        await state.set_state(RegisterStates.waiting_openapi_key)
        await message.answer("Теперь введи OpenAPI key:")

    @router.message(RegisterStates.waiting_openapi_key, F.text)
    async def register_openapi_key_handler(message: Message, state: FSMContext) -> None:
        if message.from_user is None:
            return
        openapi_key = (message.text or "").strip()
        if len(openapi_key) < 12:
            await message.answer("OpenAPI key слишком короткий. Попробуй еще раз.")
            return

        data = await state.get_data()
        flow = (data.get("openapi_flow") or "").strip()
        if flow == "update":
            user = await svc.db.update_openapi_key(message.from_user.id, openapi_key)
            if user is None:
                await state.clear()
                await message.answer("Пользователь не найден. Отправь /start.")
                return
            await svc.ensure_primary_api_key(user)
            svc.bot_state.set_user_cache(user)
            svc.bot_state.activated_users.add(user.telegram_user_id)
            await svc.sync_runtime_clients(user)
            await state.clear()
            await message.answer("OpenAPI key обновлен.")
            await svc.send_api_menu(message, user)
            return

        username = (data.get("twitch_username") or "").strip().lower()
        token = (data.get("twitch_oauth_token") or "").strip()
        if not USERNAME_RE.fullmatch(username):
            await state.set_state(RegisterStates.waiting_twitch_username)
            await message.answer("Сначала введи корректный Twitch username:")
            return
        if len(token) < 10:
            await state.set_state(RegisterStates.waiting_twitch_token)
            await message.answer("Сначала введи корректный TWITCH_TOKEN:")
            return

        user = await svc.db.upsert_user(
            telegram_user_id=message.from_user.id,
            telegram_username=message.from_user.username or "",
            twitch_username=username,
            twitch_oauth_token=token,
            openapi_key=openapi_key,
            target_channel=username,
        )
        await svc.db.upsert_api_key(
            telegram_user_id=user.telegram_user_id,
            key_name="primary",
            twitch_username=username,
            api_key=token,
            allow_multiple=False,
        )
        svc.bot_state.invalidate_user_cache(user.telegram_user_id)
        if await svc.is_channel_blocked_for_non_mod(user, user.target_channel):
            svc.bot_state.activated_users.add(user.telegram_user_id)
            await state.clear()
            await message.answer(
                "Готово. Регистрация завершена.\n"
                f"Твой TG ник: {_format_tg_username(user.telegram_username)}\n"
                f"Текущий канал: {user.target_channel}\n"
                "Этот канал заблокирован для не-mod пользователей.\n"
                "Смени канал кнопкой `Смена канала`.",
                reply_markup=menu_keyboard(user.target_channel),
            )
            return
        svc.bot_state.activated_users.add(user.telegram_user_id)
        await svc.sync_runtime_clients(user)
        await state.clear()

        await message.answer(
            "Готово. Регистрация завершена.\n"
            f"Твой TG ник: {_format_tg_username(user.telegram_username)}\n"
            f"Канал по умолчанию: {user.target_channel}\n"
            "Теперь отправь текст, и я переадресую его в Twitch.",
            reply_markup=menu_keyboard(user.target_channel),
        )

    return router
