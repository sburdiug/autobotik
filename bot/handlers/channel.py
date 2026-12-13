import logging
from datetime import datetime, timezone

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import BufferedInputFile, Message

from bot.context_preview import context_markdown
from bot.core_defs import (
    RegisterStates,
    CHANNEL_RE,
    menu_keyboard,
    BTN_CHANGE_CHANNEL_PREFIX,
    BTN_CONTEXT,
    BTN_CLEAR_CONTEXT,
    BTN_LAST_MESSAGES,
)
from bot.services import BotServices


def register_context_handler(router: Router, svc: BotServices) -> None:
    @router.message(Command("context"), flags={"context_document": True})
    @router.message(
        F.text.in_({BTN_CONTEXT, BTN_LAST_MESSAGES})
        | (F.text.strip().casefold().rstrip(".!") == "выведи мне контекст"),
        flags={"context_document": True},
    )
    async def context_handler(message: Message) -> Message | None:
        user = await svc.require_ready_message_user(message, require_channel_allowed=True)
        if user is None:
            return None

        content = await context_markdown(svc, user)
        if content is None:
            await message.answer("Настройки парса недоступны.")
            return None
        day = datetime.now(timezone.utc).date()
        document = BufferedInputFile(content.encode("utf-8"), filename=f"context_{user.target_channel}_{day}.md")
        return await message.answer_document(document)


def create_router(svc: BotServices, autoplay=None) -> Router:
    router = Router()

    @router.message(F.text.startswith(BTN_CHANGE_CHANNEL_PREFIX))
    async def change_channel_button_handler(message: Message, state: FSMContext) -> None:
        user = await svc.require_ready_message_user(message)
        if user is None:
            return
        await state.set_state(RegisterStates.waiting_new_channel)
        await message.answer("Введи новый Twitch-канал (без #):")

    @router.message(RegisterStates.waiting_new_channel, F.text)
    async def change_channel_input_handler(message: Message, state: FSMContext) -> None:
        if message.from_user is None:
            return
        channel = (message.text or "").strip().lower()
        if not CHANNEL_RE.fullmatch(channel):
            await message.answer("Некорректный канал. Пример: `some_channel`")
            return
        user = await svc.get_user_synced(message)
        if user is None or not svc.is_user_ready(user):
            await state.clear()
            await message.answer("Пользователь не найден. Нажми /start для регистрации.")
            return
        if await svc.is_channel_blocked_for_non_mod(user, channel):
            await message.answer(
                f"Канал `{channel}` заблокирован для не-mod пользователей. Выбери другой."
            )
            return

        updated = await svc.db.update_target_channel(message.from_user.id, channel)
        if updated and channel != user.target_channel:
            svc.bot_state.logs.stop(user.telegram_user_id)
            await svc.cancel_pending_parse_confirms_for_user(user.telegram_user_id, tg_bot=message.bot)
        await state.clear()
        if updated is None:
            await message.answer("Пользователь не найден. Нажми /start для регистрации.")
            return
        svc.bot_state.invalidate_user_cache(updated.telegram_user_id)

        await svc.sync_runtime_clients(updated)
        await message.answer(
            f"Канал обновлен: {updated.target_channel}",
            reply_markup=menu_keyboard(updated.target_channel),
        )

    @router.message(F.text == BTN_CLEAR_CONTEXT)
    async def clear_context_handler(message: Message) -> None:
        user = await svc.require_ready_message_user(message, require_channel_allowed=True)
        if user is not None:
            await svc.clear_context(user, autoplay, tg_bot=message.bot)
            await message.answer(f"Контекст #{user.target_channel} очищен для твоего профиля. Жду новые реплики.",
                                 reply_markup=menu_keyboard(user.target_channel))

    @router.message(F.text)
    async def forward_text_handler(message: Message, state: FSMContext) -> None:
        current_state = await state.get_state()
        if current_state in {
            RegisterStates.waiting_twitch_username.state,
            RegisterStates.waiting_twitch_token.state,
            RegisterStates.waiting_openapi_key.state,
            RegisterStates.waiting_new_channel.state,
            RegisterStates.waiting_api_key_username.state,
            RegisterStates.waiting_api_key_value.state,
            RegisterStates.waiting_parse_chat_limit.state,
            RegisterStates.waiting_parse_speech_window_minutes.state,
            RegisterStates.waiting_parse_user_prompt.state,
            RegisterStates.waiting_chatcmd_trigger.state,
            RegisterStates.waiting_chatcmd_response.state,
        }:
            return

        text = (message.text or "").strip()
        if not text:
            return

        user = await svc.require_ready_message_user(message, require_channel_allowed=True)
        if user is None:
            return

        try:
            user, send_status = await svc.send_text_to_twitch(user, text)
        except Exception:
            from_user_id = message.from_user.id if message.from_user is not None else 0
            logging.getLogger(__name__).exception("Failed to forward message for user %s", from_user_id)
            send_status = "Не удалось отправить сообщение в Twitch. Проверь подключение, логин и токен."
        await message.answer(send_status, reply_markup=menu_keyboard(user.target_channel))

    return router
