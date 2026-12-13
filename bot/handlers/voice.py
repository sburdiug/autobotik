from aiogram import F, Router
from aiogram.filters import Command
from aiogram.types import CallbackQuery, Message

from bot.context_preview import recent_voice_preview
from bot.core_defs import (
    SETTINGS_CB_STT_MENU,
    SETTINGS_CB_STT_TOGGLE,
    SETTINGS_CB_STT_BACKEND_FAST,
    SETTINGS_CB_STT_BACKEND_OPENAI,
    SETTINGS_CB_STT_RETENTION_PREFIX,
    VOICE_STT_BACKEND_FASTWHISPER,
    VOICE_STT_BACKEND_OPENAI,
)
from bot.services import BotServices


def create_router(svc: BotServices) -> Router:
    router = Router()

    @router.message(Command("voice_on"))
    async def voice_on_handler(message: Message) -> None:
        user = await svc.require_ready_message_user(message, require_channel_allowed=True)
        if user is None:
            return
        await svc.db.set_user_voice_enabled(user.telegram_user_id, True)
        await svc.sync_runtime_clients(user)
        await message.answer("Voice-парсинг включен для твоего канала.")

    @router.message(Command("voice_off"))
    async def voice_off_handler(message: Message) -> None:
        user = await svc.require_ready_message_user(message, require_channel_allowed=True)
        if user is None:
            return
        await svc.db.set_user_voice_enabled(user.telegram_user_id, False)
        await svc.sync_runtime_clients(user)
        await message.answer("Voice-парсинг выключен для твоего канала.")

    @router.message(Command("voice_window"))
    async def voice_window_handler(message: Message) -> None:
        user = await svc.require_ready_message_user(message, require_channel_allowed=True)
        if user is None:
            return

        text = (message.text or "").strip()
        parts = text.split()
        if len(parts) < 2 or not parts[1].isdigit():
            await message.answer(f"Использование: /voice_window 1..{svc.ctx.voice_max_retention_minutes}")
            return
        requested = int(parts[1])
        settings = await svc.db.set_user_voice_retention_minutes(
            user.telegram_user_id,
            requested,
            max_minutes=svc.ctx.voice_max_retention_minutes,
        )
        if settings is None:
            await message.answer("Не удалось обновить voice window.")
            return
        await message.answer(
            f"Voice window обновлен: {settings.retention_minutes} мин (макс {svc.ctx.voice_max_retention_minutes})."
        )

    @router.message(Command("voice_last"))
    async def voice_last_handler(message: Message) -> None:
        user = await svc.require_ready_message_user(message, require_channel_allowed=True)
        if user is None:
            return
        await message.answer(await recent_voice_preview(svc, user))

    @router.callback_query(F.data == SETTINGS_CB_STT_MENU)
    async def settings_stt_menu_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is None:
            return
        settings = await svc.require_voice_settings_for_callback(callback, user)
        if settings is None:
            return
        await callback.answer()
        await svc.refresh_stt_settings_menu(callback, settings, user.target_channel)

    @router.callback_query(F.data == SETTINGS_CB_STT_TOGGLE)
    async def settings_stt_toggle_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is None:
            return
        current = await svc.require_voice_settings_for_callback(callback, user)
        if current is None:
            return
        await svc.apply_stt_settings_update(
            callback,
            user,
            updater=lambda owner, settings: svc.db.set_user_voice_enabled(owner.telegram_user_id, not settings.is_enabled),
            success_text=f"STT {'включен' if not current.is_enabled else 'выключен'}.",
            update_error_text="Не удалось обновить STT настройки.",
            sync_runtime=True,
            current_settings=current,
        )

    @router.callback_query(F.data == SETTINGS_CB_STT_BACKEND_FAST)
    async def settings_stt_backend_fast_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is None:
            return
        await svc.apply_stt_settings_update(
            callback,
            user,
            updater=lambda owner, _current: svc.db.set_user_voice_stt_backend(
                owner.telegram_user_id,
                VOICE_STT_BACKEND_FASTWHISPER,
            ),
            success_text="STT backend: fastwhisper",
            update_error_text="Не удалось обновить backend.",
            sync_runtime=True,
        )

    @router.callback_query(F.data == SETTINGS_CB_STT_BACKEND_OPENAI)
    async def settings_stt_backend_openai_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is None:
            return
        if not user.openapi_key:
            await callback.answer("Сначала задай OpenAPI key.", show_alert=True)
            return
        await svc.apply_stt_settings_update(
            callback,
            user,
            updater=lambda owner, _current: svc.db.set_user_voice_stt_backend(
                owner.telegram_user_id,
                VOICE_STT_BACKEND_OPENAI,
            ),
            success_text="STT backend: openai",
            update_error_text="Не удалось обновить backend.",
            sync_runtime=True,
        )

    @router.callback_query(lambda cb: bool(cb.data and cb.data.startswith(SETTINGS_CB_STT_RETENTION_PREFIX)))
    async def settings_stt_retention_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is None:
            return
        minutes = svc.parse_stt_retention_minutes(callback.data)
        if minutes is None:
            await callback.answer("Некорректное значение.", show_alert=True)
            return
        await svc.apply_stt_settings_update(
            callback,
            user,
            updater=lambda owner, _current: svc.db.set_user_voice_retention_minutes(
                owner.telegram_user_id,
                minutes,
                max_minutes=svc.ctx.voice_max_retention_minutes,
            ),
            success_text=lambda updated: f"Окно хранения: {updated.retention_minutes} мин",
            update_error_text="Не удалось обновить окно хранения.",
        )

    return router
