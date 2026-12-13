import logging
import re

from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message

from bot.core_defs import (
    RegisterStates,
    BTN_MISC,
    SETTINGS_CB_MISC_MENU,
    SETTINGS_CB_CHATCMD_MENU,
    SETTINGS_CB_CHATCMD_BOT_PREFIX,
    SETTINGS_CB_CHATCMD_ADD_PREFIX,
    SETTINGS_CB_CHATCMD_DELETE_PREFIX,
    misc_settings_text,
    misc_settings_keyboard,
    chat_commands_for_bot_text,
    chat_commands_for_bot_keyboard,
)
from bot.services import BotServices

LOGGER = logging.getLogger(__name__)


def create_router(svc: BotServices) -> Router:
    router = Router()

    @router.message(F.text == BTN_MISC)
    async def misc_button_handler(message: Message) -> None:
        user = await svc.require_ready_message_user(message)
        if user is None:
            return
        await svc.send_misc_menu(message, user)

    @router.callback_query(F.data == SETTINGS_CB_MISC_MENU)
    async def settings_misc_menu_callback_handler(callback: CallbackQuery, state: FSMContext) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        if not user.is_mod:
            await callback.answer("Доступно только для mod.", show_alert=True)
            return
        await state.clear()
        await callback.answer()
        if isinstance(callback.message, Message):
            await callback.message.edit_text(
                misc_settings_text(user),
                reply_markup=misc_settings_keyboard(user),
            )

    @router.callback_query(F.data == SETTINGS_CB_CHATCMD_MENU)
    async def settings_chatcmd_menu_callback_handler(callback: CallbackQuery, state: FSMContext) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        if not user.is_mod:
            await callback.answer("Доступно только для mod.", show_alert=True)
            return
        await state.clear()
        await callback.answer()
        await svc.commands.refresh_menu(callback, user)

    @router.callback_query(lambda cb: bool(cb.data and cb.data.startswith(SETTINGS_CB_CHATCMD_BOT_PREFIX)))
    async def settings_chatcmd_bot_callback_handler(callback: CallbackQuery, state: FSMContext) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        if not user.is_mod:
            await callback.answer("Доступно только для mod.", show_alert=True)
            return
        api_key_id = svc.commands.parse_bot_id(callback.data)
        if api_key_id is None:
            await callback.answer("Некорректный бот.", show_alert=True)
            return
        await state.clear()
        await callback.answer()
        await svc.commands.refresh_for_bot_menu(callback, user, api_key_id)

    @router.callback_query(lambda cb: bool(cb.data and cb.data.startswith(SETTINGS_CB_CHATCMD_ADD_PREFIX)))
    async def settings_chatcmd_add_callback_handler(callback: CallbackQuery, state: FSMContext) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        if not user.is_mod:
            await callback.answer("Доступно только для mod.", show_alert=True)
            return
        api_key_id = svc.commands.parse_add_bot_id(callback.data)
        if api_key_id is None:
            await callback.answer("Некорректный бот.", show_alert=True)
            return
        keys = await svc.ensure_primary_api_key(user, force_refresh=True)
        selected = next((key for key in keys if key.id == api_key_id and key.is_enabled), None)
        if selected is None:
            await callback.answer("Бот не найден или выключен.", show_alert=True)
            return
        await state.clear()
        await state.update_data(chatcmd_api_key_id=api_key_id)
        await state.set_state(RegisterStates.waiting_chatcmd_trigger)
        await callback.answer()
        if isinstance(callback.message, Message):
            await callback.message.answer(
                f"Бот: {selected.twitch_username}\n"
                "Введи команду (пример: !сенса). Пробелы нельзя."
            )

    @router.message(RegisterStates.waiting_chatcmd_trigger, F.text)
    async def settings_chatcmd_trigger_input_handler(message: Message, state: FSMContext) -> None:
        if message.from_user is None:
            return
        user = await svc.get_user_synced(message)
        if user is None or not svc.is_user_ready(user):
            await state.clear()
            await message.answer("Сначала отправь /start и пройди регистрацию.")
            return
        if not await svc.ensure_activated_message(message, user):
            await state.clear()
            return
        if not user.is_mod:
            await state.clear()
            await message.answer("Доступно только для mod.")
            return
        raw_trigger = (message.text or "").strip().lower()
        if not raw_trigger:
            await message.answer("Пустая команда. Пример: !сенса")
            return
        if not raw_trigger.startswith("!"):
            raw_trigger = f"!{raw_trigger}"
        if not re.fullmatch(r"![a-zа-яё0-9_]{1,63}", raw_trigger, flags=re.IGNORECASE):
            await message.answer("Некорректная команда. Разрешены буквы/цифры/_, формат: !команда")
            return
        state_data = await state.get_data()
        api_key_id = state_data.get("chatcmd_api_key_id")
        if not isinstance(api_key_id, int):
            await state.clear()
            await message.answer("Сессия истекла. Выбери бота заново в меню `Разное`.")
            return
        await state.update_data(chatcmd_trigger=raw_trigger)
        await state.set_state(RegisterStates.waiting_chatcmd_response)
        await message.answer(
            "Введи ответ-шаблон.\n"
            "Поддержка:\n"
            "- случайное число: `randint(n-m)`\n"
            "- условия: `if/elif/else`"
        )

    @router.message(RegisterStates.waiting_chatcmd_response, F.text)
    async def settings_chatcmd_response_input_handler(message: Message, state: FSMContext) -> None:
        if message.from_user is None:
            return
        user = await svc.get_user_synced(message)
        if user is None or not svc.is_user_ready(user):
            await state.clear()
            await message.answer("Сначала отправь /start и пройди регистрацию.")
            return
        if not await svc.ensure_activated_message(message, user):
            await state.clear()
            return
        if not user.is_mod:
            await state.clear()
            await message.answer("Доступно только для mod.")
            return

        response_template = (message.text or "").strip()
        if not response_template:
            await message.answer("Ответ пустой. Введи текст ответа.")
            return
        if len(response_template) > 1000:
            await message.answer("Слишком длинно. Максимум 1000 символов.")
            return
        state_data = await state.get_data()
        trigger = (state_data.get("chatcmd_trigger") or "").strip().lower()
        api_key_id = state_data.get("chatcmd_api_key_id")
        if not trigger:
            await state.set_state(RegisterStates.waiting_chatcmd_trigger)
            await message.answer("Сначала введи команду, например: !сенса")
            return
        if not isinstance(api_key_id, int):
            await state.clear()
            await message.answer("Сессия истекла. Выбери бота заново в меню `Разное`.")
            return
        keys = await svc.ensure_primary_api_key(user, force_refresh=True)
        selected = next((key for key in keys if key.id == api_key_id and key.is_enabled), None)
        if selected is None:
            await state.clear()
            await message.answer("Бот не найден или выключен. Выбери другого в меню `Разное`.")
            return
        try:
            await svc.commands.upsert_command(
                user_id=user.telegram_user_id,
                api_key_id=api_key_id,
                trigger=trigger,
                template=response_template,
                channel=user.target_channel,
            )
        except ValueError:
            await message.answer("Не удалось сохранить команду (проверь формат).")
            return
        except Exception:
            LOGGER.exception("Failed to save chat command for user %s", user.telegram_user_id)
            await message.answer("Ошибка сохранения команды.")
            return
        await state.clear()
        commands = await svc.db.list_user_chat_commands_for_api_key(user.telegram_user_id, api_key_id)
        await message.answer(
            f"Команда {trigger} сохранена для {selected.twitch_username}.",
        )
        await message.answer(
            chat_commands_for_bot_text(selected.twitch_username, commands),
            reply_markup=chat_commands_for_bot_keyboard(api_key_id, commands),
        )

    @router.callback_query(lambda cb: bool(cb.data and cb.data.startswith(SETTINGS_CB_CHATCMD_DELETE_PREFIX)))
    async def settings_chatcmd_delete_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        if not user.is_mod:
            await callback.answer("Доступно только для mod.", show_alert=True)
            return
        parsed = svc.commands.parse_delete_payload(callback.data)
        if parsed is None:
            await callback.answer("Некорректная команда.", show_alert=True)
            return
        api_key_id, command_id = parsed
        deleted = await svc.commands.delete_command(user.telegram_user_id, command_id, user.target_channel)
        if not deleted:
            await callback.answer("Команда не найдена.", show_alert=True)
            return
        await callback.answer("Команда удалена.")
        await svc.commands.refresh_for_bot_menu(callback, user, api_key_id)

    return router
