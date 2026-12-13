import logging

from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message

from bot.core_defs import (
    RegisterStates,
    USERNAME_RE,
    BTN_SETTINGS,
    BTN_API_KEYS_LEGACY,
    SETTINGS_CB_OPENAPI,
    SETTINGS_CB_MODE_ROUND,
    SETTINGS_CB_MODE_PARALLEL,
    SETTINGS_CB_MODE_SINGLE,
    SETTINGS_CB_MODE_SINGLE_KEY_PREFIX,
    SETTINGS_CB_BACK,
    API_CB_LANG_MENU_PREFIX,
    API_CB_LANG_SET_PREFIX,
    API_CB_REPLACE,
    API_CB_ADD,
    API_CB_TOGGLE_PREFIX,
    API_CB_DELETE_PREFIX,
    SEND_MODE_ROUND_ROBIN,
    SEND_MODE_PARALLEL,
    SEND_MODE_SINGLE,
    _language_label,
    language_keyboard,
)
from bot.services import BotServices
from db import ApiKeyLimitExceededError, UserRecord


def create_router(svc: BotServices) -> Router:
    router = Router()

    @router.message(lambda msg: (msg.text or "").strip() in {BTN_SETTINGS, BTN_API_KEYS_LEGACY})
    async def api_keys_button_handler(message: Message) -> None:
        user = await svc.require_ready_message_user(message)
        if user is None:
            return
        await svc.send_api_menu(message, user)

    @router.callback_query(F.data.startswith("logs:"))
    async def recording_callback(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is None:
            return
        parts = (callback.data or "").split(":")
        if len(parts) != 3 or parts[1] not in {"on", "off"} or parts[2] != user.target_channel:
            await callback.answer("Канал изменился. Открой настройки снова.", show_alert=True)
            return
        try:
            await svc.set_recording(user, parts[1] == "on")
        except ValueError as exc:
            await callback.answer(str(exc), show_alert=True)
            return
        await callback.answer("Запись включена." if parts[1] == "on" else "Запись выключена.")
        await svc.refresh_api_menu(callback, user)

    @router.callback_query(F.data == SETTINGS_CB_OPENAPI)
    async def settings_openapi_callback_handler(callback: CallbackQuery, state: FSMContext) -> None:
        if await svc.require_ready_callback_user(callback) is None:
            return
        await state.update_data(openapi_flow="update")
        await state.set_state(RegisterStates.waiting_openapi_key)
        await callback.answer()
        if isinstance(callback.message, Message):
            await callback.message.answer("Введи новый OpenAPI key:")

    async def apply_mode(callback: CallbackQuery, user: UserRecord, mode: str,
                         success_text: str, *, key_id: int | None = None) -> None:
        try:
            updated = await svc.set_send_mode(user, mode, key_id=key_id)
        except ValueError as exc:
            await callback.answer(str(exc), show_alert=True)
            return
        if updated is None:
            await callback.answer("Профиль недоступен.", show_alert=True)
            return
        await callback.answer(success_text)
        await svc.refresh_api_menu(callback, updated)

    @router.callback_query(F.data == SETTINGS_CB_MODE_ROUND)
    async def settings_mode_round_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is not None:
            await apply_mode(callback, user, SEND_MODE_ROUND_ROBIN, "Режим: по очереди")

    @router.callback_query(F.data == SETTINGS_CB_MODE_PARALLEL)
    async def settings_mode_parallel_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is not None:
            await apply_mode(callback, user, SEND_MODE_PARALLEL, "Режим: параллельно")

    @router.callback_query(F.data == SETTINGS_CB_MODE_SINGLE)
    async def settings_mode_single_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is None:
            return
        keys = await svc.ensure_primary_api_key(user, force_refresh=True)
        enabled_keys = [k for k in keys if k.is_enabled]
        if not enabled_keys:
            await callback.answer("Нет включенных Twitch API ключей.", show_alert=True)
            return
        selected_id = user.single_api_key_id if any(k.id == user.single_api_key_id for k in enabled_keys) else enabled_keys[0].id
        await apply_mode(callback, user, SEND_MODE_SINGLE, "Режим: один аккаунт", key_id=selected_id)

    @router.callback_query(lambda cb: bool(cb.data and cb.data.startswith(SETTINGS_CB_MODE_SINGLE_KEY_PREFIX)))
    async def settings_single_key_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is None:
            return
        api_key_id = svc.parse_api_key_id(callback.data, SETTINGS_CB_MODE_SINGLE_KEY_PREFIX)
        if api_key_id is None:
            await callback.answer("Некорректный ключ.", show_alert=True)
            return
        await apply_mode(callback, user, SEND_MODE_SINGLE, "Аккаунт выбран.", key_id=api_key_id)

    @router.callback_query(F.data == SETTINGS_CB_BACK)
    async def settings_back_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        await callback.answer()
        await svc.refresh_api_menu(callback, user)

    @router.callback_query(lambda cb: bool(cb.data and cb.data.startswith(API_CB_LANG_MENU_PREFIX)))
    async def api_lang_menu_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        api_key_id = svc.parse_api_key_id(callback.data, API_CB_LANG_MENU_PREFIX)
        if api_key_id is None:
            await callback.answer("Некорректный ключ.", show_alert=True)
            return

        keys = await svc.ensure_primary_api_key(user)
        selected = next((k for k in keys if k.id == api_key_id), None)
        if selected is None:
            await callback.answer("Ключ не найден.", show_alert=True)
            return

        await callback.answer()
        if isinstance(callback.message, Message):
            options = svc.language_options_for_user(user)
            await callback.message.edit_text(
                f"Язык для {selected.twitch_username}: {_language_label(selected.language_code)}",
                reply_markup=language_keyboard(selected.id, selected.language_code, options),
            )

    @router.callback_query(lambda cb: bool(cb.data and cb.data.startswith(API_CB_LANG_SET_PREFIX)))
    async def api_lang_set_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        parsed = svc.parse_language_payload(callback.data)
        if parsed is None:
            await callback.answer("Некорректные данные языка.", show_alert=True)
            return
        api_key_id, language_code = parsed
        allowed_codes = {code for code, _ in svc.language_options_for_user(user)}
        if language_code not in allowed_codes:
            await callback.answer("Этот язык доступен только в mod режиме.", show_alert=True)
            return
        updated_key = await svc.db.update_api_key_language(
            telegram_user_id=user.telegram_user_id,
            api_key_id=api_key_id,
            language_code=language_code,
        )
        if updated_key is None:
            await callback.answer("Ключ не найден.", show_alert=True)
            return
        svc.bot_state.invalidate_user_cache(user.telegram_user_id)
        await callback.answer(f"Язык: {_language_label(updated_key.language_code)}")
        await svc.refresh_api_menu(callback, user)

    @router.callback_query(F.data == API_CB_REPLACE)
    async def api_replace_callback_handler(callback: CallbackQuery, state: FSMContext) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        keys = await svc.ensure_primary_api_key(user)
        key_name = keys[0].key_name if keys else "primary"
        await state.update_data(api_flow="replace", api_key_name=key_name)
        await state.set_state(RegisterStates.waiting_api_key_username)
        await callback.answer()
        if isinstance(callback.message, Message):
            await callback.message.answer("Введи ник нового Twitch аккаунта (без @):")

    @router.message(RegisterStates.waiting_api_key_username, F.text)
    async def api_key_username_handler(message: Message, state: FSMContext) -> None:
        if message.from_user is None:
            return
        user = await svc.get_user_synced(message)
        if user is None or not svc.is_user_ready(user):
            await state.clear()
            await message.answer("Сначала отправь /start и пройди регистрацию.")
            return

        username = (message.text or "").strip().lower()
        if not USERNAME_RE.fullmatch(username):
            await message.answer("Некорректный Twitch username. Пример: my_twitch_name")
            return

        data = await state.get_data()
        flow = (data.get("api_flow") or "").strip()
        if flow == "add":
            await state.update_data(api_add_twitch_username=username)
            await message.answer("Теперь отправь Twitch API key для этого аккаунта:")
        else:
            await state.update_data(api_replace_twitch_username=username)
            await message.answer("Теперь отправь новый Twitch API key:")
        await state.set_state(RegisterStates.waiting_api_key_value)

    @router.callback_query(F.data == API_CB_ADD)
    async def api_add_callback_handler(callback: CallbackQuery, state: FSMContext) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        if not user.is_mod:
            await callback.answer("Обычный пользователь может только поменять свой Twitch API key.", show_alert=True)
            return
        await state.update_data(api_flow="add")
        await state.set_state(RegisterStates.waiting_api_key_username)
        await callback.answer()
        if isinstance(callback.message, Message):
            await callback.message.answer("Введи ник Twitch аккаунта для нового ключа (без @):")

    @router.message(RegisterStates.waiting_api_key_value, F.text)
    async def api_key_value_handler(message: Message, state: FSMContext) -> None:
        if message.from_user is None:
            return
        user = await svc.get_user_synced(message)
        if user is None or not svc.is_user_ready(user):
            await state.clear()
            await message.answer("Сначала отправь /start и пройди регистрацию.")
            return

        key_value = (message.text or "").strip()
        if len(key_value) < 6:
            await message.answer("API ключ слишком короткий. Попробуй еще раз.")
            return

        data = await state.get_data()
        flow = (data.get("api_flow") or "").strip()
        key_name = (data.get("api_key_name") or "").strip()
        api_twitch_username: str

        if flow == "add":
            if not user.is_mod:
                await state.clear()
                await message.answer("Обычный пользователь не может добавлять новые ключи.")
                return
            api_twitch_username = (data.get("api_add_twitch_username") or "").strip().lower()
            if not USERNAME_RE.fullmatch(api_twitch_username):
                await state.set_state(RegisterStates.waiting_api_key_username)
                await message.answer("Сначала введи корректный ник Twitch аккаунта для нового ключа.")
                return
            key_name = api_twitch_username
            allow_multiple = True
            success_text = f"Twitch API ключ для {api_twitch_username} добавлен."
        else:
            if not key_name:
                key_name = "primary"
            allow_multiple = False
            api_twitch_username = (data.get("api_replace_twitch_username") or "").strip().lower()
            if not USERNAME_RE.fullmatch(api_twitch_username):
                await state.set_state(RegisterStates.waiting_api_key_username)
                await message.answer("Сначала введи корректный ник нового Twitch аккаунта.")
                return
            success_text = "Twitch API ключ и ник аккаунта обновлены."

        logger = logging.getLogger(__name__)
        try:
            await svc.db.upsert_api_key(
                telegram_user_id=user.telegram_user_id,
                key_name=key_name,
                twitch_username=api_twitch_username,
                api_key=key_value,
                allow_multiple=allow_multiple,
                replace_credentials=flow != "add",
            )
            if flow != "add":
                updated_user = await svc.db.get_user(user.telegram_user_id)
                if updated_user is not None:
                    user = updated_user
        except ApiKeyLimitExceededError:
            await message.answer("Обычный пользователь может хранить только один Twitch API ключ.")
            await state.clear()
            return
        except ValueError:
            await message.answer("Не удалось сохранить API ключ. Проверь формат и попробуй снова.")
            return

        await state.clear()
        svc.bot_state.invalidate_user_cache(user.telegram_user_id)
        svc.bot_state.mod_round_robin_index.pop(user.telegram_user_id, None)
        await svc.sync_runtime_clients(user)
        await message.answer(success_text)
        await svc.send_api_menu(message, user)

    @router.callback_query(lambda cb: bool(cb.data and cb.data.startswith(API_CB_TOGGLE_PREFIX)))
    async def api_toggle_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        if not user.is_mod:
            await callback.answer("Только mod может включать/выключать ключи.", show_alert=True)
            return

        api_key_id = svc.parse_api_key_id(callback.data, API_CB_TOGGLE_PREFIX)
        if api_key_id is None:
            await callback.answer("Некорректный ключ.", show_alert=True)
            return

        updated = await svc.db.toggle_api_key(user.telegram_user_id, api_key_id)
        if updated is None:
            await callback.answer("Ключ не найден.", show_alert=True)
            return

        await callback.answer("Статус ключа обновлен.")
        svc.bot_state.invalidate_user_cache(user.telegram_user_id)
        svc.bot_state.mod_round_robin_index.pop(user.telegram_user_id, None)
        refreshed_user = await svc.db.get_user(user.telegram_user_id)
        if refreshed_user is not None:
            user = refreshed_user
        await svc.sync_runtime_clients(user)
        await svc.refresh_api_menu(callback, user)

    @router.callback_query(lambda cb: bool(cb.data and cb.data.startswith(API_CB_DELETE_PREFIX)))
    async def api_delete_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.get_user_synced(callback)
        if user is None or not svc.is_user_ready(user):
            await callback.answer("Сначала пройди регистрацию через /start.", show_alert=True)
            return
        if not await svc.ensure_activated_callback(callback, user):
            return
        if not user.is_mod:
            await callback.answer("Только mod может удалять ключи.", show_alert=True)
            return

        api_key_id = svc.parse_api_key_id(callback.data, API_CB_DELETE_PREFIX)
        if api_key_id is None:
            await callback.answer("Некорректный ключ.", show_alert=True)
            return

        deleted = await svc.db.delete_api_key(user.telegram_user_id, api_key_id)
        if not deleted:
            await callback.answer("Ключ не найден.", show_alert=True)
            return

        await callback.answer("Ключ удален.")
        svc.bot_state.invalidate_user_cache(user.telegram_user_id)
        svc.bot_state.mod_round_robin_index.pop(user.telegram_user_id, None)
        refreshed_user = await svc.db.get_user(user.telegram_user_id)
        if refreshed_user is not None:
            user = refreshed_user
        await svc.sync_runtime_clients(user)
        await svc.refresh_api_menu(callback, user)

    return router
