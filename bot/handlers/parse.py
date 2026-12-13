import asyncio
import logging
from datetime import datetime, timezone

from aiogram import F, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from bot.core_defs import (
    RegisterStates,
    BTN_PARSE_SETTINGS,
    BTN_RUN_PARSE,
    PARSE_CB_SET_CHAT_LIMIT,
    PARSE_CB_SET_SPEECH_WINDOW,
    PARSE_CB_SET_USER_PROMPT,
    PARSE_CB_TOGGLE_CHAT_PARSE,
    PARSE_CB_TOGGLE_STT_PARSE,
    PARSE_CB_TOGGLE_EMOTES,
    PARSE_CB_NEXT_EMOTE_LEVEL,
    PARSE_CB_NEXT_REPLY_FREQ,
    PARSE_CB_NEXT_RESPONSE_LENGTH,
    PARSE_CB_NEXT_REPLY_MOOD,
    PARSE_CB_NEXT_REPLY_SENSITIVITY,
    PARSE_CB_CHAT_PRESET_PREFIX,
    PARSE_REPLY_MOOD_LABELS,
    PARSE_REPLY_SENSITIVITY_LABELS,
    PARSE_SOURCE_PRIORITY_LABELS,
    source_settings_priority,
    PARSE_CB_TOGGLE_PUNCT,
    PARSE_CB_TOGGLE_LINKS,
    PARSE_CB_TOGGLE_CONFIRM,
    PARSE_CB_REFRESH,
    PARSE_CB_SEND_PREFIX,
    PARSE_CB_REROLL_PREFIX,
    parse_send_confirm_keyboard,
    _next_emote_level,
    _next_reply_frequency_level,
    _next_parse_response_length,
    _emote_level_label,
    _reply_frequency_label,
    _parse_response_length_label,
)
from db import (
    MAX_PARSE_CHAT_MESSAGES_LIMIT,
    MAX_PARSE_SPEECH_WINDOW_MINUTES,
    MIN_PARSE_CHAT_MESSAGES_LIMIT,
    MIN_PARSE_SPEECH_WINDOW_MINUTES,
)
from db.normalizers import parse_source_priority
from bot.services import BotServices
from voice_autoear import speaker_description

LOGGER = logging.getLogger(__name__)

PARSE_CB_REJECT_PREFIX = "parse:reject:"

def autoplay_confirm_keyboard(token: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="Отправить", callback_data=PARSE_CB_SEND_PREFIX + token),
        InlineKeyboardButton(text="Не отправлять", callback_data=PARSE_CB_REJECT_PREFIX + token),
    ]])

def _parse_summary(result: dict) -> str:
    text = result["ai_text"] or result["reason"]
    chat = PARSE_SOURCE_PRIORITY_LABELS[parse_source_priority(result.get("chat_priority"), result["parse_chat_enabled"])]
    stt = PARSE_SOURCE_PRIORITY_LABELS[parse_source_priority(result.get("speech_priority"), result["parse_speech_enabled"])]
    language = result["translation_language_code"] or "-"
    model = "on" if result["openai_used"] else "off"
    summary = (
        f"🧪 Parse test result\n{text}\n\n"
        f"Чат: {result['chat_count']}/{result['chat_messages_limit']}, "
        f"Speech: {result['speech_count']}, окно: {result['speech_window_minutes']}м\n"
        f"Приоритеты: чат — {chat}, STT — {stt}\n"
        f"Язык parse: {language}\n{result['translation_tag']} | OpenAI: {model}"
    )
    analysis = result["context"].analysis
    if analysis.focus:
        source = "Чат"
        if analysis.source == "speech":
            speaker = analysis.focus_speaker
            source = "AutoEar · " + speaker_description(speaker) if speaker else "STT"
        focus = " ".join(analysis.focus.split())
        if len(focus) > 140:
            focus = focus[:139].rstrip() + "…"
        summary += f"\nОпора · {source} · {focus}"
    if result.get("analysis_reason"):
        summary += f"\nОснование: {result['analysis_reason']}"
    if result.get("preset_id"):
        summary += f"\nПресет: {result['preset_id']}"
    return summary


def create_router(svc: BotServices, autoplay=None) -> Router:
    router = Router()

    @router.message(F.text == BTN_PARSE_SETTINGS)
    async def parse_settings_button_handler(message: Message) -> None:
        user = await svc.require_ready_message_user(message)
        if user is None:
            return
        await svc.send_parse_settings_menu(message, user)

    @router.message(F.text == BTN_RUN_PARSE)
    async def run_parse_button_handler(message: Message) -> None:
        await run_parse_command_handler(message)

    async def run_parse_command_handler(message: Message, *, force: bool = False) -> None:
        user = await svc.require_ready_message_user(message, require_channel_allowed=True)
        if user is None:
            return
        if force and not user.is_mod:
            await message.answer("Принудительный предпросмотр доступен модератору.")
            return
        user_id = user.telegram_user_id
        with svc.bot_state.parse_operation(user_id) as available:
            if not available:
                await message.answer("Парс уже выполняется.")
                return
            await svc.cancel_pending_parse_confirms_for_user(user_id, tg_bot=message.bot, source="telegram")
            try:
                result = await svc.run_parse_for_user(user, force=force)
            except Exception:
                LOGGER.exception("Parse run failed for user %s", user_id)
                await message.answer("Ошибка запуска парса. Подробности в консоли.")
                return
            text = result["ai_text"]
            summary = _parse_summary(result)
            if not text:
                await message.answer(summary)
                return
            if result["confirm_before_send"]:
                token = svc.bot_state.create_parse_confirm_token()
                confirmation = await message.answer(
                    f"{summary}\n\nОтправка в Twitch: ожидает подтверждения.",
                    reply_markup=parse_send_confirm_keyboard(token),
                )
                svc.bot_state.pending_parse_confirms[token] = {
                    "user_id": user_id,
                    "channel": user.target_channel,
                    "result": result,
                    "drafts": (text,),
                    "created_ts": datetime.now(timezone.utc).timestamp(),
                    "chat_id": confirmation.chat.id,
                    "message_id": confirmation.message_id,
                }
                return
            try:
                status = await svc.parse.send_reply(user, result["context"], text)
            except Exception:
                LOGGER.exception("Failed to auto-send parse result for user %s", user_id)
                status = "ошибка"
            await message.answer(f"{summary}\n\nОтправка в Twitch: {status}")

    @router.message(Command("run_parse"))
    async def run_parse_command_router_handler(message: Message) -> None:
        await run_parse_command_handler(message)

    @router.message(Command("run_parse_force"))
    async def force_parse_command_handler(message: Message) -> None:
        await run_parse_command_handler(message, force=True)

    @router.callback_query(
        lambda cb: bool(cb.data and cb.data.startswith((PARSE_CB_SEND_PREFIX, PARSE_CB_REROLL_PREFIX, PARSE_CB_REJECT_PREFIX)))
    )
    async def parse_preview_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is None:
            return
        user_id = user.telegram_user_id
        data = callback.data or ""
        reroll = data.startswith(PARSE_CB_REROLL_PREFIX)
        reject = data.startswith(PARSE_CB_REJECT_PREFIX)
        prefix = PARSE_CB_REROLL_PREFIX if reroll else PARSE_CB_REJECT_PREFIX if reject else PARSE_CB_SEND_PREFIX
        token = data.removeprefix(prefix)
        message = callback.message
        with svc.bot_state.parse_operation(user_id) as available:
            if not available:
                await callback.answer("Подожди завершения текущего действия.")
                return
            pending = svc.bot_state.pending_parse_confirms.get(token)
            source = pending.get("source", "telegram") if pending else ""
            if source not in {"telegram", "autoplay"} or (reject and source != "autoplay") or (reroll and source == "autoplay"):
                await callback.answer("Предпросмотр устарел. Запусти парс снова.", show_alert=True)
                return
            if pending["user_id"] != user_id:
                await callback.answer("Эта кнопка не для твоего парса.", show_alert=True)
                return
            if (
                not isinstance(message, Message)
                or message.chat.id != pending["chat_id"]
                or message.message_id != pending["message_id"]
                or svc.bot_state.is_pending_parse_confirm_stale(pending)
                or pending["channel"] != user.target_channel
            ):
                svc.bot_state.pending_parse_confirms.pop(token, None)
                await callback.answer("Предпросмотр устарел. Запусти парс снова.", show_alert=True)
                return
            if await svc.is_channel_blocked_for_non_mod(user, pending["channel"]):
                await callback.answer("Канал заблокирован для не-mod пользователей.", show_alert=True)
                return

            result = pending["result"]
            if reject:
                svc.bot_state.pending_parse_confirms.pop(token, None)
                if autoplay is not None:
                    await autoplay.rejected(user_id, result["context"])
                await callback.answer("Черновик отклонён.")
                try:
                    await message.edit_text(f"{_parse_summary(result)}\n\nОтправка отклонена.")
                except TelegramBadRequest:
                    LOGGER.warning("Unable to close rejected preview for user %s", user_id)
                return
            if reroll:
                await callback.answer("Подбираю другой вариант…")
                try:
                    new_result = await svc.run_parse_for_user(
                        user, context=result["context"], previous_drafts=pending["drafts"], force=result["force"],
                    )
                    if not new_result["ai_text"]:
                        await message.edit_text(
                            f"{_parse_summary(result)}\n\nРеролл: {new_result['reason']}",
                            reply_markup=parse_send_confirm_keyboard(token),
                        )
                        return
                    new_token = svc.bot_state.create_parse_confirm_token()
                    await message.edit_text(
                        f"{_parse_summary(new_result)}\n\nОтправка в Twitch: ожидает подтверждения.",
                        reply_markup=parse_send_confirm_keyboard(new_token),
                    )
                except Exception:
                    LOGGER.exception("Failed to reroll parse preview for user %s", user_id)
                    await message.answer("Не удалось обновить предпросмотр.")
                    return
                svc.bot_state.pending_parse_confirms.pop(token, None)
                svc.bot_state.pending_parse_confirms[new_token] = {
                    **pending,
                    "result": new_result,
                    "drafts": (*pending["drafts"][-4:], new_result["ai_text"]),
                }
                return

            svc.bot_state.pending_parse_confirms.pop(token, None)
            try:
                async with asyncio.timeout(2):
                    await callback.answer("Отправляю в Twitch…")
            except (TelegramAPIError, TimeoutError):
                LOGGER.debug("Could not acknowledge parse confirmation for user %s", user_id)
            try:
                status = await svc.parse.send_reply(user, result["context"], result["ai_text"], force=result["force"])
            except Exception:
                LOGGER.exception("Failed to send parse confirmation for user %s", user_id)
                status = "не удалось подтвердить отправку"
            if source == "autoplay" and autoplay is not None:
                await autoplay.record_delivery(user_id, result["context"], status)
            try:
                await message.edit_text(f"{_parse_summary(result)}\n\nОтправка в Twitch: {status}")
            except TelegramAPIError:
                LOGGER.warning("Unable to close parse preview for user %s", user_id)

    @router.callback_query(F.data == PARSE_CB_SET_CHAT_LIMIT)
    async def parse_set_chat_limit_callback_handler(callback: CallbackQuery, state: FSMContext) -> None:
        if await svc.require_ready_callback_user(callback) is None:
            return
        await state.set_state(RegisterStates.waiting_parse_chat_limit)
        await callback.answer()
        if isinstance(callback.message, Message):
            await callback.message.answer(
                f"Введи N для чата ({MIN_PARSE_CHAT_MESSAGES_LIMIT}..{MAX_PARSE_CHAT_MESSAGES_LIMIT}):"
            )

    @router.callback_query(F.data == PARSE_CB_SET_SPEECH_WINDOW)
    async def parse_set_speech_window_callback_handler(callback: CallbackQuery, state: FSMContext) -> None:
        if await svc.require_ready_callback_user(callback) is None:
            return
        await state.set_state(RegisterStates.waiting_parse_speech_window_minutes)
        await callback.answer()
        if isinstance(callback.message, Message):
            await callback.message.answer(
                f"Введи M минут для speech ({MIN_PARSE_SPEECH_WINDOW_MINUTES}..{MAX_PARSE_SPEECH_WINDOW_MINUTES}):"
            )

    @router.callback_query(F.data == PARSE_CB_SET_USER_PROMPT)
    async def parse_set_user_prompt_callback_handler(callback: CallbackQuery, state: FSMContext) -> None:
        if await svc.require_ready_callback_user(callback) is None:
            return
        await state.set_state(RegisterStates.waiting_parse_user_prompt)
        await callback.answer()
        if isinstance(callback.message, Message):
            await callback.message.answer(
                "Введи короткий доп промпт (до 300 символов).\n"
                "Отправь `-`, чтобы очистить."
            )

    parse_toggle_chat_parse_callback_handler = svc.build_parse_settings_toggle_handler(
        updater=lambda owner, current: svc.db.set_user_parse_chat_priority(
            owner.telegram_user_id,
            (source_settings_priority(current, "chat") + 1) % len(PARSE_SOURCE_PRIORITY_LABELS),
        ),
        success_text_builder=lambda updated: f"Приоритет чата: {PARSE_SOURCE_PRIORITY_LABELS[source_settings_priority(updated, 'chat')]}",
        sync_runtime=True,
    )
    router.callback_query(F.data == PARSE_CB_TOGGLE_CHAT_PARSE)(parse_toggle_chat_parse_callback_handler)

    parse_toggle_stt_parse_callback_handler = svc.build_parse_settings_toggle_handler(
        updater=lambda owner, current: svc.db.set_user_parse_speech_priority(
            owner.telegram_user_id,
            (source_settings_priority(current, "speech") + 1) % len(PARSE_SOURCE_PRIORITY_LABELS),
        ),
        success_text_builder=lambda updated: f"Приоритет STT: {PARSE_SOURCE_PRIORITY_LABELS[source_settings_priority(updated, 'speech')]}",
        sync_runtime=True,
    )
    router.callback_query(F.data == PARSE_CB_TOGGLE_STT_PARSE)(parse_toggle_stt_parse_callback_handler)

    parse_next_emote_level_callback_handler = svc.build_parse_settings_toggle_handler(
        updater=lambda owner, current: svc.db.set_user_parse_emote_level(
            owner.telegram_user_id,
            _next_emote_level(current.emote_level),
        ),
        success_text_builder=lambda updated: (
            f"Смайлы: {updated.emote_level}/5 ({_emote_level_label(updated.emote_level)})"
        ),
    )
    router.callback_query(F.data == PARSE_CB_TOGGLE_EMOTES)(parse_next_emote_level_callback_handler)
    router.callback_query(F.data == PARSE_CB_NEXT_EMOTE_LEVEL)(parse_next_emote_level_callback_handler)

    parse_next_reply_frequency_callback_handler = svc.build_parse_settings_toggle_handler(
        updater=lambda owner, current: svc.db.set_user_parse_reply_frequency_level(
            owner.telegram_user_id,
            _next_reply_frequency_level(current.reply_frequency_level),
        ),
        success_text_builder=lambda updated: (
            f"Частота ответа: {updated.reply_frequency_level}/5 "
            f"({_reply_frequency_label(updated.reply_frequency_level)})"
        ),
    )
    router.callback_query(F.data == PARSE_CB_NEXT_REPLY_FREQ)(parse_next_reply_frequency_callback_handler)

    parse_next_response_length_callback_handler = svc.build_parse_settings_toggle_handler(
        updater=lambda owner, current: svc.db.set_user_parse_response_length(
            owner.telegram_user_id,
            _next_parse_response_length(current.response_length),
        ),
        success_text_builder=lambda updated: (
            f"Длина ответа: {_parse_response_length_label(updated.response_length)}"
        ),
    )
    router.callback_query(F.data == PARSE_CB_NEXT_RESPONSE_LENGTH)(parse_next_response_length_callback_handler)

    moods = tuple(PARSE_REPLY_MOOD_LABELS)
    parse_next_reply_mood_callback_handler = svc.build_parse_settings_toggle_handler(
        updater=lambda owner, current: svc.db.set_user_parse_reply_mood(
            owner.telegram_user_id,
            moods[(moods.index(current.reply_mood) + 1) % len(moods)],
        ),
        success_text_builder=lambda updated: f"Настроение: {PARSE_REPLY_MOOD_LABELS[updated.reply_mood]}",
    )
    router.callback_query(F.data == PARSE_CB_NEXT_REPLY_MOOD)(parse_next_reply_mood_callback_handler)

    sensitivities = tuple(PARSE_REPLY_SENSITIVITY_LABELS)
    parse_next_reply_sensitivity_callback_handler = svc.build_parse_settings_toggle_handler(
        updater=lambda owner, current: svc.db.set_user_parse_reply_sensitivity(
            owner.telegram_user_id,
            sensitivities[(sensitivities.index(current.reply_sensitivity) + 1) % len(sensitivities)],
        ),
        success_text_builder=lambda updated: f"Порог автоплея: {PARSE_REPLY_SENSITIVITY_LABELS[updated.reply_sensitivity]}",
    )
    router.callback_query(F.data == PARSE_CB_NEXT_REPLY_SENSITIVITY)(parse_next_reply_sensitivity_callback_handler)

    @router.callback_query(F.data.startswith(PARSE_CB_CHAT_PRESET_PREFIX))
    async def parse_next_chat_preset_callback_handler(callback: CallbackQuery) -> None:
        user = await svc.require_ready_callback_user(callback)
        if user is None:
            return
        channel = (callback.data or "").removeprefix(PARSE_CB_CHAT_PRESET_PREFIX)
        if channel != user.target_channel:
            await callback.answer("Канал изменился. Открой настройки парса заново.", show_alert=True)
            return
        current = await svc.get_channel_chat_preset(user.telegram_user_id, channel)
        available = await svc.list_available_chat_presets()
        if not available and not current:
            await callback.answer("Добавь логи в папку presets/.", show_alert=True)
            return
        options = ["", *available]
        index = options.index(current) if current in options else -1
        try:
            preset_id = await svc.set_channel_chat_preset(
                user.telegram_user_id, channel, options[(index + 1) % len(options)],
            )
        except ValueError as exc:
            await callback.answer(str(exc), show_alert=True)
            return
        await callback.answer(f"Пресет: {preset_id or 'выкл'}")
        await svc.refresh_parse_settings_menu(callback, user)

    parse_toggle_punctuation_callback_handler = svc.build_parse_settings_toggle_handler(
        updater=lambda owner, current: svc.db.set_user_parse_allow_punctuation(
            owner.telegram_user_id,
            not current.allow_punctuation,
        ),
        success_text_builder=lambda updated: f"!? : {'on' if updated.allow_punctuation else 'off'}",
    )
    router.callback_query(F.data == PARSE_CB_TOGGLE_PUNCT)(parse_toggle_punctuation_callback_handler)

    parse_toggle_links_callback_handler = svc.build_parse_settings_toggle_handler(
        updater=lambda owner, current: svc.db.set_user_parse_allow_links(
            owner.telegram_user_id,
            not current.allow_links,
        ),
        success_text_builder=lambda updated: f"Ссылки: {'on' if updated.allow_links else 'off'}",
    )
    router.callback_query(F.data == PARSE_CB_TOGGLE_LINKS)(parse_toggle_links_callback_handler)

    parse_toggle_confirm_callback_handler = svc.build_parse_settings_toggle_handler(
        updater=lambda owner, current: svc.db.set_user_parse_confirm_before_send(
            owner.telegram_user_id,
            not current.confirm_before_send,
        ),
        success_text_builder=lambda updated: (
            f"Подтв. отправки: {'on' if updated.confirm_before_send else 'off'}"
        ),
    )
    router.callback_query(F.data == PARSE_CB_TOGGLE_CONFIRM)(parse_toggle_confirm_callback_handler)

    @router.callback_query(F.data == PARSE_CB_REFRESH)
    async def parse_refresh_callback_handler(callback: CallbackQuery) -> None:
        if await svc.require_ready_callback_user(callback) is None:
            return
        await callback.answer("Уже актуально.")

    @router.message(RegisterStates.waiting_parse_chat_limit, F.text)
    async def parse_chat_limit_input_handler(message: Message, state: FSMContext) -> None:
        user = await svc.require_ready_message_user(message, clear_state=state)
        if user is None:
            return

        raw = (message.text or "").strip()
        if not raw.isdigit():
            await message.answer(
                f"Нужно число {MIN_PARSE_CHAT_MESSAGES_LIMIT}..{MAX_PARSE_CHAT_MESSAGES_LIMIT}."
            )
            return
        requested = int(raw)
        settings = await svc.db.set_user_parse_chat_messages_limit(user.telegram_user_id, requested)
        if settings is None:
            await message.answer("Не удалось обновить N.")
            return
        svc.bot_state.cache_parse_settings(settings)
        await state.clear()
        await svc.send_parse_settings_menu(message, user)

    @router.message(RegisterStates.waiting_parse_speech_window_minutes, F.text)
    async def parse_speech_window_input_handler(message: Message, state: FSMContext) -> None:
        user = await svc.require_ready_message_user(message, clear_state=state)
        if user is None:
            return

        raw = (message.text or "").strip()
        if not raw.isdigit():
            await message.answer(
                f"Нужно число {MIN_PARSE_SPEECH_WINDOW_MINUTES}..{MAX_PARSE_SPEECH_WINDOW_MINUTES}."
            )
            return
        requested = int(raw)
        settings = await svc.db.set_user_parse_speech_window_minutes(user.telegram_user_id, requested)
        if settings is None:
            await message.answer("Не удалось обновить M.")
            return
        svc.bot_state.cache_parse_settings(settings)
        await state.clear()
        await svc.send_parse_settings_menu(message, user)

    @router.message(RegisterStates.waiting_parse_user_prompt, F.text)
    async def parse_user_prompt_input_handler(message: Message, state: FSMContext) -> None:
        user = await svc.require_ready_message_user(message, clear_state=state)
        if user is None:
            return

        raw = (message.text or "").strip()
        prompt_value = "" if raw == "-" else raw
        if len(prompt_value) > 300:
            await message.answer("Слишком длинно. Максимум 300 символов.")
            return
        settings = await svc.db.set_user_parse_user_prompt(user.telegram_user_id, prompt_value, max_length=300)
        if settings is None:
            await message.answer("Не удалось обновить доп промпт.")
            return
        svc.bot_state.cache_parse_settings(settings)
        await state.clear()
        await svc.send_parse_settings_menu(message, user)

    return router
