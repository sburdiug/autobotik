import asyncio
import logging
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from time import perf_counter
from typing import Any
from zlib import crc32

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from ..context import BotContext
from ..core_defs import (
    ALL_LANGUAGE_OPTIONS,
    CHANNEL_RE,
    PARSE_CB_CHAT_PRESET_PREFIX,
    REGULAR_LANGUAGE_OPTIONS,
    URL_RE,
    QUESTION_EXCLAMATION_RE,
    UNICODE_EMOJI_RE,
    PARSE_EMOTE_LIMITS,
    TEXT_WORD_RE,
    _build_twitch_emote_pattern,
    _normalize_emote_level,
    _normalize_reply_frequency_level,
    _normalize_parse_response_length,
    _next_emote_level,
    _next_reply_frequency_level,
    _next_parse_response_length,
    _parse_response_length_label,
    _emote_level_label,
    _reply_frequency_label,
    _format_tg_username,
    _language_label,
    _stt_backend_title,
    parse_settings_keyboard,
    parse_settings_text,
    source_settings_priority,
    api_keys_keyboard,
    api_keys_text,
    stt_settings_keyboard,
    RegisterStates,
)
from ..core_defs import (
    SEND_MODE_PARALLEL,
    SEND_MODE_ROUND_ROBIN,
    SEND_MODE_SINGLE,
    VOICE_STT_BACKEND_FASTWHISPER,
    VOICE_STT_BACKEND_OPENAI,
)
from ..core_defs import (
    API_KEY_LANG_OFF,
    misc_settings_keyboard,
    misc_settings_text,
)
from .chat_commands_service import ChatCommandsService
from .parse_service import ParseContext, ParseService
from db import (
    ApiKeyLimitExceededError,
    ApiKeyRecord,
    Database,
    MAX_PARSE_CHAT_MESSAGES_LIMIT,
    MAX_PARSE_SPEECH_WINDOW_MINUTES,
    MIN_PARSE_CHAT_MESSAGES_LIMIT,
    MIN_PARSE_SPEECH_WINDOW_MINUTES,
    UserRecord,
)

LOGGER = logging.getLogger(__name__)


class BotServices:
    def __init__(self, ctx: BotContext) -> None:
        self.ctx = ctx
        self.commands = ChatCommandsService(self)
        self.parse = ParseService(self)
        self.autoplay = None
        self._send_mode_locks: dict[int, asyncio.Lock] = {}

    # ── PROPERTIES для удобного доступа ──────────────────────────────────────

    @property
    def db(self) -> Database:
        return self.ctx.db

    @property
    def bot_state(self):
        return self.ctx.bot_state

    # ── HELPER METHODS ────────────────────────────────────────────────────────

    async def get_parse_settings(self, user_id: int, force_refresh: bool = False) -> Any | None:
        if not force_refresh:
            cached = self.bot_state.get_cached_parse_settings(user_id)
            if cached is not None:
                return cached
        settings = await self.db.ensure_user_parse_settings(user_id)
        if settings is None:
            self.bot_state.parse_settings_cache.pop(user_id, None)
            return None
        self.bot_state.cache_parse_settings(settings)
        return settings

    async def set_parse_reply_mood(self, user_id: int, reply_mood: str) -> Any | None:
        settings = await self.db.set_user_parse_reply_mood(user_id, reply_mood)
        if settings is not None:
            self.bot_state.cache_parse_settings(settings)
        return settings

    async def list_available_chat_presets(self) -> list[str]:
        from ml.chat_presets import list_chat_presets

        return await asyncio.to_thread(list_chat_presets)

    async def list_chat_preset_assignments(self, user_id: int) -> dict[str, str]:
        return await self.db.list_user_chat_preset_assignments(user_id)

    async def get_channel_chat_preset(self, user_id: int, channel: str) -> str:
        channel = channel.strip().lower()
        if not CHANNEL_RE.fullmatch(channel):
            return ""
        preset_id = await self.db.get_user_channel_chat_preset(user_id, channel)
        if preset_id is not None:
            return preset_id
        if getattr(self.ctx, "chat_presets_enabled", False) and channel in await self.list_available_chat_presets():
            return channel
        return ""

    async def set_channel_chat_preset(self, user_id: int, channel: str, preset_id: str) -> str:
        from ml.chat_presets import load_chat_preset

        channel = channel.strip().lower()
        if not CHANNEL_RE.fullmatch(channel):
            raise ValueError("Введите Twitch-логин канала.")
        if preset_id:
            if preset_id not in await self.list_available_chat_presets():
                raise ValueError("Выберите пресет из списка.")
            try:
                await asyncio.to_thread(load_chat_preset, preset_id)
            except (OSError, ValueError) as exc:
                raise ValueError("Не удалось прочитать пресет. Проверьте логи в папке presets/.") from exc
        await self.db.set_user_channel_chat_preset(user_id, channel, preset_id)
        return preset_id

    async def cancel_pending_parse_confirms_for_user(
        self, user_id: int, tg_bot: Bot | None = None, *, channel: str | None = None, source: str | None = None,
    ) -> int:
        tokens = [
            token
            for token, item in self.bot_state.pending_parse_confirms.items()
            if int(item.get("user_id", 0)) == user_id and (channel is None or item.get("channel") == channel)
            and (source is None or item.get("source", "telegram") == source)
        ]
        if not tokens:
            return 0
        cancelled = 0
        for token in tokens:
            payload = self.bot_state.pending_parse_confirms.pop(token, None)
            if payload is None:
                continue
            cancelled += 1
            if tg_bot is None:
                continue
            chat_id = payload.get("chat_id")
            message_id = payload.get("message_id")
            if isinstance(chat_id, int) and isinstance(message_id, int):
                try:
                    await tg_bot.edit_message_reply_markup(
                        chat_id=chat_id,
                        message_id=message_id,
                        reply_markup=None,
                    )
                except TelegramBadRequest:
                    pass
                except TelegramAPIError:
                    LOGGER.exception(
                        "Failed to clear parse confirm keyboard user_id=%s chat_id=%s message_id=%s",
                        user_id,
                        chat_id,
                        message_id,
                    )
        return cancelled

    def sanitize_parse_output_text(
        self,
        text: str,
        emote_level: int,
        allow_punctuation: bool,
        allow_links: bool,
        *,
        channel_emotes: tuple[str, ...] = (),
        word_limit: int | None = None,
        preserve_punctuation: bool = False,
    ) -> str:
        text = (text or "").strip()
        parts = URL_RE.split(text) if allow_links else [URL_RE.sub(" ", text)]
        global_pattern = self.ctx.twitch_emote_pattern
        channel_names = {name.casefold(): name for name in channel_emotes}
        channel_pattern = _build_twitch_emote_pattern(set(channel_emotes))
        native_patterns = [pattern.pattern for pattern in (global_pattern, channel_pattern) if pattern is not None]
        native = re.compile("|".join(native_patterns), re.IGNORECASE) if native_patterns else None
        level = _normalize_emote_level(emote_level)
        limit = PARSE_EMOTE_LIMITS[level]
        prefer_native = 0 < level < 4 and native is not None and any(native.search(part) for part in parts[::2])
        allowed_pattern = native if prefer_native else re.compile(
            "|".join([*native_patterns, UNICODE_EMOJI_RE.pattern]), re.IGNORECASE,
        )
        used = 0

        def cap_emotes(match: re.Match[str]) -> str:
            nonlocal used
            if used >= limit:
                return " "
            used += 1
            name = match.group()
            return channel_names.get(name.casefold(), name)

        # Captured URLs are at odd indices and retain their original syntax.
        for index in range(0, len(parts), 2):
            part = parts[index]
            if not allow_punctuation:
                part = QUESTION_EXCLAMATION_RE.sub("", part)
            if prefer_native:
                part = UNICODE_EMOJI_RE.sub(" ", part)
            part = allowed_pattern.sub(cap_emotes, part)
            parts[index] = part if preserve_punctuation else part.replace("—", " ")
        rendered = " ".join("".join(parts).split()[:word_limit])
        if not preserve_punctuation:
            rendered = rendered.rstrip(",;:")
        if level >= 4 and rendered:
            without_links = URL_RE.sub(" ", rendered)
            present = [match.group().casefold() for match in allowed_pattern.finditer(without_links)]
            reply_words = " ".join(allowed_pattern.sub(" ", without_links).split())
            rotation = crc32(reply_words.encode())
            # Keep draft and send formatting stable while varying the minimum for level four.
            bucket = rotation % 10
            minimum = 2 if level == 5 or bucket < 6 else int(bucket < 9)
            for pool in (channel_emotes, tuple(self.ctx.twitch_emote_prompt_hints), ("🙂", "🙌")):
                if len(present) >= minimum:
                    break
                if not pool:
                    continue
                start = rotation % len(pool)
                for emote in pool[start:] + pool[:start]:
                    if emote.casefold() not in present:
                        rendered = f"{rendered} {emote}"
                        present.append(emote.casefold())
                    if len(present) >= minimum:
                        break
        return rendered

    @staticmethod
    def _token_set(value: str) -> set[str]:
        text = (value or "").strip().lower()
        if not text:
            return set()
        return {token for token in TEXT_WORD_RE.findall(text) if token}

    @staticmethod
    def _jaccard_similarity(left: str, right: str) -> float:
        left_tokens = BotServices._token_set(left)
        right_tokens = BotServices._token_set(right)
        if not left_tokens or not right_tokens:
            return 0.0
        union = left_tokens | right_tokens
        if not union:
            return 0.0
        return float(len(left_tokens & right_tokens) / len(union))

    @staticmethod
    def _is_prompt_loop(
        candidate_text: str,
        user_prompt_text: str,
        previous_output_text: str,
    ) -> bool:
        current = (candidate_text or "").strip()
        if not current:
            return True
        previous = (previous_output_text or "").strip()
        if previous and current.lower() == previous.lower():
            return True
        user_prompt = (user_prompt_text or "").strip()
        if not user_prompt:
            return False
        lexical_overlap = BotServices._jaccard_similarity(current, user_prompt)
        if lexical_overlap >= 0.72 and len(current) >= max(20, int(len(user_prompt) * 0.6)):
            return True
        return False

    @staticmethod
    def is_user_ready(user: UserRecord) -> bool:
        return bool(user.twitch_username and user.twitch_oauth_token)

    @staticmethod
    def _user_with_twitch_credentials(
        user: UserRecord,
        twitch_username: str,
        twitch_oauth_token: str,
    ) -> UserRecord:
        return UserRecord(
            telegram_user_id=user.telegram_user_id,
            telegram_username=user.telegram_username,
            twitch_username=twitch_username,
            twitch_oauth_token=twitch_oauth_token,
            target_channel=user.target_channel,
            openapi_key=user.openapi_key,
            send_mode=user.send_mode,
            single_api_key_id=user.single_api_key_id,
            is_mod=user.is_mod,
            created_at=user.created_at,
            updated_at=user.updated_at,
        )

    async def is_channel_blocked_for_non_mod(self, user: UserRecord, channel: str) -> bool:
        if user.is_mod:
            return False
        return await self.db.is_twitch_channel_blocked(channel)

    async def ensure_channel_allowed_message(self, message: Message, user: UserRecord) -> bool:
        if await self.is_channel_blocked_for_non_mod(user, user.target_channel):
            await message.answer(
                f"Канал `{user.target_channel}` заблокирован для не-mod пользователей.\n"
                "Смени канал через кнопку `Смена канала`."
            )
            return False
        return True

    async def ensure_channel_allowed_callback(self, callback: CallbackQuery, user: UserRecord) -> bool:
        if await self.is_channel_blocked_for_non_mod(user, user.target_channel):
            await callback.answer(
                f"Канал {user.target_channel} заблокирован для не-mod пользователей.",
                show_alert=True,
            )
            return False
        return True

    @staticmethod
    def language_options_for_user(user: UserRecord) -> list[tuple[str, str]]:
        if user.is_mod:
            return ALL_LANGUAGE_OPTIONS
        return REGULAR_LANGUAGE_OPTIONS

    async def get_user_synced(self, message: Message | CallbackQuery) -> UserRecord | None:
        tg_user = message.from_user
        if tg_user is None:
            return None
        current_tg_username = tg_user.username or ""
        cached = self.bot_state.get_cached_user(tg_user.id)
        if cached is not None:
            if cached.telegram_username != current_tg_username:
                await self.db.update_telegram_username(tg_user.id, current_tg_username)
                self.bot_state.invalidate_user_cache(tg_user.id)
            else:
                return cached
        user = await self.db.get_user(tg_user.id)
        if user is not None:
            self.bot_state.set_user_cache(user)
        return user

    async def ensure_activated_message(self, message: Message, user: UserRecord) -> bool:
        if user.telegram_user_id in self.bot_state.activated_users:
            return True
        await message.answer("После перезапуска отправь /start для активации.")
        return False

    async def ensure_activated_callback(self, callback: CallbackQuery, user: UserRecord) -> bool:
        if user.telegram_user_id in self.bot_state.activated_users:
            return True
        await callback.answer("После перезапуска нажми /start.", show_alert=True)
        return False

    async def require_ready_message_user(
        self,
        message: Message,
        *,
        require_channel_allowed: bool = False,
        clear_state: FSMContext | None = None,
        not_ready_text: str = "Сначала отправь /start и пройди регистрацию.",
    ) -> UserRecord | None:
        if message.from_user is None:
            if clear_state is not None:
                await clear_state.clear()
            return None
        user = await self.get_user_synced(message)
        if user is None or not self.is_user_ready(user):
            if clear_state is not None:
                await clear_state.clear()
            await message.answer(not_ready_text)
            return None
        if not await self.ensure_activated_message(message, user):
            if clear_state is not None:
                await clear_state.clear()
            return None
        if require_channel_allowed and not await self.ensure_channel_allowed_message(message, user):
            if clear_state is not None:
                await clear_state.clear()
            return None
        return user

    async def require_ready_callback_user(
        self,
        callback: CallbackQuery,
        *,
        require_channel_allowed: bool = False,
        not_ready_text: str = "Сначала пройди регистрацию через /start.",
    ) -> UserRecord | None:
        user = await self.get_user_synced(callback)
        if user is None or not self.is_user_ready(user):
            await callback.answer(not_ready_text, show_alert=True)
            return None
        if not await self.ensure_activated_callback(callback, user):
            return None
        if require_channel_allowed and not await self.ensure_channel_allowed_callback(callback, user):
            return None
        return user

    async def activate_local_user(self, user: UserRecord) -> None:
        if not self.is_user_ready(user) or await self.is_channel_blocked_for_non_mod(user, user.target_channel):
            raise ValueError("Профиль или канал недоступен.")
        user_id = user.telegram_user_id
        was_active = user_id in self.bot_state.activated_users
        self.bot_state.activated_users.add(user_id)
        try:
            await self.sync_runtime_clients(user)
        except Exception:
            if not was_active:
                self.bot_state.activated_users.discard(user_id)
            raise

    async def disconnect_user(self, uid: int) -> None:
        self.bot_state.logs.stop(uid)
        self.bot_state.activated_users.discard(uid)
        await self.cancel_pending_parse_confirms_for_user(uid)
        self.bot_state.analysis_traces.pop(uid, None)
        self.bot_state.generation_traces.pop(uid, None)
        self.bot_state.live_profile_channels.pop(uid, None)
        self.bot_state.profile_bot_logins.pop(uid, None)
        if self.autoplay is not None:
            await self.autoplay.stop(uid)
        await self.ctx.twitch_manager.remove_client(uid)
        await self.ctx.voice_manager.remove_client(uid)

    async def set_recording(self, user: UserRecord, enabled: bool) -> None:
        uid, channel = user.telegram_user_id, user.target_channel
        logs = self.bot_state.logs
        if enabled:
            current = await self.db.get_user(uid)
            if current is None or current.target_channel != channel:
                raise ValueError("Канал изменился. Открой настройки снова.")
            user = current
            if await self.is_channel_blocked_for_non_mod(user, channel):
                raise ValueError("Канал заблокирован для этого профиля.")
            if uid not in self.bot_state.activated_users:
                raise ValueError("Сначала подключи профиль.")
            logs.start(uid, channel)
        else:
            logs.stop(uid)
        if uid in self.bot_state.activated_users:
            try:
                await self.sync_runtime_clients(user)
            except BaseException:
                logs.stop(uid)
                raise

    async def clear_context(self, user: UserRecord, autoplay=None, tg_bot: Bot | None = None) -> None:
        uid, channel = user.telegram_user_id, user.target_channel
        since = datetime.now(timezone.utc)
        key = (uid, channel)
        self.bot_state.context_versions[key] = self.bot_state.context_versions.get(key, 0) + 1
        async with self.bot_state.reset_operation(uid):
            await self.db.clear_channel_context(uid, channel, since)
            self.bot_state.context_reset_times[key] = since.isoformat()
            if autoplay is not None:
                autoplay.clear_context(uid)
            await self.bot_state.logs.write_reset(uid, channel, since)
            await self.cancel_pending_parse_confirms_for_user(uid, tg_bot=tg_bot, channel=channel)

    async def set_send_mode(self, user: UserRecord, mode: str, *, key_id: int | None = None) -> UserRecord | None:
        uid = user.telegram_user_id
        async with self._send_mode_locks.setdefault(uid, asyncio.Lock()):
            try:
                updated = await self.db.update_send_mode(uid, mode, single_api_key_id=key_id)
            except ValueError as exc:
                raise ValueError("Выбери включённый Twitch-аккаунт.") from exc
            if updated is not None:
                self.bot_state.invalidate_user_cache(uid)
                self.bot_state.mod_round_robin_index.pop(uid, None)
                if uid in self.bot_state.activated_users:
                    await self.sync_runtime_clients(updated)
            return updated

    async def sync_runtime_clients(self, user: UserRecord) -> None:
        uid, channel = user.telegram_user_id, user.target_channel
        if self.autoplay is not None:
            await self.autoplay.channel_changed(uid, channel)
        if uid in self.bot_state.activated_users:
            self.bot_state.live_profile_channels[uid] = channel
        logs = self.bot_state.logs
        if not logs.enabled(uid, channel):
            logs.stop(uid)
        parse_settings = await self.get_parse_settings(user.telegram_user_id)
        parse_chat_enabled = True if parse_settings is None else bool(parse_settings.parse_chat_enabled)
        parse_speech_enabled = True if parse_settings is None else bool(parse_settings.parse_speech_enabled)

        voice_settings = await self.db.ensure_user_voice_settings(user.telegram_user_id)
        voice_enabled = True if voice_settings is None else bool(voice_settings.is_enabled)

        recording = logs.enabled(uid, channel)
        chat_available = False
        account_logins = {user.twitch_username.lower()}
        if parse_chat_enabled or recording:
            keys = await self.ensure_primary_api_key(user, force_refresh=True)
            active_keys = self._active_api_keys(keys)
            account_logins.update(key.twitch_username.lower() for key in active_keys)
            listener_user = user
            if active_keys:
                if user.send_mode == SEND_MODE_SINGLE:
                    selected = next((key for key in active_keys if key.id == user.single_api_key_id), active_keys[0])
                elif user.send_mode == SEND_MODE_PARALLEL:
                    selected = active_keys[0]
                else:
                    idx = self.bot_state.mod_round_robin_index.get(user.telegram_user_id, 0) % len(active_keys)
                    selected = active_keys[idx]
                listener_user = self._user_with_twitch_credentials(
                    user,
                    selected.twitch_username,
                    selected.api_key,
                )
            elif user.is_mod:
                # Mod users with zero enabled keys should not connect chat listener.
                await self.ctx.twitch_manager.remove_client(user.telegram_user_id)
                listener_user = None

            if listener_user is not None:
                await self.ctx.twitch_manager.upsert_client(listener_user)
                chat_available = True
        else:
            await self.ctx.twitch_manager.remove_client(user.telegram_user_id)

        await self.ctx.voice_manager.upsert_client(
            user,
            voice_enabled=bool(voice_enabled and (parse_speech_enabled or recording)),
        )
        logs.sources(uid, channel, chat_available, voice_enabled)
        if uid in self.bot_state.activated_users:
            self.bot_state.profile_bot_logins[uid] = account_logins

    async def ensure_primary_api_key(self, user: UserRecord, force_refresh: bool = False) -> list[ApiKeyRecord]:
        user_id = user.telegram_user_id
        if not force_refresh:
            cached = self.bot_state.get_cached_api_keys(user_id)
            if cached is not None:
                return cached

        keys = await self.db.list_api_keys(user_id)
        if keys:
            self.bot_state.set_api_keys_cache(user_id, keys)
            return keys
        try:
            await self.db.upsert_api_key(
                telegram_user_id=user_id,
                key_name="primary",
                twitch_username=user.twitch_username,
                api_key=user.twitch_oauth_token,
                allow_multiple=bool(user.is_mod),
            )
            self.bot_state.invalidate_user_cache(user_id)
        except Exception:
            LOGGER.exception("Failed to bootstrap primary API key for user %s", user_id)
        keys = await self.db.list_api_keys(user_id)
        self.bot_state.set_api_keys_cache(user_id, keys)
        return keys

    async def translate_for_key(self, user: UserRecord, key: ApiKeyRecord, text: str) -> str:
        if key.language_code == API_KEY_LANG_OFF:
            return text
        started = perf_counter()
        translated = await self.ctx.translator.translate_keep_style(
            api_key=user.openapi_key,
            text=text,
            language_code=key.language_code,
        )
        LOGGER.info("TWITCH_SEND_TRANSLATION language=%s time_ms=%.0f", key.language_code, (perf_counter() - started) * 1000)
        return translated if translated else text

    async def translate_by_languages(self, user: UserRecord, text: str, language_codes: set[str]) -> dict[str, str]:
        result: dict[str, str] = {}

        async def translate_one(language_code: str) -> tuple[str, str]:
            if language_code == API_KEY_LANG_OFF:
                return language_code, text
            translated = await self.ctx.translator.translate_keep_style(
                api_key=user.openapi_key,
                text=text,
                language_code=language_code,
            )
            return language_code, translated if translated else text

        tasks = [translate_one(language_code) for language_code in language_codes]
        task_results = await asyncio.gather(*tasks, return_exceptions=True)
        for item in task_results:
            if isinstance(item, Exception):
                LOGGER.exception("Language translation task failed", exc_info=item)
                continue
            language_code, translated_text = item
            result[language_code] = translated_text

        for language_code in language_codes:
            if language_code not in result:
                result[language_code] = text
        return result

    async def send_text_to_twitch(
        self,
        user: UserRecord,
        text: str,
        target_channel: str | None = None,
        *,
        prepare_text: Callable[[str], str] | None = None,
        on_sent: Callable[[str], None] | None = None,
        pinned_account: tuple[int | None, str] | None = None,
        prepared_language: str | None = None,
    ) -> tuple[UserRecord, str]:
        send_channel = (target_channel or user.target_channel or "").strip().lower()
        if not send_channel:
            raise RuntimeError("target_channel_empty")
        keys = (await self.ensure_primary_api_key(user, force_refresh=True)
                if pinned_account else await self.ensure_primary_api_key(user))
        active_keys = [k for k in keys if k.is_enabled and k.twitch_username and k.api_key]
        if pinned_account:
            account_id, login = pinned_account
            if account_id is None and not active_keys and login == user.twitch_username.lower():
                credentials = user.twitch_oauth_token
                prepared = text
            else:
                account = next((key for key in active_keys
                                if key.id == account_id and key.twitch_username.lower() == login), None)
                if account is None:
                    raise ValueError("Аккаунт черновика отключён или изменился.")
                credentials = account.api_key
                prepared = (text if account.language_code == prepared_language
                            else await self.translate_for_key(user, account, text))
            if prepare_text is not None:
                prepared = prepare_text(prepared)
            await self.ctx.twitch_manager.send_message_as(send_channel, login, credentials, prepared)
            if active_keys and user.send_mode != SEND_MODE_SINGLE:
                index = next(i for i, key in enumerate(active_keys) if key.id == account_id)
                self.bot_state.mod_round_robin_index[user.telegram_user_id] = (index + 1) % len(active_keys)
            if on_sent is not None:
                on_sent(prepared)
            return user, f"Отправлено в {send_channel} ({login})"
        if active_keys:
            if user.send_mode == SEND_MODE_PARALLEL:
                language_codes = {key.language_code for key in active_keys}
                translated_by_language = await self.translate_by_languages(user, text, language_codes)

                async def send_for_key(key: ApiKeyRecord) -> bool:
                    translated_text = translated_by_language.get(key.language_code, text)
                    if prepare_text is not None:
                        translated_text = prepare_text(translated_text)
                    await self.ctx.twitch_manager.send_message_as(
                        channel=send_channel,
                        username=key.twitch_username,
                        oauth_token=key.api_key,
                        text=translated_text,
                    )
                    if on_sent is not None:
                        on_sent(translated_text)
                    return True

                tasks = [send_for_key(key) for key in active_keys]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                success_count = sum(1 for item in results if not isinstance(item, Exception))
                if success_count == 0:
                    raise RuntimeError("parallel_send_failed")
                return user, f"Отправлено в {send_channel} параллельно ({success_count}/{len(active_keys)} акк.)"

            if user.send_mode == SEND_MODE_SINGLE:
                selected = next((k for k in active_keys if k.id == user.single_api_key_id), None)
                if selected is None:
                    selected = active_keys[0]
                    updated_user = await self.db.update_send_mode(
                        user.telegram_user_id,
                        SEND_MODE_SINGLE,
                        single_api_key_id=selected.id,
                    )
                    if updated_user is not None:
                        user = updated_user
                        self.bot_state.invalidate_user_cache(user.telegram_user_id)
                prepared_text = await self.translate_for_key(user, selected, text)
                if prepare_text is not None:
                    prepared_text = prepare_text(prepared_text)
                await self.ctx.twitch_manager.send_message_as(
                    channel=send_channel,
                    username=selected.twitch_username,
                    oauth_token=selected.api_key,
                    text=prepared_text,
                )
                if on_sent is not None:
                    on_sent(prepared_text)
                return user, f"Отправлено в {send_channel} (single: {selected.twitch_username})"

            idx = self.bot_state.mod_round_robin_index.get(user.telegram_user_id, 0) % len(active_keys)
            selected = active_keys[idx]
            self.bot_state.mod_round_robin_index[user.telegram_user_id] = (idx + 1) % len(active_keys)
            prepared_text = await self.translate_for_key(user, selected, text)
            if prepare_text is not None:
                prepared_text = prepare_text(prepared_text)
            await self.ctx.twitch_manager.send_message_as(
                channel=send_channel,
                username=selected.twitch_username,
                oauth_token=selected.api_key,
                text=prepared_text,
            )
            if on_sent is not None:
                on_sent(prepared_text)
            return user, f"Отправлено в {send_channel} (по очереди: {selected.twitch_username})"

        if prepare_text is not None:
            text = prepare_text(text)
        # For default channel sends, prefer connected listener path to keep behavior
        # consistent with direct chat forwarding.
        if target_channel is None or send_channel == user.target_channel:
            sent = await self.ctx.twitch_manager.send_message(user.telegram_user_id, text)
            if sent:
                if on_sent is not None:
                    on_sent(text)
                return user, f"Отправлено в Twitch канал {send_channel}"

        await self.ctx.twitch_manager.send_message_as(
            channel=send_channel,
            username=user.twitch_username,
            oauth_token=user.twitch_oauth_token,
            text=text,
        )
        if on_sent is not None:
            on_sent(text)
        return user, f"Отправлено в Twitch канал {send_channel}"

    async def send_api_menu(self, chat_message: Message, user: UserRecord) -> None:
        keys = await self.ensure_primary_api_key(user)
        rr_index = self.bot_state.mod_round_robin_index.get(user.telegram_user_id, 0)
        voice_settings = await self.db.ensure_user_voice_settings(user.telegram_user_id)
        stt_line = (
            f"{'on' if voice_settings and voice_settings.is_enabled else 'off'} | "
            f"{_stt_backend_title(voice_settings.stt_backend if voice_settings else VOICE_STT_BACKEND_FASTWHISPER)} | "
            f"{voice_settings.retention_minutes if voice_settings else 1}м"
        )
        await chat_message.answer(
            api_keys_text(user, keys, rr_index, stt_line=stt_line),
            reply_markup=api_keys_keyboard(user, keys, recording=self.bot_state.logs.enabled(user.telegram_user_id, user.target_channel)),
        )

    async def refresh_api_menu(self, callback: CallbackQuery, user: UserRecord) -> None:
        keys = await self.ensure_primary_api_key(user)
        rr_index = self.bot_state.mod_round_robin_index.get(user.telegram_user_id, 0)
        voice_settings = await self.db.ensure_user_voice_settings(user.telegram_user_id)
        stt_line = (
            f"{'on' if voice_settings and voice_settings.is_enabled else 'off'} | "
            f"{_stt_backend_title(voice_settings.stt_backend if voice_settings else VOICE_STT_BACKEND_FASTWHISPER)} | "
            f"{voice_settings.retention_minutes if voice_settings else 1}м"
        )
        if isinstance(callback.message, Message):
            await callback.message.edit_text(
                api_keys_text(user, keys, rr_index, stt_line=stt_line),
                reply_markup=api_keys_keyboard(user, keys, recording=self.bot_state.logs.enabled(user.telegram_user_id, user.target_channel)),
            )
            return
        await callback.answer()

    @staticmethod
    def parse_api_key_id(data: str | None, prefix: str) -> int | None:
        if not data or not data.startswith(prefix):
            return None
        raw = data[len(prefix):]
        if not raw.isdigit():
            return None
        return int(raw)

    @staticmethod
    def parse_language_payload(data: str | None) -> tuple[int, str] | None:
        from bot.core_defs import API_CB_LANG_SET_PREFIX
        if not data or not data.startswith(API_CB_LANG_SET_PREFIX):
            return None
        raw = data[len(API_CB_LANG_SET_PREFIX):]
        if ":" not in raw:
            return None
        key_id_raw, language_code = raw.split(":", 1)
        if not key_id_raw.isdigit():
            return None
        return int(key_id_raw), language_code.strip().lower()

    @staticmethod
    def parse_stt_retention_minutes(data: str | None) -> int | None:
        from bot.core_defs import SETTINGS_CB_STT_RETENTION_PREFIX
        if not data or not data.startswith(SETTINGS_CB_STT_RETENTION_PREFIX):
            return None
        raw = data[len(SETTINGS_CB_STT_RETENTION_PREFIX):]
        if not raw.isdigit():
            return None
        return int(raw)

    def render_stt_settings(self, settings: Any) -> InlineKeyboardMarkup:
        return stt_settings_keyboard(
            enabled=settings.is_enabled,
            backend=settings.stt_backend,
            retention_minutes=settings.retention_minutes,
            max_retention_minutes=self.ctx.voice_max_retention_minutes,
        )

    async def refresh_stt_settings_menu(self, callback: CallbackQuery, settings: Any, channel: str) -> None:
        if isinstance(callback.message, Message):
            await callback.message.edit_text(
                f"Распознавание речи · #{channel}\n{self.ctx.voice_manager.backend_status(channel)}",
                reply_markup=self.render_stt_settings(settings),
            )

    async def require_voice_settings_for_callback(
        self,
        callback: CallbackQuery,
        user: UserRecord,
    ) -> Any | None:
        settings = await self.db.ensure_user_voice_settings(user.telegram_user_id)
        if settings is None:
            await callback.answer("Не удалось загрузить STT настройки.", show_alert=True)
            return None
        return settings

    async def apply_stt_settings_update(
        self,
        callback: CallbackQuery,
        user: UserRecord,
        updater: Callable[[UserRecord, Any], Awaitable[Any | None]],
        success_text: str | Callable[[Any], str],
        *,
        update_error_text: str,
        sync_runtime: bool = False,
        current_settings: Any | None = None,
    ) -> None:
        current = current_settings
        if current is None:
            current = await self.require_voice_settings_for_callback(callback, user)
            if current is None:
                return
        updated = await updater(user, current)
        if updated is None:
            await callback.answer(update_error_text, show_alert=True)
            return
        if sync_runtime:
            await self.sync_runtime_clients(user)
        text = success_text(updated) if callable(success_text) else success_text
        await callback.answer(text)
        await self.refresh_stt_settings_menu(callback, updated, user.target_channel)

    @staticmethod
    def render_parse_settings(
        settings: Any, channel: str = "", preset_id: str = "",
    ) -> tuple[str, InlineKeyboardMarkup]:
        chat_priority = source_settings_priority(settings, "chat")
        speech_priority = source_settings_priority(settings, "speech")
        text, keyboard = (
            parse_settings_text(
                settings.chat_messages_limit,
                settings.speech_window_minutes,
                chat_priority,
                speech_priority,
                settings.confirm_before_send,
                settings.reply_frequency_level,
                settings.user_parse_prompt,
                settings.response_length,
                settings.emote_level,
                settings.allow_punctuation,
                settings.allow_links,
                reply_mood=settings.reply_mood,
                reply_sensitivity=settings.reply_sensitivity,
            ),
            parse_settings_keyboard(
                settings.chat_messages_limit,
                settings.speech_window_minutes,
                chat_priority,
                speech_priority,
                settings.confirm_before_send,
                settings.reply_frequency_level,
                settings.user_parse_prompt,
                settings.response_length,
                settings.emote_level,
                settings.allow_punctuation,
                settings.allow_links,
                reply_mood=settings.reply_mood,
                reply_sensitivity=settings.reply_sensitivity,
            ),
        )
        if channel:
            preset_label = preset_id or "выкл"
            text += f"\nПресет @{channel}: {preset_label}"
            keyboard.inline_keyboard.append([
                InlineKeyboardButton(
                    text=f"💾 Пресет: {preset_label}",
                    callback_data=f"{PARSE_CB_CHAT_PRESET_PREFIX}{channel}",
                ),
            ])
        return text, keyboard

    async def require_parse_settings_for_callback(
        self,
        callback: CallbackQuery,
        user: UserRecord,
    ) -> Any | None:
        settings = await self.get_parse_settings(user.telegram_user_id, force_refresh=True)
        if settings is None:
            await callback.answer("Не удалось загрузить настройки.", show_alert=True)
            return None
        return settings

    def build_parse_settings_toggle_handler(
        self,
        updater: Callable[[UserRecord, Any], Awaitable[Any | None]],
        success_text_builder: Callable[[Any], str],
        *,
        sync_runtime: bool = False,
        update_error_text: str = "Не удалось обновить настройку.",
    ) -> Callable[[CallbackQuery], Awaitable[None]]:
        svc = self

        async def _handler(callback: CallbackQuery) -> None:
            user = await svc.require_ready_callback_user(callback)
            if user is None:
                return
            current = await svc.require_parse_settings_for_callback(callback, user)
            if current is None:
                return
            updated = await updater(user, current)
            if updated is None:
                await callback.answer(update_error_text, show_alert=True)
                return
            svc.bot_state.cache_parse_settings(updated)
            if sync_runtime:
                await svc.sync_runtime_clients(user)
            await callback.answer(success_text_builder(updated))
            await svc.refresh_parse_settings_menu(callback, user)

        return _handler

    async def send_parse_settings_menu(self, chat_message: Message, user: UserRecord) -> None:
        settings = await self.get_parse_settings(user.telegram_user_id)
        if settings is None:
            await chat_message.answer("Не удалось загрузить настройки парса.")
            return
        preset_id = await self.get_channel_chat_preset(user.telegram_user_id, user.target_channel)
        text, keyboard = self.render_parse_settings(settings, user.target_channel, preset_id)
        await chat_message.answer(
            text,
            reply_markup=keyboard,
        )

    async def refresh_parse_settings_menu(self, callback: CallbackQuery, user: UserRecord) -> None:
        settings = await self.get_parse_settings(user.telegram_user_id, force_refresh=True)
        if settings is None:
            await callback.answer("Не удалось загрузить настройки парса.", show_alert=True)
            return
        preset_id = await self.get_channel_chat_preset(user.telegram_user_id, user.target_channel)
        text, keyboard = self.render_parse_settings(settings, user.target_channel, preset_id)
        if isinstance(callback.message, Message):
            try:
                await callback.message.edit_text(
                    text,
                    reply_markup=keyboard,
                )
            except TelegramBadRequest as exc:
                if "message is not modified" not in str(exc).lower():
                    raise
            return
        await callback.answer()

    async def send_misc_menu(self, chat_message: Message, user: UserRecord) -> None:
        if not user.is_mod:
            await chat_message.answer("Доступно только для mod.")
            return
        await chat_message.answer(
            misc_settings_text(user),
            reply_markup=misc_settings_keyboard(user),
        )

    @staticmethod
    def _active_api_keys(keys: list[ApiKeyRecord]) -> list[ApiKeyRecord]:
        return [key for key in keys if key.is_enabled and key.twitch_username and key.api_key]

    async def run_parse_for_user(
        self, user: UserRecord, *, context: ParseContext | None = None,
        previous_drafts: tuple[str, ...] = (), force: bool = False, respect_auto_gate: bool = False,
    ) -> dict[str, Any]:
        return await self.parse.run_parse_for_user(user, context=context, previous_drafts=previous_drafts,
                                                  force=force, respect_auto_gate=respect_auto_gate)
