import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path

from aiogram import Bot, Dispatcher, Router
from aiogram.fsm.storage.memory import MemoryStorage

from .autoplay import DryAutoplay
from .chatcmd_helpers import _chat_command_response_with_randint, _is_chat_command_match
from .context import BotContext
from .context_documents import ContextDocuments
from .decision_trace import remember_event
from ml.chat_presets import COMMON_CHAT_EMOTES
from ml.window_analysis import event_id
from .core_defs import (
    CHANNEL_RE, _load_twitch_emote_tokens, _build_twitch_emote_pattern, _format_tg_username, twitch_emote_prompt_hints,
)
from .services import BotServices
from .state import BotState
from config import load_settings
from db import (
    Database,
)
from ml.window_embeddings import LocalWindowEncoder
from translator import OpenAIParseResponder, OpenAITranslator
from twitch import TwitchManager, TwitchViewerCounts
from voice import TwitchVoiceManager, VoiceChannelSttConfig
from voice_autoear import align_speech_times

LOGGER = logging.getLogger(__name__)


class PostgresConnectionRefusedError(RuntimeError):
    """The configured PostgreSQL endpoint rejected the startup connection."""


def create_services(
    db: Database,
    twitch_manager: TwitchManager,
    voice_manager: TwitchVoiceManager,
    voice_max_retention_minutes: int,
    parse_responder: OpenAIParseResponder,
    parse_prompt_text: str,
    bot_state: BotState,
    chat_presets_enabled: bool = False,
    parse_embedding_model: str = "",
    parse_analysis_method: str = "lexical",
) -> BotServices:
    translator = OpenAITranslator()
    embedding_path = Path(parse_embedding_model).expanduser() if parse_embedding_model else None
    twitch_emote_tokens = _load_twitch_emote_tokens()
    twitch_emote_pattern = _build_twitch_emote_pattern(twitch_emote_tokens.union(COMMON_CHAT_EMOTES.values()))

    ctx = BotContext(
        db=db,
        bot_state=bot_state,
        twitch_manager=twitch_manager,
        voice_manager=voice_manager,
        voice_max_retention_minutes=voice_max_retention_minutes,
        parse_responder=parse_responder,
        parse_prompt_text=parse_prompt_text,
        translator=translator,
        twitch_emote_pattern=twitch_emote_pattern,
        twitch_emote_prompt_hints=twitch_emote_prompt_hints(twitch_emote_tokens),
        chat_presets_enabled=chat_presets_enabled,
        parse_encoder=(
            LocalWindowEncoder(str(embedding_path.resolve()))
            if parse_analysis_method == "hybrid" and embedding_path and embedding_path.is_dir() else None
        ),
        parse_analysis_method=parse_analysis_method,
    )
    return BotServices(ctx)


def create_router(svc: BotServices, autoplay: DryAutoplay) -> Router:
    from .handlers import autoplay as autoplay_handlers, registration, channel, parse, settings, voice, chatcmd

    router = Router()
    documents = ContextDocuments()
    router.message.middleware(documents)
    router.callback_query.middleware(documents)
    router.shutdown.register(documents.close)
    channel.register_context_handler(router, svc)
    router.include_router(registration.create_router(svc))
    router.include_router(parse.create_router(svc, autoplay))
    router.include_router(settings.create_router(svc))
    router.include_router(voice.create_router(svc))
    router.include_router(chatcmd.create_router(svc))
    router.include_router(autoplay_handlers.create_router(svc, autoplay))
    router.include_router(channel.create_router(svc, autoplay))
    return router


def _check_console_secret(args: str, console_secret: str) -> tuple[bool, str]:
    """Extract and verify secret from command args. Returns (ok, remaining_args)."""
    if not console_secret:
        return True, args
    parts = args.rsplit(None, 1)
    if len(parts) < 2 or parts[-1] != console_secret:
        return False, args
    return True, parts[0]


async def console_admin_commands(
    db: Database,
    bot_state: BotState,
    shutdown_callback: Callable[[], Awaitable[None]],
    console_secret: str = "",
) -> None:
    while True:
        try:
            line = await asyncio.to_thread(input)
        except EOFError:
            return
        except Exception:
            LOGGER.exception("Console command loop error")
            await asyncio.sleep(1)
            continue

        command = line.strip()
        if not command:
            continue

        command_lower = command.lower()
        if command_lower == "/turnoff":
            LOGGER.info("Получена консольная команда /turnoff. Запускаю graceful shutdown.")
            await shutdown_callback()
            break

        if command_lower == "/block_tw" or command_lower.startswith("/block_tw "):
            raw_channel = command_lower.removeprefix("/block_tw").strip()
            if raw_channel in {"", "list"}:
                blocked_channels = await db.list_blocked_twitch_channels(limit=500)
                if not blocked_channels:
                    LOGGER.info("Список blocked Twitch-каналов пуст.")
                else:
                    LOGGER.info("Blocked Twitch-каналы (%s): %s", len(blocked_channels), ", ".join(blocked_channels))
                continue
            if not CHANNEL_RE.fullmatch(raw_channel):
                LOGGER.warning("Некорректный канал. Использование: /block_tw channel_name")
                continue
            added = await db.block_twitch_channel(raw_channel)
            for uid, recording in list(bot_state.logs.sessions.items()):
                if recording.channel == raw_channel:
                    owner = await db.get_user(uid)
                    if (owner is None or not owner.is_mod) and bot_state.logs.enabled(uid, raw_channel):
                        bot_state.logs.stop(uid)
            if added:
                LOGGER.info("Канал %s добавлен в block-лист для не-mod пользователей.", raw_channel)
            else:
                LOGGER.info("Канал %s уже в block-листе.", raw_channel)
            continue

        is_op = command_lower.startswith("/op ")
        is_deop = command_lower.startswith("/deop ")
        if not is_op and not is_deop:
            LOGGER.warning(
                "Неизвестная консольная команда: %s. Доступно: /op username secret, /deop username secret, /block_tw channel, /block_tw list, /turnoff",
                command,
            )
            continue

        raw_args = command[6:].strip() if is_deop else command[4:].strip()
        secret_ok, raw_username_part = _check_console_secret(raw_args, console_secret)
        if not secret_ok:
            LOGGER.warning("Неверный секрет для консольной команды. Команда отклонена.")
            continue
        normalized_username = raw_username_part.strip().lstrip("@").strip().lower()
        if not normalized_username:
            usage = "/deop username secret" if is_deop else "/op username secret"
            LOGGER.warning("Пустой username. Использование: %s", usage)
            continue

        updated = await db.set_mod_by_telegram_username(normalized_username, is_mod=is_op)
        if updated is None:
            LOGGER.warning("Пользователь @%s не найден в БД.", normalized_username)
            continue
        bot_state.invalidate_user_cache(updated.telegram_user_id)

        if is_op:
            LOGGER.info(
                "Пользователь %s получил mod-режим.",
                _format_tg_username(updated.telegram_username),
            )
        else:
            if bot_state.logs.enabled(updated.telegram_user_id, updated.target_channel) and await db.is_twitch_channel_blocked(updated.target_channel):
                bot_state.logs.stop(updated.telegram_user_id)
            LOGGER.info(
                "Пользователь %s лишен mod-режима.",
                _format_tg_username(updated.telegram_username),
            )


async def run(*, ui_port: int | None = None, telegram_enabled: bool = True, chat_presets: bool = False) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    if not telegram_enabled and ui_port is None:
        raise ValueError("The UI-only mode requires a local port.")
    settings = load_settings(require_telegram_token=telegram_enabled)
    db = Database(settings.database_url, settings.data_encryption_key)
    twitch_manager: TwitchManager | None = None
    viewer_counts = (TwitchViewerCounts(settings.twitch_helix_client_id, settings.twitch_helix_access_token)
                     if settings.twitch_helix_client_id and settings.twitch_helix_access_token else None)
    voice_manager: TwitchVoiceManager | None = None
    console_task: asyncio.Task[None] | None = None
    bot: Bot | None = None
    autoplay: DryAutoplay | None = None
    ui_runner = None
    bot_state = BotState()

    try:
        try:
            await db.connect()
        except ConnectionRefusedError as exc:
            raise PostgresConnectionRefusedError(
                "PostgreSQL отклонила подключение. Запусти службу PostgreSQL и проверь адрес и порт в DATABASE_URL."
            ) from exc
        await db.init_schema()

        async def process_twitch_chat_commands(
            channel: str,
            sender: str,
            message_text: str,
        ) -> None:
            text = (message_text or "").strip()
            if not text.startswith("!"):
                return
            commands = bot_state.get_cached_chat_commands(channel)
            if commands is None:
                commands = await db.list_channel_chat_commands_runtime(channel)
                bot_state.set_chat_commands_cache(channel, commands)
            if not commands:
                return
            sender_normalized = (sender or "").strip().lower()
            managed_bot_usernames = {
                (item.bot_twitch_username or "").strip().lower()
                for item in commands
                if (item.bot_twitch_username or "").strip()
            }
            if sender_normalized and sender_normalized in managed_bot_usernames:
                return
            sender_tag = ""
            if re.fullmatch(r"[a-z0-9_]{3,25}", sender_normalized):
                sender_tag = sender_normalized
            for item in commands:
                if not _is_chat_command_match(text, item.command_trigger):
                    continue
                response = _chat_command_response_with_randint(item.response_template).strip()
                if not response:
                    continue
                response_text = f"@{sender_tag} {response}".strip() if sender_tag else response
                try:
                    if twitch_manager is None:
                        continue
                    await twitch_manager.send_message_as(
                        channel=channel,
                        username=item.bot_twitch_username,
                        oauth_token=item.bot_api_key,
                        text=response_text,
                    )
                    LOGGER.info(
                        "CHAT_COMMAND_TRIGGER channel=%s trigger=%s bot=%s sender=%s tagged=%s",
                        channel,
                        item.command_trigger,
                        item.bot_twitch_username,
                        sender_normalized or "-",
                        sender_tag or "-",
                    )
                except Exception:
                    LOGGER.exception(
                        "Chat command send failed channel=%s trigger=%s bot=%s",
                        channel,
                        item.command_trigger,
                        item.bot_twitch_username,
                    )

        async def on_twitch_message(
            channel: str,
            sender: str,
            message_text: str,
            tags: dict[str, str],
        ) -> None:
            stamp = datetime.now(timezone.utc)
            related = {"twitch_message_id": tags.get("id"), "reply_parent_msg_id": tags.get("reply-parent-msg-id"),
                       "reply_parent_login": tags.get("reply-parent-user-login")}
            row_id = await db.insert_chat_message(channel, sender, message_text, received_at=stamp, **related)
            if row_id is None:
                return
            row = dict(id=row_id, sender=sender, message_text=message_text, created_at=stamp, **related)
            remember_event(bot_state, channel, row, "chat")
            if autoplay is not None and sender.casefold() not in bot_state.channel_bot_logins(channel):
                addressed = event_id(row, "chat") if related["reply_parent_login"] or "@" in message_text else ""
                autoplay.notify(
                    channel, "chat", message_text, addressed_id=addressed,
                    reply_parent_login=related["reply_parent_login"] or "",
                )
            await bot_state.logs.write(channel, "text", stamp, id=row_id, sender=sender, text=message_text,
                                       available_at=stamp.isoformat(), **related)
            await process_twitch_chat_commands(channel, sender, message_text)

        async def on_voice_transcript(
            channel: str,
            language: str,
            transcript: str,
            segment_started_at: datetime,
            segment_ended_at: datetime,
            retention_minutes: int,
            speaker_label: str | None = None,
            speaker_coverage: float | None = None,
        ) -> None:
            stamp = datetime.now(timezone.utc)
            estimated_end = segment_ended_at
            segment_started_at, segment_ended_at = align_speech_times(segment_started_at, segment_ended_at, stamp)
            row_id = await db.insert_voice_segment(
                channel=channel,
                language=language,
                transcript=transcript,
                segment_started_at=segment_started_at,
                segment_ended_at=segment_ended_at,
                retention_minutes=retention_minutes,
                max_retention_minutes=settings.voice_max_retention_minutes,
                speaker_label=speaker_label,
                speaker_coverage=speaker_coverage,
                received_at=stamp,
            )
            if row_id is None:
                return
            remember_event(bot_state, channel, dict(id=row_id, transcript=transcript, language=language,
                                                    segment_started_at=segment_started_at,
                                                    segment_ended_at=segment_ended_at, created_at=stamp,
                                                    speaker_label=speaker_label, speaker_coverage=speaker_coverage), "speech")
            if autoplay is not None:
                autoplay.notify(channel, "speech", transcript)
            clock_fields = {"estimated_ended_at": estimated_end.isoformat()} if estimated_end != segment_ended_at else {}
            await bot_state.logs.write(channel, "audio", segment_started_at, id=row_id,
                                       ended_at=segment_ended_at.isoformat(), available_at=stamp.isoformat(),
                                       text=transcript, language=language, speaker=speaker_label, coverage=speaker_coverage,
                                       **clock_fields)

        async def get_voice_retention_minutes(channel: str) -> int:
            return await db.get_channel_voice_retention_minutes(
                channel=channel,
                default_minutes=settings.voice_default_retention_minutes,
                max_minutes=settings.voice_max_retention_minutes,
            )

        async def get_voice_stt_config(channel: str) -> VoiceChannelSttConfig:
            backend, openai_key = await db.get_channel_voice_stt_config(
                channel=channel,
                default_backend=settings.voice_stt_backend,
            )
            return VoiceChannelSttConfig(
                backend=backend,
                openai_api_key=openai_key,
            )

        twitch_manager = TwitchManager(on_message=on_twitch_message)
        voice_manager = TwitchVoiceManager(
            fastwhisper_model=settings.voice_fastwhisper_model,
            openai_model=settings.voice_openai_model,
            on_transcript=on_voice_transcript,
            get_retention_minutes=get_voice_retention_minutes,
            get_stt_config=get_voice_stt_config,
            chunk_seconds=settings.voice_chunk_seconds,
            silence_threshold=settings.voice_silence_threshold,
            temp_root=settings.voice_temp_dir,
            autoear_channel=settings.voice_autoear_channel,
            autoear_python=settings.voice_autoear_python,
            autoear_root=settings.voice_autoear_root,
            autoear_diar_model=settings.voice_autoear_diar_model,
            autoear_shared=settings.voice_autoear_shared,
            on_autoear_transcript=on_voice_transcript,
        )
        parse_responder = OpenAIParseResponder(settings.parse_openai_model)

        svc = create_services(
            db=db,
            twitch_manager=twitch_manager,
            voice_manager=voice_manager,
            voice_max_retention_minutes=settings.voice_max_retention_minutes,
            parse_responder=parse_responder,
            parse_prompt_text=settings.parse_prompt_text,
            bot_state=bot_state,
            chat_presets_enabled=chat_presets,
            parse_embedding_model=settings.parse_embedding_model,
            parse_analysis_method=settings.parse_analysis_method,
        )
        bot = Bot(token=settings.telegram_bot_token) if telegram_enabled else None
        autoplay = DryAutoplay(svc, bot=bot, viewer_count=viewer_counts.get if viewer_counts else None)
        svc.autoplay = autoplay
        if ui_port is not None:
            from .local_ui import start_local_ui

            ui_runner = await start_local_ui(svc, ui_port, autoplay=autoplay)
            LOGGER.info("Local UI: http://127.0.0.1:%s/", ui_port)
        if not telegram_enabled:
            await asyncio.Event().wait()
            return

        dp = Dispatcher(storage=MemoryStorage())
        dp.include_router(create_router(svc, autoplay))
        console_task = asyncio.create_task(
            console_admin_commands(db, bot_state, dp.stop_polling, console_secret=settings.console_secret),
            name="console-admin-commands",
        )

        await dp.start_polling(bot)
    finally:
        bot_state.logs.sessions.clear()
        if ui_runner is not None:
            try:
                await ui_runner.cleanup()
            except Exception:
                LOGGER.exception("Failed to close the local UI.")
        if autoplay is not None:
            await autoplay.close()
        if viewer_counts is not None:
            await viewer_counts.close()
        if console_task is not None:
            console_task.cancel()
            try:
                await console_task
            except asyncio.CancelledError:
                pass
            except Exception:
                LOGGER.exception("Console admin task failed during shutdown.")
        if twitch_manager is not None:
            try:
                await twitch_manager.stop_all()
            except Exception:
                LOGGER.exception("Failed to stop Twitch manager during shutdown.")
        if voice_manager is not None:
            try:
                await voice_manager.stop_all()
            except Exception:
                LOGGER.exception("Failed to stop voice manager during shutdown.")
        if bot is not None:
            try:
                await bot.session.close()
            except Exception:
                LOGGER.exception("Failed to close Telegram bot session during shutdown.")
        try:
            await db.close()
        except Exception:
            LOGGER.exception("Failed to close database during shutdown.")
