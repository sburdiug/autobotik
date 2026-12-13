from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter
from typing import TYPE_CHECKING, Any

from ml.window_analysis import WindowAnalysis, analyze_window, event_id, open_question_window
from db import ParseUserSettingsRecord, UserRecord
from twitch import TWITCH_MAX_MESSAGE_LENGTH
from .parse_memory import auto_reply_decision, auto_send_wait_seconds, context_already_answered, similar_reply
from ..core_defs import (
    API_KEY_LANG_OFF, CHANNEL_RE,
    SEND_MODE_SINGLE,
    PARSE_RESPONSE_LENGTH_SHORT,
    PARSE_RESPONSE_LENGTH_LONG,
    PARSE_RESPONSE_LENGTH_MEDIUM,
    _normalize_emote_level,
    _normalize_reply_frequency_level,
    _normalize_parse_response_length,
    _language_label,
    _format_tg_username,
    source_settings_priority,
)
from ..decision_trace import remember_analysis, trace_for_context

if TYPE_CHECKING:
    from . import BotServices

LOGGER = logging.getLogger(__name__)
_CONTEXT_WORD = re.compile(r"\b(?:контекст\w*|context)\b", re.IGNORECASE)
_CONTEXT_EXCUSE = re.compile(
    r"\b(?:не хватает|не вистачає|нехватка|недостаточно|недостатньо|мало|"
    r"нет|нужно больше|мне нужен|без|without|need more|need some|lack of|not enough|missing)[:\s]+(?:\w+\s+){0,2}"
    r"(?:контекст\w*|context)\b|\bконтекст\w*\s+(?:не хватает|нет|недостаточно)",
    re.IGNORECASE,
)


def _mentions_missing_context(text: str, action: str) -> bool:
    return bool(_CONTEXT_EXCUSE.search(text) or action in {"clarify", "wait", "skip"} and _CONTEXT_WORD.search(text))


_REPLY_LIMITS = {
    PARSE_RESPONSE_LENGTH_SHORT: (8, 48),
    PARSE_RESPONSE_LENGTH_MEDIUM: (18, 80),
    PARSE_RESPONSE_LENGTH_LONG: (35, 128),
}

_REPLY_MOOD_RULES = {
    "calm": "Спокойный. Пиши сдержанно, без резких оценок.",
    "kind": "Добрый. Реагируй тепло, дружелюбно и с поддержкой, когда это уместно.",
    "rude": "Грубый. Реагируй резко и прямо, без смягчающих фраз и личных оскорблений.",
    "toxic": "Токсичный. Допустимы язвительность и сарказм по поводу ситуации, без нападок на людей.",
    "upset": "Расстроенный. Передай лёгкую досаду или разочарование, без преувеличений.",
    "troll": (
        "Тролль. Подкалывай происходящее по-доброму, без личных выпадов. "
        "Шути по-зумерски: коротко, с лёгкой иронией, самоиронией или уместным мемом из чата. "
        "Используй сленг естественно. В серьёзном разговоре обойдись без подколов."
    ),
}


def parse_reply_limits(response_length: str) -> tuple[int, int]:
    return _REPLY_LIMITS[_normalize_parse_response_length(response_length)]


def parse_mention_usernames(chat_rows) -> list[str]:
    usernames = {}
    for row in chat_rows:
        name = str(row["sender"]).strip().lower()
        if CHANNEL_RE.fullmatch(name):
            usernames.setdefault(name, None)
            if len(usernames) == 12:
                break
    return list(usernames)


@dataclass(frozen=True)
class ParseContext:
    channel: str
    settings: ParseUserSettingsRecord
    analysis: WindowAnalysis
    chat_count: int
    speech_count: int
    translation_tag: str
    translation_language_code: str | None
    prompt: str
    preset_id: str = ""
    version: int = 0
    bot_login: str = ""
    account_id: int | None = None
    channel_emotes: tuple[str, ...] = ()
    unanswered_window: int = 0


def build_parse_payload(
    *, bot_login: str, translation_tag: str, analysis: WindowAnalysis | None = None,
    raw_chat=(), raw_speech=(), recent_replies=(),
) -> dict[str, Any]:
    payload = {
        "bot_twitch_login": bot_login,
        "translation_tag": translation_tag,
    }
    if analysis is not None:
        plan = {"topic_terms": analysis.topic, "focus": analysis.focus, "reaction_plan": analysis.guidance}
        reading = analysis.interpretation
        if reading:
            plan.update(message_type=reading["kind"], recipient=reading["recipient"])
            if reading.get("grounding"):
                plan["requested_detail"] = reading["grounding"]
        if analysis.action in {"answer", "clarify", "react"}:
            plan["action"] = analysis.action
            if analysis.action == "clarify" and reading.get("grounding") != "missing":
                plan["reaction_plan"] = "Спроси про одну конкретную деталь прямо, без объяснения, каких данных тебе не хватает."
        if analysis.chat_wave.get("kind") == "paste":
            plan["reaction_plan"] = (
                "Зрители повторяют одну пасту. Если она подходит правилам и настройкам, повтори её один раз "
                "целиком, без ника, кавычек и пояснений. Иначе коротко отреагируй своими словами."
            )
            plan["paste"] = analysis.chat_wave["text"]
        payload["window_analysis"] = plan
    payload.update(
        chat_messages=analysis.chat if analysis is not None else list(raw_chat),
        speech_segments=analysis.speech if analysis is not None else list(raw_speech),
        recent_replies=list(recent_replies[:6]),
    )
    if analysis is None:
        return payload
    if analysis.thread:
        payload["dialogue_thread"] = analysis.thread
        for key in ("chat_messages", "speech_segments"):
            payload[key] = [row for row in payload[key] if row not in analysis.thread]
    observed = {}
    for scope in ("window", "thread"):
        signals = analysis.state.get(scope, {})
        values = {k: signals[k] for k in ("amusement", "approval", "frustration", "activity")
                  if signals.get(k) is not None}
        for key in ("changes", "from_usual"):
            changes = {k: v for k, v in signals.get(key, {}).items() if v is not None and abs(v) >= 0.15}
            if changes:
                values[key] = changes
        if values:
            observed[scope] = values
    if observed:
        payload["observed_chat_state"] = observed
    return payload


class ParseService:
    def __init__(self, svc: BotServices) -> None:
        self._svc = svc

    # ── spam detection ────────────────────────────────────────────────────────

    # ── senders / translation helpers ────────────────────────────────────────

    @staticmethod
    def _active_api_keys(keys):
        return [key for key in keys if key.is_enabled and key.twitch_username and key.api_key]

    async def excluded_bot_senders(self, user: UserRecord) -> set[str]:
        active = self._active_api_keys(await self._svc.ensure_primary_api_key(user))
        return self._excluded_senders(user, active)

    def _excluded_senders(self, user, active) -> set[str]:
        return ({key.twitch_username.strip().lower() for key in active}
                | {(user.twitch_username or "").strip().lower()}) - {""}

    def _parse_account(self, user: UserRecord, active, rows, preferred_event_ids=()):
        if not active:
            return None
        by_login = {}
        for key in active:
            by_login.setdefault(key.twitch_username.lower(), key)
        prioritized = [row for row in rows if event_id(row, "chat") in preferred_event_ids]
        for row in prioritized or rows:
            if row["sender"].lower() in by_login or row["sender"].lower() == user.twitch_username.lower():
                continue
            parent = (row.get("reply_parent_login") or "").lower()
            addressees = [parent, *re.findall(r"@([a-z0-9_]{3,25})\b", row["message_text"].lower())]
            for login in addressees:
                if login in by_login:
                    return by_login[login]
            # The latest viewer message establishes the addressed account for this check.
            if not prioritized:
                break
        if user.send_mode == SEND_MODE_SINGLE:
            return next((key for key in active if key.id == user.single_api_key_id), active[0])
        index = self._svc.bot_state.mod_round_robin_index.get(user.telegram_user_id, 0)
        return active[index % len(active)]

    # ── prompt building ───────────────────────────────────────────────────────

    @staticmethod
    def _sanitize_prompt_data(text: str) -> str:
        """Strip characters that could break prompt structure when embedding untrusted Twitch chat data."""
        sanitized = re.sub(r"[\r\n\t]", " ", text)
        sanitized = sanitized.replace('"', "'")
        sanitized = re.sub(r"\s{2,}", " ", sanitized).strip()
        return sanitized

    @staticmethod
    def build_runtime_prompt(
        *,
        base_prompt: str,
        user_prompt_text: str,
        send_channel: str,
        emote_level: int,
        reply_frequency_level: int,
        response_length: str,
        allow_punctuation: bool,
        allow_links: bool,
        translation_tag: str,
        translation_language_code: str | None,
        mention_usernames: list[str],
        reply_mood: str,
        emote_hints: list[str],
        analysis: WindowAnalysis | None = None,
        channel_emotes: tuple[str, ...] = (),
    ) -> str:
        lines: list[str] = [f"Ответ для Twitch-канала {send_channel}. Учитывай свежие сообщения чата и фрагменты речи."]
        base = (base_prompt or "").strip()
        if base:
            lines.append(base)
        user_prompt = ParseService._sanitize_prompt_data((user_prompt_text or "").strip())
        if user_prompt:
            lines.append(f"User extra prompt (style preference): {user_prompt}")

        lines.extend((
            "Сохраняй смысл и позицию автора. Не придумывай факты, цифры, имена или источники.",
            "Пиши разговорно, без канцелярита, пафоса и шаблонных выводов. Повторять реплику чата можно, если план предлагает подхватить пасту.",
            "Избегай начала с «Ну» или «Ой» и частых повторов «чел», «лол», «ору».",
            "Юмор уместен, если он подходит настроению и плану реакции.",
            "Если чего-то неясно, задай один конкретный вопрос или отреагируй на понятную часть. Не пиши, что тебе не хватает контекста.",
        ))

        normalized_response_length = _normalize_parse_response_length(response_length)
        if normalized_response_length == PARSE_RESPONSE_LENGTH_SHORT:
            length_rule = "- Пиши коротко и по делу (1 фраза, обычно 2-8 слов)."
        elif normalized_response_length == PARSE_RESPONSE_LENGTH_LONG:
            length_rule = "- Пиши длиннее: 1-3 короткие фразы (обычно 12-35 слов)."
        else:
            length_rule = "- Пиши средне: 1-2 короткие фразы (обычно 6-18 слов)."

        normalized_emote_level = _normalize_emote_level(emote_level)
        if normalized_emote_level <= 0:
            emote_rule = "- Эмодзи и Twitch-эмоуты не используй."
        elif normalized_emote_level == 1:
            emote_rule = "- Добавляй один эмоут изредка, когда он дополняет реакцию."
        elif normalized_emote_level == 2:
            emote_rule = "- Часто добавляй один Twitch-эмоут. Без подходящего Twitch-эмоута можно использовать Unicode."
        elif normalized_emote_level == 3:
            emote_rule = "- Используй Twitch-эмоуты в большинстве реплик. Обычно один, иногда два."
        elif normalized_emote_level == 4:
            emote_rule = "- Почти всегда добавляй Twitch-эмоуты. Обычно два, по ситуации от одного до трёх."
        else:
            emote_rule = "- В каждой реплике используй от двух до четырёх Twitch-эмоутов. Разные эмоуты допустимы в одной реплике."

        if allow_links:
            links_rule = "- Ссылки можно давать только если это действительно уместно."
        else:
            links_rule = "- Ссылки в финальном тексте запрещены."

        lines.append(f"- Настроение реплики: {_REPLY_MOOD_RULES[reply_mood]}")
        lines.append(length_rule)
        lines.append(emote_rule)
        if allow_punctuation:
            lines.append("- Используй простую пунктуацию без повторяющихся знаков.")
        else:
            lines.append("- Не используй вопросительные и восклицательные знаки.")
        if normalized_emote_level:
            lines.append("- Ориентируйся на эмоуты чата, если они есть. Избегай повторения эмоутов из недавних ответов.")
            if channel_emotes:
                lines.append(f"- В первую очередь используй эмоуты этого канала — {', '.join(channel_emotes[:8])}.")
            elif normalized_emote_level > 1 and emote_hints:
                lines.append(f"- Примеры Twitch-эмоутов: {', '.join(emote_hints[:16])}.")

        normalized_reply_frequency = _normalize_reply_frequency_level(reply_frequency_level)
        if mention_usernames:
            mention_list = ", ".join(f"@{username}" for username in mention_usernames[:12])
            if normalized_reply_frequency <= 1:
                lines.append("- @mentions используй редко и только по делу.")
            elif normalized_reply_frequency == 2:
                lines.append("- @mentions можно использовать иногда (примерно 30-50% ответов).")
            elif normalized_reply_frequency == 3:
                lines.append("- @mentions используй часто (примерно 50-70% ответов).")
            elif normalized_reply_frequency == 4:
                lines.append("- @mentions используй очень часто (примерно 70-85% ответов).")
            else:
                lines.append("- @mentions используй в большинстве ответов (примерно 85-95%), естественно.")
            lines.append("- Не больше 1-2 упоминаний в одном сообщении.")
            lines.append(f"- Используй только эти недавние ники: {mention_list}")
        else:
            lines.append("- Если подходящих ников нет, не выдумывай @mentions.")

        lines.append(links_rule)

        if translation_language_code:
            lines.append(
                f"- Язык финального текста: {_language_label(translation_language_code)} ({translation_language_code})."
            )
        elif translation_tag.startswith("translation:on"):
            lines.append("- Перевод включен, но язык неочевиден: держи язык текущего чата.")
        lines.append("- Верни одну строку готового сообщения без заголовков, комментариев и оформления.")
        if analysis and any(row.get("speaker", "").startswith(("primary_", "speaker_"))
                            for row in (*analysis.speech, *analysis.thread)):
            lines.append("Номер голоса относится к текущему подключению. Личность стримера по нему неизвестна.")
        return "\n".join(lines).strip()

    async def collect_context(self, user: UserRecord, *, preferred_event_ids=(), autoplay=False, viewer_count=None,
                              reply_available=None) -> ParseContext:
        total_started = perf_counter()
        version = self._svc.bot_state.context_versions.get((user.telegram_user_id, user.target_channel), 0)

        svc = self._svc
        settings = await svc.get_parse_settings(user.telegram_user_id)
        if settings is None:
            raise RuntimeError("parse_settings_unavailable")
        observed = tuple(svc.bot_state.channel_events.get(user.target_channel, ()))
        LOGGER.info(
            "PARSE_START user_id=%s tg=%s channel=%s chat_enabled=%s stt_enabled=%s",
            user.telegram_user_id,
            _format_tg_username(user.telegram_username),
            user.target_channel,
            settings.parse_chat_enabled,
            settings.parse_speech_enabled,
        )

        async with asyncio.TaskGroup() as jobs:
            keys = jobs.create_task(svc.ensure_primary_api_key(user))
            preset = jobs.create_task(svc.get_channel_chat_preset(user.telegram_user_id, user.target_channel))
            if settings.parse_chat_enabled:
                chat = jobs.create_task(svc.db.get_last_messages(
                    channel=user.target_channel, limit=settings.chat_messages_limit,
                    user_id=user.telegram_user_id, include_reply_parents=True,
                ))
            if settings.parse_speech_enabled:
                speech = jobs.create_task(svc.db.get_voice_segments_for_window(
                    channel=user.target_channel, speech_window_minutes=settings.speech_window_minutes, user_id=user.telegram_user_id))
        active = self._active_api_keys(keys.result())
        chat_rows = chat.result() if settings.parse_chat_enabled else []
        speech_rows = speech.result() if settings.parse_speech_enabled else []
        recent_chat = [row for row in chat_rows if not row.get("branch_context")]
        account = self._parse_account(user, active, recent_chat, preferred_event_ids)
        bot_login = (account.twitch_username if account else user.twitch_username).lower()
        excluded_senders = self._excluded_senders(user, active) | svc.bot_state.channel_bot_logins(user.target_channel)
        language = account.language_code if account and account.language_code != API_KEY_LANG_OFF else None
        translation_tag = f"translation:on;language={language}" if language else "translation:off"
        preset_id = preset.result()

        chat_payload: list[dict[str, object]] = []
        removed_count = 0
        for row in recent_chat:
            sender = str(row["sender"]).strip().lower()
            if excluded_senders and sender in excluded_senders:
                removed_count += 1
                continue
            chat_payload.append(row)
        if excluded_senders and removed_count > 0:
            LOGGER.info(
                "PARSE_CHAT_FILTER_SELF user_id=%s channel=%s removed=%s excluded=%s",
                user.telegram_user_id,
                user.target_channel,
                removed_count,
                ",".join(sorted(excluded_senders)),
            )
        mention_usernames = parse_mention_usernames(chat_payload)
        chat_count = len(chat_payload)
        referenced_parents = {row.get("reply_parent_msg_id") for row in chat_payload}
        branch_context = [row for row in chat_rows if row.get("branch_context")
                          and row["twitch_message_id"] in referenced_parents]
        chat_payload.extend(row for row in branch_context if row["sender"].strip().lower() not in excluded_senders)
        chat_rows = [*recent_chat, *branch_context]

        channel_style = ""
        mood_pct = {}
        channel_emotes = ()
        if preset_id:
            from ml.chat_presets import load_chat_preset_details

            try:
                channel_style, mood_pct, channel_emotes = await asyncio.to_thread(load_chat_preset_details, preset_id)
            except (OSError, ValueError):
                LOGGER.warning("Unavailable chat preset %s for channel %s", preset_id, user.target_channel)
                preset_id = ""
        reference_time = datetime.now(timezone.utc)
        analysis_method = getattr(svc.ctx, "parse_analysis_method", "lexical")
        encoder = getattr(svc.ctx, "parse_encoder", None)
        embeddings_used = False

        def encode(texts):
            nonlocal embeddings_used
            vectors = encoder(texts)
            embeddings_used = vectors is not None
            return vectors

        focus_ranking = []
        chat_priority = source_settings_priority(settings, "chat")
        speech_priority = source_settings_priority(settings, "speech")
        unanswered_window = (open_question_window(chat_payload, reference_time, settings.chat_messages_limit, viewer_count)
                             if autoplay and chat_priority else 0)
        analysis = await asyncio.to_thread(
            analyze_window, chat_payload, speech_rows, {bot_login},
            reference_time=reference_time,
            embed_texts=encode if encoder else None,
            preset_mood_pct=mood_pct,
            timing_mode=getattr(settings, "reply_sensitivity", "balanced"),
            analysis_method=analysis_method,
            preferred_event_ids=preferred_event_ids,
            focus_ranking=focus_ranking,
            chat_priority=chat_priority,
            speech_priority=speech_priority,
            channel_emotes=channel_emotes,
            allow_emote_wave=settings.emote_level > 0,
            unanswered_window=unanswered_window,
            reply_available=reply_available,
        )
        prompt = self.build_runtime_prompt(
            base_prompt=svc.ctx.parse_prompt_text,
            user_prompt_text=settings.user_parse_prompt,
            send_channel=user.target_channel,
            emote_level=settings.emote_level,
            reply_frequency_level=settings.reply_frequency_level,
            response_length=settings.response_length,
            allow_punctuation=settings.allow_punctuation,
            allow_links=settings.allow_links,
            translation_tag=translation_tag,
            translation_language_code=language,
            mention_usernames=mention_usernames,
            reply_mood=settings.reply_mood,
            emote_hints=svc.ctx.twitch_emote_prompt_hints if settings.emote_level > 1 else [],
            channel_emotes=channel_emotes,
            analysis=analysis,
        )
        if channel_style:
            prompt += f"\nЛексика канала по архиву, с учётом выбранного настроения: {channel_style}"
        if chat_priority and speech_priority and chat_priority != speech_priority:
            preferred_source = "на сообщения чата" if chat_priority > speech_priority else "на речь из трансляции"
            prompt += f"\nПри равной уместности опирайся в первую очередь {preferred_source}."
        LOGGER.info(
            "PARSE_CONTEXT user_id=%s channel=%s chat=%s stt=%s time_ms=%s",
            user.telegram_user_id, user.target_channel, chat_count, len(speech_rows),
            int((perf_counter() - total_started) * 1000),
        )
        context = ParseContext(
            user.target_channel, settings, analysis, chat_count, len(speech_rows),
            translation_tag, language, prompt, preset_id, version, bot_login, account.id if account else None,
            channel_emotes, unanswered_window,
        )
        if svc.bot_state.context_versions.get((user.telegram_user_id, context.channel), 0) == version:
            remember_analysis(svc.bot_state, user, context, chat_rows, speech_rows, excluded_senders, observed,
                              reference_time, analysis_method, embeddings_used, focus_ranking=focus_ranking)
        return context

    def _format_reply(self, text: str, context: ParseContext) -> str:
        settings = context.settings
        word_limit, _ = parse_reply_limits(settings.response_length)
        wave = context.analysis.chat_wave
        channel_emotes = context.channel_emotes
        if wave.get("kind") == "emote":
            channel_emotes = (*channel_emotes, wave["text"])
        options = dict(
            emote_level=settings.emote_level,
            allow_punctuation=settings.allow_punctuation,
            allow_links=settings.allow_links,
            channel_emotes=channel_emotes,
        )
        if wave.get("kind") == "paste":
            paste = wave["text"]
            prepared = self._svc.sanitize_parse_output_text(paste, preserve_punctuation=settings.allow_punctuation,
                                                        **options)[:TWITCH_MAX_MESSAGE_LENGTH].rstrip()
            if text in (paste, prepared):
                return prepared
        return self._svc.sanitize_parse_output_text(text, word_limit=word_limit, **options)

    async def run_parse_for_user(
        self,
        user: UserRecord,
        *,
        context: ParseContext | None = None,
        previous_drafts: tuple[str, ...] = (),
        force: bool = False,
        respect_auto_gate: bool = False,
        snapshot_only: bool = False,
    ) -> dict[str, Any]:
        svc = self._svc
        context = context or await self.collect_context(user)
        trace = trace_for_context(svc.bot_state, user.telegram_user_id, context)
        force = bool(force and user.is_mod)
        settings = context.settings
        analysis = context.analysis
        history = [] if snapshot_only else await svc.db.list_recent_parse_replies(user.telegram_user_id, context.channel)
        rejected = list(previous_drafts[-5:])
        sent = [row["text"] for row in history]
        text = ""
        reason = ""
        used_llm = False
        version_key = (user.telegram_user_id, context.channel)
        if context.version != svc.bot_state.context_versions.get(version_key, 0):
            reason = "Контекст очищен."
        elif not analysis.focus:
            reason = "В выбранном окне пока нет чата и речи для ответа."
        elif not force and context_already_answered(history, analysis.topic, analysis.focus):
            reason = "На эту реплику по теме уже недавно ответили."
        elif respect_auto_gate and not force and not settings.confirm_before_send:
            action, detail = auto_reply_decision(analysis, history, settings.reply_frequency_level)
            if action != "respond":
                reason = detail
        wave = analysis.chat_wave
        if not reason and wave.get("kind") == "emote" and not previous_drafts:
            count = (0, 1, 1, 2, 2, 3)[_normalize_emote_level(settings.emote_level)]
            if count:
                text = self._format_reply(" ".join([wave["text"]] * count), context)
                if any(similar_reply(text, old) for old in sent):
                    text, reason = "", "Эта реакция уже была отправлена."
                elif trace is not None:
                    trace["generation_source"] = "chat_emote_wave"
        if not text and not reason and not (user.openapi_key or "").strip():
            reason = "Для генерации нужен ключ OpenAI."
        if not text and not reason:
            payload = build_parse_payload(
                bot_login=context.bot_login or user.twitch_username, translation_tag=context.translation_tag,
                analysis=analysis, recent_replies=sent,
            )
            _, token_limit = parse_reply_limits(settings.response_length)
            if wave.get("kind") == "paste":
                token_limit = max(token_limit, min(400, len(wave["text"])))
            for attempt in range(2):
                payload["rejected_replies"] = rejected[-5:]
                if trace is not None:
                    trace["llm_event_ids"] = analysis.evidence_event_ids
                    trace["llm_input"] = {
                        key: payload[key] for key in (
                            "bot_twitch_login", "window_analysis", "chat_messages", "speech_segments", "dialogue_thread",
                        ) if key in payload
                    }
                    trace["generation_started_at"] = datetime.now(timezone.utc).isoformat()
                    svc.bot_state.generation_traces[user.telegram_user_id] = trace
                started = perf_counter()
                used_llm = True
                candidate = await svc.ctx.parse_responder.build_reply(
                    api_key=user.openapi_key,
                    parse_payload=payload,
                    translation_tag=context.translation_tag,
                    custom_prompt=context.prompt,
                    max_output_tokens=token_limit,
                    **({"report_usage": trace.setdefault("llm_usage", []).append} if trace is not None else {}),
                )
                if trace is not None:
                    trace.setdefault("llm_attempt_ms", []).append(round((perf_counter() - started) * 1000, 2))
                if candidate and context.translation_language_code:
                    translated = await svc.ctx.translator.translate_keep_style(
                        api_key=user.openapi_key, text=candidate,
                        language_code=context.translation_language_code,
                    )
                    candidate = translated or candidate
                candidate = self._format_reply(candidate or "", context)
                if not candidate:
                    reason = "Модель не вернула реплику." if attempt == 0 else "Модель не предложила новый вариант."
                    break
                if _mentions_missing_context(candidate, analysis.action):
                    rejected.append(candidate)
                    if attempt == 1:
                        reason = "Модель не предложила подходящую реплику."
                    continue
                if (
                    not svc._is_prompt_loop(candidate, settings.user_parse_prompt, "")
                    and not any(similar_reply(candidate, old) for old in (*sent, *rejected))
                ):
                    text = candidate
                    break
                rejected.append(candidate)
            if not text and not reason:
                reason = "Модель повторила недавнюю реплику. Подходящего варианта нет."

        if context.version != svc.bot_state.context_versions.get(version_key, 0):
            text, reason = "", "Контекст очищен."
        if trace is not None:
            if reason:
                trace["generation_reason"] = reason
            elif not used_llm:
                trace["generation_reason"] = "Реакция на волну эмоутов собрана локально."
            else:
                trace.pop("generation_reason", None)
            if trace.get("mode") != "active":
                await svc.bot_state.logs.write_decision(user.telegram_user_id, context.channel, trace)
                if context.version != svc.bot_state.context_versions.get(version_key, 0):
                    text, reason = "", "Контекст очищен."
        return {
            "context": context,
            "chat_messages_limit": settings.chat_messages_limit,
            "speech_window_minutes": settings.speech_window_minutes,
            "parse_chat_enabled": settings.parse_chat_enabled,
            "parse_speech_enabled": settings.parse_speech_enabled,
            "chat_priority": source_settings_priority(settings, "chat"),
            "speech_priority": source_settings_priority(settings, "speech"),
            "chat_count": context.chat_count,
            "speech_count": context.speech_count,
            "analysis_reason": " · ".join(filter(None, (analysis.reason, analysis.action_reason))),
            "preset_id": context.preset_id,
            "translation_tag": context.translation_tag,
            "translation_language_code": context.translation_language_code or "",
            "openai_used": bool(text) and used_llm,
            "ai_text": text,
            "reason": reason,
            "force": force,
            "confirm_before_send": settings.confirm_before_send or force,
        }

    async def send_reply(
        self, user: UserRecord, context: ParseContext, text: str, *,
        automatic: bool = False, force: bool = False, timed: bool = False,
    ) -> str:
        svc = self._svc
        analysis = context.analysis
        history = await svc.db.list_recent_parse_replies(user.telegram_user_id, context.channel)
        repeated_context = context_already_answered(history, analysis.topic, analysis.focus)
        context_override = force and user.is_mod and not automatic
        if (repeated_context and not context_override) or any(similar_reply(text, row["text"]) for row in history):
            return "Пропущено: похожая реплика уже отправлена."
        if automatic:
            frequency = _normalize_reply_frequency_level(context.settings.reply_frequency_level)
            if timed:
                if auto_send_wait_seconds(history, frequency):
                    return "Автоотправка пропущена: недавно отправлена другая реплика."
            else:
                action, reason = auto_reply_decision(analysis, history, frequency)
                if action != "respond":
                    return f"Автоотправка пропущена: {reason}"

        def prepare_text(outgoing: str) -> str:
            if context.version != svc.bot_state.context_versions.get((user.telegram_user_id, context.channel), 0):
                raise ValueError("Контекст очищен.")
            outgoing = self._format_reply(outgoing, context)
            if _mentions_missing_context(outgoing, analysis.action):
                raise ValueError("Реплика должна уточнять конкретную деталь")
            if not outgoing or any(similar_reply(outgoing, row["text"]) for row in history):
                raise ValueError("Пустая или повторяющаяся реплика")
            return outgoing

        delivered: list[str] = []
        pinned = {"pinned_account": (context.account_id, context.bot_login),
                  "prepared_language": context.translation_language_code} if context.bot_login else {}
        _, status = await svc.send_text_to_twitch(
            user, text, target_channel=context.channel, prepare_text=prepare_text, on_sent=delivered.append, **pinned,
        )
        try:
            for reply in dict.fromkeys(delivered):
                await svc.db.remember_parse_reply(
                    user.telegram_user_id, context.channel, reply, analysis.topic, analysis.focus,
                )
        except Exception:
            LOGGER.exception("Sent parse reply could not be saved for user %s", user.telegram_user_id)
            return f"{status}. История реплик временно недоступна."
        return status
