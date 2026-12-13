from datetime import datetime
from typing import Any

from .constants import (
    DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
    DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
    MAX_PARSE_SPEECH_WINDOW_MINUTES,
    VALID_PARSE_REPLY_MOODS,
    VALID_PARSE_REPLY_SENSITIVITIES,
)
from .models import ParseUserSettingsRecord
from .normalizers import (
    _normalize_parse_chat_messages_limit,
    _normalize_parse_emote_level,
    _normalize_parse_reply_frequency_level,
    _normalize_parse_response_length,
    _normalize_parse_speech_window_minutes,
    parse_source_priority,
)


class DatabaseParseMixin:
    async def clear_channel_context(self, user_id: int, channel: str, since: datetime) -> None:
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute("""
                INSERT INTO tg_context_resets (telegram_user_id, channel, reset_at) VALUES ($1, $2, $3)
                ON CONFLICT (telegram_user_id, channel) DO UPDATE
                SET reset_at = GREATEST(tg_context_resets.reset_at, EXCLUDED.reset_at)
            """, user_id, channel, since)
            await conn.execute("DELETE FROM tg_parse_reply_history WHERE telegram_user_id=$1 AND channel=$2",
                               user_id, channel)

    async def get_user_channel_chat_preset(self, telegram_user_id: int, channel: str) -> str | None:
        return await self.pool.fetchval(
            """
            SELECT preset_id FROM tg_user_chat_presets
            WHERE telegram_user_id = $1 AND channel = $2;
            """,
            telegram_user_id, channel,
        )

    async def list_user_chat_preset_assignments(self, telegram_user_id: int) -> dict[str, str]:
        rows = await self.pool.fetch(
            """
            SELECT channel, preset_id FROM tg_user_chat_presets
            WHERE telegram_user_id = $1 ORDER BY channel;
            """,
            telegram_user_id,
        )
        return {row["channel"]: row["preset_id"] for row in rows}

    async def set_user_channel_chat_preset(self, telegram_user_id: int, channel: str, preset_id: str) -> None:
        await self.pool.execute(
            """
            INSERT INTO tg_user_chat_presets (telegram_user_id, channel, preset_id)
            VALUES ($1, $2, $3)
            ON CONFLICT (telegram_user_id, channel) DO UPDATE SET preset_id = EXCLUDED.preset_id;
            """,
            telegram_user_id, channel, preset_id,
        )

    async def list_recent_parse_replies(self, telegram_user_id: int, channel: str) -> list[dict[str, Any]]:
        rows = await self.pool.fetch(
            """
            SELECT reply_text AS text, topic, focus, sent_at
            FROM tg_parse_reply_history
            WHERE telegram_user_id = $1 AND channel = $2 AND sent_at >= NOW() - INTERVAL '30 minutes'
            ORDER BY id DESC
            LIMIT 12;
            """,
            telegram_user_id,
            channel,
        )
        return [dict(row) for row in rows]

    async def remember_parse_reply(
        self, telegram_user_id: int, channel: str, text: str, topic: str, focus: str,
    ) -> None:
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO tg_parse_reply_history(telegram_user_id, channel, reply_text, topic, focus)
                VALUES ($1, $2, $3, $4, $5);
                """,
                telegram_user_id, channel, text, topic, focus,
            )
            await conn.execute(
                """
                DELETE FROM tg_parse_reply_history
                WHERE id IN (
                    SELECT id FROM tg_parse_reply_history
                    WHERE telegram_user_id = $1 AND channel = $2
                    ORDER BY id DESC OFFSET 12
                );
                """,
                telegram_user_id, channel,
            )

    async def ensure_user_parse_settings(self, telegram_user_id: int) -> ParseUserSettingsRecord | None:
        query = """
        INSERT INTO tg_user_parse_settings(telegram_user_id, chat_messages_limit, speech_window_minutes)
        VALUES ($1, $2, $3)
        ON CONFLICT (telegram_user_id) DO NOTHING
        RETURNING *;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
                DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
            )
        if row is not None:
            return self._row_to_parse_settings(row)
        return await self.get_user_parse_settings(telegram_user_id)

    async def get_user_parse_settings(self, telegram_user_id: int) -> ParseUserSettingsRecord | None:
        query = """
        SELECT
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            parse_chat_enabled,
            parse_speech_enabled,
            parse_chat_priority,
            parse_speech_priority,
            user_parse_prompt,
            emote_level,
            allow_punctuation,
            allow_links,
            response_length,
            confirm_before_send,
            reply_frequency_level,
            reply_mood,
            reply_sensitivity,
            created_at,
            updated_at
        FROM tg_user_parse_settings
        WHERE telegram_user_id = $1;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id)
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_chat_messages_limit(
        self,
        telegram_user_id: int,
        chat_messages_limit: int,
    ) -> ParseUserSettingsRecord | None:
        normalized_limit = _normalize_parse_chat_messages_limit(chat_messages_limit)
        query = """
        INSERT INTO tg_user_parse_settings(telegram_user_id, chat_messages_limit, speech_window_minutes, updated_at)
        VALUES ($1, $2, $3, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET chat_messages_limit = EXCLUDED.chat_messages_limit,
                updated_at = NOW()
        RETURNING
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            parse_chat_enabled,
            parse_speech_enabled,
            parse_chat_priority,
            parse_speech_priority,
            user_parse_prompt,
            emote_level,
            allow_punctuation,
            allow_links,
            response_length,
            confirm_before_send,
            reply_frequency_level,
            reply_mood,
            reply_sensitivity,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                normalized_limit,
                DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
            )
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_speech_window_minutes(
        self,
        telegram_user_id: int,
        speech_window_minutes: int,
        max_minutes: int = MAX_PARSE_SPEECH_WINDOW_MINUTES,
    ) -> ParseUserSettingsRecord | None:
        normalized_window = _normalize_parse_speech_window_minutes(
            speech_window_minutes,
            max_minutes=max_minutes,
        )
        query = """
        INSERT INTO tg_user_parse_settings(telegram_user_id, chat_messages_limit, speech_window_minutes, updated_at)
        VALUES ($1, $2, $3, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET speech_window_minutes = EXCLUDED.speech_window_minutes,
                updated_at = NOW()
        RETURNING
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            parse_chat_enabled,
            parse_speech_enabled,
            parse_chat_priority,
            parse_speech_priority,
            user_parse_prompt,
            emote_level,
            allow_punctuation,
            allow_links,
            response_length,
            confirm_before_send,
            reply_frequency_level,
            reply_mood,
            reply_sensitivity,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
                normalized_window,
            )
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_emote_level(
        self,
        telegram_user_id: int,
        emote_level: int,
    ) -> ParseUserSettingsRecord | None:
        normalized_emote_level = _normalize_parse_emote_level(emote_level)
        query = """
        INSERT INTO tg_user_parse_settings(
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            emote_level,
            allow_emotes,
            updated_at
        )
        VALUES ($1, $2, $3, $4, $5, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET emote_level = EXCLUDED.emote_level,
                allow_emotes = EXCLUDED.allow_emotes,
                updated_at = NOW()
        RETURNING
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            parse_chat_enabled,
            parse_speech_enabled,
            parse_chat_priority,
            parse_speech_priority,
            user_parse_prompt,
            emote_level,
            allow_punctuation,
            allow_links,
            response_length,
            confirm_before_send,
            reply_frequency_level,
            reply_mood,
            reply_sensitivity,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
                DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
                normalized_emote_level,
                normalized_emote_level > 0,
            )
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_chat_enabled(self, telegram_user_id: int, is_enabled: bool) -> ParseUserSettingsRecord | None:
        return await self.set_user_parse_chat_priority(telegram_user_id, parse_source_priority(None, is_enabled))

    async def set_user_parse_speech_enabled(self, telegram_user_id: int, is_enabled: bool) -> ParseUserSettingsRecord | None:
        return await self.set_user_parse_speech_priority(telegram_user_id, parse_source_priority(None, is_enabled))

    async def set_user_parse_chat_priority(self, telegram_user_id: int, priority: int) -> ParseUserSettingsRecord | None:
        return await self._set_user_parse_source_priority(telegram_user_id, priority, speech=False)

    async def set_user_parse_speech_priority(self, telegram_user_id: int, priority: int) -> ParseUserSettingsRecord | None:
        return await self._set_user_parse_source_priority(telegram_user_id, priority, speech=True)

    async def _set_user_parse_source_priority(
        self, telegram_user_id: int, priority: int, *, speech: bool,
    ) -> ParseUserSettingsRecord | None:
        priority = parse_source_priority(priority)
        priority_column = "parse_speech_priority" if speech else "parse_chat_priority"
        enabled_column = "parse_speech_enabled" if speech else "parse_chat_enabled"
        query = f"""
        INSERT INTO tg_user_parse_settings(telegram_user_id, {priority_column}, {enabled_column}, updated_at)
        VALUES ($1, $2, $3, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET {priority_column} = EXCLUDED.{priority_column},
                {enabled_column} = EXCLUDED.{enabled_column},
                updated_at = NOW()
        RETURNING *;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id, priority, priority > 0)
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_user_prompt(
        self,
        telegram_user_id: int,
        prompt: str,
        max_length: int = 300,
    ) -> ParseUserSettingsRecord | None:
        normalized_prompt = (prompt or "").strip()
        if len(normalized_prompt) > max_length:
            normalized_prompt = normalized_prompt[:max_length]
        query = """
        INSERT INTO tg_user_parse_settings(
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            user_parse_prompt,
            updated_at
        )
        VALUES ($1, $2, $3, $4, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET user_parse_prompt = EXCLUDED.user_parse_prompt,
                updated_at = NOW()
        RETURNING
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            parse_chat_enabled,
            parse_speech_enabled,
            parse_chat_priority,
            parse_speech_priority,
            user_parse_prompt,
            emote_level,
            allow_punctuation,
            allow_links,
            response_length,
            confirm_before_send,
            reply_frequency_level,
            reply_mood,
            reply_sensitivity,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
                DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
                normalized_prompt,
            )
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_allow_punctuation(
        self,
        telegram_user_id: int,
        allow_punctuation: bool,
    ) -> ParseUserSettingsRecord | None:
        query = """
        INSERT INTO tg_user_parse_settings(
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            allow_punctuation,
            updated_at
        )
        VALUES ($1, $2, $3, $4, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET allow_punctuation = EXCLUDED.allow_punctuation,
                updated_at = NOW()
        RETURNING
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            parse_chat_enabled,
            parse_speech_enabled,
            parse_chat_priority,
            parse_speech_priority,
            user_parse_prompt,
            emote_level,
            allow_punctuation,
            allow_links,
            response_length,
            confirm_before_send,
            reply_frequency_level,
            reply_mood,
            reply_sensitivity,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
                DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
                bool(allow_punctuation),
            )
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_allow_links(
        self,
        telegram_user_id: int,
        allow_links: bool,
    ) -> ParseUserSettingsRecord | None:
        query = """
        INSERT INTO tg_user_parse_settings(
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            allow_links,
            updated_at
        )
        VALUES ($1, $2, $3, $4, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET allow_links = EXCLUDED.allow_links,
                updated_at = NOW()
        RETURNING
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            parse_chat_enabled,
            parse_speech_enabled,
            parse_chat_priority,
            parse_speech_priority,
            user_parse_prompt,
            emote_level,
            allow_punctuation,
            allow_links,
            response_length,
            confirm_before_send,
            reply_frequency_level,
            reply_mood,
            reply_sensitivity,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
                DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
                bool(allow_links),
            )
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_response_length(
        self,
        telegram_user_id: int,
        response_length: str,
    ) -> ParseUserSettingsRecord | None:
        normalized_length = _normalize_parse_response_length(response_length)
        query = """
        INSERT INTO tg_user_parse_settings(
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            response_length,
            updated_at
        )
        VALUES ($1, $2, $3, $4, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET response_length = EXCLUDED.response_length,
                updated_at = NOW()
        RETURNING
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            parse_chat_enabled,
            parse_speech_enabled,
            parse_chat_priority,
            parse_speech_priority,
            user_parse_prompt,
            emote_level,
            allow_punctuation,
            allow_links,
            response_length,
            confirm_before_send,
            reply_frequency_level,
            reply_mood,
            reply_sensitivity,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
                DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
                normalized_length,
            )
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_confirm_before_send(
        self,
        telegram_user_id: int,
        confirm_before_send: bool,
    ) -> ParseUserSettingsRecord | None:
        query = """
        INSERT INTO tg_user_parse_settings(
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            confirm_before_send,
            updated_at
        )
        VALUES ($1, $2, $3, $4, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET confirm_before_send = EXCLUDED.confirm_before_send,
                updated_at = NOW()
        RETURNING
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            parse_chat_enabled,
            parse_speech_enabled,
            parse_chat_priority,
            parse_speech_priority,
            user_parse_prompt,
            emote_level,
            allow_punctuation,
            allow_links,
            response_length,
            confirm_before_send,
            reply_frequency_level,
            reply_mood,
            reply_sensitivity,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
                DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
                bool(confirm_before_send),
            )
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_reply_frequency_level(
        self,
        telegram_user_id: int,
        reply_frequency_level: int,
    ) -> ParseUserSettingsRecord | None:
        normalized_level = _normalize_parse_reply_frequency_level(reply_frequency_level)
        query = """
        INSERT INTO tg_user_parse_settings(
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            reply_frequency_level,
            updated_at
        )
        VALUES ($1, $2, $3, $4, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET reply_frequency_level = EXCLUDED.reply_frequency_level,
                updated_at = NOW()
        RETURNING
            telegram_user_id,
            chat_messages_limit,
            speech_window_minutes,
            parse_chat_enabled,
            parse_speech_enabled,
            parse_chat_priority,
            parse_speech_priority,
            user_parse_prompt,
            emote_level,
            allow_punctuation,
            allow_links,
            response_length,
            confirm_before_send,
            reply_frequency_level,
            reply_mood,
            reply_sensitivity,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
                DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
                normalized_level,
            )
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_reply_mood(
        self,
        telegram_user_id: int,
        reply_mood: str,
    ) -> ParseUserSettingsRecord | None:
        if reply_mood not in VALID_PARSE_REPLY_MOODS:
            raise ValueError("Unknown parse reply mood")
        row = await self.pool.fetchrow(
            """
            INSERT INTO tg_user_parse_settings(telegram_user_id, reply_mood)
            VALUES ($1, $2)
            ON CONFLICT (telegram_user_id) DO UPDATE
                SET reply_mood = EXCLUDED.reply_mood, updated_at = NOW()
            RETURNING *;
            """,
            telegram_user_id,
            reply_mood,
        )
        return self._row_to_parse_settings(row) if row is not None else None

    async def set_user_parse_reply_sensitivity(
        self,
        telegram_user_id: int,
        reply_sensitivity: str,
    ) -> ParseUserSettingsRecord | None:
        if reply_sensitivity not in VALID_PARSE_REPLY_SENSITIVITIES:
            raise ValueError("Unknown parse reply sensitivity")
        row = await self.pool.fetchrow(
            """
            INSERT INTO tg_user_parse_settings(telegram_user_id, reply_sensitivity)
            VALUES ($1, $2)
            ON CONFLICT (telegram_user_id) DO UPDATE
                SET reply_sensitivity = EXCLUDED.reply_sensitivity, updated_at = NOW()
            RETURNING *;
            """,
            telegram_user_id,
            reply_sensitivity,
        )
        return self._row_to_parse_settings(row) if row is not None else None
