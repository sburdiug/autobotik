from datetime import datetime
from typing import Any

from .constants import MAX_PARSE_SPEECH_WINDOW_MINUTES, VOICE_STT_BACKEND_FASTWHISPER
from .models import VoiceUserSettingsRecord
from .normalizers import (
    _normalize_parse_speech_window_minutes,
    _normalize_voice_retention_minutes,
    _normalize_voice_stt_backend,
)


class DatabaseVoiceMixin:
    async def ensure_user_voice_settings(self, telegram_user_id: int) -> VoiceUserSettingsRecord | None:
        query = """
        INSERT INTO tg_user_voice_settings(telegram_user_id, is_enabled, retention_minutes, stt_backend)
        VALUES ($1, TRUE, 1, 'fastwhisper')
        ON CONFLICT (telegram_user_id) DO NOTHING RETURNING *;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id)
        return self._row_to_voice_settings(row) if row is not None else await self.get_user_voice_settings(telegram_user_id)

    async def get_user_voice_settings(self, telegram_user_id: int) -> VoiceUserSettingsRecord | None:
        query = """
        SELECT telegram_user_id, is_enabled, retention_minutes, stt_backend, created_at, updated_at
        FROM tg_user_voice_settings
        WHERE telegram_user_id = $1;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id)
        return self._row_to_voice_settings(row) if row is not None else None

    async def set_user_voice_enabled(
        self,
        telegram_user_id: int,
        is_enabled: bool,
    ) -> VoiceUserSettingsRecord | None:
        query = """
        INSERT INTO tg_user_voice_settings(telegram_user_id, is_enabled, retention_minutes, stt_backend, updated_at)
        VALUES ($1, $2, 1, 'fastwhisper', NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET is_enabled = EXCLUDED.is_enabled,
                updated_at = NOW()
        RETURNING telegram_user_id, is_enabled, retention_minutes, stt_backend, created_at, updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id, is_enabled)
        return self._row_to_voice_settings(row) if row is not None else None

    async def set_user_voice_retention_minutes(
        self,
        telegram_user_id: int,
        retention_minutes: int,
        max_minutes: int = 5,
    ) -> VoiceUserSettingsRecord | None:
        normalized_minutes = _normalize_voice_retention_minutes(retention_minutes, max_minutes=max_minutes)
        query = """
        INSERT INTO tg_user_voice_settings(telegram_user_id, is_enabled, retention_minutes, stt_backend, updated_at)
        VALUES ($1, TRUE, $2, 'fastwhisper', NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET retention_minutes = EXCLUDED.retention_minutes,
                updated_at = NOW()
        RETURNING telegram_user_id, is_enabled, retention_minutes, stt_backend, created_at, updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id, normalized_minutes)
        return self._row_to_voice_settings(row) if row is not None else None

    async def set_user_voice_stt_backend(
        self,
        telegram_user_id: int,
        stt_backend: str,
    ) -> VoiceUserSettingsRecord | None:
        normalized_backend = _normalize_voice_stt_backend(stt_backend)
        query = """
        INSERT INTO tg_user_voice_settings(telegram_user_id, is_enabled, retention_minutes, stt_backend, updated_at)
        VALUES ($1, TRUE, 1, $2, NOW())
        ON CONFLICT (telegram_user_id) DO UPDATE
            SET stt_backend = EXCLUDED.stt_backend,
                updated_at = NOW()
        RETURNING telegram_user_id, is_enabled, retention_minutes, stt_backend, created_at, updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id, normalized_backend)
        return self._row_to_voice_settings(row) if row is not None else None

    async def get_channel_voice_retention_minutes(
        self,
        channel: str,
        default_minutes: int = 1,
        max_minutes: int = 5,
    ) -> int:
        normalized_channel = channel.strip().lower()
        query = """
        SELECT COALESCE(MAX(v.retention_minutes), $2)::INT AS retention_minutes
        FROM tg_users u
        LEFT JOIN tg_user_voice_settings v
          ON v.telegram_user_id = u.telegram_user_id
        WHERE u.target_channel = $1
          AND COALESCE(v.is_enabled, TRUE) = TRUE;
        """
        async with self.pool.acquire() as conn:
            raw = await conn.fetchval(query, normalized_channel, default_minutes)
        value = int(raw or default_minutes)
        return _normalize_voice_retention_minutes(value, max_minutes=max_minutes)

    async def get_channel_voice_stt_config(
        self,
        channel: str,
        default_backend: str = VOICE_STT_BACKEND_FASTWHISPER,
    ) -> tuple[str, str]:
        normalized_channel = channel.strip().lower()
        normalized_default = _normalize_voice_stt_backend(default_backend)
        query = """
        SELECT v.stt_backend, u.openapi_key
        FROM tg_users u
        LEFT JOIN tg_user_voice_settings v
          ON v.telegram_user_id = u.telegram_user_id
        WHERE u.target_channel = $1
          AND COALESCE(v.is_enabled, TRUE) = TRUE
        ORDER BY v.updated_at DESC NULLS LAST, u.updated_at DESC
        LIMIT 1;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, normalized_channel)
        if row is None:
            return normalized_default, ""
        backend = _normalize_voice_stt_backend(row["stt_backend"] or normalized_default)
        raw_openapi = (row["openapi_key"] or "").strip()
        openapi = self._cipher.decrypt(raw_openapi) if raw_openapi else ""
        return backend, openapi

    async def insert_voice_segment(
        self,
        channel: str,
        language: str,
        transcript: str,
        segment_started_at: datetime,
        segment_ended_at: datetime,
        retention_minutes: int,
        max_retention_minutes: int = 5,
        speaker_label: str | None = None,
        speaker_coverage: float | None = None,
        received_at: datetime | None = None,
    ) -> int | None:
        normalized_channel = channel.strip().lower()
        normalized_language = (language or "").strip().lower()
        normalized_text = (transcript or "").strip()
        if not normalized_text:
            return
        normalized_retention = _normalize_voice_retention_minutes(
            retention_minutes,
            max_minutes=max_retention_minutes,
        )

        query = """
        WITH ensure_channel AS (
            INSERT INTO twitch_channels (channel)
            VALUES ($1)
            ON CONFLICT (channel) DO NOTHING
        ),
        inserted AS (
            INSERT INTO twitch_channel_voice_segments(
                channel,
                language,
                transcript,
                segment_started_at,
                segment_ended_at,
                speaker_label,
                speaker_coverage,
                created_at
            )
            VALUES ($1, $2, $3, $4, $5, $7, $8, COALESCE($9::timestamptz, NOW()))
            RETURNING id
        ),
        cleaned AS (
            DELETE FROM twitch_channel_voice_segments
            WHERE channel = $1
              AND created_at < NOW() - make_interval(mins => $6)
            RETURNING id
        )
        SELECT id FROM inserted LIMIT 1;
        """
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                query,
                normalized_channel,
                normalized_language,
                normalized_text,
                segment_started_at,
                segment_ended_at,
                normalized_retention,
                speaker_label,
                speaker_coverage,
                received_at,
            )

    async def get_last_voice_segments(self, channel: str, limit: int = 10, *, user_id: int | None = None) -> list[dict[str, Any]]:
        normalized_channel = channel.strip().lower()
        query = """
        SELECT id, channel, language, transcript, segment_started_at, segment_ended_at, created_at,
               speaker_label, speaker_coverage
        FROM twitch_channel_voice_segments
        WHERE channel = $1
          AND segment_started_at >= COALESCE((SELECT reset_at FROM tg_context_resets
              WHERE telegram_user_id=$3 AND channel=$1), '-infinity'::timestamptz)
        ORDER BY created_at DESC
        LIMIT $2;
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, normalized_channel, limit, user_id)
        return [dict(row) for row in rows]

    async def get_voice_segments_for_window(
        self,
        channel: str,
        speech_window_minutes: int,
        max_window_minutes: int = MAX_PARSE_SPEECH_WINDOW_MINUTES,
        max_rows: int = 2000,
        *, user_id: int | None = None,
    ) -> list[dict[str, Any]]:
        normalized_channel = channel.strip().lower()
        normalized_window = _normalize_parse_speech_window_minutes(
            speech_window_minutes,
            max_minutes=max_window_minutes,
        )
        normalized_max_rows = max(1, min(max_rows, 10000))
        query = """
        SELECT id, channel, language, transcript, segment_started_at, segment_ended_at, created_at,
               speaker_label, speaker_coverage
        FROM twitch_channel_voice_segments
        WHERE channel = $1
          AND segment_ended_at >= NOW() - make_interval(mins => $2)
          AND segment_started_at >= COALESCE((SELECT reset_at FROM tg_context_resets
              WHERE telegram_user_id=$4 AND channel=$1), '-infinity'::timestamptz)
        ORDER BY segment_ended_at DESC, id DESC
        LIMIT $3;
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, normalized_channel, normalized_window, normalized_max_rows, user_id)
        return [dict(row) for row in rows]
