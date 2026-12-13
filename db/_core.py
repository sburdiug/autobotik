import asyncpg

from .constants import (
    DEFAULT_PARSE_REPLY_MOOD,
    DEFAULT_PARSE_REPLY_SENSITIVITY,
    PARSE_RESPONSE_LENGTH_MEDIUM,
    VALID_PARSE_REPLY_MOODS,
    VALID_PARSE_REPLY_SENSITIVITIES,
)
from .models import (
    ApiKeyRecord,
    ChannelChatCommandRuntimeRecord,
    ChatCommandRecord,
    ParseUserSettingsRecord,
    UserRecord,
    VoiceUserSettingsRecord,
)
from .normalizers import (
    _normalize_api_key_language,
    _normalize_oauth_token,
    _normalize_parse_chat_messages_limit,
    _normalize_parse_emote_level,
    _normalize_parse_reply_frequency_level,
    _normalize_parse_response_length,
    _normalize_parse_speech_window_minutes,
    _normalize_send_mode,
    _normalize_voice_retention_minutes,
    _normalize_voice_stt_backend,
    parse_source_priority,
)
from .security import SecretCipher


SCHEMA_QUERY = """
        CREATE TABLE IF NOT EXISTS twitch_channels (
            channel TEXT PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS twitch_blocked_channels (
            channel TEXT PRIMARY KEY REFERENCES twitch_channels(channel) ON DELETE CASCADE ON UPDATE CASCADE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS tg_users (
            telegram_user_id BIGINT PRIMARY KEY,
            telegram_username TEXT NOT NULL DEFAULT '',
            twitch_username TEXT NOT NULL,
            twitch_oauth_token TEXT NOT NULL,
            target_channel TEXT NOT NULL,
            openapi_key TEXT NOT NULL DEFAULT '',
            send_mode TEXT NOT NULL DEFAULT 'round_robin',
            single_api_key_id BIGINT NULL,
            is_mod BOOLEAN NOT NULL DEFAULT FALSE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        ALTER TABLE tg_users
            ADD COLUMN IF NOT EXISTS telegram_username TEXT NOT NULL DEFAULT '';

        ALTER TABLE tg_users
            ADD COLUMN IF NOT EXISTS is_mod BOOLEAN NOT NULL DEFAULT FALSE;

        ALTER TABLE tg_users
            ADD COLUMN IF NOT EXISTS openapi_key TEXT NOT NULL DEFAULT '';

        ALTER TABLE tg_users
            ADD COLUMN IF NOT EXISTS send_mode TEXT NOT NULL DEFAULT 'round_robin';

        ALTER TABLE tg_users
            ADD COLUMN IF NOT EXISTS single_api_key_id BIGINT NULL;

        ALTER TABLE tg_users
            DROP COLUMN IF EXISTS twitch_client_id;

        UPDATE tg_users
        SET send_mode = 'round_robin'
        WHERE send_mode IS NULL OR send_mode NOT IN ('round_robin', 'parallel', 'single');

        UPDATE tg_users
        SET telegram_username = CONCAT('user_', telegram_user_id::text)
        WHERE telegram_username IS NULL OR telegram_username = '';

        CREATE TABLE IF NOT EXISTS tg_user_channels (
            telegram_user_id BIGINT NOT NULL REFERENCES tg_users(telegram_user_id) ON DELETE CASCADE,
            channel TEXT NOT NULL REFERENCES twitch_channels(channel) ON DELETE CASCADE ON UPDATE CASCADE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (telegram_user_id, channel)
        );

        CREATE TABLE IF NOT EXISTS twitch_channel_messages (
            id BIGSERIAL PRIMARY KEY,
            channel TEXT NOT NULL,
            sender TEXT NOT NULL,
            message_text TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        ALTER TABLE twitch_channel_messages ADD COLUMN IF NOT EXISTS twitch_message_id TEXT;
        ALTER TABLE twitch_channel_messages ADD COLUMN IF NOT EXISTS reply_parent_msg_id TEXT;
        ALTER TABLE twitch_channel_messages ADD COLUMN IF NOT EXISTS reply_parent_login TEXT;
        CREATE UNIQUE INDEX IF NOT EXISTS idx_twitch_channel_message_external_id
            ON twitch_channel_messages (channel, twitch_message_id) WHERE twitch_message_id IS NOT NULL;

        CREATE TABLE IF NOT EXISTS tg_user_api_keys (
            id BIGSERIAL PRIMARY KEY,
            telegram_user_id BIGINT NOT NULL REFERENCES tg_users(telegram_user_id) ON DELETE CASCADE,
            key_name TEXT NOT NULL,
            twitch_username TEXT NOT NULL DEFAULT '',
            api_key TEXT NOT NULL,
            language_code TEXT NOT NULL DEFAULT 'off',
            is_enabled BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (telegram_user_id, key_name)
        );

        CREATE TABLE IF NOT EXISTS tg_user_chat_commands (
            id BIGSERIAL PRIMARY KEY,
            telegram_user_id BIGINT NOT NULL REFERENCES tg_users(telegram_user_id) ON DELETE CASCADE,
            api_key_id BIGINT NOT NULL REFERENCES tg_user_api_keys(id) ON DELETE CASCADE,
            command_trigger TEXT NOT NULL,
            response_template TEXT NOT NULL,
            is_enabled BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS tg_user_voice_settings (
            telegram_user_id BIGINT PRIMARY KEY REFERENCES tg_users(telegram_user_id) ON DELETE CASCADE,
            is_enabled BOOLEAN NOT NULL DEFAULT TRUE,
            retention_minutes SMALLINT NOT NULL DEFAULT 1,
            stt_backend TEXT NOT NULL DEFAULT 'fastwhisper',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS tg_user_parse_settings (
            telegram_user_id BIGINT PRIMARY KEY REFERENCES tg_users(telegram_user_id) ON DELETE CASCADE,
            chat_messages_limit SMALLINT NOT NULL DEFAULT 50,
            speech_window_minutes SMALLINT NOT NULL DEFAULT 1,
            parse_chat_enabled BOOLEAN NOT NULL DEFAULT TRUE,
            parse_speech_enabled BOOLEAN NOT NULL DEFAULT TRUE,
            user_parse_prompt TEXT NOT NULL DEFAULT '',
            emote_level SMALLINT NOT NULL DEFAULT 1,
            allow_punctuation BOOLEAN NOT NULL DEFAULT TRUE,
            allow_links BOOLEAN NOT NULL DEFAULT TRUE,
            response_length TEXT NOT NULL DEFAULT 'medium',
            confirm_before_send BOOLEAN NOT NULL DEFAULT TRUE,
            reply_frequency_level SMALLINT NOT NULL DEFAULT 3,
            reply_sensitivity TEXT NOT NULL DEFAULT 'balanced',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS tg_user_chat_presets (
            telegram_user_id BIGINT NOT NULL REFERENCES tg_users(telegram_user_id) ON DELETE CASCADE,
            channel TEXT NOT NULL,
            preset_id TEXT NOT NULL,
            PRIMARY KEY (telegram_user_id, channel)
        );

        CREATE TABLE IF NOT EXISTS tg_parse_reply_history (
            id BIGSERIAL PRIMARY KEY,
            telegram_user_id BIGINT NOT NULL REFERENCES tg_users(telegram_user_id) ON DELETE CASCADE,
            channel TEXT NOT NULL,
            reply_text TEXT NOT NULL,
            topic TEXT NOT NULL DEFAULT '',
            focus TEXT NOT NULL DEFAULT '',
            sent_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE INDEX IF NOT EXISTS idx_tg_parse_reply_history_recent
            ON tg_parse_reply_history(telegram_user_id, channel, id DESC);

        CREATE TABLE IF NOT EXISTS tg_context_resets (
            telegram_user_id BIGINT NOT NULL REFERENCES tg_users(telegram_user_id) ON DELETE CASCADE,
            channel TEXT NOT NULL,
            reset_at TIMESTAMPTZ NOT NULL,
            PRIMARY KEY (telegram_user_id, channel)
        );

        CREATE TABLE IF NOT EXISTS twitch_channel_voice_segments (
            id BIGSERIAL PRIMARY KEY,
            channel TEXT NOT NULL,
            language TEXT NOT NULL DEFAULT '',
            transcript TEXT NOT NULL,
            segment_started_at TIMESTAMPTZ NOT NULL,
            segment_ended_at TIMESTAMPTZ NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        ALTER TABLE twitch_channel_voice_segments
            ADD COLUMN IF NOT EXISTS speaker_label TEXT,
            ADD COLUMN IF NOT EXISTS speaker_coverage DOUBLE PRECISION;

        ALTER TABLE tg_user_api_keys
            ADD COLUMN IF NOT EXISTS twitch_username TEXT NOT NULL DEFAULT '';

        ALTER TABLE tg_user_api_keys
            ADD COLUMN IF NOT EXISTS language_code TEXT NOT NULL DEFAULT 'off';

        ALTER TABLE tg_user_chat_commands
            ADD COLUMN IF NOT EXISTS is_enabled BOOLEAN NOT NULL DEFAULT TRUE;

        ALTER TABLE tg_user_chat_commands
            DROP CONSTRAINT IF EXISTS tg_user_chat_commands_telegram_user_id_command_trigger_key;

        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1
                FROM pg_constraint
                WHERE conname = 'uq_tg_user_chat_commands_user_bot_trigger'
            ) THEN
                ALTER TABLE tg_user_chat_commands
                ADD CONSTRAINT uq_tg_user_chat_commands_user_bot_trigger
                UNIQUE (telegram_user_id, api_key_id, command_trigger);
            END IF;
        END
        $$;

        CREATE INDEX IF NOT EXISTS idx_tg_user_chat_commands_user
            ON tg_user_chat_commands(telegram_user_id);

        CREATE INDEX IF NOT EXISTS idx_tg_user_chat_commands_trigger
            ON tg_user_chat_commands(command_trigger);

        UPDATE tg_user_api_keys
        SET language_code = 'off'
        WHERE language_code IS NULL OR language_code NOT IN (
            'off',
            'ru',
            'en',
            'es',
            'de',
            'fr',
            'ca',
            'uk',
            'ha',
            'ar',
            'no',
            'ja_latn'
        );

        ALTER TABLE tg_user_voice_settings
            ADD COLUMN IF NOT EXISTS is_enabled BOOLEAN NOT NULL DEFAULT TRUE;

        ALTER TABLE tg_user_voice_settings
            ADD COLUMN IF NOT EXISTS retention_minutes SMALLINT NOT NULL DEFAULT 1;

        ALTER TABLE tg_user_voice_settings
            ADD COLUMN IF NOT EXISTS stt_backend TEXT NOT NULL DEFAULT 'fastwhisper';

        UPDATE tg_user_voice_settings
        SET retention_minutes = 1
        WHERE retention_minutes IS NULL OR retention_minutes < 1 OR retention_minutes > 5;

        UPDATE tg_user_voice_settings
        SET stt_backend = 'fastwhisper'
        WHERE stt_backend IS NULL OR stt_backend NOT IN ('fastwhisper', 'openai');

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS chat_messages_limit SMALLINT NOT NULL DEFAULT 50;

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS speech_window_minutes SMALLINT NOT NULL DEFAULT 1;

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS parse_chat_enabled BOOLEAN NOT NULL DEFAULT TRUE;

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS parse_speech_enabled BOOLEAN NOT NULL DEFAULT TRUE;

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS parse_chat_priority SMALLINT CHECK (parse_chat_priority BETWEEN 0 AND 3),
            ADD COLUMN IF NOT EXISTS parse_speech_priority SMALLINT CHECK (parse_speech_priority BETWEEN 0 AND 3);

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS user_parse_prompt TEXT NOT NULL DEFAULT '';

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS allow_emotes BOOLEAN NOT NULL DEFAULT TRUE;

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS emote_level SMALLINT NOT NULL DEFAULT 1;

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS allow_punctuation BOOLEAN NOT NULL DEFAULT TRUE;

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS allow_links BOOLEAN NOT NULL DEFAULT TRUE;

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS response_length TEXT NOT NULL DEFAULT 'medium';

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS confirm_before_send BOOLEAN NOT NULL DEFAULT TRUE;

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS reply_frequency_level SMALLINT NOT NULL DEFAULT 3;

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS reply_mood TEXT NOT NULL DEFAULT 'calm';

        ALTER TABLE tg_user_parse_settings
            ADD COLUMN IF NOT EXISTS reply_sensitivity TEXT NOT NULL DEFAULT 'balanced';

        UPDATE tg_user_parse_settings
        SET chat_messages_limit = 50
        WHERE chat_messages_limit IS NULL OR chat_messages_limit < 1 OR chat_messages_limit > 200;

        UPDATE tg_user_parse_settings
        SET speech_window_minutes = 1
        WHERE speech_window_minutes IS NULL OR speech_window_minutes < 1 OR speech_window_minutes > 5;

        UPDATE tg_user_parse_settings
        SET parse_chat_enabled = TRUE
        WHERE parse_chat_enabled IS NULL;

        UPDATE tg_user_parse_settings
        SET parse_speech_enabled = TRUE
        WHERE parse_speech_enabled IS NULL;

        UPDATE tg_user_parse_settings
        SET user_parse_prompt = ''
        WHERE user_parse_prompt IS NULL;

        UPDATE tg_user_parse_settings
        SET allow_emotes = TRUE
        WHERE allow_emotes IS NULL;

        UPDATE tg_user_parse_settings
        SET emote_level = 0
        WHERE allow_emotes IS FALSE
          AND emote_level = 1;

        UPDATE tg_user_parse_settings
        SET emote_level = 0
        WHERE emote_level < 0;

        UPDATE tg_user_parse_settings
        SET emote_level = 5
        WHERE emote_level > 5;

        UPDATE tg_user_parse_settings
        SET allow_punctuation = TRUE
        WHERE allow_punctuation IS NULL;

        UPDATE tg_user_parse_settings
        SET allow_links = TRUE
        WHERE allow_links IS NULL;

        UPDATE tg_user_parse_settings
        SET response_length = 'medium'
        WHERE response_length IS NULL
           OR response_length NOT IN ('short', 'medium', 'long');

        UPDATE tg_user_parse_settings
        SET confirm_before_send = TRUE
        WHERE confirm_before_send IS NULL;

        UPDATE tg_user_parse_settings
        SET reply_frequency_level = 3
        WHERE reply_frequency_level IS NULL
           OR reply_frequency_level < 0
           OR reply_frequency_level > 5;

        UPDATE tg_user_api_keys k
        SET twitch_username = u.twitch_username
        FROM tg_users u
        WHERE k.telegram_user_id = u.telegram_user_id
          AND (k.twitch_username IS NULL OR k.twitch_username = '');

        INSERT INTO twitch_channels(channel)
        SELECT DISTINCT target_channel
        FROM tg_users
        WHERE target_channel IS NOT NULL AND target_channel <> ''
        ON CONFLICT (channel) DO NOTHING;

        INSERT INTO twitch_channels(channel)
        SELECT DISTINCT channel
        FROM twitch_channel_messages
        WHERE channel IS NOT NULL AND channel <> ''
        ON CONFLICT (channel) DO NOTHING;

        INSERT INTO twitch_channels(channel)
        SELECT DISTINCT channel
        FROM twitch_channel_voice_segments
        WHERE channel IS NOT NULL AND channel <> ''
        ON CONFLICT (channel) DO NOTHING;

        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint
                WHERE conname = 'fk_tg_users_target_channel'
            ) THEN
                ALTER TABLE tg_users
                ADD CONSTRAINT fk_tg_users_target_channel
                FOREIGN KEY (target_channel) REFERENCES twitch_channels(channel)
                ON UPDATE CASCADE ON DELETE RESTRICT;
            END IF;
        END
        $$;

        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint
                WHERE conname = 'fk_twitch_channel_messages_channel'
            ) THEN
                ALTER TABLE twitch_channel_messages
                ADD CONSTRAINT fk_twitch_channel_messages_channel
                FOREIGN KEY (channel) REFERENCES twitch_channels(channel)
                ON UPDATE CASCADE ON DELETE CASCADE;
            END IF;
        END
        $$;

        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint
                WHERE conname = 'fk_twitch_channel_voice_segments_channel'
            ) THEN
                ALTER TABLE twitch_channel_voice_segments
                ADD CONSTRAINT fk_twitch_channel_voice_segments_channel
                FOREIGN KEY (channel) REFERENCES twitch_channels(channel)
                ON UPDATE CASCADE ON DELETE CASCADE;
            END IF;
        END
        $$;

        INSERT INTO tg_user_channels(telegram_user_id, channel)
        SELECT telegram_user_id, target_channel
        FROM tg_users
        WHERE target_channel IS NOT NULL AND target_channel <> ''
        ON CONFLICT (telegram_user_id, channel) DO NOTHING;

        INSERT INTO tg_user_voice_settings(telegram_user_id)
        SELECT telegram_user_id
        FROM tg_users
        ON CONFLICT (telegram_user_id) DO NOTHING;

        INSERT INTO tg_user_parse_settings(telegram_user_id)
        SELECT telegram_user_id
        FROM tg_users
        ON CONFLICT (telegram_user_id) DO NOTHING;

        CREATE INDEX IF NOT EXISTS idx_tg_user_channels_channel
            ON tg_user_channels(channel);

        CREATE UNIQUE INDEX IF NOT EXISTS idx_tg_users_telegram_username
            ON tg_users(telegram_username)
            WHERE telegram_username <> '';

        CREATE INDEX IF NOT EXISTS idx_twitch_channel_messages_channel_created
            ON twitch_channel_messages(channel, created_at DESC);

        CREATE INDEX IF NOT EXISTS idx_tg_user_api_keys_user_created
            ON tg_user_api_keys(telegram_user_id, created_at ASC, id ASC);

        CREATE INDEX IF NOT EXISTS idx_twitch_channel_voice_segments_channel_created
            ON twitch_channel_voice_segments(channel, created_at DESC);

        CREATE OR REPLACE FUNCTION prune_twitch_channel_messages()
        RETURNS TRIGGER AS $$
        BEGIN
            DELETE FROM twitch_channel_messages
            WHERE id IN (
                SELECT id
                FROM twitch_channel_messages
                WHERE channel = NEW.channel
                ORDER BY created_at DESC, id DESC
                OFFSET 200
            );
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;

        DROP TRIGGER IF EXISTS trg_prune_twitch_channel_messages ON twitch_channel_messages;

        CREATE TRIGGER trg_prune_twitch_channel_messages
        AFTER INSERT ON twitch_channel_messages
        FOR EACH ROW
        EXECUTE FUNCTION prune_twitch_channel_messages();

        DROP TABLE IF EXISTS twitch_chat_messages;

        CREATE TABLE IF NOT EXISTS tg_user_ml_profiles (
            id BIGSERIAL PRIMARY KEY,
            telegram_user_id BIGINT NOT NULL REFERENCES tg_users(telegram_user_id) ON DELETE CASCADE,
            profile_name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            is_enabled BOOLEAN NOT NULL DEFAULT TRUE,
            use_supervised BOOLEAN NOT NULL DEFAULT TRUE,
            use_unsupervised BOOLEAN NOT NULL DEFAULT TRUE,
            supervised_artifact_key TEXT NOT NULL DEFAULT '',
            unsupervised_artifact_key TEXT NOT NULL DEFAULT '',
            reply_threshold REAL NULL,
            use_risk_tags BOOLEAN NOT NULL DEFAULT TRUE,
            use_cluster_summary BOOLEAN NOT NULL DEFAULT TRUE,
            extra_config_json TEXT NOT NULL DEFAULT '{}',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (telegram_user_id, profile_name)
        );

        CREATE TABLE IF NOT EXISTS tg_user_ml_runtime_settings (
            telegram_user_id BIGINT PRIMARY KEY REFERENCES tg_users(telegram_user_id) ON DELETE CASCADE,
            active_profile_id BIGINT NULL REFERENCES tg_user_ml_profiles(id) ON DELETE SET NULL,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE INDEX IF NOT EXISTS idx_tg_user_ml_profiles_user
            ON tg_user_ml_profiles(telegram_user_id);

        CREATE UNIQUE INDEX IF NOT EXISTS uq_idx_tg_user_ml_profiles_owner_id
            ON tg_user_ml_profiles(telegram_user_id, id);

        UPDATE tg_user_ml_runtime_settings s
        SET active_profile_id = NULL,
            updated_at = NOW()
        WHERE s.active_profile_id IS NOT NULL
          AND NOT EXISTS (
              SELECT 1
              FROM tg_user_ml_profiles p
              WHERE p.id = s.active_profile_id
                AND p.telegram_user_id = s.telegram_user_id
          );

        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1
                FROM pg_constraint
                WHERE conname = 'fk_tg_user_ml_runtime_settings_active_profile_owner'
            ) THEN
                ALTER TABLE tg_user_ml_runtime_settings
                ADD CONSTRAINT fk_tg_user_ml_runtime_settings_active_profile_owner
                FOREIGN KEY (telegram_user_id, active_profile_id)
                REFERENCES tg_user_ml_profiles(telegram_user_id, id)
                DEFERRABLE INITIALLY DEFERRED;
            END IF;
        END
        $$;
"""


class DatabaseCoreMixin:
    def __init__(self, dsn: str, encryption_key: str) -> None:
        self._dsn = dsn
        self._pool: asyncpg.Pool | None = None
        self._cipher = SecretCipher(encryption_key)

    async def connect(self) -> None:
        self._pool = await asyncpg.create_pool(dsn=self._dsn, min_size=1, max_size=10)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("Database is not connected")
        return self._pool

    async def init_schema(self) -> None:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(SCHEMA_QUERY)
                await self._migrate_secrets(conn)

    async def _migrate_secrets(self, conn: asyncpg.Connection) -> None:
        user_rows = await conn.fetch(
            """
            SELECT telegram_user_id, twitch_oauth_token, openapi_key
            FROM tg_users;
            """
        )
        for row in user_rows:
            raw_token = (row["twitch_oauth_token"] or "").strip()
            if raw_token and not self._cipher.is_encrypted(raw_token):
                normalized = _normalize_oauth_token(raw_token)
                encrypted = self._cipher.encrypt(normalized)
                await conn.execute(
                    """
                    UPDATE tg_users
                    SET twitch_oauth_token = $2
                    WHERE telegram_user_id = $1;
                    """,
                    row["telegram_user_id"],
                    encrypted,
                )

            raw_openapi_key = (row["openapi_key"] or "").strip()
            if raw_openapi_key and not self._cipher.is_encrypted(raw_openapi_key):
                encrypted_openapi_key = self._cipher.encrypt(raw_openapi_key)
                await conn.execute(
                    """
                    UPDATE tg_users
                    SET openapi_key = $2
                    WHERE telegram_user_id = $1;
                    """,
                    row["telegram_user_id"],
                    encrypted_openapi_key,
                )

        key_rows = await conn.fetch(
            """
            SELECT id, api_key
            FROM tg_user_api_keys;
            """
        )
        for row in key_rows:
            raw_key = (row["api_key"] or "").strip()
            if not raw_key:
                continue
            if self._cipher.is_encrypted(raw_key):
                continue
            normalized = _normalize_oauth_token(raw_key)
            encrypted = self._cipher.encrypt(normalized)
            await conn.execute(
                """
                UPDATE tg_user_api_keys
                SET api_key = $2
                WHERE id = $1;
                """,
                row["id"],
                encrypted,
            )

    def _row_to_user(self, row: asyncpg.Record) -> UserRecord:
        raw_openapi = (row["openapi_key"] or "").strip()
        return UserRecord(
            telegram_user_id=row["telegram_user_id"],
            telegram_username=row["telegram_username"],
            twitch_username=row["twitch_username"],
            twitch_oauth_token=self._cipher.decrypt(row["twitch_oauth_token"]),
            target_channel=row["target_channel"],
            openapi_key=self._cipher.decrypt(raw_openapi) if raw_openapi else "",
            send_mode=_normalize_send_mode(row["send_mode"]),
            single_api_key_id=row["single_api_key_id"],
            is_mod=row["is_mod"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_api_key(self, row: asyncpg.Record) -> ApiKeyRecord:
        return ApiKeyRecord(
            id=row["id"],
            telegram_user_id=row["telegram_user_id"],
            key_name=row["key_name"],
            twitch_username=row["twitch_username"],
            api_key=self._cipher.decrypt(row["api_key"]),
            language_code=_normalize_api_key_language(row["language_code"]),
            is_enabled=row["is_enabled"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_chat_command(self, row: asyncpg.Record) -> ChatCommandRecord:
        return ChatCommandRecord(
            id=row["id"],
            telegram_user_id=row["telegram_user_id"],
            api_key_id=row["api_key_id"],
            command_trigger=(row["command_trigger"] or "").strip().lower(),
            response_template=(row["response_template"] or "").strip(),
            is_enabled=bool(row["is_enabled"]),
            bot_twitch_username=(row["bot_twitch_username"] or "").strip().lower(),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_channel_chat_command_runtime(
        self,
        row: asyncpg.Record,
    ) -> ChannelChatCommandRuntimeRecord:
        return ChannelChatCommandRuntimeRecord(
            id=row["id"],
            telegram_user_id=row["telegram_user_id"],
            command_trigger=(row["command_trigger"] or "").strip().lower(),
            response_template=(row["response_template"] or "").strip(),
            bot_twitch_username=(row["bot_twitch_username"] or "").strip().lower(),
            bot_api_key=self._cipher.decrypt(row["bot_api_key"]),
            is_enabled=bool(row["is_enabled"]),
        )

    def _row_to_voice_settings(self, row: asyncpg.Record) -> VoiceUserSettingsRecord:
        return VoiceUserSettingsRecord(
            telegram_user_id=row["telegram_user_id"],
            is_enabled=bool(row["is_enabled"]),
            retention_minutes=_normalize_voice_retention_minutes(int(row["retention_minutes"])),
            stt_backend=_normalize_voice_stt_backend(row["stt_backend"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_parse_settings(self, row: asyncpg.Record) -> ParseUserSettingsRecord:
        mood = row.get("reply_mood")
        sensitivity = row.get("reply_sensitivity")
        chat_priority = parse_source_priority(row.get("parse_chat_priority"), bool(row["parse_chat_enabled"]))
        speech_priority = parse_source_priority(row.get("parse_speech_priority"), bool(row["parse_speech_enabled"]))
        return ParseUserSettingsRecord(
            telegram_user_id=row["telegram_user_id"],
            chat_messages_limit=_normalize_parse_chat_messages_limit(int(row["chat_messages_limit"])),
            speech_window_minutes=_normalize_parse_speech_window_minutes(int(row["speech_window_minutes"])),
            parse_chat_enabled=chat_priority > 0,
            parse_speech_enabled=speech_priority > 0,
            parse_chat_priority=chat_priority,
            parse_speech_priority=speech_priority,
            user_parse_prompt=(row["user_parse_prompt"] or "").strip(),
            emote_level=_normalize_parse_emote_level(int(row["emote_level"])),
            allow_punctuation=bool(row["allow_punctuation"]),
            allow_links=bool(row["allow_links"]),
            response_length=_normalize_parse_response_length(row.get("response_length", PARSE_RESPONSE_LENGTH_MEDIUM)),
            confirm_before_send=bool(row["confirm_before_send"]),
            reply_frequency_level=_normalize_parse_reply_frequency_level(int(row["reply_frequency_level"])),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            reply_mood=mood if mood in VALID_PARSE_REPLY_MOODS else DEFAULT_PARSE_REPLY_MOOD,
            reply_sensitivity=(
                sensitivity if sensitivity in VALID_PARSE_REPLY_SENSITIVITIES else DEFAULT_PARSE_REPLY_SENSITIVITY
            ),
        )
