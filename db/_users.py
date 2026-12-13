from .constants import SEND_MODE_SINGLE
from .models import (
    ApiKeyLimitExceededError,
    ApiKeyRecord,
    ChannelChatCommandRuntimeRecord,
    ChatCommandRecord,
    UserRecord,
)
from .normalizers import (
    _normalize_api_key_language,
    _normalize_api_key_name,
    _normalize_chat_command_response,
    _normalize_chat_command_trigger,
    _normalize_oauth_token,
    _normalize_openapi_key,
    _normalize_send_mode,
    _normalize_telegram_username,
)


class DatabaseUsersMixin:
    async def draft_profiles(self):
        rows = await self.pool.fetch("""
            SELECT telegram_user_id, telegram_username, twitch_username
            FROM tg_users JOIN tg_user_parse_settings USING (telegram_user_id)
            WHERE openapi_key <> '' ORDER BY telegram_user_id
        """)
        return [dict(id=str(row["telegram_user_id"]), name=row["telegram_username"] or row["twitch_username"])
                for row in rows]

    async def draft_user(self, user_id: int) -> UserRecord | None:
        # Observation needs the selected model key, never a Twitch credential.
        row = await self.pool.fetchrow("""
            SELECT telegram_user_id, telegram_username, twitch_username, '' AS twitch_oauth_token,
                   target_channel, openapi_key, send_mode, single_api_key_id, is_mod, created_at, updated_at
            FROM tg_users WHERE telegram_user_id = $1 AND openapi_key <> ''
        """, user_id)
        return self._row_to_user(row) if row else None

    async def upsert_user(
        self,
        telegram_user_id: int,
        telegram_username: str,
        twitch_username: str,
        twitch_oauth_token: str,
        openapi_key: str,
        target_channel: str | None = None,
    ) -> UserRecord:
        normalized_tg_username = _normalize_telegram_username(telegram_username, fallback_user_id=telegram_user_id)
        normalized_username = twitch_username.strip().lower()
        normalized_channel = (target_channel or normalized_username).strip().lower()
        normalized_token = _normalize_oauth_token(twitch_oauth_token)
        encrypted_token = self._cipher.encrypt(normalized_token)
        normalized_openapi_key = _normalize_openapi_key(openapi_key)
        encrypted_openapi_key = self._cipher.encrypt(normalized_openapi_key)

        query = """
        WITH ensure_channel AS (
            INSERT INTO twitch_channels (channel)
            VALUES ($5)
            ON CONFLICT (channel) DO NOTHING
        ),
        upserted AS (
            INSERT INTO tg_users (
                telegram_user_id,
                telegram_username,
                twitch_username,
                twitch_oauth_token,
                target_channel,
                openapi_key
            )
            VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (telegram_user_id) DO UPDATE
                SET telegram_username = EXCLUDED.telegram_username,
                    twitch_username = EXCLUDED.twitch_username,
                    twitch_oauth_token = EXCLUDED.twitch_oauth_token,
                    target_channel = COALESCE(tg_users.target_channel, EXCLUDED.target_channel),
                    openapi_key = EXCLUDED.openapi_key,
                    updated_at = NOW()
            RETURNING
                telegram_user_id,
                telegram_username,
                twitch_username,
                twitch_oauth_token,
                target_channel,
                openapi_key,
                send_mode,
                single_api_key_id,
                is_mod,
                created_at,
                updated_at
        ),
        linked AS (
            INSERT INTO tg_user_channels(telegram_user_id, channel)
            SELECT telegram_user_id, target_channel
            FROM upserted
            ON CONFLICT (telegram_user_id, channel) DO NOTHING
        )
        SELECT
            telegram_user_id,
            telegram_username,
            twitch_username,
            twitch_oauth_token,
            target_channel,
            openapi_key,
            send_mode,
            single_api_key_id,
            is_mod,
            created_at,
            updated_at
        FROM upserted;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                normalized_tg_username,
                normalized_username,
                encrypted_token,
                normalized_channel,
                encrypted_openapi_key,
            )
        if row is None:
            raise RuntimeError("Failed to upsert user")
        return self._row_to_user(row)

    async def get_user(self, telegram_user_id: int) -> UserRecord | None:
        query = """
        SELECT
            telegram_user_id,
            telegram_username,
            twitch_username,
            twitch_oauth_token,
            target_channel,
            openapi_key,
            send_mode,
            single_api_key_id,
            is_mod,
            created_at,
            updated_at
        FROM tg_users
        WHERE telegram_user_id = $1;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id)
        return self._row_to_user(row) if row is not None else None

    async def get_all_users(self) -> list[UserRecord]:
        query = """
        SELECT
            telegram_user_id,
            telegram_username,
            twitch_username,
            twitch_oauth_token,
            target_channel,
            openapi_key,
            send_mode,
            single_api_key_id,
            is_mod,
            created_at,
            updated_at
        FROM tg_users;
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query)
        return [self._row_to_user(row) for row in rows]

    async def update_telegram_username(self, telegram_user_id: int, telegram_username: str) -> None:
        normalized_username = _normalize_telegram_username(telegram_username, fallback_user_id=telegram_user_id)
        query = """
        UPDATE tg_users
        SET telegram_username = $2, updated_at = NOW()
        WHERE telegram_user_id = $1
          AND telegram_username <> $2;
        """
        async with self.pool.acquire() as conn:
            await conn.execute(query, telegram_user_id, normalized_username)

    async def set_mod_by_telegram_username(self, telegram_username: str, is_mod: bool = True) -> UserRecord | None:
        normalized_username = _normalize_telegram_username(telegram_username)
        query = """
        UPDATE tg_users
        SET is_mod = $2, updated_at = NOW()
        WHERE telegram_username = $1
        RETURNING
            telegram_user_id,
            telegram_username,
            twitch_username,
            twitch_oauth_token,
            target_channel,
            openapi_key,
            send_mode,
            single_api_key_id,
            is_mod,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, normalized_username, is_mod)
        return self._row_to_user(row) if row is not None else None

    async def update_twitch_credentials(
        self,
        telegram_user_id: int,
        twitch_username: str,
        twitch_oauth_token: str,
    ) -> UserRecord | None:
        normalized_username = twitch_username.strip().lower()
        normalized_token = _normalize_oauth_token(twitch_oauth_token)
        encrypted_token = self._cipher.encrypt(normalized_token)
        query = """
        UPDATE tg_users
        SET twitch_username = $2,
            twitch_oauth_token = $3,
            updated_at = NOW()
        WHERE telegram_user_id = $1
        RETURNING
            telegram_user_id,
            telegram_username,
            twitch_username,
            twitch_oauth_token,
            target_channel,
            openapi_key,
            send_mode,
            single_api_key_id,
            is_mod,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                telegram_user_id,
                normalized_username,
                encrypted_token,
            )
        return self._row_to_user(row) if row is not None else None

    async def update_openapi_key(self, telegram_user_id: int, openapi_key: str) -> UserRecord | None:
        normalized_openapi_key = _normalize_openapi_key(openapi_key)
        encrypted_openapi_key = self._cipher.encrypt(normalized_openapi_key)
        query = """
        UPDATE tg_users
        SET openapi_key = $2,
            updated_at = NOW()
        WHERE telegram_user_id = $1
        RETURNING
            telegram_user_id,
            telegram_username,
            twitch_username,
            twitch_oauth_token,
            target_channel,
            openapi_key,
            send_mode,
            single_api_key_id,
            is_mod,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id, encrypted_openapi_key)
        return self._row_to_user(row) if row is not None else None

    async def update_send_mode(
        self,
        telegram_user_id: int,
        send_mode: str,
        single_api_key_id: int | None = None,
    ) -> UserRecord | None:
        normalized_mode = _normalize_send_mode(send_mode)
        normalized_key_id = single_api_key_id if normalized_mode == SEND_MODE_SINGLE else None
        query = """
        UPDATE tg_users
        SET send_mode = $2,
            single_api_key_id = $3,
            updated_at = NOW()
        WHERE telegram_user_id = $1
        RETURNING
            telegram_user_id,
            telegram_username,
            twitch_username,
            twitch_oauth_token,
            target_channel,
            openapi_key,
            send_mode,
            single_api_key_id,
            is_mod,
            created_at,
            updated_at;
        """
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                if normalized_mode == SEND_MODE_SINGLE:
                    if normalized_key_id is None:
                        raise ValueError("single_api_key_required")
                    exists = await conn.fetchval(
                        """
                        SELECT 1
                        FROM tg_user_api_keys
                        WHERE telegram_user_id = $1 AND id = $2 AND is_enabled
                        FOR SHARE;
                        """,
                        telegram_user_id,
                        normalized_key_id,
                    )
                    if exists is None:
                        raise ValueError("single_api_key_not_found")
                row = await conn.fetchrow(
                    query,
                    telegram_user_id,
                    normalized_mode,
                    normalized_key_id,
                )
        return self._row_to_user(row) if row is not None else None

    async def list_api_keys(self, telegram_user_id: int) -> list[ApiKeyRecord]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, telegram_user_id, key_name, twitch_username, api_key, language_code, is_enabled, created_at, updated_at
                FROM tg_user_api_keys
                WHERE telegram_user_id = $1
                ORDER BY created_at ASC, id ASC;
                """,
                telegram_user_id,
            )
        return [self._row_to_api_key(row) for row in rows]

    async def upsert_api_key(
        self,
        telegram_user_id: int,
        key_name: str,
        twitch_username: str,
        api_key: str,
        allow_multiple: bool,
        *,
        replace_credentials: bool = False,
    ) -> ApiKeyRecord:
        normalized_name = _normalize_api_key_name(key_name)
        normalized_twitch_username = twitch_username.strip().lower()
        if not normalized_twitch_username:
            raise ValueError("api_key_twitch_username_empty")
        raw_key = api_key.strip()
        if not raw_key:
            raise ValueError("api_key_empty")
        normalized_key = _normalize_oauth_token(raw_key)
        encrypted_key = self._cipher.encrypt(normalized_key)

        query = """
        INSERT INTO tg_user_api_keys(telegram_user_id, key_name, twitch_username, api_key, is_enabled, updated_at)
        VALUES ($1, $2, $3, $4, TRUE, NOW())
        ON CONFLICT (telegram_user_id, key_name) DO UPDATE
            SET twitch_username = EXCLUDED.twitch_username,
                api_key = EXCLUDED.api_key,
                is_enabled = TRUE,
                updated_at = NOW()
        RETURNING id, telegram_user_id, key_name, twitch_username, api_key, language_code, is_enabled, created_at, updated_at;
        """
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                if not allow_multiple:
                    existing_same = await conn.fetchval(
                        """
                        SELECT id
                        FROM tg_user_api_keys
                        WHERE telegram_user_id = $1 AND key_name = $2;
                        """,
                        telegram_user_id,
                        normalized_name,
                    )
                    if existing_same is None:
                        has_any = await conn.fetchval(
                            """
                            SELECT 1
                            FROM tg_user_api_keys
                            WHERE telegram_user_id = $1
                            LIMIT 1;
                            """,
                            telegram_user_id,
                        )
                        if has_any is not None:
                            raise ApiKeyLimitExceededError("Regular users can store only one API key")
                row = await conn.fetchrow(
                    query,
                    telegram_user_id,
                    normalized_name,
                    normalized_twitch_username,
                    encrypted_key,
                )
                if replace_credentials:
                    await conn.execute(
                        """UPDATE tg_users SET twitch_username=$2, twitch_oauth_token=$3,
                           updated_at=NOW() WHERE telegram_user_id=$1""",
                        telegram_user_id, normalized_twitch_username, encrypted_key,
                    )
        if row is None:
            raise RuntimeError("Failed to upsert API key")
        return self._row_to_api_key(row)

    async def toggle_api_key(self, telegram_user_id: int, api_key_id: int, *, enabled: bool | None = None) -> ApiKeyRecord | None:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    """
                    UPDATE tg_user_api_keys
                    SET is_enabled = COALESCE($3::boolean, NOT is_enabled),
                        updated_at = NOW()
                    WHERE telegram_user_id = $1 AND id = $2
                    RETURNING id, telegram_user_id, key_name, twitch_username, api_key, language_code, is_enabled, created_at, updated_at;
                    """,
                    telegram_user_id,
                    api_key_id,
                    enabled,
                )
                if row is not None and not row["is_enabled"]:
                    await conn.execute(
                        """
                        UPDATE tg_users
                        SET single_api_key_id = NULL,
                            updated_at = NOW()
                        WHERE telegram_user_id = $1
                          AND single_api_key_id = $2;
                        """,
                        telegram_user_id,
                        api_key_id,
                    )
        return self._row_to_api_key(row) if row is not None else None

    async def delete_api_key(self, telegram_user_id: int, api_key_id: int) -> bool:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    """
                    DELETE FROM tg_user_api_keys
                    WHERE telegram_user_id = $1 AND id = $2
                    RETURNING id;
                    """,
                    telegram_user_id,
                    api_key_id,
                )
                if row is not None:
                    await conn.execute(
                        """
                        UPDATE tg_users
                        SET single_api_key_id = NULL,
                            updated_at = NOW()
                        WHERE telegram_user_id = $1
                          AND single_api_key_id = $2;
                        """,
                        telegram_user_id,
                        api_key_id,
                    )
        return row is not None

    async def update_api_key_language(
        self,
        telegram_user_id: int,
        api_key_id: int,
        language_code: str,
    ) -> ApiKeyRecord | None:
        normalized_language = _normalize_api_key_language(language_code)
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE tg_user_api_keys
                SET language_code = $3,
                    updated_at = NOW()
                WHERE telegram_user_id = $1 AND id = $2
                RETURNING id, telegram_user_id, key_name, twitch_username, api_key, language_code, is_enabled, created_at, updated_at;
                """,
                telegram_user_id,
                api_key_id,
                normalized_language,
            )
        return self._row_to_api_key(row) if row is not None else None

    async def list_user_chat_commands(self, telegram_user_id: int) -> list[ChatCommandRecord]:
        query = """
        SELECT
            c.id,
            c.telegram_user_id,
            c.api_key_id,
            c.command_trigger,
            c.response_template,
            c.is_enabled,
            k.twitch_username AS bot_twitch_username,
            c.created_at,
            c.updated_at
        FROM tg_user_chat_commands c
        INNER JOIN tg_user_api_keys k
            ON k.id = c.api_key_id
           AND k.telegram_user_id = c.telegram_user_id
        WHERE c.telegram_user_id = $1
        ORDER BY c.command_trigger ASC, c.id ASC;
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, telegram_user_id)
        return [self._row_to_chat_command(row) for row in rows]

    async def list_user_chat_commands_for_api_key(
        self,
        telegram_user_id: int,
        api_key_id: int,
    ) -> list[ChatCommandRecord]:
        query = """
        SELECT
            c.id,
            c.telegram_user_id,
            c.api_key_id,
            c.command_trigger,
            c.response_template,
            c.is_enabled,
            k.twitch_username AS bot_twitch_username,
            c.created_at,
            c.updated_at
        FROM tg_user_chat_commands c
        INNER JOIN tg_user_api_keys k
            ON k.id = c.api_key_id
           AND k.telegram_user_id = c.telegram_user_id
        WHERE c.telegram_user_id = $1
          AND c.api_key_id = $2
        ORDER BY c.command_trigger ASC, c.id ASC;
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, telegram_user_id, api_key_id)
        return [self._row_to_chat_command(row) for row in rows]

    async def list_user_chat_command_counts(self, telegram_user_id: int) -> dict[int, int]:
        query = """
        SELECT api_key_id, COUNT(*)::INT AS commands_count
        FROM tg_user_chat_commands
        WHERE telegram_user_id = $1
        GROUP BY api_key_id;
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, telegram_user_id)
        return {int(row["api_key_id"]): int(row["commands_count"]) for row in rows}

    async def upsert_user_chat_command(
        self,
        telegram_user_id: int,
        api_key_id: int,
        command_trigger: str,
        response_template: str,
    ) -> ChatCommandRecord:
        normalized_trigger = _normalize_chat_command_trigger(command_trigger)
        normalized_response = _normalize_chat_command_response(response_template)
        if not normalized_response:
            raise ValueError("chat_command_response_empty")
        query = """
        WITH upserted AS (
            INSERT INTO tg_user_chat_commands(
                telegram_user_id,
                api_key_id,
                command_trigger,
                response_template,
                is_enabled,
                updated_at
            )
            VALUES ($1, $2, $3, $4, TRUE, NOW())
            ON CONFLICT (telegram_user_id, api_key_id, command_trigger) DO UPDATE
                SET api_key_id = EXCLUDED.api_key_id,
                    response_template = EXCLUDED.response_template,
                    is_enabled = TRUE,
                    updated_at = NOW()
            RETURNING
                id,
                telegram_user_id,
                api_key_id,
                command_trigger,
                response_template,
                is_enabled,
                created_at,
                updated_at
        )
        SELECT
            u.id,
            u.telegram_user_id,
            u.api_key_id,
            u.command_trigger,
            u.response_template,
            u.is_enabled,
            k.twitch_username AS bot_twitch_username,
            u.created_at,
            u.updated_at
        FROM upserted u
        INNER JOIN tg_user_api_keys k
            ON k.id = u.api_key_id
           AND k.telegram_user_id = u.telegram_user_id;
        """
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                api_key_exists = await conn.fetchval(
                    """
                    SELECT 1
                    FROM tg_user_api_keys
                    WHERE telegram_user_id = $1 AND id = $2;
                    """,
                    telegram_user_id,
                    api_key_id,
                )
                if api_key_exists is None:
                    raise ValueError("chat_command_api_key_not_found")
                row = await conn.fetchrow(
                    query,
                    telegram_user_id,
                    api_key_id,
                    normalized_trigger,
                    normalized_response,
                )
        if row is None:
            raise RuntimeError("Failed to upsert chat command")
        return self._row_to_chat_command(row)

    async def delete_user_chat_command(self, telegram_user_id: int, command_id: int) -> bool:
        query = """
        DELETE FROM tg_user_chat_commands
        WHERE telegram_user_id = $1 AND id = $2
        RETURNING id;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id, command_id)
        return row is not None

    async def list_channel_chat_commands_runtime(self, channel: str) -> list[ChannelChatCommandRuntimeRecord]:
        normalized_channel = channel.strip().lower()
        query = """
        SELECT
            c.id,
            c.telegram_user_id,
            c.command_trigger,
            c.response_template,
            c.is_enabled,
            k.twitch_username AS bot_twitch_username,
            k.api_key AS bot_api_key
        FROM tg_user_chat_commands c
        INNER JOIN tg_users u
            ON u.telegram_user_id = c.telegram_user_id
        INNER JOIN tg_user_api_keys k
            ON k.id = c.api_key_id
           AND k.telegram_user_id = c.telegram_user_id
        WHERE u.target_channel = $1
          AND c.is_enabled = TRUE
          AND k.is_enabled = TRUE
        ORDER BY c.id ASC;
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, normalized_channel)
        return [self._row_to_channel_chat_command_runtime(row) for row in rows]

    async def update_target_channel(self, telegram_user_id: int, channel: str) -> UserRecord | None:
        normalized_channel = channel.strip().lower()
        query = """
        WITH old_channel_cte AS (
            SELECT target_channel AS old_channel
            FROM tg_users
            WHERE telegram_user_id = $1
        ),
        ensure_channel AS (
            INSERT INTO twitch_channels (channel)
            VALUES ($2)
            ON CONFLICT (channel) DO NOTHING
        ),
        updated AS (
            UPDATE tg_users
            SET target_channel = $2, updated_at = NOW()
            WHERE telegram_user_id = $1
            RETURNING
                telegram_user_id,
                telegram_username,
                twitch_username,
                twitch_oauth_token,
                target_channel,
                openapi_key,
                send_mode,
                single_api_key_id,
                is_mod,
                created_at,
                updated_at
        ),
        linked AS (
            INSERT INTO tg_user_channels(telegram_user_id, channel)
            SELECT telegram_user_id, target_channel
            FROM updated
            ON CONFLICT (telegram_user_id, channel) DO NOTHING
        ),
        unlinked AS (
                DELETE FROM tg_user_channels
                WHERE telegram_user_id = $1
                  AND channel IN (
                      SELECT old_channel
                      FROM old_channel_cte
                      WHERE old_channel <> $2
                  )
        ),
        cleaned_messages AS (
            DELETE FROM twitch_channel_messages m
            WHERE m.channel IN (
                SELECT old_channel
                FROM old_channel_cte
                WHERE old_channel <> $2
            )
            AND NOT EXISTS (
                SELECT 1
                FROM tg_users u
                WHERE u.target_channel = m.channel
                  AND u.telegram_user_id <> $1
            )
        ),
        cleaned_voice AS (
            DELETE FROM twitch_channel_voice_segments s
            WHERE s.channel IN (
                SELECT old_channel
                FROM old_channel_cte
                WHERE old_channel <> $2
            )
            AND NOT EXISTS (
                SELECT 1
                FROM tg_users u
                WHERE u.target_channel = s.channel
                  AND u.telegram_user_id <> $1
            )
        )
        SELECT
            telegram_user_id,
            telegram_username,
            twitch_username,
            twitch_oauth_token,
            target_channel,
            openapi_key,
            send_mode,
            single_api_key_id,
            is_mod,
            created_at,
            updated_at
        FROM updated;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, telegram_user_id, normalized_channel)
        return self._row_to_user(row) if row is not None else None
