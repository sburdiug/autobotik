from datetime import datetime
from typing import Any

from .constants import PARSE_REPLY_PARENT_LIMIT, PARSE_REPLY_PARENT_WINDOW_SECONDS


_RESET_FILTER = """
    COALESCE((SELECT reset_at FROM tg_context_resets
        WHERE telegram_user_id=$3 AND channel=$1), '-infinity'::timestamptz)
"""
_RECENT_CHAT = f"""
    SELECT id, channel, sender, message_text, created_at, twitch_message_id, reply_parent_msg_id, reply_parent_login
    FROM twitch_channel_messages
    WHERE channel = $1 AND created_at >= {_RESET_FILTER}
    ORDER BY created_at DESC, id DESC
    LIMIT $2
"""
_CHAT_WITH_REPLY_PARENTS = f"""
    WITH recent AS MATERIALIZED ({_RECENT_CHAT}),
    replies AS (
        SELECT DISTINCT ON (reply_parent_msg_id) reply_parent_msg_id, created_at, id
        FROM recent
        WHERE reply_parent_msg_id IS NOT NULL
        ORDER BY reply_parent_msg_id, created_at DESC, id DESC
    ),
    parents AS (
        SELECT p.id, p.channel, p.sender, p.message_text, p.created_at,
               p.twitch_message_id, p.reply_parent_msg_id, p.reply_parent_login
        FROM replies r
        JOIN twitch_channel_messages p ON p.channel = $1 AND p.twitch_message_id = r.reply_parent_msg_id
        WHERE p.created_at >= {_RESET_FILTER}
          AND p.created_at >= statement_timestamp() - make_interval(secs => $4)
          AND (p.created_at, p.id) < (r.created_at, r.id)
          AND NOT EXISTS (SELECT 1 FROM recent WHERE recent.id = p.id)
        ORDER BY r.created_at DESC, r.id DESC
        LIMIT $5
    )
    SELECT recent.*, FALSE AS branch_context FROM recent
    UNION ALL SELECT parents.*, TRUE AS branch_context FROM parents
    ORDER BY branch_context, created_at DESC, id DESC
"""


class DatabaseMessagesMixin:
    async def insert_chat_message(
        self,
        channel: str,
        sender: str,
        message_text: str,
        *, received_at: datetime | None = None,
        twitch_message_id: str | None = None,
        reply_parent_msg_id: str | None = None,
        reply_parent_login: str | None = None,
    ) -> int | None:
        query = """
        WITH ensure_channel AS (
            INSERT INTO twitch_channels (channel)
            VALUES ($1)
            ON CONFLICT (channel) DO NOTHING
        )
        INSERT INTO twitch_channel_messages (
            channel, sender, message_text, created_at, twitch_message_id, reply_parent_msg_id, reply_parent_login
        ) VALUES ($1, $2, $3, COALESCE($4::timestamptz, NOW()), $5, $6, $7)
        ON CONFLICT (channel, twitch_message_id) WHERE twitch_message_id IS NOT NULL DO NOTHING
        RETURNING id;
        """
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                query,
                channel.strip().lower(),
                sender.strip(),
                message_text.strip(),
                received_at,
                twitch_message_id, reply_parent_msg_id, reply_parent_login,
            )

    async def get_last_messages(
        self, channel: str, limit: int = 10, *, user_id: int | None = None, include_reply_parents: bool = False,
    ) -> list[dict[str, Any]]:
        args = (channel.strip().lower(), limit, user_id)
        async with self.pool.acquire() as conn:
            if include_reply_parents:
                rows = await conn.fetch(_CHAT_WITH_REPLY_PARENTS, *args,
                                        PARSE_REPLY_PARENT_WINDOW_SECONDS, PARSE_REPLY_PARENT_LIMIT)
            else:
                rows = await conn.fetch(_RECENT_CHAT, *args)
        return [dict(row) for row in rows]

    async def block_twitch_channel(self, channel: str) -> bool:
        normalized_channel = channel.strip().lower()
        query = """
        WITH ensure_channel AS (
            INSERT INTO twitch_channels(channel)
            VALUES ($1)
            ON CONFLICT (channel) DO NOTHING
        ),
        inserted AS (
            INSERT INTO twitch_blocked_channels(channel)
            VALUES ($1)
            ON CONFLICT (channel) DO NOTHING
            RETURNING channel
        )
        SELECT channel FROM inserted;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, normalized_channel)
        return row is not None

    async def unblock_twitch_channel(self, channel: str) -> bool:
        normalized_channel = channel.strip().lower()
        query = """
        DELETE FROM twitch_blocked_channels
        WHERE channel = $1
        RETURNING channel;
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, normalized_channel)
        return row is not None

    async def is_twitch_channel_blocked(self, channel: str) -> bool:
        normalized_channel = channel.strip().lower()
        query = """
        SELECT 1
        FROM twitch_blocked_channels
        WHERE channel = $1
        LIMIT 1;
        """
        async with self.pool.acquire() as conn:
            value = await conn.fetchval(query, normalized_channel)
        return value is not None

    async def list_blocked_twitch_channels(self, limit: int = 200) -> list[str]:
        normalized_limit = max(1, min(int(limit), 1000))
        query = """
        SELECT channel
        FROM twitch_blocked_channels
        ORDER BY channel ASC
        LIMIT $1;
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, normalized_limit)
        return [str(row["channel"]) for row in rows]
