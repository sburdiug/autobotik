import secrets
import asyncio
from collections import deque
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from typing import Any

from db import ApiKeyRecord, UserRecord
from .session_logs import SessionLogs

from .core_defs import (
    USER_CACHE_TTL_SECONDS,
    API_KEYS_CACHE_TTL_SECONDS,
    PARSE_SETTINGS_CACHE_TTL_SECONDS,
    CHAT_COMMANDS_CACHE_TTL_SECONDS,
)


class BotState:
    PARSE_CONFIRM_MAX_AGE_SECONDS = 1800

    def __init__(self) -> None:
        self.mod_round_robin_index: dict[int, int] = {}
        self.activated_users: set[int] = set()
        self.logs = SessionLogs()
        self.context_versions: dict[tuple[int, str], int] = {}
        self.context_reset_times: dict[tuple[int, str], str] = {}
        self.analysis_traces: dict[int, dict[str, Any]] = {}
        self.generation_traces: dict[int, dict[str, Any]] = {}
        self.channel_events: dict[str, deque[dict[str, Any]]] = {}
        self.live_profile_channels: dict[int, str] = {}
        self.profile_bot_logins: dict[int, set[str]] = {}
        self._active_parse_operations: dict[int, asyncio.Event] = {}
        self._reset_locks: dict[int, asyncio.Lock] = {}
        self.pending_parse_confirms: dict[str, dict[str, Any]] = {}
        self.user_cache: dict[int, tuple[float, UserRecord]] = {}
        self.api_keys_cache: dict[int, tuple[float, list[ApiKeyRecord]]] = {}
        self.parse_settings_cache: dict[int, tuple[float, Any]] = {}
        self.chat_commands_cache: dict[str, tuple[float, list]] = {}

    def channel_bot_logins(self, channel: str) -> set[str]:
        return {login for uid, target in self.live_profile_channels.items() if target == channel
                for login in self.profile_bot_logins.get(uid, ())}

    # ── timestamps ────────────────────────────────────────────────────────────

    @staticmethod
    def _now_ts() -> float:
        return datetime.now(timezone.utc).timestamp()

    @staticmethod
    def _is_cache_fresh(cached_at_ts: float, ttl_seconds: float) -> bool:
        return (BotState._now_ts() - cached_at_ts) <= ttl_seconds

    # ── user cache ────────────────────────────────────────────────────────────

    def get_cached_user(self, user_id: int) -> UserRecord | None:
        cached = self.user_cache.get(user_id)
        if cached is None:
            return None
        cached_at_ts, user = cached
        if self._is_cache_fresh(cached_at_ts, USER_CACHE_TTL_SECONDS):
            return user
        return None

    def set_user_cache(self, user: UserRecord) -> None:
        self.user_cache[user.telegram_user_id] = (self._now_ts(), user)

    def invalidate_user_cache(self, user_id: int) -> None:
        self.user_cache.pop(user_id, None)
        self.api_keys_cache.pop(user_id, None)
        self.parse_settings_cache.pop(user_id, None)

    def get_cached_api_keys(self, user_id: int) -> list[ApiKeyRecord] | None:
        cached = self.api_keys_cache.get(user_id)
        if cached is None:
            return None
        cached_at_ts, keys = cached
        if self._is_cache_fresh(cached_at_ts, API_KEYS_CACHE_TTL_SECONDS):
            return keys
        return None

    def set_api_keys_cache(self, user_id: int, keys: list[ApiKeyRecord]) -> None:
        self.api_keys_cache[user_id] = (self._now_ts(), keys)

    def cache_parse_settings(self, settings: Any) -> None:
        user_id = int(getattr(settings, "telegram_user_id", 0) or 0)
        if user_id <= 0:
            return
        self.parse_settings_cache[user_id] = (self._now_ts(), settings)

    def get_cached_parse_settings(self, user_id: int) -> Any | None:
        cached = self.parse_settings_cache.get(user_id)
        if cached is None:
            return None
        cached_at_ts, settings = cached
        if self._is_cache_fresh(cached_at_ts, PARSE_SETTINGS_CACHE_TTL_SECONDS):
            return settings
        return None

    # ── channel chat commands cache ───────────────────────────────────────────

    def get_cached_chat_commands(self, channel: str) -> list | None:
        cached = self.chat_commands_cache.get(channel)
        if cached is None:
            return None
        cached_at_ts, commands = cached
        if self._is_cache_fresh(cached_at_ts, CHAT_COMMANDS_CACHE_TTL_SECONDS):
            return commands
        return None

    def set_chat_commands_cache(self, channel: str, commands: list) -> None:
        self.chat_commands_cache[channel] = (self._now_ts(), commands)

    def invalidate_chat_commands_cache(self, channel: str) -> None:
        self.chat_commands_cache.pop(channel, None)

    # ── pending parse confirms ────────────────────────────────────────────────

    @contextmanager
    def parse_operation(self, user_id: int) -> Iterator[bool]:
        reset = self._reset_locks.get(user_id)
        if user_id in self._active_parse_operations or (reset and reset.locked()):
            yield False
            return
        finished = self._active_parse_operations[user_id] = asyncio.Event()
        try:
            yield True
        finally:
            del self._active_parse_operations[user_id]
            finished.set()

    @asynccontextmanager
    async def reset_operation(self, user_id: int):
        async with self._reset_locks.setdefault(user_id, asyncio.Lock()):
            if finished := self._active_parse_operations.get(user_id):
                await finished.wait()
            yield

    @classmethod
    def _is_pending_parse_confirm_stale_by_ts(
        cls,
        *,
        now_ts: float,
        created_ts: float,
        max_age_seconds: int,
    ) -> bool:
        return (now_ts - created_ts) > max_age_seconds

    def is_pending_parse_confirm_stale(
        self,
        item: dict[str, Any],
        max_age_seconds: int | None = None,
    ) -> bool:
        now_ts = self._now_ts()
        raw_created_ts = item.get("created_ts", now_ts)
        try:
            created_ts = float(raw_created_ts)
        except (TypeError, ValueError):
            # Corrupted payload is considered stale and rejected.
            return True
        ttl = self.PARSE_CONFIRM_MAX_AGE_SECONDS if max_age_seconds is None else max_age_seconds
        return self._is_pending_parse_confirm_stale_by_ts(
            now_ts=now_ts,
            created_ts=created_ts,
            max_age_seconds=ttl,
        )

    def cleanup_pending_parse_confirms(self, max_age_seconds: int | None = None) -> None:
        if not self.pending_parse_confirms:
            return
        ttl = self.PARSE_CONFIRM_MAX_AGE_SECONDS if max_age_seconds is None else max_age_seconds
        stale_tokens = [
            token
            for token, item in self.pending_parse_confirms.items()
            if self.is_pending_parse_confirm_stale(item, max_age_seconds=ttl)
        ]
        for token in stale_tokens:
            self.pending_parse_confirms.pop(token, None)

    def create_parse_confirm_token(self) -> str:
        self.cleanup_pending_parse_confirms()
        for _ in range(20):
            token = secrets.token_urlsafe(16)
            if token not in self.pending_parse_confirms:
                return token
        return secrets.token_urlsafe(16)
