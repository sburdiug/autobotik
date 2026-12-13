from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from time import perf_counter
from typing import TYPE_CHECKING

from aiohttp import ClientError, ClientSession, ClientTimeout

if TYPE_CHECKING:
    from db import UserRecord

LOGGER = logging.getLogger(__name__)

MessageCallback = Callable[[str, str, str, dict[str, str]], Awaitable[None]]


class TwitchViewerCounts:
    """Share the last Helix result across profiles without waiting on the network in autoplay."""

    def __init__(self, client_id: str, token: str) -> None:
        self._headers = {"Client-Id": client_id, "Authorization": f"Bearer {token.removeprefix('oauth:')}"}
        self._cache: dict[str, tuple[float, int | None]] = {}
        self._requests: dict[str, asyncio.Task] = {}

    def get(self, channel: str) -> int | None:
        expires, count = self._cache.get(channel, (0, None))
        if perf_counter() < expires:
            return count
        if channel not in self._requests:
            self._requests[channel] = asyncio.create_task(self._refresh(channel))
        return count

    async def _refresh(self, channel: str) -> None:
        count = None
        try:
            async with ClientSession(headers=self._headers, timeout=ClientTimeout(total=3)) as http:
                async with http.get("https://api.twitch.tv/helix/streams", params={"user_login": channel},
                                    allow_redirects=False) as response:
                    if response.status == 200:
                        streams = (await response.json()).get("data", [])
                        for stream in streams:
                            if stream.get("user_login", "").casefold() == channel:
                                viewers = stream.get("viewer_count")
                                if type(viewers) is int and viewers >= 0:
                                    count = viewers
                                break
        except (ClientError, TimeoutError, ValueError, AttributeError, TypeError):
            LOGGER.debug("Twitch viewer count unavailable for %s", channel)
        finally:
            self._cache[channel] = (perf_counter() + 60, count)
            self._requests.pop(channel, None)

    async def close(self) -> None:
        tasks = tuple(self._requests.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _open_twitch_connection() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    async with asyncio.timeout(8):
        return await asyncio.open_connection(
            host="irc.chat.twitch.tv", port=6697, ssl=True, ssl_shutdown_timeout=1,
        )


class TwitchChannelListener:
    def __init__(self, channel: str, username: str, oauth_token: str, on_message: MessageCallback) -> None:
        self._channel = channel
        self._username = username
        self._oauth_token = oauth_token
        self._on_message = on_message
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._listen_task: asyncio.Task[None] | None = None
        self._stopped = asyncio.Event()
        self._connected = asyncio.Event()
        self._write_lock = asyncio.Lock()

    async def start(self) -> None:
        self._stopped.clear()
        if self._listen_task is None or self._listen_task.done():
            self._listen_task = asyncio.create_task(self._run(), name=f"twitch-listener-{self._channel}")

    async def stop(self) -> None:
        self._stopped.set()
        self._connected.clear()
        if self._listen_task is not None:
            self._listen_task.cancel()
            try:
                await self._listen_task
            except asyncio.CancelledError:
                pass
            self._listen_task = None
        await self._close_connection()

    async def _run(self) -> None:
        backoff_sec = 2
        while not self._stopped.is_set():
            try:
                if not self._connected.is_set():
                    await self._connect()
                await self._read_loop()
            except asyncio.CancelledError:
                raise
            except Exception:
                LOGGER.exception("Twitch listener crashed for channel %s", self._channel)
            finally:
                self._connected.clear()
                await self._close_connection()

            if self._stopped.is_set():
                break
            await asyncio.sleep(backoff_sec)
            backoff_sec = min(backoff_sec * 2, 30)

    async def _connect(self) -> None:
        if self._connected.is_set():
            return

        self._reader, self._writer = await _open_twitch_connection()

        await self._send_raw(f"PASS {self._oauth_token}")
        await self._send_raw(f"NICK {self._username}")
        await self._send_raw("CAP REQ :twitch.tv/tags")
        await self._send_raw(f"JOIN #{self._channel}")
        self._connected.set()
        LOGGER.info("Connected listener to twitch channel #%s", self._channel)

    async def _close_connection(self) -> None:
        if self._writer is not None:
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except Exception:
                pass
        self._writer = None
        self._reader = None

    async def _read_loop(self) -> None:
        if self._reader is None:
            raise RuntimeError("No reader available")

        while not self._stopped.is_set():
            raw = await self._reader.readline()
            if not raw:
                raise ConnectionError("Twitch connection closed")
            line = raw.decode("utf-8", errors="ignore").strip()

            if line.startswith("PING"):
                await self._send_raw(line.replace("PING", "PONG", 1))
                continue

            parsed = _parse_privmsg(line)
            if parsed is None:
                continue

            sender, channel, message_text, tags = parsed
            if channel == self._channel:
                await self._on_message(channel, sender, message_text, tags)

    async def send_privmsg(self, text: str) -> bool:
        """Send a PRIVMSG via the existing persistent connection. Returns False if not connected."""
        if not self._connected.is_set() or self._writer is None:
            return False
        message = _sanitize_privmsg_text(text)
        if not message:
            return False
        try:
            await self._send_raw(f"PRIVMSG #{self._channel} :{message}")
            return True
        except Exception:
            return False

    async def _send_raw(self, command: str) -> None:
        if self._writer is None:
            raise RuntimeError("No writer available")
        async with self._write_lock:
            self._writer.write((command + "\r\n").encode("utf-8"))
            await self._writer.drain()


class TwitchManager:
    def __init__(self, on_message: MessageCallback) -> None:
        self._on_message = on_message
        self._listeners: dict[str, TwitchChannelListener] = {}
        self._channel_refcounts: dict[str, int] = {}
        self._user_channels: dict[int, str] = {}
        self._users: dict[int, UserRecord] = {}
        self._lock = asyncio.Lock()

    async def upsert_client(self, user: UserRecord) -> None:
        user_id = user.telegram_user_id
        new_channel = user.target_channel.strip().lower()

        async with self._lock:
            previous_channel = self._user_channels.get(user_id)
            previous_user = self._users.get(user_id)
            self._users[user_id] = user

            if previous_channel == new_channel:
                if (previous_user is not None and new_channel in self._listeners
                    and previous_user.twitch_username == user.twitch_username
                    and previous_user.twitch_oauth_token == user.twitch_oauth_token):
                    return
                await self._replace_listener_locked(new_channel, user)
                return

            if previous_channel is not None:
                await self._decrement_channel_locked(previous_channel)

            self._user_channels[user_id] = new_channel
            await self._increment_channel_locked(new_channel, user)

    async def send_message(self, telegram_user_id: int, text: str) -> bool:
        user = self._users.get(telegram_user_id)
        if user is None:
            return False
        channel = user.target_channel
        listener = self._listeners.get(channel)
        if listener is not None and listener._username == user.twitch_username:
            if await listener.send_privmsg(text):
                return True
        await _send_once(
            channel=channel,
            username=user.twitch_username,
            oauth_token=user.twitch_oauth_token,
            text=text,
        )
        return True

    async def send_message_as(
        self, channel: str, username: str, oauth_token: str, text: str, *, require_server_response: bool = False,
    ) -> bool:
        listener = None if require_server_response else self._listeners.get(channel)
        if listener is not None and listener._username == username:
            if await listener.send_privmsg(text):
                return True
        await _send_once(
            channel=channel,
            username=username,
            oauth_token=oauth_token,
            text=text,
            require_server_response=require_server_response,
        )
        return True

    async def remove_client(self, telegram_user_id: int) -> bool:
        async with self._lock:
            previous_channel = self._user_channels.pop(telegram_user_id, None)
            self._users.pop(telegram_user_id, None)
            if previous_channel is None:
                return False
            await self._decrement_channel_locked(previous_channel)
            return True

    async def stop_all(self) -> None:
        async with self._lock:
            listeners = list(self._listeners.values())
            self._listeners.clear()
            self._channel_refcounts.clear()
            self._user_channels.clear()
            self._users.clear()
        for listener in listeners:
            await listener.stop()

    async def _increment_channel_locked(self, channel: str, user: UserRecord) -> None:
        current = self._channel_refcounts.get(channel, 0)
        if current > 0:
            self._channel_refcounts[channel] = current + 1
            return

        listener = TwitchChannelListener(
            channel=channel,
            username=user.twitch_username,
            oauth_token=user.twitch_oauth_token,
            on_message=self._on_message,
        )
        self._listeners[channel] = listener
        self._channel_refcounts[channel] = 1
        await listener.start()

    async def _replace_listener_locked(self, channel: str, user: UserRecord) -> None:
        if channel not in self._listeners:
            if self._channel_refcounts.get(channel, 0) <= 0:
                self._channel_refcounts[channel] = 1
            listener = TwitchChannelListener(
                channel=channel,
                username=user.twitch_username,
                oauth_token=user.twitch_oauth_token,
                on_message=self._on_message,
            )
            self._listeners[channel] = listener
            await listener.start()
            return

        old = self._listeners.pop(channel)
        await old.stop()

        listener = TwitchChannelListener(
            channel=channel,
            username=user.twitch_username,
            oauth_token=user.twitch_oauth_token,
            on_message=self._on_message,
        )
        self._listeners[channel] = listener
        await listener.start()

    async def _decrement_channel_locked(self, channel: str) -> None:
        current = self._channel_refcounts.get(channel, 0)
        if current <= 0:
            return
        if current > 1:
            self._channel_refcounts[channel] = current - 1
            return

        self._channel_refcounts.pop(channel, None)
        listener = self._listeners.pop(channel, None)
        if listener is not None:
            await listener.stop()


TWITCH_MAX_MESSAGE_LENGTH = 500


def _sanitize_privmsg_text(text: str) -> str:
    # Strip IRC frame delimiters from untrusted content before embedding into PRIVMSG.
    sanitized = (text or "").replace("\r", " ").replace("\n", " ").strip()
    if not sanitized:
        return ""
    return sanitized[:TWITCH_MAX_MESSAGE_LENGTH]


async def _send_once(
    channel: str, username: str, oauth_token: str, text: str, *, require_server_response: bool = False,
) -> None:
    message = _sanitize_privmsg_text(text)
    if not message:
        if require_server_response:
            raise ValueError("An IRC message is required")
        return
    started = perf_counter()
    reader, writer = await _open_twitch_connection()
    LOGGER.info("TWITCH_SEND_CONNECT channel=%s time_ms=%.0f", channel, (perf_counter() - started) * 1000)
    try:
        async with asyncio.timeout(5):
            await _join_irc(reader, writer, channel, username, oauth_token, confirm=require_server_response)
            await _send_raw(writer, f"PRIVMSG #{channel} :{message}")
            if require_server_response:
                await _wait_for_irc(reader, writer, b"USERSTATE", f"#{channel}")
                return
        # Let the server process the message before the socket closes.
        try:
            await asyncio.wait_for(reader.readline(), timeout=0.3)
        except TimeoutError:
            pass
    finally:
        writer.close()
        with suppress(Exception):
            await writer.wait_closed()


async def _join_irc(reader, writer, channel, username, oauth_token, *, confirm):
    if confirm:
        await _send_raw(writer, "CAP REQ :twitch.tv/commands twitch.tv/tags")
    await _send_raw(writer, f"PASS {_normalize_oauth(oauth_token)}")
    await _send_raw(writer, f"NICK {username}")
    if confirm:
        await _wait_for_irc(reader, writer, b"001", username)
    await _send_raw(writer, f"JOIN #{channel}")
    if confirm:
        await _wait_for_irc(reader, writer, b"USERSTATE", f"#{channel}")


@asynccontextmanager
async def observe_chat_messages(channel: str, username: str, oauth_token: str):
    """Join as a second account and wait for an exact, tagged chat message."""
    reader, writer = await _open_twitch_connection()
    try:
        async with asyncio.timeout(5):
            await _join_irc(reader, writer, channel, username, oauth_token, confirm=True)

        async def wait_for_message(sender: str, text: str) -> None:
            expected = (sender, channel, _sanitize_privmsg_text(text))

            def matches(line):
                parsed = _parse_privmsg(line.decode("utf-8", errors="replace"))
                return parsed is not None and parsed[:3] == expected and bool(parsed[3].get("id"))

            async with asyncio.timeout(5):
                await _wait_for_irc(reader, writer, b"PRIVMSG", f"#{channel}", matches=matches)

        yield wait_for_message
    finally:
        writer.close()
        with suppress(Exception):
            await writer.wait_closed()


async def _wait_for_irc(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, expected: bytes, target: str,
    *, matches: Callable[[bytes], bool] | None = None,
) -> None:
    target_bytes = target.encode("ascii")
    while True:
        raw_line = (await reader.readline()).rstrip(b"\r\n")
        if not raw_line:
            raise ConnectionError("Twitch closed IRC before responding")
        line = raw_line
        if line.startswith(b"PING "):
            await _send_raw(writer, "PONG " + line[5:].decode("utf-8"))
            continue
        if line.startswith(b"@"):
            _, _, line = line.partition(b" ")
        if not line.startswith(b":"):
            continue
        _, _, message = line.partition(b" ")
        command, _, params = message.partition(b" ")
        first_param, _, rest = params.partition(b" ")
        if command in {b"NOTICE", b"RECONNECT", b"ERROR"} or command == b"CAP" and rest.startswith(b"NAK"):
            raise ConnectionError("Twitch rejected the IRC operation")
        if command == expected and first_param == target_bytes and (matches is None or matches(raw_line)):
            return


async def _send_raw(writer: asyncio.StreamWriter, command: str) -> None:
    writer.write((command + "\r\n").encode("utf-8"))
    await writer.drain()


def _normalize_oauth(token: str) -> str:
    raw = token.strip()
    if raw.lower().startswith("oauth:"):
        return raw
    return f"oauth:{raw}"


def _parse_privmsg(line: str) -> tuple[str, str, str, dict[str, str]] | None:
    content = line
    tags = {}
    if content.startswith("@"):
        split = content.split(" ", 1)
        if len(split) < 2:
            return None
        for field in split[0][1:].split(";"):
            key, _, value = field.partition("=")
            if value and key in {"id", "reply-parent-msg-id", "reply-parent-user-login"}:
                tags[key] = value
        content = split[1]

    if " PRIVMSG " not in content:
        return None

    prefix, rest = content.split(" PRIVMSG ", 1)
    if " :" not in rest:
        return None

    channel_part, message_text = rest.split(" :", 1)
    sender = prefix.lstrip(":").split("!", 1)[0].strip()
    channel = channel_part.strip().lstrip("#").lower()
    message = message_text.strip()

    if not sender or not channel or not message:
        return None
    return sender, channel, message, tags
