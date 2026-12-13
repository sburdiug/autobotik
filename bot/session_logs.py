import asyncio
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path

from .core_defs import CHANNEL_RE


LOGGER = logging.getLogger(__name__)
_DECISION_SUFFIX = "_decisions.jsonl"
_DECISION_PART_BYTES = 4 * 1024 * 1024
_DECISION_FIELDS = (
    "analysis_version", "profile_id", "context_version", "channel", "bot_login", "checked_at",
    "event_rows", "analysis", "score", "threshold", "focus_ranking", "action", "reason", "mode", "stage",
    "settings", "analysis_ms", "queue_ms", "generation_started_at", "generation_ms", "generation_reason",
    "generation_source", "llm_event_ids", "llm_input", "llm_attempt_ms", "llm_usage", "delivery",
)
_DECISION_SETTINGS = (
    "window_mode", "chat_limit", "speech_seconds", "chat_enabled", "speech_enabled", "chat_priority",
    "speech_priority", "channel_emotes", "allow_emote_wave", "unanswered_window", "analysis_method",
    "timing_mode", "embeddings_used",
)
_LLM_INPUT_FIELDS = ("bot_twitch_login", "window_analysis", "chat_messages", "speech_segments", "dialogue_thread")


def _decision_time(value: str | None) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return stamp if stamp.tzinfo is not None else None


@dataclass
class Recording:
    channel: str
    started: datetime
    chat_since: datetime | None = None
    audio_since: datetime | None = None
    last_transition: tuple | None = None


class SessionLogs:
    def __init__(self, root: Path | None = None):
        self.root = root or Path(__file__).resolve().parents[1] / "logs"
        self.sessions: dict[int, Recording] = {}
        self._writing = asyncio.Lock()

    def enabled(self, uid: int, channel: str) -> bool:
        session = self.sessions.get(uid)
        return session is not None and session.channel == channel

    def start(self, uid: int, channel: str):
        if not CHANNEL_RE.fullmatch(channel):
            raise ValueError("Некорректный канал.")
        if not self.enabled(uid, channel):
            self.sessions[uid] = Recording(channel, datetime.now(timezone.utc))

    def stop(self, uid: int):
        self.sessions.pop(uid, None)

    def sources(self, uid: int, channel: str, chat: bool, audio: bool):
        session = self.sessions.get(uid)
        if session and session.channel == channel:
            now = datetime.now(timezone.utc)
            session.chat_since = (session.chat_since or now) if chat else None
            session.audio_since = (session.audio_since or now) if audio else None

    async def write(self, channel: str, mode: str, stamp: datetime, **data):
        await self._write(channel, mode, stamp, data)

    async def write_reset(self, uid: int, channel: str, stamp: datetime):
        await self._write(channel, "text", stamp, {"source": "reset"}, reset_uid=uid)

    async def write_decision(self, uid: int, channel: str, trace: dict, *, transition: bool = False) -> None:
        session = self.sessions.get(uid)
        if (session is None or session.channel != channel or trace.get("channel") != channel
                or str(trace.get("profile_id")) != str(uid)):
            return
        stamp = _decision_time(trace.get("checked_at"))
        if stamp is None or stamp < session.started:
            return
        stamp = stamp.astimezone(timezone.utc)
        snapshot = deepcopy({key: trace[key] for key in _DECISION_FIELDS if key in trace})
        snapshot["checked_at"] = stamp.isoformat()
        settings = snapshot.get("settings", {})
        snapshot["settings"] = {key: settings[key] for key in _DECISION_SETTINGS if key in settings}
        if "llm_input" in snapshot:
            inputs = snapshot["llm_input"]
            snapshot["llm_input"] = {key: inputs[key] for key in _LLM_INPUT_FIELDS if key in inputs}

        async with self._writing:
            if self.sessions.get(uid) is not session:
                return
            rows = []
            for row in snapshot["event_rows"]:
                available = _decision_time(row.get("available_at"))
                source = row.get("source")
                if source == "chat":
                    since, started = session.chat_since, available
                elif source == "speech":
                    since, started = session.audio_since, _decision_time(row.get("started_at"))
                else:
                    since, started = None, None
                if (since is not None and started is not None and available is not None
                        and max(session.started, since) <= started <= available <= stamp):
                    if row.get("in_window") and not settings.get(f"{source}_enabled", True):
                        return
                    rows.append(row)
                elif row.get("in_window"):
                    return
            snapshot["event_rows"] = rows

            analysis = snapshot["analysis"]
            key = (snapshot.get("action"), analysis.get("reply_score", {}).get("cause_id"),
                   analysis.get("focus_event_id") or analysis.get("focus"), snapshot.get("mode"),
                   snapshot.get("bot_login"), snapshot.get("context_version"), snapshot["settings"])
            if transition and key == session.last_transition:
                return
            path = self.root / str(uid) / f"{stamp:%Y-%m-%d}_{channel}{_DECISION_SUFFIX}"
            try:
                line = json.dumps({"timestamp": snapshot["checked_at"], "source": "decision", "snapshot": snapshot},
                                  ensure_ascii=False, allow_nan=False) + "\n"
            except (TypeError, ValueError):
                LOGGER.warning("Не удалось сериализовать снимок решения профиля %s", uid)
                return
            written = await self._append_line([path], line)
            if transition and written:
                session.last_transition = key

    async def _write(self, channel: str, mode: str, stamp: datetime, data: dict, *, reset_uid: int | None = None):
        if not self.sessions:
            return
        stamp = stamp.astimezone(timezone.utc)

        def accepts(session: Recording) -> bool:
            if session.channel != channel:
                return False
            if mode == "text":
                return (session.chat_since is not None or reset_uid is not None) and stamp >= session.started
            return mode == "audio" and session.audio_since is not None and stamp >= session.audio_since

        owners = [(uid, session) for uid, session in self.sessions.items()
                  if (reset_uid is None or uid == reset_uid) and accepts(session)]
        if not owners:
            return
        async with self._writing:
            paths = [self.root / str(uid) / f"{stamp:%Y-%m-%d}_{channel}_{mode}.jsonl"
                     for uid, session in owners if self.sessions.get(uid) is session and accepts(session)]
            if paths:
                line = json.dumps({"timestamp": stamp.isoformat(), **data}, ensure_ascii=False) + "\n"
                await self._append_line(paths, line)

    async def _append_line(self, paths, line) -> bool:
        task = asyncio.create_task(asyncio.to_thread(self._append, paths, line))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    @staticmethod
    def _decision_part(path: Path, line_bytes: int) -> Path:
        prefix = path.name.removesuffix(_DECISION_SUFFIX) + "_part"
        number, current = 1, path
        for candidate in path.parent.glob(f"{prefix}*{_DECISION_SUFFIX}"):
            suffix = candidate.name.removeprefix(prefix).removesuffix(_DECISION_SUFFIX)
            if suffix.isascii() and suffix.isdecimal() and int(suffix) > number:
                number, current = int(suffix), candidate
        if current.exists() and 0 < (size := current.stat().st_size) and size + line_bytes > _DECISION_PART_BYTES:
            return path.with_name(f"{prefix}{number + 1:06d}{_DECISION_SUFFIX}")
        return current

    def _append(self, paths, line):
        success = True
        for path in paths:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.name.endswith(_DECISION_SUFFIX):
                    path = self._decision_part(path, len(line.encode("utf-8")) + 1)
                with path.open("a", encoding="utf-8") as file:
                    file.write(line)
            except OSError:
                success = False
                LOGGER.exception("Не удалось записать лог %s", path)
        return success
