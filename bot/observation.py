"""Anonymous, local-only observation. No application accounts or command handlers."""

import asyncio
from collections import Counter, OrderedDict
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets

from dotenv import dotenv_values
from streamlink import Streamlink

from ml.replay import ReplayEvent, read_recordings
from twitch import TwitchChannelListener
from voice import FastWhisperTranscriber, TwitchVoiceChannelListener, VoiceChannelSttConfig
from voice_autoear import AutoEarWorker, align_speech_times
from .core_defs import CHANNEL_RE

ROOT = Path(__file__).resolve().parents[1]
PERMISSIONS = ("watch", "train", "blocked")
VOICE_MODES = ("off", "basic", "speakers")
AUTOEAR_PATHS = ("VOICE_AUTOEAR_PYTHON", "VOICE_AUTOEAR_ROOT", "VOICE_AUTOEAR_DIAR_MODEL")


def _save_map(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _stream_status(name):
    session = Streamlink()
    session.set_option("http-timeout", 8)
    try:
        return "online" if session.streams(f"https://twitch.tv/{name}") else "offline"
    except Exception:
        # A network failure does not prove that the stream ended.
        return "unknown"


class ReadOnlyChat(TwitchChannelListener):
    def __init__(self, channel, on_message):
        super().__init__(channel, f"justinfan{secrets.randbelow(900000) + 100000}", "SCHMOOPIIE", on_message)

    async def _send_raw(self, command):
        if "\r" in command or "\n" in command or command.partition(" ")[0] not in {
            "PASS", "NICK", "CAP", "JOIN", "PONG",
        }:
            raise PermissionError("Канал открыт только для наблюдения.")
        await super()._send_raw(command)


async def _local_stt(channel):
    return VoiceChannelSttConfig("fastwhisper", "")


async def _retention(channel):
    return 5


class Observation:
    def __init__(self, channel, path, voice_mode, transcriber, settings):
        self.channel = channel
        self.path = path
        self.events = []
        self.reply_windows = OrderedDict()
        self.reply_drafts = OrderedDict()
        self.auto_causes = set()
        self.counts = Counter()
        self.seen = set()
        self.closed = False
        self.monitor = None
        self.write_failed = False
        self.chat = ReadOnlyChat(channel, self.message)
        self.transcriber = transcriber
        self.settings = settings
        self.voice_mode = voice_mode
        self.voice = self._listener(voice_mode)

    def _listener(self, mode):
        if mode == "off":
            return None
        worker = None
        if mode == "speakers":
            paths = [self.settings[key] for key in AUTOEAR_PATHS]
            worker = AutoEarWorker(*paths, self.settings.get("VOICE_FASTWHISPER_MODEL") or "small")
        return TwitchVoiceChannelListener(
            self.channel, self.transcriber, None, self.speech, _retention, _local_stt, 10, 250,
            str(ROOT / ".voice_tmp" / "observation"), autoear_worker=worker, on_autoear_transcript=self.speech,
        )

    async def set_voice_mode(self, mode):
        if mode == self.voice_mode:
            return
        listener = self._listener(mode)
        if self.voice:
            await self.voice.stop()
        self.voice_mode, self.voice = mode, listener
        if listener:
            await listener.start()

    async def start(self):
        await self.chat.start()
        if self.voice:
            await self.voice.start()

    async def stop(self):
        self.closed = True
        self.reply_windows.clear()
        self.reply_drafts.clear()
        if self.monitor is not None and self.monitor is not asyncio.current_task():
            self.monitor.cancel()
            await asyncio.gather(self.monitor, return_exceptions=True)
        await asyncio.gather(self.chat.stop(), *([self.voice.stop()] if self.voice else []))

    def append(self, source, text, arrived, start, end, **fields):
        if self.closed or not text.strip():
            return
        native = fields.get("twitch_message_id")
        if native:
            if native in self.seen:
                return
            self.seen.add(native)
        key = f"twitch:{native}" if native else f"{source}:{len(self.events) + 1}"
        event = ReplayEvent(key, source, text, end, arrived, start, **fields)
        self.counts[source] += 1
        self.events.append(event)
        if self.path and not self.write_failed:
            try:
                row = asdict(event)
                for field in ("occurred_at", "available_at", "started_at"):
                    row[field] = row[field].isoformat()
                with self.path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            except OSError:
                self.write_failed = True

    async def message(self, channel, sender, text, tags):
        if channel == self.channel:
            now = datetime.now(timezone.utc)
            self.append("chat", text, now, now, now, sender=sender, twitch_message_id=tags.get("id"),
                        reply_parent_msg_id=tags.get("reply-parent-msg-id"),
                        reply_parent_login=tags.get("reply-parent-user-login"))

    async def speech(self, channel, language, text, start, end, retention, label=None, coverage=None):
        if channel == self.channel:
            now = datetime.now(timezone.utc)
            start, end = align_speech_times(start, end, now)
            self.append("speech", text, now, start, end, language=language, speaker=label, coverage=coverage)

    def status(self):
        return dict(running=True, connected=self.chat._connected.is_set(), chat=self.counts["chat"],
                    speech=self.counts["speech"], voice=self.voice.status if self.voice else "Речь выключена",
                    last=self.events[-1].available_at.isoformat() if self.events else None,
                    write_failed=self.write_failed)


class Observatory:
    def __init__(self, root=ROOT):
        self.file = root / "ml_artifacts" / "observation_channels.json"
        self.voice_file = self.file.with_name("observation_voice_modes.json")
        self.voice_modes = json.loads(self.voice_file.read_text(encoding="utf-8")) if self.voice_file.exists() else {}
        if not isinstance(self.voice_modes, dict) or any(
            not CHANNEL_RE.fullmatch(name) or mode not in VOICE_MODES for name, mode in self.voice_modes.items()
        ):
            raise ValueError("Некорректные режимы распознавания.")
        self.logs = root / "logs" / "observation"
        self.channels = json.loads(self.file.read_text(encoding="utf-8")) if self.file.exists() else {}
        if not isinstance(self.channels, dict) or any(
            not CHANNEL_RE.fullmatch(name) or mode not in PERMISSIONS for name, mode in self.channels.items()
        ):
            raise ValueError("Некорректный список наблюдения.")
        self.active = {}
        self.checks = {}
        self.lock = asyncio.Lock()
        values = dotenv_values(root / ".env", interpolate=False)
        self.settings = {key: value for key, value in values.items() if key.startswith("VOICE_")}
        self.speakers_available = all(self.settings.get(k) and Path(self.settings[k]).exists() for k in AUTOEAR_PATHS)
        self.transcriber = FastWhisperTranscriber(
            self.settings.get("VOICE_FASTWHISPER_MODEL") or "small",
            autoear_python=self.settings.get("VOICE_AUTOEAR_PYTHON") or "",
        )
        self.demo = ROOT / "docs" / "autobotico_pipeline" / "demo-final.jsonl"

    def archives(self):
        writing = {session.path for session in self.active.values()}
        return {p.stem: p for p in sorted(self.logs.glob("*/*.jsonl"), key=lambda p: p.stem.partition("-")[2], reverse=True)
                if self.channels.get(p.parent.name) == "train" and p not in writing
                and p.stem.startswith(p.parent.name + "-") and p.resolve().is_relative_to(self.logs.resolve())}

    def voice_mode(self, name):
        mode = self.voice_modes.get(name, "basic")
        return "basic" if mode == "speakers" and not self.speakers_available else mode

    def status(self):
        return dict(channels=[
            dict(name=channel, access=access, **self.checks.get(channel, {}),
                 voice_mode=self.active[channel].voice_mode if channel in self.active else self.voice_mode(channel),
                 **(self.active[channel].status() if channel in self.active else {"running": False}))
            for channel, access in self.channels.items()
        ], archives=list(self.archives()), speakers_available=self.speakers_available)

    async def check(self, name):
        state = await asyncio.to_thread(_stream_status, name)
        self.checks[name] = dict(stream=state, checked=datetime.now(timezone.utc).isoformat())
        return state

    async def monitor(self, session):
        while not session.closed:
            await asyncio.sleep(90)
            name = session.channel
            state = await self.check(name)
            if state == "offline":
                async with self.lock:
                    if self.active.get(name) is session:
                        self.active.pop(name)
                        await session.stop()
                return

    async def change(self, value):
        name = value.get("channel")
        if not isinstance(name, str) or not CHANNEL_RE.fullmatch(name.strip().lstrip("#")):
            raise ValueError("Укажи логин Twitch из 3–25 латинских букв, цифр или знаков подчёркивания.")
        name = name.strip().lstrip("#").lower()
        action = value.get("action")
        async with self.lock:
            if action == "access":
                mode = value.get("access")
                if mode not in PERMISSIONS:
                    raise ValueError("Неизвестный тип доступа.")
                if self.channels.get(name) == mode:
                    return
                if session := self.active.pop(name, None):
                    await session.stop()
                updated = {**self.channels, name: mode}
                _save_map(self.file, updated)
                self.channels = updated
                self.checks.pop(name, None)
            elif action == "voice":
                if self.channels.get(name) not in ("train", "watch"):
                    raise PermissionError("Сначала разреши канал в списке.")
                mode = value.get("mode")
                if mode not in VOICE_MODES or mode == "speakers" and not self.speakers_available:
                    raise ValueError("Режим недоступен. Проверь настройки AutoEar.")
                updated = {**self.voice_modes, name: mode}
                _save_map(self.voice_file, updated)
                self.voice_modes = updated
                if session := self.active.get(name):
                    await session.set_voice_mode(mode)
            elif action == "stop":
                if session := self.active.pop(name, None):
                    await session.stop()
            elif action in ("start", "check"):
                if self.channels.get(name) not in ("train", "watch"):
                    raise PermissionError("Сначала разреши канал в списке.")
                if name in self.active and action == "start":
                    return
                if type(value.get("voice", True)) is not bool:
                    raise ValueError("Некорректная настройка речи.")
                state = await self.check(name)
                if state == "offline" and (session := self.active.pop(name, None)):
                    await session.stop()
                if action == "check" or state != "online":
                    return
                path = None
                if self.channels[name] == "train":
                    folder = self.logs / name
                    folder.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
                    path = folder / f"{name}-{stamp}.jsonl"
                mode = self.voice_mode(name) if value.get("voice", True) else "off"
                session = Observation(name, path, mode, self.transcriber, self.settings)
                try:
                    await session.start()
                except BaseException:
                    await session.stop()
                    raise
                self.active[name] = session
                session.monitor = asyncio.create_task(self.monitor(session))
            else:
                raise ValueError("Неизвестное действие.")

    async def close(self, app):
        async with self.lock:
            await asyncio.gather(*(s.stop() for s in self.active.values()))
            self.active.clear()

    def recording(self, name):
        if name == "demo":
            path = self.demo
        else:
            path = self.archives().get(name)
            if path is None:
                raise PermissionError("Запись недоступна.")
        files = [(path.name, path.read_bytes().decode("utf-8-sig"))]
        return read_recordings(files), files
