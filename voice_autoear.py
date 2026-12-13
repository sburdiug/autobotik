"""Bounded subprocess adapter for the separate AutoEar checkout."""

import asyncio
import base64
from collections import deque
from contextlib import closing, redirect_stdout, suppress
from dataclasses import dataclass
from datetime import datetime
import json
from itertools import count
import logging
import math
import os
from pathlib import Path
import re
import struct
import sys


LOGGER = logging.getLogger(__name__)
REPLY_PREFIX = b"AUTOEAR "
VOICE_ID = re.compile(r"(primary|speaker)_0([1-4])")
PCM_BYTES_PER_SECOND = 32_000
STARTUP_TIMEOUT = 90
TRANSCRIPTION_TIMEOUT = 30
SHUTDOWN_TIMEOUT = 5


def align_speech_times(start: datetime, end: datetime, received: datetime) -> tuple[datetime, datetime]:
    # Buffered PCM can be decoded ahead of its estimated wall-clock timestamp.
    if end > received:
        return start - (end - received), received
    return start, end


def speaker_description(label: str | None) -> str:
    match = VOICE_ID.fullmatch(label or "")
    if match:
        return f"Голос {match[2]}" + (" · основной по длительности речи" if match[1] == "primary" else "")
    return {"single": "один голос", "mixed": "несколько голосов", "unknown": "голос не определён"}.get(label, "STT")


@dataclass(frozen=True, slots=True)
class AutoEarTranscript:
    text: str
    language: str
    start_seconds: float
    end_seconds: float
    speaker_label: str
    speaker_coverage: float

    @classmethod
    def from_reply(cls, row: list) -> "AutoEarTranscript":
        text, language, start, end, label, coverage = row
        if (
            not isinstance(text, str) or not text.strip() or not isinstance(language, str)
            or not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end
            or not isinstance(label, str) or not (label in {"single", "mixed", "unknown"} or VOICE_ID.fullmatch(label)) or not 0 <= coverage <= 1
        ):
            raise ValueError("invalid AutoEar transcript")
        return cls(
            text, language, start, end, label, coverage,
        )


class _AutoEarClient:
    def __init__(self) -> None:
        self._failed = False
        self.status = "AutoEar · ожидание аудиопотока"

    @property
    def failed(self) -> bool:
        return self._failed

    async def start(self, threshold: int) -> bool:
        self.status = "AutoEar · загрузка моделей"
        try:
            async with asyncio.timeout(STARTUP_TIMEOUT):
                await self._start(threshold)
            self._failed = False
            self.status = "AutoEar · ожидание PCM"
            return True
        except (OSError, ValueError, RuntimeError) as exc:
            await self._fallback(exc)
            return False

    async def feed(self, pcm: bytes) -> tuple[list[AutoEarTranscript], float] | None:
        """Send one second of mono PCM or an empty final frame. Times are stream-relative."""
        try:
            async with asyncio.timeout(TRANSCRIPTION_TIMEOUT):
                rows, pending = await self._feed(pcm)
                if not isinstance(pending, (int, float)) or not 0 <= pending <= 15:
                    raise ValueError("invalid audio buffer duration")
                return [AutoEarTranscript.from_reply(row) for row in rows], pending
        except (OSError, ValueError, TypeError, OverflowError, RuntimeError) as exc:
            await self._fallback(exc)
            return None

    async def _fallback(self, exc: Exception) -> None:
        self._failed = True
        self.status = "Резервный STT · сбой AutoEar"
        LOGGER.warning("AutoEar fallback: %s", str(exc) or type(exc).__name__)
        await self.close()


async def _spawn_worker(settings, mode: str) -> asyncio.subprocess.Process:
    executable, checkout, diar_model, asr_model = settings
    if not all((executable, checkout, diar_model)):
        raise ValueError("configure VOICE_AUTOEAR_PYTHON, VOICE_AUTOEAR_ROOT and VOICE_AUTOEAR_DIAR_MODEL")
    python, root, model = (Path(value).expanduser().resolve() for value in (executable, checkout, diar_model))
    if not python.is_file() or not (root / "autoear" / "nemo_live.py").is_file() or not model.is_file():
        raise ValueError("AutoEar Python, checkout or explicit Sortformer model path is missing")
    environment = dict(os.environ, HF_HUB_OFFLINE="1")
    for key in ("TELEGRAM_BOT_TOKEN", "DATABASE_URL", "DATA_ENCRYPTION_KEY", "CONSOLE_SECRET", "OPENAI_API_KEY",
                "TWITCH_HELIX_ACCESS_TOKEN"):
        environment.pop(key, None)
    return await asyncio.create_subprocess_exec(
        str(python), "-I", "-B", "-u", str(Path(__file__).resolve()), str(root), str(model), asr_model, mode,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        env=environment,
    )


async def _read_reply(process: asyncio.subprocess.Process):
    assert process.stdout is not None
    while line := await process.stdout.readline():
        if line.startswith(REPLY_PREFIX):
            reply = json.loads(line[len(REPLY_PREFIX):])
            if isinstance(reply, dict) and isinstance(reply.get("error"), str):
                raise RuntimeError(reply["error"])
            return reply
    raise RuntimeError("AutoEar worker exited without a reply")


async def _stop_worker(process: asyncio.subprocess.Process) -> None:
    if process.stdin is not None:
        process.stdin.close()
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()
    try:
        await asyncio.wait_for(process.communicate(), timeout=SHUTDOWN_TIMEOUT)
    except TimeoutError:
        LOGGER.warning("Timed out waiting for AutoEar worker pipes to close")


class AutoEarWorker(_AutoEarClient):
    def __init__(self, python: str, root: str, diar_model: str, asr_model: str) -> None:
        super().__init__()
        self._settings = (python, root, diar_model, asr_model)
        self._process: asyncio.subprocess.Process | None = None

    async def _start(self, threshold: int) -> None:
        self._process = await _spawn_worker(self._settings, str(threshold))
        if await _read_reply(self._process) != "ready":
            raise ValueError("unexpected AutoEar startup response")

    async def _feed(self, pcm: bytes):
        assert self._process is not None and self._process.stdin is not None
        self._process.stdin.write(struct.pack("<I", len(pcm)) + pcm)
        await self._process.stdin.drain()
        return await _read_reply(self._process)

    async def close(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            await _stop_worker(process)


class _SharedConnection:
    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process = process
        self.leases = 0
        self._ids = count(1)
        self._pending: dict[int, asyncio.Future] = {}
        self._reader = asyncio.create_task(self._receive(), name="autoear-shared-replies")

    @property
    def running(self) -> bool:
        return self.process.returncode is None and not self._reader.done()

    async def _receive(self) -> None:
        try:
            while True:
                request_id, payload = await _read_reply(self.process)
                future = self._pending.get(request_id)
                if future is not None and not future.done():
                    future.set_result(payload)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            LOGGER.info("Shared AutoEar replies stopped: %s", exc)
        finally:
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(RuntimeError("Shared AutoEar process disconnected"))

    async def request(self, op: str, stream_id: int, payload=None):
        if not self.running:
            raise RuntimeError("Shared AutoEar process is unavailable")
        stdin = self.process.stdin
        assert stdin is not None
        request_id = next(self._ids)
        result = self._pending[request_id] = asyncio.get_running_loop().create_future()
        try:
            stdin.write(json.dumps([request_id, op, stream_id, payload]).encode("ascii") + b"\n")
            await stdin.drain()
            reply = await result
            if isinstance(reply, dict) and isinstance(reply.get("error"), str):
                raise RuntimeError(reply["error"])
            return reply
        finally:
            self._pending.pop(request_id)
            if result.done() and not result.cancelled():
                result.exception()

    async def close(self) -> None:
        self._reader.cancel()
        await asyncio.gather(self._reader, return_exceptions=True)
        await _stop_worker(self.process)


class SharedAutoEar:
    """Own one process while there are active channel sessions."""

    def __init__(self, python: str, root: str, diar_model: str, asr_model: str) -> None:
        self._settings = (python, root, diar_model, asr_model)
        self._connection: _SharedConnection | None = None
        self._lock = asyncio.Lock()

    async def acquire(self) -> _SharedConnection:
        async with self._lock:
            conn = self._connection
            if conn is None or not conn.running:
                self._connection = None
                if conn is not None:
                    await conn.close()
                process = await _spawn_worker(self._settings, "shared")
                try:
                    if await _read_reply(process) != "ready":
                        raise ValueError("unexpected shared AutoEar startup response")
                except BaseException:
                    await _stop_worker(process)
                    raise
                conn = self._connection = _SharedConnection(process)
                LOGGER.info("AUTOEAR_SHARED_READY pid=%s", process.pid)
            conn.leases += 1
            return conn

    async def release(self, conn: _SharedConnection) -> None:
        async with self._lock:
            conn.leases -= 1
            if conn is self._connection and not conn.leases:
                self._connection = None
                await conn.close()


class SharedAutoEarChannel(_AutoEarClient):
    _sessions = count(1)

    def __init__(self, pool: SharedAutoEar) -> None:
        super().__init__()
        self._pool = pool
        self._connection: _SharedConnection | None = None
        self._stream_id = 0

    async def _start(self, threshold: int) -> None:
        self._connection = await self._pool.acquire()
        self._stream_id = next(self._sessions)
        if await self._connection.request("open", self._stream_id, threshold) != "ready":
            raise ValueError("unexpected shared AutoEar channel response")

    async def _feed(self, pcm: bytes):
        assert self._connection is not None
        return await self._connection.request("feed", self._stream_id, base64.b64encode(pcm).decode("ascii"))

    async def close(self) -> None:
        conn, self._connection = self._connection, None
        if conn is None:
            return
        try:
            if conn.running:
                async with asyncio.timeout(SHUTDOWN_TIMEOUT):
                    await conn.request("close", self._stream_id)
        except (OSError, ValueError, RuntimeError) as exc:
            LOGGER.warning("Shared AutoEar channel could not acknowledge closure: %s", exc)
        finally:
            await self._pool.release(conn)


def _write_reply(stdout, payload) -> None:
    stdout.write(REPLY_PREFIX + json.dumps(payload, allow_nan=False).encode("utf-8") + b"\n")
    stdout.flush()


class _AutoEarStream:
    """PCM and speaker state for one channel. The caller owns both models."""

    def __init__(self, diarizer, transcriber, threshold: int) -> None:
        from autoear.speaker import SpeakerTimeline
        from autoear.stt import AudioEndpoint

        self._diarizer = diarizer
        self._transcriber = transcriber
        self._endpoint = AudioEndpoint(threshold, 0.8, 10.0)
        self._timeline = SpeakerTimeline()
        self._pending = deque()
        self._position = 0

    async def feed(self, raw: bytes) -> tuple[list[tuple[str, str, float, float, str, float]], float]:
        """Process up to one second of PCM, or finish the stream on an empty frame."""
        import numpy as np
        from autoear.stt import DIARIZATION_LOOKAHEAD_SECONDS, FRAME_SAMPLES, SAMPLE_RATE, _join_words

        utterances = []
        if raw:
            pcm = np.frombuffer(raw, dtype="<i2")
            turns = self._diarizer.push_and_snapshot(pcm.astype(np.float32) / 32768.0)
            for offset in range(0, pcm.size, FRAME_SAMPLES):
                frame = pcm[offset:offset + FRAME_SAMPLES]
                utterances.extend(self._endpoint.push(frame))
                self._position += frame.size
            active_start = self._endpoint._start_sample
        else:
            turns = self._diarizer.finish_and_snapshot()
            tail = self._endpoint.flush()
            if tail is not None:
                utterances.append(tail)
            active_start = None

        # Speech recognition can start before speaker attribution has enough context.
        pending = self._pending
        for utterance in utterances:
            transcript = await self._transcriber.transcribe(utterance.samples.astype(np.float32) / 32768.0)
            pending.append((utterance, transcript))
        seconds = self._position / SAMPLE_RATE
        rows = []
        if pending and (not raw or pending[0][0].end_seconds + DIARIZATION_LOOKAHEAD_SECONDS <= seconds):
            self._timeline.replace(turns)
        while pending and (not raw or pending[0][0].end_seconds + DIARIZATION_LOOKAHEAD_SECONDS <= seconds):
            utterance, transcript = pending.popleft()
            if not transcript or not transcript.words:
                continue
            start = utterance.start_seconds + max(0, transcript.words[0].start_seconds)
            end = min(utterance.end_seconds, utterance.start_seconds + transcript.words[-1].end_seconds)
            if end <= start:
                continue
            speaker = self._timeline.attribute(start, end)
            label = speaker.raw_speaker_id or speaker.label
            if speaker.raw_speaker_id and speaker.label == "primary":
                label = speaker.raw_speaker_id.replace("speaker_", "primary_", 1)
            rows.append((_join_words(transcript.words), transcript.language, start, end, label, speaker.coverage))
        earliest = pending[0][0].start_seconds if pending else (
            active_start / SAMPLE_RATE if active_start is not None else seconds)
        return rows, seconds - earliest


class _SharedWhisper:
    def __init__(self, transcriber) -> None:
        self._transcriber = transcriber
        self._lock = asyncio.Lock()

    async def transcribe(self, pcm):
        async with self._lock:
            return await self._transcriber.transcribe(pcm)


async def _serve_channels(stdout, transcriber, make_diarizer) -> None:
    whisper = _SharedWhisper(transcriber)
    channels = {}

    async def handle(request):
        request_id, op, stream_id, payload = request
        try:
            if op == "open":
                if stream_id in channels:
                    raise ValueError("duplicate AutoEar channel session")
                threshold = int(payload)
                diarizer = make_diarizer()
                channels[stream_id] = (diarizer, _AutoEarStream(diarizer, whisper, threshold), asyncio.Lock())
                result = "ready"
            elif op == "close" and stream_id not in channels:
                result = "closed"
            else:
                channel = channels.get(stream_id)
                if channel is None:
                    raise ValueError("unknown AutoEar channel session")
                diarizer, stream, lock = channel
                async with lock:
                    if channels.get(stream_id) is not channel:
                        raise ValueError("AutoEar channel already closed")
                    if op == "feed":
                        pcm = base64.b64decode(payload, validate=True)
                        if len(pcm) > PCM_BYTES_PER_SECOND or len(pcm) % 2:
                            raise ValueError("invalid PCM frame")
                        result = await stream.feed(pcm)
                    elif op == "close":
                        channels.pop(stream_id)
                        diarizer.close()
                        result = "closed"
                    else:
                        raise ValueError("unknown AutoEar request")
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {str(exc)[:500]}"}
        _write_reply(stdout, [request_id, result])

    _write_reply(stdout, "ready")
    try:
        async with asyncio.TaskGroup() as tasks:
            while line := await asyncio.to_thread(sys.stdin.buffer.readline, 65536):
                tasks.create_task(handle(json.loads(line)))
    finally:
        for diarizer, _, _ in channels.values():
            diarizer.close()


async def _serve(root: str, diar_model: str, asr_model: str, threshold: str) -> None:
    stdout = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        sys.path.insert(0, root)
        from autoear.nemo_live import NativeSortformer
        from autoear.stt import CudaWhisperTranscriber, _cuda_available

        transcriber = CudaWhisperTranscriber(asr_model)
        await transcriber._get_model()
        if threshold == "shared":
            gpu = 0 if _cuda_available() else -1
            await _serve_channels(stdout, transcriber, lambda: NativeSortformer(Path(diar_model), gpu))
            return
        stream_threshold = int(threshold)
        with closing(NativeSortformer(Path(diar_model), 0 if _cuda_available() else -1)) as diarizer:
            stream = _AutoEarStream(diarizer, transcriber, stream_threshold)
            _write_reply(stdout, "ready")
            while header := sys.stdin.buffer.read(4):
                size, = struct.unpack("<I", header)
                if size > PCM_BYTES_PER_SECOND or size % 2:
                    raise ValueError("invalid PCM frame")
                raw = sys.stdin.buffer.read(size)
                if len(raw) != size:
                    raise EOFError("incomplete PCM frame")
                _write_reply(stdout, await stream.feed(raw))
                if not size:
                    return


if __name__ == "__main__":
    try:
        asyncio.run(_serve(*sys.argv[1:]))
    except Exception as exc:
        _write_reply(sys.stdout.buffer, {"error": f"{type(exc).__name__}: {str(exc)[:500]}"})
        sys.exit(1)
