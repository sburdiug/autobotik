import asyncio
import ctypes
import json
import logging
import os
from dataclasses import dataclass
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import wave

import aiohttp
import numpy as np
from streamlink import Streamlink
from streamlink.exceptions import PluginError

from db import (
    VOICE_STT_BACKEND_FASTWHISPER,
    VOICE_STT_BACKEND_OPENAI,
    UserRecord,
)
from voice_autoear import AutoEarWorker, PCM_BYTES_PER_SECOND, SharedAutoEar, SharedAutoEarChannel

LOGGER = logging.getLogger(__name__)
OFFLINE_RETRY_SECONDS = 30
OFFLINE_LOG_COOLDOWN_SECONDS = 60
PCM_IDLE_TIMEOUT_SECONDS = 30
FASTWHISPER_LANGUAGE_CONFIDENCE_FALLBACK_THRESHOLD = 0.50
FASTWHISPER_DEFAULT_LANGUAGE = "ru"
TWITCH_GQL_URL = "https://gql.twitch.tv/gql"
TWITCH_GQL_CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"
TWITCH_USHER_URL_TEMPLATE = "https://usher.ttvnw.net/api/channel/hls/{channel}.m3u8"

TranscriptCallback = Callable[
    [str, str, str, datetime, datetime, int],
    Awaitable[None],
]
AutoEarTranscriptCallback = Callable[
    [str, str, str, datetime, datetime, int, str, float],
    Awaitable[None],
]
RetentionCallback = Callable[[str], Awaitable[int]]
SttConfigCallback = Callable[[str], Awaitable["VoiceChannelSttConfig"]]


@dataclass(slots=True)
class VoiceChannelSttConfig:
    backend: str
    openai_api_key: str


class StreamUnavailableError(RuntimeError):
    pass


class _GQLFallbackNeeded(Exception):
    """Raised by _resolve_stream_url (sync/thread) to signal that the async GQL fallback should be used."""
    pass


class TranscriberBase:
    async def transcribe(
        self,
        audio_path: Path,
        openai_api_key: str = "",
        channel: str = "",
    ) -> tuple[str, str] | None:
        raise NotImplementedError


class FastWhisperTranscriber(TranscriberBase):
    def __init__(self, model_name: str, *, autoear_python: str = "") -> None:
        self._model_name = model_name
        self._autoear_python = autoear_python
        self._cuda_libraries = ()
        self._model = None
        self._infer_lock = asyncio.Lock()

    def _load_autoear_cuda_libraries(self) -> None:
        interpreter = Path(self._autoear_python).expanduser()
        if not interpreter.is_file():
            return
        folder = interpreter.parent
        environment = folder.parent if folder.name.casefold() == "scripts" else folder
        try:
            dll_dir = (environment / "Lib/site-packages/torch/lib").resolve()
            paths = (dll_dir / "cublasLt64_12.dll", dll_dir / "cublas64_12.dll")
            if not all(path.is_file() for path in paths):
                return
            # CTranslate2 loads cuBLAS lazily by filename on Windows.
            with os.add_dll_directory(str(dll_dir)):
                self._cuda_libraries = tuple(ctypes.WinDLL(str(path)) for path in paths)
        except OSError as exc:
            LOGGER.debug("Could not load cuBLAS from the AutoEar environment: %s", exc)

    async def _get_model(self):
        if self._model is not None:
            return self._model
        if os.name == "nt" and self._autoear_python:
            await asyncio.to_thread(self._load_autoear_cuda_libraries)
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Install dependencies from requirements.txt."
            ) from exc
        self._model = await asyncio.to_thread(self._build_model_with_fallback, WhisperModel)
        return self._model

    def _build_model_with_fallback(self, whisper_model_factory, *, cpu_only: bool = False):
        attempts = (("cpu", "int8"),)
        if not cpu_only:
            attempts = (("cuda", "float16"), ("cuda", "int8_float16"), *attempts)
        last_error: Exception | None = None
        for device, compute_type in attempts:
            try:
                model = whisper_model_factory(
                    self._model_name,
                    device=device,
                    compute_type=compute_type,
                )
                LOGGER.info(
                    "FastWhisper model initialized model=%s device=%s compute_type=%s",
                    self._model_name,
                    device,
                    compute_type,
                )
                return model
            except Exception as exc:
                last_error = exc
                LOGGER.warning(
                    "FastWhisper init failed model=%s device=%s compute_type=%s error=%s",
                    self._model_name,
                    device,
                    compute_type,
                    str(exc)[:300],
                )
        raise RuntimeError(
            f"Unable to initialize faster-whisper model '{self._model_name}' on CUDA or CPU."
        ) from last_error

    @staticmethod
    def _transcribe_file(model, audio_path: Path):
        segments, info = model.transcribe(
            str(audio_path),
            vad_filter=True,
            beam_size=1,
            condition_on_previous_text=False,
        )
        return list(segments), info

    async def transcribe(
        self,
        audio_path: Path,
        openai_api_key: str = "",
        channel: str = "",
    ) -> tuple[str, str] | None:
        async with self._infer_lock:
            model = await self._get_model()
            try:
                try:
                    segments, info = await asyncio.to_thread(self._transcribe_file, model, audio_path)
                except RuntimeError as exc:
                    if model.model.device != "cuda" or not any(
                        name in str(exc).lower() for name in ("cuda", "cublas", "cudnn")
                    ):
                        raise
                    LOGGER.warning("FastWhisper CUDA inference failed, retrying on CPU: %s", exc)
                    self._model = await asyncio.to_thread(
                        self._build_model_with_fallback, type(model), cpu_only=True,
                    )
                    segments, info = await asyncio.to_thread(self._transcribe_file, self._model, audio_path)
            except Exception:
                LOGGER.exception(
                    "FastWhisper failed channel=%s segment=%s",
                    channel or "-",
                    audio_path.name,
                )
                return None

        parts = [segment.text.strip() for segment in segments if segment.text and segment.text.strip()]
        text = " ".join(parts).strip()
        if not text:
            return None
        language = (getattr(info, "language", "") or "").strip().lower()
        probability_raw = getattr(info, "language_probability", None)
        probability = self._parse_probability(probability_raw)
        if not language:
            language = FASTWHISPER_DEFAULT_LANGUAGE
        if probability is not None and probability < FASTWHISPER_LANGUAGE_CONFIDENCE_FALLBACK_THRESHOLD:
            LOGGER.info(
                "FastWhisper low language confidence %.2f channel=%s segment=%s, fallback to %s",
                probability,
                channel or "-",
                audio_path.name,
                FASTWHISPER_DEFAULT_LANGUAGE,
            )
            language = FASTWHISPER_DEFAULT_LANGUAGE
        return text, language

    @staticmethod
    def _parse_probability(value: object) -> float | None:
        if value is None:
            return None
        try:
            probability = float(value)
        except (TypeError, ValueError):
            return None
        if probability < 0.0:
            return 0.0
        if probability > 1.0:
            return 1.0
        return probability


class OpenAIWhisperTranscriber(TranscriberBase):
    def __init__(self, model_name: str) -> None:
        self._model_name = model_name.strip() or "whisper-1"

    async def transcribe(
        self,
        audio_path: Path,
        openai_api_key: str = "",
        channel: str = "",
    ) -> tuple[str, str] | None:
        api_key = (openai_api_key or "").strip()
        if not api_key:
            LOGGER.warning(
                "OpenAI whisper selected but user OPENAI key is empty. channel=%s segment=%s",
                channel or "-",
                audio_path.name,
            )
            return None
        try:
            form = aiohttp.FormData()
            form.add_field("model", self._model_name)
            form.add_field("response_format", "json")
            with audio_path.open("rb") as fp:
                form.add_field("file", fp, filename=audio_path.name, content_type="audio/wav")
                timeout = aiohttp.ClientTimeout(total=30)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(
                        "https://api.openai.com/v1/audio/transcriptions",
                        data=form,
                        headers={"Authorization": f"Bearer {api_key}"},
                    ) as response:
                        if response.status >= 400:
                            body = await response.text()
                            LOGGER.warning(
                                "OpenAI whisper failed channel=%s segment=%s status=%s body=%s",
                                channel or "-",
                                audio_path.name,
                                response.status,
                                body[:500],
                            )
                            return None
                        payload = await response.json()
        except Exception:
            LOGGER.exception(
                "OpenAI whisper request failed channel=%s segment=%s",
                channel or "-",
                audio_path.name,
            )
            return None

        text = (payload.get("text") or "").strip()
        if not text:
            return None
        language = (payload.get("language") or "").strip().lower()
        return text, language


class TwitchVoiceChannelListener:
    def __init__(
        self,
        channel: str,
        fastwhisper_transcriber: FastWhisperTranscriber,
        openai_transcriber: OpenAIWhisperTranscriber,
        on_transcript: TranscriptCallback,
        get_retention_minutes: RetentionCallback,
        get_stt_config: SttConfigCallback,
        chunk_seconds: int,
        silence_threshold: int,
        temp_root: str,
        *,
        autoear_worker: AutoEarWorker | SharedAutoEarChannel | None = None,
        on_autoear_transcript: AutoEarTranscriptCallback | None = None,
    ) -> None:
        self._channel = channel
        self._fastwhisper_transcriber = fastwhisper_transcriber
        self._openai_transcriber = openai_transcriber
        self._on_transcript = on_transcript
        self._get_retention_minutes = get_retention_minutes
        self._get_stt_config = get_stt_config
        self._chunk_seconds = max(chunk_seconds, 1)
        self._silence_threshold = max(silence_threshold, 1)
        self._temp_root = Path(temp_root)
        self._autoear_worker = autoear_worker
        self._on_autoear_transcript = on_autoear_transcript

        self._stopped = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._last_offline_log_at: datetime | None = None
        self._status: str | None = "Поиск аудиопотока"

    @property
    def status(self) -> str:
        if self._status is not None:
            return self._status
        assert self._autoear_worker is not None
        return self._autoear_worker.status

    def _set_standard_status(self, stage: str) -> None:
        mode = "Резервный STT · сбой AutoEar" if self._autoear_worker is not None else "Штатный STT"
        self._status = f"{mode} · {stage}"

    async def start(self) -> None:
        self._stopped.clear()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name=f"voice-listener-{self._channel}")

    async def stop(self) -> None:
        self._stopped.set()
        try:
            if self._task is not None:
                self._task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._task
                self._task = None
        finally:
            if self._autoear_worker is not None:
                await self._autoear_worker.close()

    async def _run(self) -> None:
        backoff_sec = 2
        while not self._stopped.is_set():
            try:
                await self._run_once()
                backoff_sec = 2
            except asyncio.CancelledError:
                raise
            except StreamUnavailableError as exc:
                self._status = f"Аудиопоток недоступен · повтор через {OFFLINE_RETRY_SECONDS} с"
                now = datetime.now(timezone.utc)
                should_log = (
                    self._last_offline_log_at is None
                    or (now - self._last_offline_log_at).total_seconds() >= OFFLINE_LOG_COOLDOWN_SECONDS
                )
                if should_log:
                    LOGGER.info("Voice stream unavailable for channel %s: %s", self._channel, exc)
                    self._last_offline_log_at = now
                await asyncio.sleep(OFFLINE_RETRY_SECONDS)
            except Exception:
                self._status = f"Ошибка аудиопотока · повтор через {backoff_sec} с"
                LOGGER.exception("Voice listener crashed for channel %s", self._channel)
                await asyncio.sleep(backoff_sec)
                backoff_sec = min(backoff_sec * 2, 30)

    async def _run_once(self) -> None:
        self._status = "Поиск аудиопотока"
        try:
            stream_url = await asyncio.to_thread(self._resolve_stream_url)
        except _GQLFallbackNeeded:
            stream_url = await self._resolve_url_via_gql_async()
            if not stream_url:
                raise StreamUnavailableError(
                    f"Streamlink persisted query failed and GQL fallback returned no URL for channel {self._channel}"
                )
            LOGGER.warning(
                "Streamlink persisted query failed for channel=%s. Using Twitch GQL fallback.",
                self._channel,
            )
        if not stream_url:
            raise RuntimeError(f"No stream URL resolved for channel {self._channel}")

        worker = self._autoear_worker
        if worker is not None:
            if await self._run_autoear(stream_url, worker):
                return
            LOGGER.warning("VOICE_BACKEND channel=%s backend=fallback", self._channel)

        self._set_standard_status("ожидание сегмента")
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        work_dir = self._temp_root / f"{self._channel}_{run_id}"
        work_dir.mkdir(parents=True, exist_ok=True)

        ffmpeg_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            stream_url,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "segment",
            "-segment_time",
            str(self._chunk_seconds),
            "-reset_timestamps",
            "1",
            str(work_dir / "seg_%06d.wav"),
        ]

        process = None
        processed: set[Path] = set()
        try:
            process = await asyncio.create_subprocess_exec(
                *ffmpeg_cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            while process.returncode is None and not self._stopped.is_set():
                await self._process_segments(work_dir, processed)
                await asyncio.sleep(1)
            await self._process_segments(
                work_dir, processed, ffmpeg_finished=process.returncode is not None
            )
            if process.returncode not in (None, 0):
                raise StreamUnavailableError("FFmpeg завершился с ошибкой в штатном потоке STT")
        finally:
            try:
                if process is not None and process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), timeout=5)
                    except TimeoutError:
                        with suppress(ProcessLookupError):
                            process.kill()
                        await asyncio.wait_for(process.wait(), timeout=5)
            finally:
                rmtree(work_dir, ignore_errors=True)

    async def _run_autoear(self, stream_url: str, worker: AutoEarWorker | SharedAutoEarChannel) -> bool:
        """Open one decoder. Only a worker startup failure needs the standard path to open it."""
        self._status = None
        LOGGER.info("AUTOEAR_INIT channel=%s backend=sortformer+whisper", self._channel)
        if not await worker.start(self._silence_threshold):
            return False
        process = None
        tail = bytearray()
        try:
            process = await asyncio.create_subprocess_exec(
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", stream_url,
                "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
            origin = None
            elapsed = 0.0
            last_logged = -10.0
            LOGGER.info("AUTOEAR_READY channel=%s pcm=16000Hz frame_ms=100 silence_s=0.8 max_utterance_s=10", self._channel)
            while True:
                pcm = await self._read_pcm(process, PCM_BYTES_PER_SECOND)
                if origin is None:
                    if not pcm:
                        raise StreamUnavailableError("FFmpeg не передал PCM для AutoEar")
                    origin = datetime.now(timezone.utc) - timedelta(seconds=len(pcm) / PCM_BYTES_PER_SECOND)
                tail.extend(pcm)
                elapsed += len(pcm) / PCM_BYTES_PER_SECOND
                reply = await worker.feed(pcm)
                if reply is None:
                    LOGGER.warning("VOICE_BACKEND channel=%s backend=fallback source=existing_pcm", self._channel)
                    start = origin + timedelta(seconds=elapsed - len(tail) / PCM_BYTES_PER_SECOND)
                    await self._process_standard_pcm(process, tail, started_at=start)
                    break
                rows, pending = reply
                keep = round(pending * 16000) * 2
                del tail[:max(0, len(tail) - keep)]
                worker.status = f"AutoEar · поток PCM · в буфере {pending:.1f} с"
                if elapsed - last_logged >= 10 or rows:
                    LOGGER.info("AUTOEAR_BUFFER channel=%s audio_s=%.1f pending_s=%.1f utterances=%d",
                                self._channel, elapsed, pending, len(rows))
                    last_logged = elapsed
                if rows:
                    retention = await self._get_retention_minutes(self._channel)
                    for row in rows:
                        args = (self._channel, row.language, row.text,
                                origin + timedelta(seconds=row.start_seconds),
                                origin + timedelta(seconds=row.end_seconds), retention)
                        if self._on_autoear_transcript is not None:
                            await self._on_autoear_transcript(*args, row.speaker_label, row.speaker_coverage)
                        else:
                            await self._on_transcript(*args)
                        LOGGER.info("AUTOEAR_SPEECH channel=%s speaker=%s coverage=%.2f text=%s",
                                    self._channel, row.speaker_label, row.speaker_coverage, " ".join(row.text.split())[:180])
                if not pcm:
                    break
            if await process.wait():
                raise StreamUnavailableError("FFmpeg завершился с ошибкой в потоке PCM")
            return True
        finally:
            if process is not None and process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.communicate()
            await worker.close()
            if not worker.failed:
                worker.status = "AutoEar · ожидание аудиопотока"

    async def _read_pcm(self, process: asyncio.subprocess.Process, size: int) -> bytes:
        reader = process.stdout
        assert reader is not None
        try:
            try:
                async with asyncio.timeout(PCM_IDLE_TIMEOUT_SECONDS):
                    return await reader.readexactly(size)
            except TimeoutError:
                LOGGER.warning("VOICE_PCM_STALL channel=%s timeout_s=%s", self._channel, PCM_IDLE_TIMEOUT_SECONDS)
                with suppress(ProcessLookupError):
                    process.kill()
                # Closing FFmpeg lets the normal EOF path flush audio already in the pipe and worker.
                try:
                    async with asyncio.timeout(5):
                        return await reader.readexactly(size)
                except TimeoutError as exc:
                    raise StreamUnavailableError("FFmpeg не закрыл зависший поток PCM") from exc
        except asyncio.IncompleteReadError as exc:
            return exc.partial

    async def _process_standard_pcm(
        self, process: asyncio.subprocess.Process, pending: bytearray, *, started_at: datetime,
    ) -> None:
        self._set_standard_status("ожидание сегмента")
        chunk_size = self._chunk_seconds * PCM_BYTES_PER_SECOND
        ended_at = started_at
        self._temp_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self._temp_root) as temp:
            path = Path(temp) / "fallback.wav"
            while True:
                while len(pending) < chunk_size:
                    size = min(PCM_BYTES_PER_SECOND, chunk_size - len(pending))
                    pcm = await self._read_pcm(process, size)
                    pending.extend(pcm)
                    if len(pcm) < size:
                        break
                if not pending:
                    return
                chunk = pending[:chunk_size]
                del pending[:len(chunk)]
                with wave.open(str(path), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(chunk)
                duration = len(chunk) / PCM_BYTES_PER_SECOND
                ended_at += timedelta(seconds=duration)
                await self._process_one(path, ended_at=ended_at, duration=duration)

    def _resolve_stream_url(self) -> str:
        session = Streamlink()
        try:
            streams = session.streams(f"https://twitch.tv/{self._channel}")
        except Exception as exc:
            message = (str(exc) or exc.__class__.__name__).strip()
            message_lower = message.lower()
            if "persistedquerynotfound" in message_lower:
                raise _GQLFallbackNeeded() from exc
            # Network/plugin errors from streamlink should be treated as transient stream unavailability.
            if (
                isinstance(exc, PluginError)
                or "timed out" in message_lower
                or "max retries exceeded" in message_lower
                or "connection" in message_lower
            ):
                raise StreamUnavailableError(f"streamlink temporary error: {message[:240]}") from exc
            raise
        if not streams:
            raise StreamUnavailableError("no streams found (channel is likely offline)")
        stream = streams.get("audio_only") or streams.get("best")
        if stream is None:
            raise StreamUnavailableError("no suitable stream quality")
        if hasattr(stream, "url"):
            return str(stream.url)
        if hasattr(stream, "to_url"):
            return str(stream.to_url())
        raise RuntimeError("Unable to resolve stream URL from streamlink stream object")

    def _resolve_stream_url_via_twitch_gql(self) -> str | None:
        token_payload = self._request_twitch_playback_token()
        if not token_payload:
            return None
        signature = str(token_payload.get("signature") or "").strip()
        token = str(token_payload.get("value") or "").strip()
        if not signature or not token:
            return None

        query = urlencode(
            {
                "allow_source": "true",
                "allow_audio_only": "true",
                "sig": signature,
                "token": token,
                "player": "twitchweb",
            }
        )
        return f"{TWITCH_USHER_URL_TEMPLATE.format(channel=self._channel)}?{query}"

    def _request_twitch_playback_token(self) -> dict[str, str] | None:
        query = """
        query PlaybackAccessToken($login: String!, $isLive: Boolean!, $vodID: ID!, $playerType: String!) {
          streamPlaybackAccessToken(
            channelName: $login
            params: {platform: "web", playerBackend: "mediaplayer", playerType: $playerType}
          ) @include(if: $isLive) {
            value
            signature
            __typename
          }
          videoPlaybackAccessToken(
            id: $vodID
            params: {platform: "web", playerBackend: "mediaplayer", playerType: $playerType}
          ) @skip(if: $isLive) {
            value
            signature
            __typename
          }
        }
        """
        payload = {
            "operationName": "PlaybackAccessToken",
            "query": query,
            "variables": {
                "isLive": True,
                "login": self._channel,
                "vodID": "",
                "playerType": "site",
            },
        }
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            TWITCH_GQL_URL,
            data=body,
            headers={
                "Client-ID": TWITCH_GQL_CLIENT_ID,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=20) as response:
                raw = response.read().decode("utf-8")
        except (HTTPError, URLError, TimeoutError) as exc:
            LOGGER.warning(
                "Twitch GQL fallback token request failed channel=%s error=%s",
                self._channel,
                str(exc)[:300],
            )
            return None

        try:
            parsed = json.loads(raw)
        except Exception:
            LOGGER.warning(
                "Twitch GQL fallback returned invalid JSON channel=%s",
                self._channel,
            )
            return None

        if isinstance(parsed, dict) and parsed.get("errors"):
            LOGGER.warning(
                "Twitch GQL fallback returned errors channel=%s errors=%s",
                self._channel,
                str(parsed.get("errors"))[:400],
            )
            return None

        token_payload = ((parsed or {}).get("data") or {}).get("streamPlaybackAccessToken")
        if not isinstance(token_payload, dict):
            return None
        return token_payload

    async def _resolve_url_via_gql_async(self) -> str | None:
        token_payload = await self._request_twitch_playback_token_async()
        if not token_payload:
            return None
        signature = str(token_payload.get("signature") or "").strip()
        token = str(token_payload.get("value") or "").strip()
        if not signature or not token:
            return None
        query = urlencode(
            {
                "allow_source": "true",
                "allow_audio_only": "true",
                "sig": signature,
                "token": token,
                "player": "twitchweb",
            }
        )
        return f"{TWITCH_USHER_URL_TEMPLATE.format(channel=self._channel)}?{query}"

    async def _request_twitch_playback_token_async(self) -> dict[str, str] | None:
        gql_query = """
        query PlaybackAccessToken($login: String!, $isLive: Boolean!, $vodID: ID!, $playerType: String!) {
          streamPlaybackAccessToken(
            channelName: $login
            params: {platform: "web", playerBackend: "mediaplayer", playerType: $playerType}
          ) @include(if: $isLive) {
            value
            signature
            __typename
          }
          videoPlaybackAccessToken(
            id: $vodID
            params: {platform: "web", playerBackend: "mediaplayer", playerType: $playerType}
          ) @skip(if: $isLive) {
            value
            signature
            __typename
          }
        }
        """
        payload = {
            "operationName": "PlaybackAccessToken",
            "query": gql_query,
            "variables": {
                "isLive": True,
                "login": self._channel,
                "vodID": "",
                "playerType": "site",
            },
        }
        try:
            timeout = aiohttp.ClientTimeout(total=20)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    TWITCH_GQL_URL,
                    json=payload,
                    headers={"Client-ID": TWITCH_GQL_CLIENT_ID},
                ) as response:
                    if response.status >= 400:
                        LOGGER.warning(
                            "Twitch GQL fallback token request failed channel=%s status=%s",
                            self._channel,
                            response.status,
                        )
                        return None
                    raw = await response.text()
        except Exception as exc:
            LOGGER.warning(
                "Twitch GQL fallback token request failed channel=%s error=%s",
                self._channel,
                str(exc)[:300],
            )
            return None

        try:
            parsed = json.loads(raw)
        except Exception:
            LOGGER.warning(
                "Twitch GQL fallback returned invalid JSON channel=%s",
                self._channel,
            )
            return None

        if isinstance(parsed, dict) and parsed.get("errors"):
            LOGGER.warning(
                "Twitch GQL fallback returned errors channel=%s errors=%s",
                self._channel,
                str(parsed.get("errors"))[:400],
            )
            return None

        token_payload = ((parsed or {}).get("data") or {}).get("streamPlaybackAccessToken")
        if not isinstance(token_payload, dict):
            return None
        return token_payload

    async def _process_segments(
        self,
        work_dir: Path,
        processed: set[Path],
        *,
        ffmpeg_finished: bool = False,
    ) -> None:
        files = sorted(work_dir.glob("seg_*.wav"))
        ready_files = files if ffmpeg_finished else files[:-1]
        for file_path in ready_files:
            if file_path in processed:
                continue
            if not ffmpeg_finished and not self._is_stable(file_path):
                continue
            processed.add(file_path)
            await self._process_one(file_path)
            try:
                file_path.unlink(missing_ok=True)
            except Exception:
                LOGGER.exception("Failed to remove processed voice segment %s", file_path)

    def _is_stable(self, file_path: Path) -> bool:
        try:
            age_sec = (datetime.now(timezone.utc).timestamp() - file_path.stat().st_mtime)
        except FileNotFoundError:
            return False
        return age_sec >= max(1, self._chunk_seconds // 2)

    async def _process_one(self, file_path: Path, *, ended_at: datetime | None = None, duration: float | None = None) -> None:
        if await asyncio.to_thread(self._is_silent, file_path):
            return
        stt_config = await self._get_stt_config(self._channel)
        backend = (stt_config.backend or "").strip().lower()
        LOGGER.info(
            "VOICE_STT_START channel=%s backend=%s segment=%s",
            self._channel,
            backend or VOICE_STT_BACKEND_FASTWHISPER,
            file_path.name,
        )
        if backend == VOICE_STT_BACKEND_OPENAI:
            self._set_standard_status("OpenAI")
            transcribed = await self._openai_transcriber.transcribe(
                file_path,
                openai_api_key=stt_config.openai_api_key,
                channel=self._channel,
            )
            if transcribed is None:
                # Fallback to local model if OpenAI backend fails.
                self._set_standard_status("Faster Whisper")
                LOGGER.info("VOICE_STT_FALLBACK channel=%s from=openai to=fastwhisper segment=%s",
                            self._channel, file_path.name)
                transcribed = await self._fastwhisper_transcriber.transcribe(
                    file_path,
                    channel=self._channel,
                )
        else:
            self._set_standard_status("Faster Whisper")
            transcribed = await self._fastwhisper_transcriber.transcribe(
                file_path,
                channel=self._channel,
            )
        if transcribed is None:
            return
        text, language = transcribed
        if not text.strip():
            return

        ended_at = ended_at or datetime.fromtimestamp(file_path.stat().st_mtime, timezone.utc)
        started_at = ended_at - timedelta(seconds=self._chunk_seconds if duration is None else duration)
        retention_minutes = await self._get_retention_minutes(self._channel)
        await self._on_transcript(
            self._channel,
            language,
            text,
            started_at,
            ended_at,
            retention_minutes,
        )

    def _is_silent(self, file_path: Path) -> bool:
        try:
            with wave.open(str(file_path), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
        except Exception:
            LOGGER.exception("Failed to read wav segment %s", file_path)
            return True
        if not frames:
            return True

        pcm = np.frombuffer(frames, dtype=np.int16)
        if pcm.size == 0:
            return True

        rms = float(np.sqrt(np.mean(np.square(pcm.astype(np.float32)))))
        return rms < float(self._silence_threshold)


class TwitchVoiceManager:
    def __init__(
        self,
        fastwhisper_model: str,
        openai_model: str,
        on_transcript: TranscriptCallback,
        get_retention_minutes: RetentionCallback,
        get_stt_config: SttConfigCallback,
        chunk_seconds: int,
        silence_threshold: int,
        temp_root: str,
        *,
        autoear_channel: str = "",
        autoear_python: str = "",
        autoear_root: str = "",
        autoear_diar_model: str = "",
        autoear_shared: bool = False,
        on_autoear_transcript: AutoEarTranscriptCallback | None = None,
    ) -> None:
        self._fastwhisper_transcriber = FastWhisperTranscriber(fastwhisper_model, autoear_python=autoear_python)
        self._openai_transcriber = OpenAIWhisperTranscriber(openai_model)
        self._on_transcript = on_transcript
        self._get_retention_minutes = get_retention_minutes
        self._get_stt_config = get_stt_config
        self._chunk_seconds = chunk_seconds
        self._silence_threshold = silence_threshold
        self._temp_root = temp_root
        self._autoear_channels = {name.strip().lower() for name in autoear_channel.split(",") if name.strip()}
        self._autoear_worker_settings = (autoear_python, autoear_root, autoear_diar_model, fastwhisper_model)
        self._shared_autoear = SharedAutoEar(*self._autoear_worker_settings) if autoear_shared and self._autoear_channels else None
        mode = "standard STT"
        if self._autoear_channels:
            mode = "shared Whisper" if self._shared_autoear is not None else "continuous PCM on selected channels"
        LOGGER.info("VOICE_CONFIG autoear_channels=%s mode=%s", ",".join(sorted(self._autoear_channels)) or "none", mode)
        self._on_autoear_transcript = on_autoear_transcript

        self._listeners: dict[str, TwitchVoiceChannelListener] = {}
        self._channel_refcounts: dict[str, int] = {}
        self._user_channels: dict[int, str] = {}
        self._lock = asyncio.Lock()

    def _uses_autoear(self, channel: str) -> bool:
        return "*" in self._autoear_channels or channel in self._autoear_channels

    def backend_status(self, channel: str) -> str:
        listener = self._listeners.get(channel.strip().lower())
        return listener.status if listener is not None else "STT · слушатель выключен"

    async def upsert_client(self, user: UserRecord, voice_enabled: bool) -> None:
        user_id = user.telegram_user_id
        new_channel = user.target_channel.strip().lower()
        async with self._lock:
            previous_channel = self._user_channels.get(user_id)
            if not voice_enabled:
                if previous_channel is not None:
                    self._user_channels.pop(user_id, None)
                    await self._decrement_channel_locked(previous_channel)
                return

            if previous_channel == new_channel:
                return
            if previous_channel is not None:
                await self._decrement_channel_locked(previous_channel)
            self._user_channels[user_id] = new_channel
            await self._increment_channel_locked(new_channel)

    async def remove_client(self, telegram_user_id: int) -> bool:
        async with self._lock:
            previous_channel = self._user_channels.pop(telegram_user_id, None)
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
        for listener in listeners:
            await listener.stop()

    async def _increment_channel_locked(self, channel: str) -> None:
        current = self._channel_refcounts.get(channel, 0)
        if current > 0:
            self._channel_refcounts[channel] = current + 1
            return
        worker = None
        if self._uses_autoear(channel):
            worker = (SharedAutoEarChannel(self._shared_autoear) if self._shared_autoear is not None
                      else AutoEarWorker(*self._autoear_worker_settings))
        listener = TwitchVoiceChannelListener(
            channel=channel,
            fastwhisper_transcriber=self._fastwhisper_transcriber,
            openai_transcriber=self._openai_transcriber,
            on_transcript=self._on_transcript,
            get_retention_minutes=self._get_retention_minutes,
            get_stt_config=self._get_stt_config,
            chunk_seconds=self._chunk_seconds,
            silence_threshold=self._silence_threshold,
            temp_root=self._temp_root,
            autoear_worker=worker,
            on_autoear_transcript=self._on_autoear_transcript,
        )
        self._listeners[channel] = listener
        self._channel_refcounts[channel] = 1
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
