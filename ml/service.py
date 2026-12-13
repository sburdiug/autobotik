"""ML service facade.

bot/services.py and all bot-layer code talk only to MLService.
They never touch ChatMLRuntime, MLArtifactLoader, or raw dicts directly.
"""

import hashlib
import logging
from datetime import datetime, timezone
from typing import Any

from .analysis_result import MLAnalysisResult
from .profile import MLProfileConfig
from .runtime import ChatMLRuntime

LOGGER = logging.getLogger(__name__)

_CACHE_TTL_SECONDS: float = 5.0
_CACHE_MAX_ITEMS: int = 256
_FINGERPRINT_MESSAGES: int = 48


class MLService:
    """Facade between Telegram bot logic and ML runtime.

    Responsibilities:
    - Delegates inference to ChatMLRuntime.
    - Owns the in-memory analysis cache (TTL + max-size).
    - Computes message fingerprints for cache keying.
    - Accepts an optional MLProfileConfig per call for future
      per-user profile routing (currently falls back to the
      profile the runtime was initialized with).
    """

    def __init__(self, runtime: ChatMLRuntime) -> None:
        self._runtime = runtime
        self._cache: dict[str, tuple[float, MLAnalysisResult]] = {}

    async def warmup(self) -> None:
        await self._runtime.warmup()

    async def analyze_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        profile: MLProfileConfig | None = None,  # noqa: ARG002 — reserved for per-user routing
    ) -> MLAnalysisResult:
        """Analyze chat messages and return a normalized MLAnalysisResult.

        Results are cached by message fingerprint.
        The ``profile`` argument is reserved for future per-user profile
        routing; the runtime currently uses its initialisation profile.
        """
        cache_key = self._fingerprint(messages)
        cached = self._get_from_cache(cache_key)
        if cached is not None:
            return cached
        result = await self._runtime.analyze_chat(messages)
        self._put_to_cache(cache_key, result)
        return result

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _get_from_cache(self, key: str) -> MLAnalysisResult | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        cached_at, result = entry
        if self._now_ts() - cached_at <= _CACHE_TTL_SECONDS:
            return result
        return None

    def _put_to_cache(self, key: str, result: MLAnalysisResult) -> None:
        self._cache[key] = (self._now_ts(), result)
        self._prune_cache()

    def _prune_cache(self) -> None:
        if not self._cache:
            return
        now_ts = self._now_ts()
        stale = [k for k, (ts, _) in self._cache.items() if now_ts - ts > _CACHE_TTL_SECONDS]
        for k in stale:
            self._cache.pop(k, None)
        overflow = len(self._cache) - _CACHE_MAX_ITEMS
        if overflow <= 0:
            return
        oldest = sorted(self._cache.items(), key=lambda item: item[1][0])[:overflow]
        for k, _ in oldest:
            self._cache.pop(k, None)

    @staticmethod
    def _now_ts() -> float:
        return datetime.now(timezone.utc).timestamp()

    # ------------------------------------------------------------------
    # Fingerprinting
    # ------------------------------------------------------------------

    @staticmethod
    def fingerprint(messages: list[dict[str, Any]]) -> str:
        """Stable hash of the message window for cache keying."""
        hasher = hashlib.sha1()
        hasher.update(str(len(messages)).encode("utf-8", errors="ignore"))
        for row in messages[:_FINGERPRINT_MESSAGES]:
            sender = str(row.get("sender", "")).strip().lower()
            text = str(row.get("message_text", "")).strip().lower()
            hasher.update(sender.encode("utf-8", errors="ignore"))
            hasher.update(b"\x1f")
            hasher.update(text.encode("utf-8", errors="ignore"))
            hasher.update(b"\x1e")
        return hasher.hexdigest()

    _fingerprint = staticmethod(fingerprint.__func__)  # type: ignore[attr-defined]
