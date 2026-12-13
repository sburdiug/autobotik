"""Shared text utilities for chat ML pipelines.

Used by both offline training scripts (ml/training/) and the runtime
inference layer. Keeping this module separate ensures the runtime
has no dependency on training code.
"""

import re

URL_RE = re.compile(r"(?i)(\b(?:https?://|www\.)\S+\b)")
CHAT_TOKEN_RE = re.compile(
    r"[a-zа-яё0-9_][a-zа-яё0-9_\-]*|[!?]{1,}|\.{2,}|<3",
    re.IGNORECASE,
)


_UNICODE_EMOJI_BASE = (
    "(?:[\u00A9\u00AE\u2122]\uFE0F|"
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U00002600-\U000026FF"
    "][\uFE0E\uFE0F]?[\U0001F3FB-\U0001F3FF]?[\U000E0020-\U000E007F]*)"
)
UNICODE_EMOJI_RE = re.compile(
    rf"[0-9#*]\uFE0F?\u20E3|[\U0001F1E6-\U0001F1FF]{{1,2}}|"
    rf"{_UNICODE_EMOJI_BASE}(?:\u200D{_UNICODE_EMOJI_BASE})*"
)


def tokenize_chat_text(text: str) -> list[str]:
    """Tokenize a single chat message into a list of lowercase tokens."""
    source = (text or "").strip().lower()
    if not source:
        return []
    tokens = CHAT_TOKEN_RE.findall(source)
    if not tokens:
        return []
    return [token for token in tokens if token and not token.isspace()]
