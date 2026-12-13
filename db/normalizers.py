from .constants import (
    API_KEY_LANG_OFF,
    DEFAULT_PARSE_SOURCE_PRIORITY,
    MAX_PARSE_CHAT_MESSAGES_LIMIT,
    MAX_PARSE_EMOTE_LEVEL,
    MAX_PARSE_REPLY_FREQUENCY_LEVEL,
    MAX_PARSE_SPEECH_WINDOW_MINUTES,
    MAX_PARSE_SOURCE_PRIORITY,
    MIN_PARSE_CHAT_MESSAGES_LIMIT,
    MIN_PARSE_EMOTE_LEVEL,
    MIN_PARSE_REPLY_FREQUENCY_LEVEL,
    MIN_PARSE_SPEECH_WINDOW_MINUTES,
    PARSE_RESPONSE_LENGTH_MEDIUM,
    SEND_MODE_ROUND_ROBIN,
    VALID_PARSE_RESPONSE_LENGTHS,
    VALID_API_KEY_LANGUAGE_CODES,
    VALID_SEND_MODES,
    VALID_VOICE_STT_BACKENDS,
    VOICE_STT_BACKEND_FASTWHISPER,
)


def parse_source_priority(value: int | None, enabled: bool = True) -> int:
    if type(value) is int:
        return min(MAX_PARSE_SOURCE_PRIORITY, max(0, value))
    return DEFAULT_PARSE_SOURCE_PRIORITY if enabled else 0


def _normalize_oauth_token(token: str) -> str:
    token = token.strip()
    if token.lower().startswith("oauth:"):
        return token
    return f"oauth:{token}"


def _normalize_telegram_username(username: str, fallback_user_id: int | None = None) -> str:
    normalized = (username or "").strip().lstrip("@").lower()
    if normalized:
        return normalized
    if fallback_user_id is None:
        return ""
    return f"user_{fallback_user_id}"


def _normalize_api_key_name(name: str) -> str:
    normalized = (name or "").strip().lower()
    if not normalized:
        raise ValueError("api_key_name_empty")
    if len(normalized) > 64:
        raise ValueError("api_key_name_too_long")
    return normalized


def _normalize_openapi_key(value: str) -> str:
    normalized = (value or "").strip()
    if not normalized:
        raise ValueError("openapi_key_empty")
    if len(normalized) < 12:
        raise ValueError("openapi_key_too_short")
    return normalized


def _normalize_send_mode(value: str) -> str:
    normalized = (value or "").strip().lower()
    if normalized not in VALID_SEND_MODES:
        return SEND_MODE_ROUND_ROBIN
    return normalized


def _normalize_api_key_language(value: str) -> str:
    normalized = (value or "").strip().lower()
    if normalized not in VALID_API_KEY_LANGUAGE_CODES:
        return API_KEY_LANG_OFF
    return normalized


def _normalize_voice_retention_minutes(value: int, max_minutes: int = 5) -> int:
    if max_minutes < 1:
        max_minutes = 1
    if value < 1:
        return 1
    if value > max_minutes:
        return max_minutes
    return value


def _normalize_voice_stt_backend(value: str) -> str:
    normalized = (value or "").strip().lower()
    if normalized not in VALID_VOICE_STT_BACKENDS:
        return VOICE_STT_BACKEND_FASTWHISPER
    return normalized


def _normalize_parse_chat_messages_limit(
    value: int,
    min_limit: int = MIN_PARSE_CHAT_MESSAGES_LIMIT,
    max_limit: int = MAX_PARSE_CHAT_MESSAGES_LIMIT,
) -> int:
    if min_limit < 1:
        min_limit = 1
    if max_limit < min_limit:
        max_limit = min_limit
    if value < min_limit:
        return min_limit
    if value > max_limit:
        return max_limit
    return value


def _normalize_parse_speech_window_minutes(
    value: int,
    min_minutes: int = MIN_PARSE_SPEECH_WINDOW_MINUTES,
    max_minutes: int = MAX_PARSE_SPEECH_WINDOW_MINUTES,
) -> int:
    if min_minutes < 1:
        min_minutes = 1
    if max_minutes < min_minutes:
        max_minutes = min_minutes
    if value < min_minutes:
        return min_minutes
    if value > max_minutes:
        return max_minutes
    return value


def _normalize_parse_emote_level(
    value: int,
    min_level: int = MIN_PARSE_EMOTE_LEVEL,
    max_level: int = MAX_PARSE_EMOTE_LEVEL,
) -> int:
    if min_level < 0:
        min_level = 0
    if max_level < min_level:
        max_level = min_level
    if value < min_level:
        return min_level
    if value > max_level:
        return max_level
    return value


def _normalize_parse_reply_frequency_level(
    value: int,
    min_level: int = MIN_PARSE_REPLY_FREQUENCY_LEVEL,
    max_level: int = MAX_PARSE_REPLY_FREQUENCY_LEVEL,
) -> int:
    if min_level < 0:
        min_level = 0
    if max_level < min_level:
        max_level = min_level
    if value < min_level:
        return min_level
    if value > max_level:
        return max_level
    return value


def _normalize_parse_response_length(value: str) -> str:
    normalized = (value or "").strip().lower()
    if normalized not in VALID_PARSE_RESPONSE_LENGTHS:
        return PARSE_RESPONSE_LENGTH_MEDIUM
    return normalized


def _normalize_chat_command_trigger(value: str) -> str:
    raw = (value or "").strip().lower()
    if not raw:
        raise ValueError("chat_command_trigger_empty")
    if not raw.startswith("!"):
        raw = f"!{raw}"
    if len(raw) < 2:
        raise ValueError("chat_command_trigger_too_short")
    if len(raw) > 64:
        raise ValueError("chat_command_trigger_too_long")
    if " " in raw or "\t" in raw or "\n" in raw:
        raise ValueError("chat_command_trigger_invalid")
    if not raw[1:].replace("_", "a").isalnum():
        raise ValueError("chat_command_trigger_invalid")
    return raw


def _normalize_chat_command_response(value: str) -> str:
    raw = (value or "").strip()
    if len(raw) > 1000:
        raw = raw[:1000]
    return raw
