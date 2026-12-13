from dataclasses import dataclass
from datetime import datetime

from .constants import DEFAULT_PARSE_REPLY_MOOD, DEFAULT_PARSE_REPLY_SENSITIVITY


@dataclass(slots=True)
class UserRecord:
    telegram_user_id: int
    telegram_username: str
    twitch_username: str
    twitch_oauth_token: str
    target_channel: str
    openapi_key: str
    send_mode: str
    single_api_key_id: int | None
    is_mod: bool
    created_at: datetime
    updated_at: datetime


@dataclass(slots=True)
class ApiKeyRecord:
    id: int
    telegram_user_id: int
    key_name: str
    twitch_username: str
    api_key: str
    language_code: str
    is_enabled: bool
    created_at: datetime
    updated_at: datetime


@dataclass(slots=True)
class VoiceUserSettingsRecord:
    telegram_user_id: int
    is_enabled: bool
    retention_minutes: int
    stt_backend: str
    created_at: datetime
    updated_at: datetime


@dataclass(slots=True)
class ParseUserSettingsRecord:
    telegram_user_id: int
    chat_messages_limit: int
    speech_window_minutes: int
    parse_chat_enabled: bool
    parse_speech_enabled: bool
    user_parse_prompt: str
    emote_level: int
    allow_punctuation: bool
    allow_links: bool
    response_length: str
    confirm_before_send: bool
    reply_frequency_level: int
    created_at: datetime
    updated_at: datetime
    reply_mood: str = DEFAULT_PARSE_REPLY_MOOD
    reply_sensitivity: str = DEFAULT_PARSE_REPLY_SENSITIVITY
    parse_chat_priority: int | None = None
    parse_speech_priority: int | None = None


@dataclass(slots=True)
class ChatCommandRecord:
    id: int
    telegram_user_id: int
    api_key_id: int
    command_trigger: str
    response_template: str
    is_enabled: bool
    bot_twitch_username: str
    created_at: datetime
    updated_at: datetime


@dataclass(slots=True)
class ChannelChatCommandRuntimeRecord:
    id: int
    telegram_user_id: int
    command_trigger: str
    response_template: str
    bot_twitch_username: str
    bot_api_key: str
    is_enabled: bool


@dataclass(slots=True)
class MLProfileRecord:
    """One ML analysis profile stored in the database.

    An ML profile is the user-facing entity that maps to a specific
    combination of artifacts and runtime flags. Users pick profiles,
    not joblib files.
    """

    id: int
    telegram_user_id: int
    profile_name: str
    description: str
    is_enabled: bool
    use_supervised: bool
    use_unsupervised: bool
    supervised_artifact_key: str    # path or registry key for the supervised artifact
    unsupervised_artifact_key: str  # path or registry key for the unsupervised artifact
    reply_threshold: float | None   # None = use value from artifact
    use_risk_tags: bool
    use_cluster_summary: bool
    extra_config_json: str          # raw JSON for future extension
    created_at: datetime
    updated_at: datetime


@dataclass(slots=True)
class MLRuntimeSettingsRecord:
    """Tracks which ML profile is currently active for a user."""

    telegram_user_id: int
    active_profile_id: int | None
    updated_at: datetime


class ApiKeyLimitExceededError(RuntimeError):
    pass
