import logging
from pathlib import Path
import re

from db.normalizers import parse_source_priority
from ml.text_utils import UNICODE_EMOJI_RE

from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)

from db import (
    API_KEY_LANG_AR,
    API_KEY_LANG_CA,
    API_KEY_LANG_DE,
    API_KEY_LANG_EN,
    API_KEY_LANG_ES,
    API_KEY_LANG_FR,
    API_KEY_LANG_HA,
    API_KEY_LANG_JA_LATN,
    API_KEY_LANG_NO,
    API_KEY_LANG_OFF,
    API_KEY_LANG_RU,
    API_KEY_LANG_UK,
    VOICE_STT_BACKEND_FASTWHISPER,
    VOICE_STT_BACKEND_OPENAI,
    SEND_MODE_PARALLEL,
    SEND_MODE_ROUND_ROBIN,
    SEND_MODE_SINGLE,
    PARSE_RESPONSE_LENGTH_LONG,
    PARSE_RESPONSE_LENGTH_MEDIUM,
    PARSE_RESPONSE_LENGTH_SHORT,
    ApiKeyRecord,
    ChatCommandRecord,
    UserRecord,
)
from db.constants import DEFAULT_PARSE_REPLY_MOOD, DEFAULT_PARSE_REPLY_SENSITIVITY
from ml.text_utils import URL_RE

LOGGER = logging.getLogger(__name__)

BTN_CONTEXT = "Контекст"
BTN_CLEAR_CONTEXT = "Очистить контекст"
BTN_LAST_MESSAGES = "Парс последних 10 сообщений"
BTN_CHANGE_CHANNEL_PREFIX = "Смена канала"
BTN_SETTINGS = "Настройки"
BTN_PARSE_SETTINGS = "Настройки парса"
BTN_RUN_PARSE = "Запустить парс"
BTN_MISC = "Разное"
BTN_API_KEYS_LEGACY = "Настройка API ключей"

API_CB_ADD = "api:add"
API_CB_REPLACE = "api:replace"
API_CB_TOGGLE_PREFIX = "api:toggle:"
API_CB_DELETE_PREFIX = "api:delete:"
API_CB_LANG_MENU_PREFIX = "api:lang_menu:"
API_CB_LANG_SET_PREFIX = "api:lang_set:"
SETTINGS_CB_OPENAPI = "settings:openapi"
SETTINGS_CB_MODE_ROUND = "settings:mode:round_robin"
SETTINGS_CB_MODE_PARALLEL = "settings:mode:parallel"
SETTINGS_CB_MODE_SINGLE = "settings:mode:single"
SETTINGS_CB_MODE_SINGLE_KEY_PREFIX = "settings:mode:single_key:"
SETTINGS_CB_STT_MENU = "settings:stt"
SETTINGS_CB_STT_TOGGLE = "settings:stt:toggle"
SETTINGS_CB_STT_BACKEND_FAST = "settings:stt:backend:fastwhisper"
SETTINGS_CB_STT_BACKEND_OPENAI = "settings:stt:backend:openai"
SETTINGS_CB_STT_RETENTION_PREFIX = "settings:stt:retention:"
SETTINGS_CB_MISC_MENU = "settings:misc"
SETTINGS_CB_CHATCMD_MENU = "settings:chatcmd"
SETTINGS_CB_CHATCMD_BOT_PREFIX = "settings:chatcmd:bot:"
SETTINGS_CB_CHATCMD_ADD_PREFIX = "settings:chatcmd:add:"
SETTINGS_CB_CHATCMD_DELETE_PREFIX = "settings:chatcmd:delete:"
SETTINGS_CB_BACK = "settings:back"
PARSE_CB_SET_CHAT_LIMIT = "parse:set_chat_limit"
PARSE_CB_SET_SPEECH_WINDOW = "parse:set_speech_window"
PARSE_CB_SET_USER_PROMPT = "parse:set_user_prompt"
PARSE_CB_TOGGLE_CHAT_PARSE = "parse:toggle:chat_parse"
PARSE_CB_TOGGLE_STT_PARSE = "parse:toggle:stt_parse"
PARSE_CB_TOGGLE_EMOTES = "parse:toggle:emotes"  # legacy callback id
PARSE_CB_NEXT_EMOTE_LEVEL = "parse:emote_level:next"
PARSE_CB_NEXT_REPLY_FREQ = "parse:reply_freq:next"
PARSE_CB_NEXT_RESPONSE_LENGTH = "parse:response_length:next"
PARSE_CB_NEXT_REPLY_MOOD = "parse:reply_mood:next"
PARSE_CB_NEXT_REPLY_SENSITIVITY = "parse:reply_sensitivity:next"
PARSE_CB_CHAT_PRESET_PREFIX = "parse:chat_preset:"
PARSE_CB_TOGGLE_PUNCT = "parse:toggle:punct"
PARSE_CB_TOGGLE_LINKS = "parse:toggle:links"
PARSE_CB_TOGGLE_CONFIRM = "parse:toggle:confirm"
PARSE_CB_REFRESH = "parse:refresh"
PARSE_CB_SEND_PREFIX = "parse:send:"
PARSE_CB_REROLL_PREFIX = "parse:reroll:"

PARSE_REPLY_MOOD_LABELS = {
    "calm": "Спокойный",
    "kind": "Добрый",
    "rude": "Грубый",
    "toxic": "Токсичный",
    "upset": "Расстроенный",
    "troll": "Тролль",
}
PARSE_REPLY_SENSITIVITY_LABELS = {
    "soft": "Мягкий",
    "balanced": "Средний",
    "strict": "Строгий",
}

REGULAR_LANGUAGE_OPTIONS: list[tuple[str, str]] = [
    (API_KEY_LANG_OFF, "Без перевода"),
    (API_KEY_LANG_RU, "Русский"),
    (API_KEY_LANG_EN, "English"),
    (API_KEY_LANG_ES, "Español"),
    (API_KEY_LANG_DE, "Deutsch"),
    (API_KEY_LANG_FR, "Français"),
]
MOD_EXTRA_LANGUAGE_OPTIONS: list[tuple[str, str]] = [
    (API_KEY_LANG_CA, "Català"),
    (API_KEY_LANG_UK, "Українська"),
    (API_KEY_LANG_HA, "Hausa"),
    (API_KEY_LANG_AR, "العربية"),
    (API_KEY_LANG_NO, "Norsk"),
    (API_KEY_LANG_JA_LATN, "Japanese (Romaji)"),
]
ALL_LANGUAGE_OPTIONS: list[tuple[str, str]] = REGULAR_LANGUAGE_OPTIONS + MOD_EXTRA_LANGUAGE_OPTIONS

USERNAME_RE = re.compile(r"^[a-zA-Z0-9_]{3,25}$")
CHANNEL_RE = re.compile(r"^[a-zA-Z0-9_]{3,25}$")
QUESTION_EXCLAMATION_RE = re.compile(r"[!?]+")
TEXT_WORD_RE = re.compile(r"[a-zа-яё0-9_]{2,}", re.IGNORECASE)
DEFAULT_TWITCH_EMOTES_FILE = "ml_config/twitch_emotes.txt"
USER_CACHE_TTL_SECONDS = 30.0
API_KEYS_CACHE_TTL_SECONDS = 8.0
PARSE_SETTINGS_CACHE_TTL_SECONDS = 5.0
CHAT_COMMANDS_CACHE_TTL_SECONDS = 30.0
PREFERRED_TWITCH_EMOTE_HINTS = (
    "LUL", "PogChamp", "HeyGuys", "Jebaited", "SeemsGood", "NotLikeThis", "WutFace", "VoHiYo",
    "4Head", "FailFish", "DansGame", "BabyRage", "Kreygasm", "Keepo", "ResidentSleeper", "KomodoHype",
)
PARSE_EMOTE_LIMITS = (0, 1, 1, 2, 3, 4)
PARSE_SOURCE_PRIORITY_LABELS = ("выкл.", "низкий", "обычный", "высокий")


def source_settings_priority(settings, source: str) -> int:
    return parse_source_priority(getattr(settings, f"parse_{source}_priority", None),
                                 getattr(settings, f"parse_{source}_enabled"))


class RegisterStates(StatesGroup):
    waiting_twitch_username = State()
    waiting_twitch_token = State()
    waiting_openapi_key = State()
    waiting_new_channel = State()
    waiting_api_key_username = State()
    waiting_api_key_value = State()
    waiting_parse_chat_limit = State()
    waiting_parse_speech_window_minutes = State()
    waiting_parse_user_prompt = State()
    waiting_chatcmd_trigger = State()
    waiting_chatcmd_response = State()


def menu_keyboard(current_channel: str) -> ReplyKeyboardMarkup:
    change_button = f"{BTN_CHANGE_CHANNEL_PREFIX} ({current_channel})"
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text=BTN_RUN_PARSE)],
            [KeyboardButton(text=change_button)],
            [KeyboardButton(text=BTN_SETTINGS), KeyboardButton(text=BTN_PARSE_SETTINGS)],
            [KeyboardButton(text=BTN_CONTEXT), KeyboardButton(text=BTN_CLEAR_CONTEXT)],
            [KeyboardButton(text=BTN_MISC)],
        ],
        resize_keyboard=True,
        is_persistent=True,
    )


def parse_settings_keyboard(
    chat_messages_limit: int,
    speech_window_minutes: int,
    chat_priority: int,
    speech_priority: int,
    confirm_before_send: bool,
    reply_frequency_level: int,
    user_parse_prompt: str,
    response_length: str,
    emote_level: int,
    allow_punctuation: bool,
    allow_links: bool,
    reply_mood: str = DEFAULT_PARSE_REPLY_MOOD,
    reply_sensitivity: str = DEFAULT_PARSE_REPLY_SENSITIVITY,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"Чат · {PARSE_SOURCE_PRIORITY_LABELS[chat_priority]}",
                    callback_data=PARSE_CB_TOGGLE_CHAT_PARSE,
                ),
                InlineKeyboardButton(
                    text=f"STT · {PARSE_SOURCE_PRIORITY_LABELS[speech_priority]}",
                    callback_data=PARSE_CB_TOGGLE_STT_PARSE,
                ),
            ],
            [
                InlineKeyboardButton(
                    text=f"{'✅' if confirm_before_send else '⬜'} Подтв. отправки",
                    callback_data=PARSE_CB_TOGGLE_CONFIRM,
                )
            ],
            [
                InlineKeyboardButton(
                    text=f"🗣 Частота ответа: {reply_frequency_level}/5",
                    callback_data=PARSE_CB_NEXT_REPLY_FREQ,
                ),
                InlineKeyboardButton(
                    text=f"Порог автоплея: {PARSE_REPLY_SENSITIVITY_LABELS[reply_sensitivity]}",
                    callback_data=PARSE_CB_NEXT_REPLY_SENSITIVITY,
                )
            ],
            [
                InlineKeyboardButton(
                    text=f"💬 N сообщений: {chat_messages_limit}",
                    callback_data=PARSE_CB_SET_CHAT_LIMIT,
                )
            ],
            [
                InlineKeyboardButton(
                    text=f"🎙 M минут STT: {speech_window_minutes}",
                    callback_data=PARSE_CB_SET_SPEECH_WINDOW,
                )
            ],
            [
                InlineKeyboardButton(
                    text=f"📝 Доп промпт: {'set' if (user_parse_prompt or '').strip() else 'off'}",
                    callback_data=PARSE_CB_SET_USER_PROMPT,
                )
            ],
            [
                InlineKeyboardButton(
                    text=f"📏 Длина ответа: {_parse_response_length_label(response_length)}",
                    callback_data=PARSE_CB_NEXT_RESPONSE_LENGTH,
                )
            ],
            [
                InlineKeyboardButton(
                    text=f"🎭 Настроение: {PARSE_REPLY_MOOD_LABELS[reply_mood]}",
                    callback_data=PARSE_CB_NEXT_REPLY_MOOD,
                )
            ],
            [
                InlineKeyboardButton(
                    text=f"😀 Смайлы: {emote_level}/5",
                    callback_data=PARSE_CB_NEXT_EMOTE_LEVEL,
                ),
                InlineKeyboardButton(
                    text=f"{'✅' if allow_punctuation else '⬜'} !?",
                    callback_data=PARSE_CB_TOGGLE_PUNCT,
                ),
                InlineKeyboardButton(
                    text=f"{'✅' if allow_links else '⬜'} Ссылки",
                    callback_data=PARSE_CB_TOGGLE_LINKS,
                ),
            ],
        ]
    )


def parse_settings_text(
    chat_messages_limit: int,
    speech_window_minutes: int,
    chat_priority: int,
    speech_priority: int,
    confirm_before_send: bool,
    reply_frequency_level: int,
    user_parse_prompt: str,
    response_length: str,
    emote_level: int,
    allow_punctuation: bool,
    allow_links: bool,
    reply_mood: str = DEFAULT_PARSE_REPLY_MOOD,
    reply_sensitivity: str = DEFAULT_PARSE_REPLY_SENSITIVITY,
) -> str:
    prompt_preview_raw = (user_parse_prompt or "").strip()
    if not prompt_preview_raw:
        prompt_preview = "off"
    elif len(prompt_preview_raw) <= 40:
        prompt_preview = prompt_preview_raw
    else:
        prompt_preview = f"{prompt_preview_raw[:40]}..."
    return (
        "Настройки парса\n"
        f"Приоритет чата: {PARSE_SOURCE_PRIORITY_LABELS[chat_priority]}\n"
        f"Приоритет STT: {PARSE_SOURCE_PRIORITY_LABELS[speech_priority]}\n"
        f"Подтв. отправки: {'on' if confirm_before_send else 'off'}\n"
        f"Частота ответа: {reply_frequency_level}/5 ({_reply_frequency_label(reply_frequency_level)})\n"
        f"Порог автоплея: {PARSE_REPLY_SENSITIVITY_LABELS[reply_sensitivity]}\n"
        f"Длина ответа: {_parse_response_length_label(response_length)}\n"
        f"Настроение: {PARSE_REPLY_MOOD_LABELS[reply_mood]}\n"
        f"N (чат): {chat_messages_limit}\n"
        f"M (speech): {speech_window_minutes} мин\n"
        f"Доп промпт: {prompt_preview}\n"
        f"Смайлы: {emote_level}/5 ({_emote_level_label(emote_level)}) | "
        f"!? : {'on' if allow_punctuation else 'off'} | "
        f"Ссылки: {'on' if allow_links else 'off'}"
    )


def parse_send_confirm_keyboard(token: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✅ Отправить",
                    callback_data=f"{PARSE_CB_SEND_PREFIX}{token}",
                ),
                InlineKeyboardButton(
                    text="🔁 Реролл",
                    callback_data=f"{PARSE_CB_REROLL_PREFIX}{token}",
                ),
            ]
        ]
    )


def _normalize_emote_level(value: int) -> int:
    if value < 0:
        return 0
    if value > 5:
        return 5
    return value


def _next_emote_level(value: int) -> int:
    normalized = _normalize_emote_level(value)
    return (normalized + 1) % 6


def _emote_level_label(value: int) -> str:
    normalized = _normalize_emote_level(value)
    labels = {
        0: "выкл",
        1: "по контексту",
        2: "часто",
        3: "часто, до двух",
        4: "почти всегда, до трёх",
        5: "всегда, от двух до четырёх",
    }
    return labels.get(normalized, "по контексту")


def _normalize_reply_frequency_level(value: int) -> int:
    if value < 0:
        return 0
    if value > 5:
        return 5
    return value


def _next_reply_frequency_level(value: int) -> int:
    normalized = _normalize_reply_frequency_level(value)
    return (normalized + 1) % 6


def _reply_frequency_label(value: int) -> str:
    normalized = _normalize_reply_frequency_level(value)
    labels = {
        0: "почти никогда",
        1: "редко",
        2: "умеренно",
        3: "нормально",
        4: "часто",
        5: "почти всегда",
    }
    return labels.get(normalized, "нормально")


def _normalize_parse_response_length(value: str) -> str:
    normalized = (value or "").strip().lower()
    if normalized not in {
        PARSE_RESPONSE_LENGTH_SHORT,
        PARSE_RESPONSE_LENGTH_MEDIUM,
        PARSE_RESPONSE_LENGTH_LONG,
    }:
        return PARSE_RESPONSE_LENGTH_MEDIUM
    return normalized


def _next_parse_response_length(value: str) -> str:
    normalized = _normalize_parse_response_length(value)
    sequence = [
        PARSE_RESPONSE_LENGTH_SHORT,
        PARSE_RESPONSE_LENGTH_MEDIUM,
        PARSE_RESPONSE_LENGTH_LONG,
    ]
    current_index = sequence.index(normalized)
    return sequence[(current_index + 1) % len(sequence)]


def _parse_response_length_label(value: str) -> str:
    normalized = _normalize_parse_response_length(value)
    labels = {
        PARSE_RESPONSE_LENGTH_SHORT: "короткое",
        PARSE_RESPONSE_LENGTH_MEDIUM: "среднее",
        PARSE_RESPONSE_LENGTH_LONG: "длинное",
    }
    return labels.get(normalized, "среднее")


def misc_settings_keyboard(user: UserRecord) -> InlineKeyboardMarkup:
    keyboard: list[list[InlineKeyboardButton]] = []
    if user.is_mod:
        keyboard.append(
            [InlineKeyboardButton(text="Twitch команды", callback_data=SETTINGS_CB_CHATCMD_MENU)]
        )
    return InlineKeyboardMarkup(inline_keyboard=keyboard)


def misc_settings_text(user: UserRecord) -> str:
    if user.is_mod:
        return "Разное\n\n- Twitch команды"
    return "Разное"


def api_keys_keyboard(user: UserRecord, keys: list[ApiKeyRecord], *, recording: bool = False) -> InlineKeyboardMarkup:
    keyboard = [[InlineKeyboardButton(text=f"Запись логов · {'Вкл' if recording else 'Выкл'}",
                 callback_data=f"logs:{'off' if recording else 'on'}:{user.target_channel}")]]
    if not user.is_mod:
        keyboard.append(
            [InlineKeyboardButton(text="✏️ Поменять Twitch API key", callback_data=API_CB_REPLACE)]
        )
        primary = keys[0] if keys else None
        if primary is not None:
            keyboard.append(
                [
                    InlineKeyboardButton(
                        text=f"🌐 Язык: {_language_short(primary.language_code)}",
                        callback_data=f"{API_CB_LANG_MENU_PREFIX}{primary.id}",
                    )
                ]
            )
    keyboard.extend(
        [
            [
                InlineKeyboardButton(text="🔐 Поменять OpenAPI key", callback_data=SETTINGS_CB_OPENAPI),
                InlineKeyboardButton(text="🎙 STT", callback_data=SETTINGS_CB_STT_MENU),
            ],
            [
                InlineKeyboardButton(
                    text=f"{'✅' if user.send_mode == SEND_MODE_ROUND_ROBIN else '⬜'} По очереди",
                    callback_data=SETTINGS_CB_MODE_ROUND,
                ),
                InlineKeyboardButton(
                    text=f"{'✅' if user.send_mode == SEND_MODE_PARALLEL else '⬜'} Параллельно",
                    callback_data=SETTINGS_CB_MODE_PARALLEL,
                ),
            ],
            [
                InlineKeyboardButton(
                    text=f"{'✅' if user.send_mode == SEND_MODE_SINGLE else '⬜'} Один аккаунт",
                    callback_data=SETTINGS_CB_MODE_SINGLE,
                )
            ],
        ]
    )

    if user.is_mod:
        keyboard.append([InlineKeyboardButton(text="➕ Добавить Twitch API key", callback_data=API_CB_ADD)])
        for key in keys:
            status_icon = "✅" if key.is_enabled else "⬜"
            label = key.twitch_username or key.key_name
            keyboard.append(
                [
                    InlineKeyboardButton(
                        text=f"{status_icon} {label}",
                        callback_data=f"{API_CB_TOGGLE_PREFIX}{key.id}",
                    ),
                    InlineKeyboardButton(
                        text=f"🗑 {label}",
                        callback_data=f"{API_CB_DELETE_PREFIX}{key.id}",
                    ),
                    InlineKeyboardButton(
                        text=f"🌐 {_language_short(key.language_code)}",
                        callback_data=f"{API_CB_LANG_MENU_PREFIX}{key.id}",
                    ),
                ]
            )

    if user.send_mode == SEND_MODE_SINGLE:
        enabled_keys = [k for k in keys if k.is_enabled]
        for key in enabled_keys:
            marker = "🎯" if key.id == user.single_api_key_id else "▫"
            label = key.twitch_username or key.key_name
            keyboard.append(
                [
                    InlineKeyboardButton(
                        text=f"{marker} {label}",
                        callback_data=f"{SETTINGS_CB_MODE_SINGLE_KEY_PREFIX}{key.id}",
                    )
                ]
            )

    return InlineKeyboardMarkup(inline_keyboard=keyboard)


def api_keys_text(
    user: UserRecord,
    keys: list[ApiKeyRecord],
    round_robin_index: int = 0,
    stt_line: str = "-",
) -> str:
    enabled_keys = [k for k in keys if k.is_enabled]
    mode_text = _send_mode_title(user.send_mode)
    active_account_text = "-"
    active_language_text = _language_label(API_KEY_LANG_OFF)

    if enabled_keys:
        if user.send_mode == SEND_MODE_SINGLE:
            selected = next((k for k in enabled_keys if k.id == user.single_api_key_id), enabled_keys[0])
            active_account_text = selected.twitch_username
            active_language_text = _language_label(selected.language_code)
        elif user.send_mode == SEND_MODE_PARALLEL:
            active_account_text = f"{len(enabled_keys)} акк."
            active_language_text = "индивидуально"
        else:
            idx = round_robin_index % len(enabled_keys)
            active_account_text = enabled_keys[idx].twitch_username
            active_language_text = _language_label(enabled_keys[idx].language_code)

    lines = [
        "Настройки",
        f"TG: {_format_tg_username(user.telegram_username)}",
        f"Twitch: {user.twitch_username} -> {user.target_channel}",
        f"OpenAPI: {_mask_secret(user.openapi_key)}",
        f"Режим: {mode_text}",
        f"Активный: {active_account_text}",
        f"Язык: {active_language_text}",
        f"STT: {stt_line}",
    ]
    return "\n".join(lines)


def _send_mode_title(mode: str) -> str:
    if mode == SEND_MODE_PARALLEL:
        return "параллельно"
    if mode == SEND_MODE_SINGLE:
        return "один аккаунт"
    return "по очереди"


def _mask_secret(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        return "не задан"
    if len(raw) <= 8:
        return "***"
    return f"{raw[:4]}...{raw[-4:]}"


def _language_label(language_code: str) -> str:
    for code, label in ALL_LANGUAGE_OPTIONS:
        if code == language_code:
            return label
    return "Без перевода"


def _language_short(language_code: str) -> str:
    if language_code == API_KEY_LANG_OFF:
        return "OFF"
    return language_code.upper()


def _stt_backend_title(backend: str) -> str:
    if backend == VOICE_STT_BACKEND_OPENAI:
        return "openai"
    return "fastwhisper"


def stt_settings_keyboard(
    enabled: bool,
    backend: str,
    retention_minutes: int,
    max_retention_minutes: int,
) -> InlineKeyboardMarkup:
    keyboard: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=f"{'✅' if enabled else '⬜'} STT Вкл",
                callback_data=SETTINGS_CB_STT_TOGGLE,
            )
        ],
        [
            InlineKeyboardButton(
                text=f"{'✅' if backend == VOICE_STT_BACKEND_FASTWHISPER else '⬜'} fastwhisper",
                callback_data=SETTINGS_CB_STT_BACKEND_FAST,
            ),
            InlineKeyboardButton(
                text=f"{'✅' if backend == VOICE_STT_BACKEND_OPENAI else '⬜'} openai",
                callback_data=SETTINGS_CB_STT_BACKEND_OPENAI,
            ),
        ],
    ]
    retention_row: list[InlineKeyboardButton] = []
    for minute in range(1, max_retention_minutes + 1):
        marker = "✅" if minute == retention_minutes else "⬜"
        retention_row.append(
            InlineKeyboardButton(
                text=f"{marker} {minute}м",
                callback_data=f"{SETTINGS_CB_STT_RETENTION_PREFIX}{minute}",
            )
        )
        if len(retention_row) == 3:
            keyboard.append(retention_row)
            retention_row = []
    if retention_row:
        keyboard.append(retention_row)
    keyboard.append([InlineKeyboardButton(text="↩ Назад", callback_data=SETTINGS_CB_BACK)])
    return InlineKeyboardMarkup(inline_keyboard=keyboard)


def language_keyboard(
    api_key_id: int,
    selected_code: str,
    language_options: list[tuple[str, str]],
) -> InlineKeyboardMarkup:
    keyboard: list[list[InlineKeyboardButton]] = []
    row: list[InlineKeyboardButton] = []
    for code, label in language_options:
        marker = "✅" if code == selected_code else "⬜"
        row.append(
            InlineKeyboardButton(
                text=f"{marker} {label}",
                callback_data=f"{API_CB_LANG_SET_PREFIX}{api_key_id}:{code}",
            )
        )
        if len(row) == 2:
            keyboard.append(row)
            row = []
    if row:
        keyboard.append(row)
    keyboard.append([InlineKeyboardButton(text="↩ Назад", callback_data=SETTINGS_CB_BACK)])
    return InlineKeyboardMarkup(inline_keyboard=keyboard)


def chat_command_bots_keyboard(
    keys: list[ApiKeyRecord],
    command_counts: dict[int, int],
) -> InlineKeyboardMarkup:
    keyboard: list[list[InlineKeyboardButton]] = []
    for key in keys:
        if not key.is_enabled or not key.twitch_username:
            continue
        count = int(command_counts.get(key.id, 0))
        keyboard.append(
            [
                InlineKeyboardButton(
                    text=f"🤖 {key.twitch_username} | команд: {count}",
                    callback_data=f"{SETTINGS_CB_CHATCMD_BOT_PREFIX}{key.id}",
                )
            ]
        )
    keyboard.append([InlineKeyboardButton(text="↩ Назад", callback_data=SETTINGS_CB_MISC_MENU)])
    return InlineKeyboardMarkup(inline_keyboard=keyboard)


def chat_command_bots_text() -> str:
    return "Twitch команды (mod)\n\nВыбери бота для настройки команд."


def chat_commands_for_bot_keyboard(
    api_key_id: int,
    commands: list[ChatCommandRecord],
) -> InlineKeyboardMarkup:
    keyboard: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text="➕ Добавить команду",
                callback_data=f"{SETTINGS_CB_CHATCMD_ADD_PREFIX}{api_key_id}",
            )
        ]
    ]
    for item in commands[:15]:
        keyboard.append(
            [
                InlineKeyboardButton(
                    text=f"🗑 {item.command_trigger}",
                    callback_data=f"{SETTINGS_CB_CHATCMD_DELETE_PREFIX}{api_key_id}:{item.id}",
                )
            ]
        )
    keyboard.append([InlineKeyboardButton(text="↩ К ботам", callback_data=SETTINGS_CB_CHATCMD_MENU)])
    return InlineKeyboardMarkup(inline_keyboard=keyboard)


def chat_commands_for_bot_text(
    bot_username: str,
    commands: list[ChatCommandRecord],
) -> str:
    lines = [f"Twitch команды: {bot_username}"]
    if not commands:
        lines.append("Пока нет команд.")
        return "\n".join(lines)
    for item in commands[:15]:
        preview = item.response_template
        if len(preview) > 55:
            preview = f"{preview[:55]}..."
        lines.append(f"{item.command_trigger}: {preview}")
    if len(commands) > 15:
        lines.append(f"...и еще {len(commands) - 15}")
    return "\n".join(lines)


def _format_tg_username(username: str) -> str:
    if username.startswith("user_"):
        return username
    return f"@{username}"


def _load_twitch_emote_tokens(path: str = DEFAULT_TWITCH_EMOTES_FILE) -> set[str]:
    emotes: set[str] = set()
    source = Path(path)
    if not source.exists():
        return emotes
    try:
        for raw in source.read_text(encoding="utf-8").splitlines():
            item = raw.strip()
            if not item or item.startswith("#"):
                continue
            emotes.add(item)
    except OSError:
        LOGGER.exception("Failed to load Twitch emotes file: %s", source)
    return emotes


def _build_twitch_emote_pattern(tokens: set[str]) -> re.Pattern[str] | None:
    if not tokens:
        return None
    escaped = sorted((re.escape(token) for token in tokens), key=len, reverse=True)
    if not escaped:
        return None
    return re.compile(rf"(?<![\w@#])({'|'.join(escaped)})(?!\w)", re.IGNORECASE)


def twitch_emote_prompt_hints(tokens: set[str]) -> list[str]:
    hints = [token for token in PREFERRED_TWITCH_EMOTE_HINTS if token in tokens]
    if len(hints) < 8:
        others = sorted((token for token in tokens.difference(hints) if token.lower() != "kappa"),
                        key=lambda token: (len(token), token.lower(), token))
        hints.extend(others[:12 - len(hints)])
    return hints


__all__ = [
    "BTN_CONTEXT",
    "BTN_CLEAR_CONTEXT",
    "BTN_LAST_MESSAGES",
    "BTN_CHANGE_CHANNEL_PREFIX",
    "BTN_SETTINGS",
    "BTN_PARSE_SETTINGS",
    "BTN_RUN_PARSE",
    "BTN_MISC",
    "BTN_API_KEYS_LEGACY",
    "API_CB_ADD",
    "API_CB_REPLACE",
    "API_CB_TOGGLE_PREFIX",
    "API_CB_DELETE_PREFIX",
    "API_CB_LANG_MENU_PREFIX",
    "API_CB_LANG_SET_PREFIX",
    "SETTINGS_CB_OPENAPI",
    "SETTINGS_CB_MODE_ROUND",
    "SETTINGS_CB_MODE_PARALLEL",
    "SETTINGS_CB_MODE_SINGLE",
    "SETTINGS_CB_MODE_SINGLE_KEY_PREFIX",
    "SETTINGS_CB_STT_MENU",
    "SETTINGS_CB_STT_TOGGLE",
    "SETTINGS_CB_STT_BACKEND_FAST",
    "SETTINGS_CB_STT_BACKEND_OPENAI",
    "SETTINGS_CB_STT_RETENTION_PREFIX",
    "SETTINGS_CB_MISC_MENU",
    "SETTINGS_CB_CHATCMD_MENU",
    "SETTINGS_CB_CHATCMD_BOT_PREFIX",
    "SETTINGS_CB_CHATCMD_ADD_PREFIX",
    "SETTINGS_CB_CHATCMD_DELETE_PREFIX",
    "SETTINGS_CB_BACK",
    "PARSE_CB_SET_CHAT_LIMIT",
    "PARSE_CB_SET_SPEECH_WINDOW",
    "PARSE_CB_SET_USER_PROMPT",
    "PARSE_CB_TOGGLE_CHAT_PARSE",
    "PARSE_CB_TOGGLE_STT_PARSE",
    "PARSE_CB_TOGGLE_EMOTES",
    "PARSE_CB_NEXT_EMOTE_LEVEL",
    "PARSE_CB_NEXT_REPLY_FREQ",
    "PARSE_CB_NEXT_RESPONSE_LENGTH",
    "PARSE_CB_NEXT_REPLY_MOOD",
    "PARSE_CB_NEXT_REPLY_SENSITIVITY",
    "PARSE_CB_CHAT_PRESET_PREFIX",
    "PARSE_REPLY_MOOD_LABELS",
    "PARSE_REPLY_SENSITIVITY_LABELS",
    "PARSE_CB_TOGGLE_PUNCT",
    "PARSE_CB_TOGGLE_LINKS",
    "PARSE_CB_TOGGLE_CONFIRM",
    "PARSE_CB_REFRESH",
    "PARSE_CB_SEND_PREFIX",
    "PARSE_CB_REROLL_PREFIX",
    "REGULAR_LANGUAGE_OPTIONS",
    "MOD_EXTRA_LANGUAGE_OPTIONS",
    "ALL_LANGUAGE_OPTIONS",
    "USERNAME_RE",
    "CHANNEL_RE",
    "URL_RE",
    "QUESTION_EXCLAMATION_RE",
    "TEXT_WORD_RE",
    "UNICODE_EMOJI_RE",
    "DEFAULT_TWITCH_EMOTES_FILE",
    "USER_CACHE_TTL_SECONDS",
    "API_KEYS_CACHE_TTL_SECONDS",
    "PARSE_SETTINGS_CACHE_TTL_SECONDS",
    "PREFERRED_TWITCH_EMOTE_HINTS",
    "RegisterStates",
    "menu_keyboard",
    "parse_settings_keyboard",
    "parse_settings_text",
    "parse_send_confirm_keyboard",
    "_normalize_emote_level",
    "_next_emote_level",
    "_emote_level_label",
    "_normalize_reply_frequency_level",
    "_next_reply_frequency_level",
    "_reply_frequency_label",
    "_normalize_parse_response_length",
    "_next_parse_response_length",
    "_parse_response_length_label",
    "misc_settings_keyboard",
    "misc_settings_text",
    "api_keys_keyboard",
    "api_keys_text",
    "_send_mode_title",
    "_mask_secret",
    "_language_label",
    "_language_short",
    "_stt_backend_title",
    "stt_settings_keyboard",
    "language_keyboard",
    "chat_command_bots_keyboard",
    "chat_command_bots_text",
    "chat_commands_for_bot_keyboard",
    "chat_commands_for_bot_text",
    "_format_tg_username",
    "_load_twitch_emote_tokens",
    "_build_twitch_emote_pattern",
    "twitch_emote_prompt_hints",
]
