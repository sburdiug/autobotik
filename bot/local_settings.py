"""Browser forms for profile settings, validated against the current user's choices."""

import re

from db.constants import MAX_PARSE_CHAT_MESSAGES_LIMIT, MAX_PARSE_SPEECH_WINDOW_MINUTES
from .core_defs import CHANNEL_RE, PARSE_REPLY_SENSITIVITY_LABELS, PARSE_SOURCE_PRIORITY_LABELS, USERNAME_RE, source_settings_priority


def field(name, label, value="", *, options=None, kind="text", minimum=None, maximum=None):
    return dict(name=name, label=label, value=value, options=options, kind=kind, min=minimum, max=maximum)


def form(action, section, title, *fields):
    return dict(action=action, section=section, title=title, fields=list(fields))


YES_NO = [("on", "Вкл"), ("off", "Выкл")]
SOURCE_FIELDS = {"chat_priority": "chat", "speech_priority": "speech"}
SOURCE_OPTIONS = [(str(value), label.capitalize()) for value, label in enumerate(PARSE_SOURCE_PRIORITY_LABELS)]
PARSE_FIELDS = (
    ("chat_priority", "Приоритет чата", "parse_chat_priority", SOURCE_OPTIONS),
    ("speech_priority", "Приоритет STT", "parse_speech_priority", SOURCE_OPTIONS),
    ("chat_messages_limit", "Сообщений чата", "chat_messages_limit", MAX_PARSE_CHAT_MESSAGES_LIMIT),
    ("speech_window_minutes", "Окно речи, мин", "speech_window_minutes", MAX_PARSE_SPEECH_WINDOW_MINUTES),
    ("confirm_before_send", "Подтверждение отправки", "confirm_before_send", YES_NO),
    ("reply_frequency_level", "Частота ответа", "reply_frequency_level", 5),
    ("reply_sensitivity", "Порог автоплея", "reply_sensitivity", list(PARSE_REPLY_SENSITIVITY_LABELS.items())),
    ("response_length", "Длина ответа", "response_length", [("short", "Короткий"), ("medium", "Средний"), ("long", "Длинный")]),
    ("emote_level", "Смайлы (частота и количество)", "emote_level", 5),
    ("allow_punctuation", "Разрешить ! и ?", "allow_punctuation", YES_NO),
    ("allow_links", "Разрешить ссылки", "allow_links", YES_NO),
    ("user_prompt", "Дополнительная инструкция", "user_parse_prompt", None),
)


async def settings_forms(svc, user):
    uid = user.telegram_user_id
    parse = await svc.get_parse_settings(uid, force_refresh=True)
    voice = await svc.db.ensure_user_voice_settings(uid)
    keys = await svc.ensure_primary_api_key(user, force_refresh=True)
    forms = [form("channel", "Канал", "Сменить канал", field("value", "Twitch-канал", user.target_channel))]
    for action, title, attr, choices in PARSE_FIELDS:
        value = (str(source_settings_priority(parse, SOURCE_FIELDS[action])) if action in SOURCE_FIELDS
                 else getattr(parse, attr))
        if isinstance(choices, int):
            minimum = 0 if action in {"reply_frequency_level", "emote_level"} else 1
            spec = field("value", title, value, kind="number", minimum=minimum, maximum=choices)
        elif choices is None:
            spec = field("value", title, value, kind="textarea", maximum=300)
        else:
            if isinstance(value, bool):
                value = "on" if value else "off"
            spec = field("value", title, value, options=choices)
        forms.append(form("parse." + action, "Парс", title, spec))
    forms.extend([
        form("voice.enabled", "Речь", "Запись речи", field("value", "Состояние", "on" if voice.is_enabled else "off", options=YES_NO)),
        form("voice.backend", "Речь", "Штатный STT (резерв для AutoEar)", field("value", "Модель", voice.stt_backend,
             options=[("fastwhisper", "Faster Whisper"), ("openai", "OpenAI")])),
        form("voice.retention", "Речь", "Хранение речи", field("value", "Минуты", voice.retention_minutes,
             kind="number", minimum=1, maximum=svc.ctx.voice_max_retention_minutes)),
        form("openai", "Аккаунты", "Изменить ключ OpenAI", field("value", "Новый ключ", kind="password", minimum=12)),
        form("credentials", "Аккаунты", "Добавить Twitch-аккаунт" if user.is_mod else "Заменить Twitch-аккаунт",
             field("username", "Логин Twitch"), field("token", "Новый OAuth-токен", kind="password", minimum=6)),
    ])
    modes = [("round_robin", "По очереди"), ("parallel", "Параллельно")]
    modes.extend((f"single.{k.id}", f"Один аккаунт · {k.twitch_username}") for k in keys if k.is_enabled)
    mode = f"single.{user.single_api_key_id}" if user.send_mode == "single" else user.send_mode
    forms.append(form("mode", "Аккаунты", "Режим отправки", field("value", "Режим", mode, options=modes)))
    for key in keys if user.is_mod else keys[:1]:
        group = f"Twitch · {key.twitch_username}"
        forms.append(form(f"language.{key.id}", group, "Перевод", field("value", "Язык", key.language_code,
                          options=svc.language_options_for_user(user))))
        if not user.is_mod:
            continue
        forms.extend([
            form(f"enabled.{key.id}", group, "Активность аккаунта", field("value", "Состояние", "on" if key.is_enabled else "off", options=YES_NO)),
            form(f"delete_key.{key.id}", group, "Удалить ключ"),
        ])
        if key.is_enabled:
            forms.append(form(f"command.{key.id}", group, "Сохранить команду",
                              field("trigger", "Команда !имя"), field("template", "Ответ", kind="textarea", minimum=1, maximum=1000)))
        commands = await svc.db.list_user_chat_commands_for_api_key(uid, key.id)
        for cmd in commands:
            forms.append({**form(f"delete_command.{cmd.id}", group, f"Удалить {cmd.command_trigger}"),
                          "description": cmd.response_template})
    return forms


async def apply_setting(svc, user, payload):
    if not isinstance(payload, dict):
        raise ValueError("Некорректная настройка.")
    legacy_sources = {"parse.chat_enabled": "parse.chat_priority", "parse.speech_enabled": "parse.speech_priority"}
    legacy_action = payload.get("action")
    if isinstance(legacy_action, str) and legacy_action in legacy_sources and payload.get("value") in ("on", "off"):
        value = "2" if payload["value"] == "on" else "0"
        payload = {**payload, "action": legacy_sources[legacy_action], "value": value}
    forms = await settings_forms(svc, user)
    selected = next((item for item in forms if item["action"] == payload.get("action")), None)
    if selected is None:
        raise ValueError("Настройка недоступна для этого профиля.")
    values = {}
    for spec in selected["fields"]:
        value = payload.get(spec["name"])
        if not isinstance(value, str):
            raise ValueError("Введите значение.")
        value = value.strip()
        if spec["options"] is not None and value not in dict(spec["options"]):
            raise ValueError("Выберите значение из списка.")
        if spec["kind"] == "number":
            value = int(value)
            size = value
        else:
            size = len(value)
        if (spec["min"] is not None and size < spec["min"]) or (spec["max"] is not None and size > spec["max"]):
            raise ValueError("Значение вне допустимого диапазона.")
        values[spec["name"]] = value
    action, _, suffix = selected["action"].partition(".")
    value = values.get("value")
    uid = user.telegram_user_id
    db = svc.db
    sync = False
    if action == "parse":
        if suffix in SOURCE_FIELDS:
            value = int(value)
        elif suffix != "user_prompt" and value in ("on", "off"):
            value = value == "on"
        updated = await getattr(db, f"set_user_parse_{suffix}")(uid, value)
        if updated is None:
            raise ValueError("Не удалось сохранить настройку парса.")
        svc.bot_state.cache_parse_settings(updated)
        sync = suffix in SOURCE_FIELDS
    elif action == "channel":
        channel = value.lower().lstrip("#")
        if not CHANNEL_RE.fullmatch(channel) or await svc.is_channel_blocked_for_non_mod(user, channel):
            raise ValueError("Канал недоступен или указан неверно.")
        await db.update_target_channel(uid, channel)
        if channel != user.target_channel:
            svc.bot_state.logs.stop(uid)
            await svc.cancel_pending_parse_confirms_for_user(uid)
        sync = True
    elif action == "voice":
        if suffix == "enabled":
            await db.set_user_voice_enabled(uid, value == "on")
        elif suffix == "retention":
            await db.set_user_voice_retention_minutes(uid, value, max_minutes=svc.ctx.voice_max_retention_minutes)
        else:
            if value == "openai" and not user.openapi_key:
                raise ValueError("Сначала задайте ключ OpenAI.")
            await db.set_user_voice_stt_backend(uid, value)
        sync = True
    elif action == "mode":
        mode, _, key_id = value.partition(".")
        if await svc.set_send_mode(user, mode, key_id=int(key_id) if key_id else None) is None:
            raise ValueError("Профиль недоступен.")
        return
    elif action == "openai":
        await db.update_openapi_key(uid, value)
        sync = True
    elif action == "credentials":
        name = values["username"].lower()
        if not USERNAME_RE.fullmatch(name):
            raise ValueError("Проверьте логин Twitch.")
        keys = await svc.ensure_primary_api_key(user, force_refresh=True)
        key_name = name if user.is_mod else (keys[0].key_name if keys else "primary")
        await db.upsert_api_key(uid, key_name, name, values["token"], user.is_mod, replace_credentials=not user.is_mod)
        sync = True
    elif action == "language":
        await db.update_api_key_language(uid, int(suffix), value)
    elif action == "enabled":
        await db.toggle_api_key(uid, int(suffix), enabled=value == "on")
        sync = True
    elif action == "delete_key":
        await db.delete_api_key(uid, int(suffix))
        sync = True
    elif action == "command":
        trigger = "!" + values["trigger"].lower().removeprefix("!")
        if not re.fullmatch(r"![a-zа-яё0-9_]{1,63}", trigger):
            raise ValueError("Проверьте имя команды.")
        await svc.commands.upsert_command(uid, int(suffix), trigger, values["template"], user.target_channel)
    elif action == "delete_command":
        await svc.commands.delete_command(uid, int(suffix), user.target_channel)
    if action != "parse":
        svc.bot_state.invalidate_user_cache(uid)
    if sync and uid in svc.bot_state.activated_users:
        if action in {"credentials", "enabled", "delete_key"}:
            svc.bot_state.mod_round_robin_index.pop(uid, None)
        await svc.sync_runtime_clients(await db.get_user(uid))
