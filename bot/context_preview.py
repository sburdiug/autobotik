import asyncio
from datetime import datetime, timezone

from voice_autoear import speaker_description


async def _load_context(svc, user, *, compact: bool) -> tuple[str, list[tuple[datetime, str, str]]] | None:
    settings = await svc.get_parse_settings(user.telegram_user_id)
    if settings is None:
        return None
    channel = user.target_channel
    async with asyncio.TaskGroup() as jobs:
        if settings.parse_chat_enabled:
            messages = jobs.create_task(svc.db.get_last_messages(channel=channel, limit=settings.chat_messages_limit,
                                                                user_id=user.telegram_user_id))
            excluded = jobs.create_task(svc.parse.excluded_bot_senders(user))
        if settings.parse_speech_enabled:
            audio = jobs.create_task(svc.db.get_voice_segments_for_window(
                channel=channel, speech_window_minutes=settings.speech_window_minutes,
                max_rows=3 if compact else 2000, user_id=user.telegram_user_id))
    entries = []
    if settings.parse_chat_enabled:
        visible = [row for row in messages.result() if row["sender"].strip().lower() not in excluded.result()]
        entries.extend((row["created_at"], row["sender"][:28] if compact else row["sender"], row["message_text"])
                       for row in (visible[:5] if compact else visible))
    if settings.parse_speech_enabled:
        for row in audio.result():
            label = row.get("speaker_label")
            source = "AutoEar · " + speaker_description(label) if label else "STT"
            entries.append((row["segment_ended_at"], source, row["transcript"]))

    status = (svc.ctx.voice_manager.backend_status(channel)
              if settings.parse_speech_enabled else "Речь выключена в парсе")
    return status, sorted(entries, key=lambda entry: entry[0], reverse=True)


async def context_preview(svc, user) -> str:
    context = await _load_context(svc, user, compact=True)
    if context is None:
        return "Настройки парса недоступны."
    status, entries = context
    lines = [f"Контекст #{user.target_channel} · UTC", status]
    for stamp, source, body in entries:
        text = " ".join(body.split())
        lines.append(f"{stamp.astimezone(timezone.utc):%H:%M:%S}  {source} · {text[:110]}{'…' if len(text) > 110 else ''}")
    if not entries:
        lines.append("Пока нет реплик в выбранном окне.")
    return "\n".join(lines)


async def recent_voice_preview(svc, user) -> str:
    channel = user.target_channel
    rows = await svc.db.get_last_voice_segments(channel, limit=10, user_id=user.telegram_user_id)
    if not rows:
        return "Пока нет транскриптов для этого канала."
    lines = [f"Речь #{channel} · UTC", svc.ctx.voice_manager.backend_status(channel)]
    for row in reversed(rows):
        stamp = row["created_at"].astimezone(timezone.utc)
        language = (row.get("language") or "").strip() or "—"
        speaker = speaker_description(row.get("speaker_label"))
        coverage = row.get("speaker_coverage")
        if coverage is not None:
            speaker += f" · {coverage:.0%} речи"
        text = " ".join(row["transcript"].split())
        lines.append(f"{stamp:%H:%M:%S}  {speaker} ({language}) · {text[:130]}{'…' if len(text) > 130 else ''}")
    return "\n".join(lines)


async def context_markdown(svc, user) -> str | None:
    context = await _load_context(svc, user, compact=False)
    if context is None:
        return None
    status, entries = context
    lines = [f"# Контекст #{user.target_channel}", "", f"Время UTC · {status}", ""]
    if entries:
        # A timestamp starts every line, so Twitch text cannot close the code block.
        lines.append("```text")
        for stamp, source, body in reversed(entries):
            line = " ".join(f"{source} · {body}".split())
            lines.append(f"{stamp.astimezone(timezone.utc):%Y-%m-%d %H:%M:%S}  {line}")
        lines.append("```")
    else:
        lines.append("Пока нет реплик в выбранном окне.")
    return "\n".join(lines) + "\n"
