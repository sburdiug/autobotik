from collections import deque
from dataclasses import asdict
from datetime import timedelta

from ml.window_analysis import ANALYSIS_VERSION, event_id

from .core_defs import source_settings_priority


def trace_for_context(state, profile_id: int, context) -> dict | None:
    for traces in (state.analysis_traces, state.generation_traces):
        trace = traces.get(profile_id)
        if trace is not None and trace.get("context_id") == id(context):
            return trace
    return None


def previous_score(snapshot: dict | None, current: dict) -> dict | None:
    if not snapshot or not current["cause_id"]:
        return None
    before = snapshot.get("analysis", {}).get("reply_score", {})
    if not before.get("cause_id"):
        return None
    result = {
        "score": before["score"], "threshold": before["threshold"],
        "same_cause": before["cause_id"] == current["cause_id"], "parts": before["parts"],
    }
    if not result["same_cause"]:
        return result

    old_parts = {(part["event_id"], part["kind"]): part for part in before["parts"]}
    new_parts = {(part["event_id"], part["kind"]): part for part in current["parts"]}
    previous_events = {row["id"]: row for row in snapshot.get("event_rows", ())}
    changes = []
    for key in new_parts | old_parts:
        event_id, _ = key
        old, new = old_parts.get(key), new_parts.get(key)
        if old is not None and new is not None and (old["kind"], old["value"]) == (new["kind"], new["value"]):
            continue
        change = {"event_id": event_id, "before": old, "after": new}
        event = previous_events.get(event_id)
        if event is not None and new is None:
            change["previous_event"] = {
                "source": event["source"], "sender": event.get("sender"), "text": (event.get("text") or "")[:130],
            }
        changes.append(change)
    result["changes"] = changes
    return result


def event_row(row: dict, source: str) -> dict:
    appeared = row.get("created_at")
    occurred = row.get("segment_ended_at") if source == "speech" else appeared
    result = {
        "id": event_id(row, source),
        "source": source,
        "text": row.get("message_text") if source == "chat" else row.get("transcript"),
        "sender": row.get("sender"),
        "occurred_at": occurred.isoformat() if occurred else None,
        "available_at": appeared.isoformat() if appeared else None,
    }
    if source == "speech":
        began = row.get("segment_started_at")
        result.update(started_at=began.isoformat() if began else result["occurred_at"],
                      speaker=row.get("speaker_label"), coverage=row.get("speaker_coverage"))
    return result


def remember_analysis(state, user, context, chat_rows, speech_rows, excluded_senders, observed,
                      reference_time, analysis_method, embeddings_used, *, focus_ranking) -> None:
    reset_at = state.context_reset_times.get((user.telegram_user_id, context.channel), "")
    speech_cutoff = (reference_time - timedelta(minutes=context.settings.speech_window_minutes)).isoformat()
    rows = {}
    for row in observed:
        chat = row["source"] == "chat"
        started = row.get("started_at") or row["occurred_at"]
        if not (context.settings.parse_chat_enabled if chat else context.settings.parse_speech_enabled):
            reason = "Чат выключен" if chat else "STT выключена"
        elif started and started < reset_at:
            reason = "До сброса контекста"
        elif not chat and row["occurred_at"] and row["occurred_at"] < speech_cutoff:
            reason = "За пределами окна речи"
        elif chat and len(chat_rows) >= context.settings.chat_messages_limit:
            reason = "За пределами лимита сообщений"
        else:
            reason = "Не вошло в выборку источника"
        rows[row["id"]] = dict(row, in_window=False, excluded_reason=reason)
    for row in chat_rows:
        event = event_row(row, "chat")
        excluded = row["sender"].strip().lower() in excluded_senders
        rows[event["id"]] = dict(event, in_window=not excluded,
                                 excluded_reason="Сообщение аккаунта бота" if excluded else "",
                                 branch_context=bool(row.get("branch_context")))
    for row in speech_rows:
        event = event_row(row, "speech")
        rows[event["id"]] = dict(event, in_window=True, excluded_reason="")
    analysis = context.analysis
    score = analysis.reply_score
    serialized = asdict(analysis)
    profile_id = user.telegram_user_id
    previous = state.analysis_traces.get(profile_id)
    if previous and (previous["channel"] != context.channel or previous["bot_login"] != context.bot_login
                     or previous.get("context_version") != context.version):
        previous = None
    state.analysis_traces[profile_id] = {
        "context_id": id(context), "profile_id": str(profile_id),
        "context_version": context.version,
        "analysis_version": ANALYSIS_VERSION,
        "channel": context.channel, "bot_login": context.bot_login,
        "checked_at": reference_time.isoformat(),
        "event_rows": sorted(rows.values(), key=lambda row: (row["occurred_at"] or "", row["id"])),
        "analysis": serialized, "score": score.score, "threshold": score.threshold,
        "focus_ranking": focus_ranking,
        "previous_score": previous_score(previous, serialized["reply_score"]),
        "action": analysis.action, "reason": analysis.action_reason,
        "settings": {
            "window_mode": "bot", "chat_limit": context.settings.chat_messages_limit,
            "speech_seconds": context.settings.speech_window_minutes * 60,
            "chat_enabled": context.settings.parse_chat_enabled, "speech_enabled": context.settings.parse_speech_enabled,
            "chat_priority": source_settings_priority(context.settings, "chat"),
            "speech_priority": source_settings_priority(context.settings, "speech"),
            "channel_emotes": list(context.channel_emotes), "allow_emote_wave": context.settings.emote_level > 0,
            "unanswered_window": context.unanswered_window,
            "analysis_method": analysis_method, "timing_mode": score.mode, "embeddings_used": embeddings_used,
        },
    }


def remember_event(state, channel: str, row: dict, source: str) -> None:
    events = state.channel_events.setdefault(channel, deque(maxlen=240))
    events.append(event_row(row, source))
