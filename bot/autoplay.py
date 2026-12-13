from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import secrets
from time import perf_counter
from typing import TYPE_CHECKING, Any

from aiogram.exceptions import TelegramAPIError

from .core_defs import _normalize_reply_frequency_level
from .decision_trace import trace_for_context
from .services.parse_memory import auto_reply_decision, auto_send_wait_seconds, context_already_answered
from ml.action_policy import ACTIONS
from ml.reply_scoring import BATCH_TRAFFIC_SAMPLE, batch_delay
from ml.window_analysis import addressed_logins

if TYPE_CHECKING:
    from bot.services import BotServices
    from bot.services.parse_service import ParseContext
    from db import UserRecord

LOGGER = logging.getLogger(__name__)
PREFERENCE_FILE = Path(__file__).resolve().parents[1] / "ml_artifacts" / "action_preferences.jsonl"
REJECTION_FILE = Path(__file__).resolve().parents[1] / "logs" / "autoplay_rejections.jsonl"
AUTOPLAY_DRAFT_SOURCES = {"autoplay", "autoplay_browser"}


def _has_enabled_source(sources, settings) -> bool:
    return (("chat" in sources and settings.parse_chat_enabled)
            or ("speech" in sources and settings.parse_speech_enabled))


@dataclass
class _Session:
    channel: str = ""
    bot_login: str = ""
    mode: str = "dry_run"
    running: bool = True
    action: str = "wait"
    reason: str = "Ожидаю первое окно."
    checked_at: str = ""
    eligible: int = 0
    checks: int = 0
    focus: str = ""
    unanswered_window: int = 0
    policy_action: str = ""
    sample_id: str = ""
    features: dict = field(default_factory=dict)
    simulated: list[dict[str, Any]] = field(default_factory=list)
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    sources: set[str] = field(default_factory=set)
    preferred_ids: set[str] = field(default_factory=set)
    urgent: asyncio.Event = field(default_factory=asyncio.Event)
    queued_at: float = 0
    arrivals: deque[float] = field(default_factory=lambda: deque(maxlen=BATCH_TRAFFIC_SAMPLE))
    batch_span: float | None = None
    cooldown_until: float = 0.0
    deferred_focus_id: str = ""
    attempted: dict[str, frozenset[str]] = field(default_factory=dict)
    generation: asyncio.Task | None = None
    draft_token: str = ""
    draft_context: ParseContext | None = None
    draft_followup_id: str = ""
    sending: bool = False

    def take_pending(self) -> tuple[set[str], float, set[str]]:
        sources, queued_at, preferred = self.sources, self.queued_at, self.preferred_ids
        self.wake.clear()
        self.sources = set()
        self.preferred_ids = set()
        self.urgent.clear()
        self.queued_at = 0
        self.batch_span = None
        return sources, queued_at, preferred


class DryAutoplay:
    """Evaluate profile windows on input changes, with dry and active delivery modes."""

    def __init__(self, svc: BotServices, interval_seconds: float | None = None, *, bot=None, viewer_count=None) -> None:
        self._svc = svc
        self._interval = interval_seconds
        self._bot = bot
        self._viewer_count = viewer_count
        self._sessions: dict[int, _Session] = {}
        self._tasks: dict[int, asyncio.Task] = {}
        self._claims: dict[tuple[str, str, str], tuple[int, float]] = {}

    def status(self, user_id: int) -> dict[str, Any]:
        session = self._sessions.get(user_id) or _Session(running=False, reason="Автоплей выключен.")
        return {key: getattr(session, key) for key in (
            "running", "mode", "action", "reason", "checked_at", "eligible", "checks", "focus",
            "policy_action", "sample_id", "unanswered_window",
        )}

    def traces(self) -> list[dict]:
        state = self._svc.bot_state
        traces = []
        for uid in state.activated_users:
            trace = state.analysis_traces.get(uid)
            session = self._sessions.get(uid)
            channel = session.channel if session and session.running else state.live_profile_channels.get(uid)
            if trace is None and channel:
                trace = {"profile_id": str(uid), "channel": channel,
                         "event_rows": [], "action": "wait", "reason": "Ожидаю анализ окна."}
            if trace is None:
                continue
            known = {row["id"] for row in trace["event_rows"]}
            arrived = [dict(row, in_window=False, excluded_reason="После снимка анализа")
                       for row in state.channel_events.get(trace["channel"], ()) if row["id"] not in known]
            traces.append({**trace, "event_rows": [*trace["event_rows"], *arrived]})
            generation = state.generation_traces.get(uid)
            if generation is not None and generation is not trace and generation["channel"] == trace["channel"]:
                traces.append({**generation, "profile_id": f"{uid} · последний черновик", "owner_profile_id": str(uid)})
        return traces

    def notify(self, channel: str, source: str, text: str, *, addressed_id: str = "", reply_parent_login: str = "") -> None:
        recipients = addressed_logins(text, reply_parent_login) if source == "chat" else set()
        profile_logins = self._svc.bot_state.profile_bot_logins
        arrived = perf_counter()
        for uid, session in self._sessions.items():
            if session.running and session.channel == channel:
                session.sources.add(source)
                addressed = not recipients.isdisjoint(profile_logins.get(uid) or {session.bot_login})
                if addressed:
                    session.urgent.set()
                if addressed and addressed_id and len(session.preferred_ids) < 200:
                    session.preferred_ids.add(addressed_id)
                session.arrivals.append(arrived)
                if not session.queued_at:
                    session.queued_at = arrived
                    session.batch_span = (arrived - session.arrivals[0]
                                          if len(session.arrivals) == BATCH_TRAFFIC_SAMPLE else None)
                session.wake.set()

    def record_preference(self, user_id: int, sample_id: str, preferred: str, rejected: str) -> None:
        session = self._sessions.get(user_id)
        if not session or not sample_id or sample_id != session.sample_id:
            raise ValueError("Окно уже сменилось или оценка сохранена.")
        if preferred not in ACTIONS or rejected not in ACTIONS or preferred == rejected:
            raise ValueError("Выбери два разных действия.")
        row = dict(session.features, preferred=preferred, rejected=rejected)
        PREFERENCE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with PREFERENCE_FILE.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        session.sample_id = ""

    async def start(self, user: UserRecord, *, active: bool = False) -> None:
        uid = user.telegram_user_id
        mode = "active" if active else "dry_run"
        if uid in self._tasks:
            if self._sessions[uid].mode == mode:
                return
            await self.stop(uid)
        session = self._sessions[uid] = _Session(channel=user.target_channel, bot_login=user.twitch_username.casefold(), mode=mode)
        self._tasks[uid] = asyncio.create_task(self._run(user, session), name=f"autoplay-{uid}")

    def _discard_draft(self, session: _Session) -> None:
        if session.draft_token:
            self._svc.bot_state.pending_parse_confirms.pop(session.draft_token, None)
            session.draft_token = ""
        session.draft_context = None
        session.draft_followup_id = ""
        if not session.sending and session.generation is not None and not session.generation.done():
            session.generation.cancel()

    async def stop(self, user_id: int) -> bool:
        task = self._tasks.pop(user_id, None)
        if task is None:
            return False
        session = self._sessions[user_id]
        session.running = False
        task.cancel()
        self._discard_draft(session)
        await asyncio.gather(task, *([session.generation] if session.generation else []), return_exceptions=True)
        session.reason = "Автоплей остановлен."
        return True

    async def close(self) -> None:
        await asyncio.gather(*(self.stop(user_id) for user_id in tuple(self._tasks)))

    async def channel_changed(self, user_id: int, channel: str) -> None:
        trace = self._svc.bot_state.analysis_traces.get(user_id)
        if trace is not None and trace["channel"] != channel:
            self._svc.bot_state.analysis_traces.pop(user_id, None)
            self._svc.bot_state.generation_traces.pop(user_id, None)
        session = self._sessions.get(user_id)
        if session is not None and session.channel != channel:
            await self.stop(user_id)

    def clear_context(self, user_id: int) -> None:
        self._svc.bot_state.analysis_traces.pop(user_id, None)
        self._svc.bot_state.generation_traces.pop(user_id, None)
        previous = self._sessions.get(user_id)
        if previous is not None:
            self._discard_draft(previous)
            if user_id in self._tasks:
                previous.wake.clear()
                previous.urgent.clear()
                self._sessions[user_id] = _Session(channel=previous.channel, bot_login=previous.bot_login,
                                                   mode=previous.mode, wake=previous.wake, urgent=previous.urgent,
                                                   reason="Ожидаю новое окно после очистки.")
            else:
                self._sessions.pop(user_id, None)

    async def _run(self, user: UserRecord, session: _Session) -> None:
        uid, channel = user.telegram_user_id, user.target_channel
        try:
            first = session.mode == "dry_run"
            while uid in self._svc.bot_state.activated_users:
                session = self._sessions[uid]
                timed = False
                if not first:
                    timeout = self._interval or None
                    if timeout is None and session.cooldown_until:
                        timeout = max(0.0, session.cooldown_until - perf_counter())
                    try:
                        await asyncio.wait_for(session.wake.wait(), timeout=timeout)
                    except TimeoutError:
                        timed = True
                    if timed and self._sessions[uid] is not session:
                        continue
                    session = self._sessions[uid]
                    if not timed and session.queued_at and not session.urgent.is_set():
                        shared_profiles = sum(item.running and item.channel == channel for item in self._sessions.values())
                        remaining = session.queued_at + batch_delay(shared_profiles, session.batch_span) - perf_counter()
                        if remaining > 0:
                            with suppress(TimeoutError):
                                await asyncio.wait_for(session.urgent.wait(), timeout=remaining)
                        session = self._sessions[uid]
                initial = first
                first = False
                sources, queued_at, preferred = session.take_pending()
                current = await self._svc.db.get_user(uid)
                if not current or current.target_channel != channel:
                    session.reason = "Канал изменился. Запусти автоплей заново."
                    return
                if await self._svc.is_channel_blocked_for_non_mod(current, channel):
                    session.reason = "Канал заблокирован."
                    return
                try:
                    settings = await self._svc.get_parse_settings(uid) if sources else None
                    if (sources and not timed and not initial and settings is not None
                            and not _has_enabled_source(sources, settings)):
                        continue
                    if session.deferred_focus_id:
                        preferred.add(session.deferred_focus_id)
                    session.cooldown_until = 0.0
                    session.deferred_focus_id = ""
                    trace = await self._check_window(current, session, queued_at=queued_at, preferred=preferred)
                    if trace is not None:
                        await self._svc.bot_state.logs.write_decision(uid, channel, trace, transition=True)
                except Exception:
                    LOGGER.exception("Autoplay analysis failed for profile %s", uid)
                    session.sample_id = session.focus = session.policy_action = ""
                    session.action, session.reason = "wait", "Ошибка анализа. Жду следующее событие."
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Autoplay stopped for profile %s", uid)
            session.reason = "Автоплей остановлен из-за ошибки."
        finally:
            session.running = False
            if self._tasks.get(uid) is asyncio.current_task():
                self._sessions[uid].running = False
                self._discard_draft(self._sessions[uid])
                self._tasks.pop(uid)

    async def _check_window(self, user: UserRecord, session: _Session, *, queued_at: float,
                            preferred: set[str]) -> dict | None:
        started = perf_counter()
        state = self._svc.bot_state
        uid = user.telegram_user_id
        history = await self._svc.db.list_recent_parse_replies(uid, user.target_channel)
        history = sorted([*history, *session.simulated], key=lambda row: row["sent_at"], reverse=True)
        attempted_causes = session.attempted.copy()

        def reply_available(topic, focus, score):
            attempted = attempted_causes.get(score.cause_id)
            return (not context_already_answered(history, topic, focus)
                    and (attempted is None or any(part["event_id"] not in attempted for part in score.parts)))

        viewers = self._viewer_count(user.target_channel) if self._viewer_count else None
        pending_draft = generating_draft = False
        # shortcut: one refresh per decision, revisit if later replies still regularly miss the draft cutoff.
        for attempt in range(2):
            context = await self._svc.parse.collect_context(
                user, preferred_event_ids=preferred, autoplay=True, viewer_count=viewers, reply_available=reply_available,
            )
            if self._sessions.get(uid) is not session or uid not in state.activated_users:
                return
            analysis = context.analysis
            score = analysis.reply_score
            frequency = _normalize_reply_frequency_level(context.settings.reply_frequency_level)
            if self._interval is not None:
                action, reason = auto_reply_decision(analysis, history, frequency)
            elif analysis.action in {"wait", "skip"}:
                action, reason = analysis.action, analysis.action_reason
            elif context_already_answered(history, analysis.topic, analysis.focus):
                action, reason = "skip", "На этот повод уже ответил бот."
            elif not score.ready:
                action, reason = "wait", f"Баллы ветки {score.score:.2f} / {score.threshold:.2f}"
            elif (pause := auto_send_wait_seconds(history, frequency)) > 0:
                session.cooldown_until = perf_counter() + pause
                if analysis.policy_inputs.get("direct"):
                    session.deferred_focus_id = analysis.focus_event_id
                action, reason = "wait", f"До следующей реплики {pause} с."
            else:
                action, reason = "respond", analysis.action_reason

            if action != "respond" or session.mode == "dry_run":
                break
            state.cleanup_pending_parse_confirms()
            pending_draft = session.draft_token in state.pending_parse_confirms
            generating_draft = session.generation is not None and not session.generation.done()
            if attempt or pending_draft or generating_draft or not _has_enabled_source(session.sources, context.settings):
                break
            _, _, new_preferred = session.take_pending()
            preferred = preferred | new_preferred

        now = datetime.now(timezone.utc)
        session.checked_at = now.isoformat(timespec="seconds")
        session.checks += attempt + 1
        session.unanswered_window = context.unanswered_window
        session.action, session.reason = action, reason
        session.focus, session.policy_action, session.features = analysis.focus, analysis.action, analysis.policy_inputs
        open_for_reply = session.features and not (session.features["thread_answered"] or session.features["addressed_elsewhere"])
        session.sample_id = secrets.token_urlsafe(12) if open_for_reply else ""
        trace = state.analysis_traces.get(uid)
        if trace is not None and trace.get("context_id") != id(context):
            trace = None
        if trace is not None:
            trace.update(action=session.action, reason=session.reason, mode=session.mode,
                         analysis_ms=round((perf_counter() - started) * 1000, 2),
                         queue_ms=round((started - queued_at) * 1000, 2) if queued_at else 0)
        if session.action != "respond":
            if trace is not None:
                trace["generation_reason"] = "Подготовка черновика пропущена."
            return trace
        if session.mode == "dry_run":
            if trace is not None:
                trace["generation_reason"] = "Режим наблюдения. Ответ учтён как пробный."
            session.eligible += 1
            session.simulated.append({"topic": analysis.topic, "focus": analysis.focus, "sent_at": now})
            session.simulated = session.simulated[-12:]
            return trace
        if pending_draft or generating_draft:
            if (session.draft_context is not None and score.cause_id != session.draft_context.analysis.reply_score.cause_id
                    and reply_available(analysis.topic, analysis.focus, score)):
                session.draft_followup_id = analysis.focus_event_id
            if trace is not None:
                trace["generation_reason"] = ("Предыдущий черновик ждёт подтверждения." if pending_draft
                                              else "Предыдущий черновик ещё готовится.")
            return trace
        evidence = frozenset(part["event_id"] for part in score.parts)
        attempted = session.attempted.get(score.cause_id, frozenset())
        if score.cause_id in session.attempted and evidence <= attempted:
            session.action, session.reason = "skip", "Этот повод уже проверен."
            if trace is not None:
                trace.update(action=session.action, reason=session.reason,
                             generation_reason="Подготовка черновика пропущена.")
            return trace
        claim = (context.channel, context.bot_login, score.cause_id)
        timestamp = now.timestamp()
        self._claims = {key: owner for key, owner in self._claims.items() if owner[1] > timestamp}
        owner = self._claims.get(claim)
        if owner is not None and owner[0] != uid:
            session.action, session.reason = "skip", "Аккаунт уже обрабатывает этот повод."
            if trace is not None:
                trace.update(action=session.action, reason=session.reason,
                             generation_reason="Подготовка черновика пропущена.")
            return trace
        self._claims[claim] = (uid, timestamp + 90)
        session.attempted[score.cause_id] = attempted | evidence
        if len(session.attempted) > 64:
            session.attempted.pop(next(iter(session.attempted)))
        session.eligible += 1
        session.draft_context = context
        session.draft_followup_id = ""
        session.generation = asyncio.create_task(self._deliver(user, context, session, trace))
        return trace

    def browser_draft(self, user_id: int) -> dict | None:
        session = self._sessions.get(user_id)
        if session is None:
            return None
        state = self._svc.bot_state
        pending = state.pending_parse_confirms.get(session.draft_token)
        if pending and pending.get("source") in AUTOPLAY_DRAFT_SOURCES and not state.is_pending_parse_confirm_stale(pending):
            return {"draft_token": session.draft_token, "text": pending["result"]["ai_text"]}
        return None

    def replace_browser_draft(self, user_id: int, old_token: str, new_token: str) -> bool:
        session = self._sessions.get(user_id)
        if not session or session.draft_token != old_token:
            return False
        session.draft_token = new_token
        return True

    async def close_telegram_preview(self, pending: dict, status: str) -> None:
        if self._bot is None or pending["source"] != "autoplay":
            return
        from .handlers.parse import _parse_summary

        try:
            async with asyncio.timeout(2):
                await self._bot.edit_message_text(
                    f"{_parse_summary(pending['result'])}\n\n{status}",
                    chat_id=pending["chat_id"], message_id=pending["message_id"],
                )
        except (TelegramAPIError, TimeoutError):
            LOGGER.warning("Could not close Telegram autoplay preview for profile %s", pending["user_id"])

    async def rejected(self, user_id: int, context) -> None:
        session = self._sessions.get(user_id)
        if session is not None:
            session.action, session.reason = "skip", "Черновик отклонён пользователем."
        await self.record_delivery(user_id, context, "rejected")
        row = dict(profile_id=user_id, channel=context.channel, bot_login=context.bot_login,
                   cause_id=context.analysis.reply_score.cause_id, at=datetime.now(timezone.utc).isoformat())
        try:
            await asyncio.to_thread(self._write_rejection, row)
        except OSError:
            LOGGER.exception("Could not save autoplay rejection for profile %s", user_id)

    async def record_delivery(self, user_id: int, context, status: str) -> None:
        state = self._svc.bot_state
        trace = trace_for_context(state, user_id, context)
        if trace is not None:
            trace["delivery"] = status
            await state.logs.write_decision(user_id, context.channel, trace)
        if session := self._sessions.get(user_id):
            self._finish_draft(user_id, session, context)

    def _finish_draft(self, user_id: int, session: _Session, context: ParseContext) -> None:
        if (self._sessions.get(user_id) is not session or not session.running or session.draft_context is not context
                or session.draft_token in self._svc.bot_state.pending_parse_confirms):
            return
        session.draft_token = ""
        session.draft_context = None
        followup, session.draft_followup_id = session.draft_followup_id, ""
        if not followup:
            return

        def resume(_task=None):
            if self._sessions.get(user_id) is session and session.running:
                session.preferred_ids.add(followup)
                session.wake.set()

        if session.generation is not None and not session.generation.done():
            session.generation.add_done_callback(resume)
        else:
            resume()

    @staticmethod
    def _write_rejection(row: dict) -> None:
        REJECTION_FILE.parent.mkdir(parents=True, exist_ok=True)
        with REJECTION_FILE.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    async def _deliver(self, user, context, session: _Session, trace) -> None:
        state = self._svc.bot_state
        uid = user.telegram_user_id
        try:
            started = perf_counter()
            if trace is not None:
                state.generation_traces[uid] = trace
            result = await self._svc.run_parse_for_user(user, context=context)
            if trace is not None:
                trace["generation_ms"] = round((perf_counter() - started) * 1000, 2)
            current = await self._svc.db.get_user(uid)
            if (not result["ai_text"] or self._sessions.get(uid) is not session or not session.running
                    or not current or uid not in state.activated_users or current.target_channel != context.channel
                    or state.context_versions.get((uid, context.channel), 0) != context.version
                    or await self._svc.is_channel_blocked_for_non_mod(current, context.channel)):
                return
            settings = await self._svc.get_parse_settings(uid)
            if (settings is None or self._sessions.get(uid) is not session or not session.running
                    or state.context_versions.get((uid, context.channel), 0) != context.version):
                return
            if settings.confirm_before_send or context.settings.confirm_before_send:
                token = state.create_parse_confirm_token()
                pending = {"source": "autoplay_browser", "user_id": uid, "channel": context.channel,
                           "drafts": (result["ai_text"],),
                           "result": result, "created_ts": datetime.now(timezone.utc).timestamp()}
                session.draft_token = token
                state.pending_parse_confirms[token] = pending
                session.reason = "Черновик ждёт подтверждения."
                if trace is not None:
                    trace["delivery"] = "awaiting_confirmation"
                if self._bot is not None:
                    from .handlers.parse import _parse_summary, autoplay_confirm_keyboard

                    try:
                        message = await self._bot.send_message(
                            uid, _parse_summary(result), reply_markup=autoplay_confirm_keyboard(token),
                        )
                    except TelegramAPIError:
                        LOGGER.warning("Autoplay preview available in browser only for profile %s", uid)
                        return
                    pending.update(source="autoplay", chat_id=message.chat.id, message_id=message.message_id)
                    if token not in state.pending_parse_confirms:
                        await self.close_telegram_preview(pending, "Черновик закрыт.")
            else:
                with state.parse_operation(uid) as available:
                    if available:
                        session.sending = True
                        try:
                            session.reason = await self._svc.parse.send_reply(current, context, result["ai_text"],
                                                                              automatic=True, timed=True)
                        finally:
                            session.sending = False
                    else:
                        session.reason = "Отправка отложена: выполняется ручной парс."
                if trace is not None:
                    trace["delivery"] = session.reason
        except asyncio.CancelledError:
            if trace is not None:
                trace["generation_reason"] = "Подготовка черновика отменена."
            raise
        except Exception:
            LOGGER.exception("Autoplay delivery failed for profile %s", uid)
            session.reason = "Ошибка подготовки или отправки черновика."
            if trace is not None:
                trace["generation_reason"] = session.reason
        finally:
            try:
                if trace is not None:
                    await state.logs.write_decision(uid, context.channel, trace)
            finally:
                self._finish_draft(uid, session, context)
