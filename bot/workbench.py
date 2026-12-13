"""Loopback workbench for replay, live diagnostics, and manual review."""

import asyncio
from bisect import bisect_right
from collections import OrderedDict
from datetime import datetime, timedelta
from hashlib import sha256
import json
from math import isfinite
from operator import attrgetter
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from aiohttp import web

from db.constants import (
    DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
    DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
    MAX_PARSE_CHAT_MESSAGES_LIMIT,
    MAX_PARSE_SPEECH_WINDOW_MINUTES,
    MAX_PARSE_SOURCE_PRIORITY,
    MIN_PARSE_CHAT_MESSAGES_LIMIT,
    MIN_PARSE_SPEECH_WINDOW_MINUTES,
)
from ml.action_policy import ACTIONS
from ml.replay import read_recordings, replay_window
from ml.window_embeddings import LocalWindowEncoder

from .decision_trace import previous_score
from .workbench_branches import branch_candidates, branch_components, branch_member_keys, branch_scope, match_branches


_ROOT = Path(__file__).resolve().parents[1]
_BODY_LIMIT = 12 * 1024 * 1024
_LOGIN = re.compile(r"[a-zA-Z0-9_]{0,25}")
_QUEUES = ("open", "deferred", "closed")
_CHAT_LIMITS = (MIN_PARSE_CHAT_MESSAGES_LIMIT, DEFAULT_PARSE_CHAT_MESSAGES_LIMIT, MAX_PARSE_CHAT_MESSAGES_LIMIT)
_SPEECH_LIMITS = tuple(minutes * 60 for minutes in (
    MIN_PARSE_SPEECH_WINDOW_MINUTES, DEFAULT_PARSE_SPEECH_WINDOW_MINUTES, MAX_PARSE_SPEECH_WINDOW_MINUTES,
))


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _digest(value):
    return sha256(_encoded(value).encode()).hexdigest()


def _decision_time(value):
    if not isinstance(value, str):
        raise ValueError("ожидается время решения в UTC")
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("ожидается время решения в UTC")
    return stamp


def _objects(value):
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("ожидается список объектов")
    return value


def _text_fields(row, fields, *, optional=False):
    return all(isinstance(row.get(field), str) or optional and row.get(field) is None for field in fields)


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _validate_decision(snapshot):
    if (not _text_fields(snapshot, ("profile_id", "channel", "bot_login", "action", "reason"))
            or not 1 <= len(snapshot["profile_id"]) <= 50
            or not all(_LOGIN.fullmatch(snapshot[key]) for key in ("channel", "bot_login"))
            or not _text_fields(snapshot, ("generation_reason", "generation_started_at", "delivery"), optional=True)
            or type(snapshot.get("context_version")) is not int
            or type(snapshot.get("analysis_version")) is not int
            or any(snapshot.get(key) is not None and not isinstance(snapshot[key], dict)
                   for key in ("generation_input", "llm_input"))
            or not all(_finite(snapshot.get(key)) for key in ("score", "threshold"))):
        raise ValueError("некорректные поля решения")
    settings = snapshot.get("settings")
    if (not isinstance(settings, dict)
            or not _text_fields(settings, ("window_mode", "analysis_method", "timing_mode"))
            or any(settings.get(key) is not None and type(settings[key]) is not int for key in (
                "window_seconds", "chat_limit", "speech_seconds", "chat_priority", "speech_priority", "unanswered_window",
            ))):
        raise ValueError("некорректные настройки окна")
    analysis = snapshot.get("analysis")
    if (not isinstance(analysis, dict) or not _text_fields(analysis, ("focus", "focus_event_id"))
            or not isinstance(analysis.get("policy_inputs"), dict)):
        raise ValueError("некорректный анализ решения")
    score = analysis.get("reply_score")
    if (not isinstance(score, dict) or not all(_finite(score.get(key)) for key in ("score", "threshold"))
            or any(not _text_fields(part, ("event_id", "kind")) or not _finite(part.get("value"))
                   for part in _objects(score.get("parts")))):
        raise ValueError("некорректные баллы реплик")
    if any(not _text_fields(edge, ("child_event_id", "parent_event_id"))
           for edge in _objects(analysis.get("thread_edges"))):
        raise ValueError("некорректные связи реплик")
    for event_ids in (analysis.get("evidence_event_ids"), snapshot.get("llm_event_ids", [])):
        if not isinstance(event_ids, list) or not all(isinstance(item, str) for item in event_ids):
            raise ValueError("некорректные идентификаторы реплик")
    for event in _objects(snapshot.get("event_rows")):
        if (not _text_fields(event, ("id", "source")) or not event["id"]
                or type(event.get("in_window")) is not bool
                or not _text_fields(event, ("text", "sender", "speaker", "occurred_at", "available_at", "excluded_reason"),
                                    optional=True)
                or event.get("coverage") is not None and not _finite(event["coverage"])):
            raise ValueError("некорректная реплика в окне")
    for candidate in _objects(snapshot.get("focus_ranking", [])):
        if (not _text_fields(candidate, ("event_id",))
                or not all(_finite(candidate.get(key)) for key in ("score", "freshness", "cross_source"))):
            raise ValueError("некорректные кандидаты в опорные реплики")
    attempts = snapshot.get("llm_attempt_ms", [])
    if not isinstance(attempts, list) or not all(_finite(value) for value in attempts):
        raise ValueError("некорректное время запросов")
    for usage in _objects(snapshot.get("llm_usage", [])):
        if any(usage.get(key) is not None and (type(usage[key]) is not int or usage[key] < 0)
               for key in ("input_tokens", "output_tokens", "total_tokens")):
            raise ValueError("некорректное число токенов")


def _read_decisions(files):
    decisions = {}
    for name, body in files:
        for line_number, line in enumerate(body.lstrip("\ufeff").split("\n"), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("source") != "decision" or not isinstance(row.get("snapshot"), dict):
                    raise ValueError("ожидается запись решения со снимком")
                snapshot = row["snapshot"]
                stamp = _decision_time(row.get("timestamp"))
                if stamp != _decision_time(snapshot.get("checked_at")):
                    raise ValueError("время записи и решения различается")
                _validate_decision(snapshot)
                identity = (stamp, snapshot["profile_id"], snapshot["channel"], snapshot["bot_login"],
                            snapshot["context_version"])
                for field in ("context_id", "previous_score", "snapshot_id", "recording_id", "replay_cursor"):
                    snapshot.pop(field, None)
                snapshot["archived_decision"] = True
                # Reject values that cannot be served as standard UTF-8 JSON.
                _encoded(snapshot).encode()
                decisions[identity] = (_digest(["decision", stamp.isoformat(), *identity[1:]]), snapshot)
            except (ValueError, RecursionError, OverflowError) as exc:
                raise ValueError(f"{name}:{line_number}: {exc}") from exc
    return [decisions[key] for key in sorted(decisions, key=lambda key: key[0])]


def _replay_with_previous(rows, cursor, *, reference_time=None, **settings):
    focus_ranking = []
    snapshot = replay_window(rows, cursor, **settings, reference_time=reference_time, focus_ranking=focus_ranking)
    snapshot["focus_ranking"] = focus_ranking
    score = snapshot["analysis"]["reply_score"]
    if cursor > 1 and score["cause_id"]:
        prior = replay_window(rows, cursor - 1, **settings)
        snapshot["previous_score"] = previous_score(prior, score)
    return snapshot


def _remember(cache, key, value, limit):
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > limit:
        cache.popitem(last=False)


async def _payload(request):
    try:
        if request.content_length is not None and request.content_length > _BODY_LIMIT:
            raise web.HTTPRequestEntityTooLarge(max_size=_BODY_LIMIT, actual_size=request.content_length)
        body = bytearray()
        async for part in request.content.iter_chunked(65536):
            body.extend(part)
            if len(body) > _BODY_LIMIT:
                raise web.HTTPRequestEntityTooLarge(max_size=_BODY_LIMIT, actual_size=len(body))
        value = json.loads(body)
        if not isinstance(value, dict):
            raise ValueError("ожидается объект JSON")
        return value
    except (ValueError, RecursionError) as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc


def _load_reviews(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _save_reviews(path, reviews):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(_encoded(reviews), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _branches_in(snapshot_id, snapshot, reviews):
    return branch_components(snapshot, (row for row in reviews.values() if row["snapshot_id"] == snapshot_id))


def _branch_record(branch_id, state, root, members, snapshot_id, snapshot, previous):
    return dict(branch_id=branch_id, queue=state, root_event_id=root, member_ids=members,
                member_keys=sorted(branch_member_keys(snapshot, members) | set(previous.get("member_keys", ()))),
                snapshot_id=snapshot_id, snapshot=snapshot)


def _later_snapshot(candidate, previous):
    if not candidate.get("checked_at"):
        return False
    return not previous.get("checked_at") or _decision_time(candidate["checked_at"]) > _decision_time(previous["checked_at"])


def register_workbench(app, token, traces=None, *, storage=None, observer=None):
    """Mount authenticated local diagnostic routes on the existing aiohttp app."""
    path = storage or _ROOT / "ml_artifacts" / "workbench_reviews.json"
    queue_path = path.with_name("workbench_review_queue.json")
    branch_path = path.with_name("workbench_branches.json")
    recordings, decision_archives, snapshots = OrderedDict(), OrderedDict(), OrderedDict()
    encoder = LocalWindowEncoder(str(_ROOT / "ml_artifacts" / "parse-multilingual-e5-small"))
    review_lock = asyncio.Lock()
    replay_lock = asyncio.Lock()
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8").replace("WORKBENCH_TOKEN", token)
    page = page.replace("/*PALETTE*/", Path(__file__).with_name("palette.css").read_text(encoding="utf-8"))
    for field, limits in (("CHAT", _CHAT_LIMITS), ("SPEECH", _SPEECH_LIMITS)):
        for key, limit in zip(("MIN", "DEFAULT", "MAX"), limits, strict=True):
            page = page.replace(f"REPLAY_{field}_{key}", str(limit))

    def public_snapshot(snapshot, key=None):
        if key is None:
            key = _digest({key: value for key, value in snapshot.items()
                           if key not in ("previous_score", "focus_ranking")})
        _remember(snapshots, key, snapshot, 40)
        return dict(snapshot, snapshot_id=key)

    def permitted(snapshot):
        channel = snapshot.get("observation_channel")
        return not channel or not observer or isinstance(channel, str) and observer.channels.get(channel) == "train"

    def check_permission(snapshot):
        if not permitted(snapshot):
            raise web.HTTPForbidden(text="Для этого канала отключено обучение.")

    def find_snapshot(key):
        snapshot = snapshots.get(key)
        if snapshot is None:
            for file in (path, branch_path, queue_path):
                snapshot = next((row["snapshot"] for row in _load_reviews(file).values()
                                 if row["snapshot_id"] == key), None)
                if snapshot:
                    break
        if snapshot:
            check_permission(snapshot)
        return snapshot

    async def publish(items):
        published = [(snapshot, public_snapshot(snapshot, key)) for snapshot, key in items]
        if not published or not branch_path.exists():
            return [view for _, view in published]
        async with review_lock:
            saved = _load_reviews(branch_path)
            scopes = {branch_scope(row["snapshot"]) for row in saved.values()}
            applicable = [(snapshot, view) for snapshot, view in published if branch_scope(snapshot) in scopes]
            if not applicable:
                return [view for _, view in published]
            reviews = _load_reviews(path)
            changed = False
            for snapshot, view in applicable:
                snapshot_id = view["snapshot_id"]
                components = _branches_in(snapshot_id, snapshot, reviews)
                matches = match_branches(snapshot, components, saved)
                if not matches:
                    continue
                view["branch_queue"] = {}
                for root, branch_id in matches.items():
                    previous = saved[branch_id]
                    view["branch_queue"][root] = {"branch_id": branch_id, "queue": previous["queue"]}
                    members = components[root]
                    if (_later_snapshot(snapshot, previous["snapshot"])
                            and branch_member_keys(snapshot, members).difference(previous["member_keys"])):
                        saved[branch_id] = _branch_record(branch_id, previous["queue"], root, members,
                                                          snapshot_id, snapshot, previous)
                        changed = True
            if changed:
                _save_reviews(branch_path, saved)
        return [view for _, view in published]

    async def index(request):
        port = request.transport.get_extra_info("sockname")[1]
        if request.host not in {f"127.0.0.1:{port}", "127.0.0.1" if port == 80 else ""}:
            raise web.HTTPForbidden()
        return web.Response(text=page, content_type="text/html", headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": (
                f"default-src 'none'; script-src 'nonce-{token}'; style-src 'unsafe-inline'; "
                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
            ),
        })

    async def live(request):
        return web.json_response(await publish([
            (snapshot, _digest(["live", snapshot["profile_id"], snapshot["channel"],
                                snapshot.get("bot_login"), snapshot.get("checked_at"),
                                snapshot.get("context_id"), snapshot.get("context_version")]))
            for snapshot in (traces() if traces else [])
        ]))

    async def upload(request):
        value = await _payload(request)
        files = value.get("files")
        if (not isinstance(files, list) or not 1 <= len(files) <= 8
                or not all(isinstance(item, dict) and isinstance(item.get("name"), str)
                           and isinstance(item.get("text"), str) for item in files)):
            raise web.HTTPBadRequest(text="Выбери от одного до восьми файлов CSV или JSONL.")
        event_files, decision_files = [], []
        for name, body in sorted((item["name"], item["text"]) for item in files):
            target = decision_files if name.lower().endswith("_decisions.jsonl") else event_files
            target.append((name, body))
        try:
            rows = await asyncio.to_thread(read_recordings, event_files)
            decisions = await asyncio.to_thread(_read_decisions, decision_files)
            if not rows and not decisions:
                raise ValueError("В записи нет событий.")
            key = _digest(event_files) if rows else None
            decision_key = _digest(decision_files) if decisions else None
        except (ValueError, RecursionError, OverflowError) as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        result = {"recording_id": key, "count": len(rows)}
        if key is not None:
            _remember(recordings, key, rows, 8)
        if decision_key is not None:
            _remember(decision_archives, decision_key, decisions, 8)
            result.update(decision_recording_id=decision_key, decision_count=len(decisions))
        return web.json_response(result)

    async def decision(request):
        value = await _payload(request)
        key = value.get("recording_id")
        decisions = decision_archives.get(key) if isinstance(key, str) else None
        if decisions is None:
            raise web.HTTPNotFound(text="Загрузи файл решений повторно.")
        cursor = value.get("cursor")
        if type(cursor) is not int or not 1 <= cursor <= len(decisions):
            raise web.HTTPBadRequest(text="Некорректный номер решения.")
        decision_archives.move_to_end(key)
        snapshot_id, snapshot = decisions[cursor - 1]
        view, = await publish([(snapshot, snapshot_id)])
        return web.json_response(view)

    async def replay(request):
        value = await _payload(request)
        key = value.get("recording_id")
        rows = recordings.get(key) if isinstance(key, str) else None
        if rows is None:
            raise web.HTTPNotFound(text="Загрузи запись повторно.")
        recordings.move_to_end(key)
        cursor = value.get("cursor")
        reference_time = value.get("reference_time")
        if reference_time is not None:
            try:
                reference_time = _decision_time(reference_time)
            except ValueError as exc:
                raise web.HTTPBadRequest(text="Некорректное время повтора.") from exc
            cursor = bisect_right(rows, reference_time, key=attrgetter("available_at"))
            if cursor == 0:
                raise web.HTTPBadRequest(text="К моменту решения ещё нет событий чата или STT в этой записи.")
        seconds = value.get("window_seconds", 90)
        window_mode = value.get("window_mode", "time")
        chat_limit = value.get("chat_limit", _CHAT_LIMITS[1])
        speech_seconds = value.get("speech_seconds", _SPEECH_LIMITS[1])
        chat_enabled = value.get("chat_enabled", True)
        speech_enabled = value.get("speech_enabled", True)
        chat_priority = value.get("chat_priority")
        speech_priority = value.get("speech_priority")
        allow_emote_wave = value.get("allow_emote_wave", True)
        autoplay_rules = value.get("autoplay_rules", False)
        bot_login = value.get("bot_login", "")
        profile = value.get("profile_id", "Повтор")
        channel = value.get("channel", "")
        method = value.get("analysis_method", "lexical")
        mode = value.get("timing_mode", "balanced")
        if (type(cursor) is not int or not 1 <= cursor <= len(rows)
                or type(seconds) is not int or not 10 <= seconds <= 600
                or window_mode not in ("bot", "time")
                or type(chat_limit) is not int or not _CHAT_LIMITS[0] <= chat_limit <= _CHAT_LIMITS[2]
                or type(speech_seconds) is not int or not _SPEECH_LIMITS[0] <= speech_seconds <= _SPEECH_LIMITS[2]
                or type(chat_enabled) is not bool or type(speech_enabled) is not bool
                or type(allow_emote_wave) is not bool or type(autoplay_rules) is not bool
                or any(priority is not None and (type(priority) is not int or not 0 <= priority <= MAX_PARSE_SOURCE_PRIORITY)
                       for priority in (chat_priority, speech_priority))
                or not isinstance(profile, str) or not 1 <= len(profile) <= 50
                or not isinstance(bot_login, str) or not _LOGIN.fullmatch(bot_login)
                or not isinstance(channel, str) or not _LOGIN.fullmatch(channel)
                or method not in ("rules", "lexical", "hybrid")
                or mode not in ("soft", "balanced", "strict")):
            raise web.HTTPBadRequest(text="Некорректные параметры повтора.")
        async with replay_lock:
            snapshot = await asyncio.to_thread(
                _replay_with_previous, rows, cursor, profile_id=profile, channel=channel,
                bot_login=bot_login, window_seconds=seconds, analysis_method=method,
                window_mode=window_mode, chat_limit=chat_limit, speech_seconds=speech_seconds,
                chat_enabled=chat_enabled, speech_enabled=speech_enabled,
                chat_priority=chat_priority, speech_priority=speech_priority,
                allow_emote_wave=allow_emote_wave, unanswered_window=None if autoplay_rules else 0,
                timing_mode=mode, embed_texts=encoder if method == "hybrid" else None,
                reference_time=reference_time,
            )
        if autoplay_rules:
            snapshot["settings"]["autoplay_rules"] = True
        view, = await publish([(dict(snapshot, recording_id=key), None)])
        return web.json_response(view)

    async def branches(request):
        value = await _payload(request) if request.method == "POST" else None
        async with review_lock:
            saved = _load_reviews(branch_path)
            if value is None:
                return web.json_response([item for item in saved.values() if permitted(item["snapshot"])])
            state = value.get("queue")
            if state not in _QUEUES:
                raise web.HTTPBadRequest(text="Выбери состояние ветки.")
            if "branch_id" in value:
                branch_id = value["branch_id"]
                if not isinstance(branch_id, str) or branch_id not in saved:
                    raise web.HTTPNotFound(text="Сохранённая ветка не найдена.")
                item = dict(saved[branch_id], queue=state)
                check_permission(item["snapshot"])
            else:
                snapshot_id, root = value.get("snapshot_id"), value.get("root_event_id")
                if not isinstance(snapshot_id, str) or not isinstance(root, str):
                    raise web.HTTPBadRequest(text="Выбери снимок и ветку.")
                snapshot = snapshots.get(snapshot_id)
                if snapshot is None:
                    raise web.HTTPNotFound(text="Снимок устарел. Открой его повторно.")
                check_permission(snapshot)
                components = _branches_in(snapshot_id, snapshot, _load_reviews(path))
                members = components.get(root)
                if not members:
                    raise web.HTTPBadRequest(text="Ветка не найдена в этом снимке.")
                branch_id = match_branches(snapshot, components, saved).get(root)
                if branch_id is None and branch_candidates(snapshot, members, saved):
                    raise web.HTTPConflict(text="Связь неоднозначна. Открой нужную ветку в очереди.")
                if branch_id is None:
                    anchor = sorted(branch_member_keys(snapshot, [root])) or [snapshot_id, root]
                    branch_id = _digest(["branch", branch_scope(snapshot), anchor])
                previous = saved.get(branch_id, {})
                if previous and _later_snapshot(previous["snapshot"], snapshot):
                    item = dict(previous, queue=state)
                else:
                    item = _branch_record(branch_id, state, root, members, snapshot_id, snapshot, previous)
            saved[branch_id] = item
            _save_reviews(branch_path, saved)
            return web.json_response(item)

    async def reviews(request):
        async with review_lock:
            saved = _load_reviews(path)
            if request.method == "GET":
                queued = _load_reviews(queue_path)
                return web.json_response([item for item in (queued | saved).values() if permitted(item["snapshot"])])
            value = await _payload(request)
            snapshot_id = value.get("snapshot_id")
            subject = value.get("subject")
            if not isinstance(snapshot_id, str) or not isinstance(subject, str):
                raise web.HTTPBadRequest(text="Выбери снимок и реплику.")
            key = _digest([snapshot_id, subject])
            previous = saved.get(key)
            if previous is None:
                previous = _load_reviews(queue_path).get(key, {})
            snapshot = snapshots.get(snapshot_id) or previous.get("snapshot")
            if snapshot is None:
                snapshot = next((branch["snapshot"] for branch in _load_reviews(branch_path).values()
                                 if branch["snapshot_id"] == snapshot_id), None)
            if snapshot is None:
                raise web.HTTPNotFound(text="Снимок устарел. Открой его повторно.")
            check_permission(snapshot)
            queue = value.get("queue", previous.get("queue", "open"))
            verdict = value.get("verdict", previous.get("verdict", ""))
            child = value.get("edge_child", previous.get("edge_child", ""))
            parent = value.get("edge_parent", previous.get("edge_parent", ""))
            preferred = value.get("preferred", previous.get("preferred", ""))
            rejected = value.get("rejected", previous.get("rejected", ""))
            confirm_draft = value.get("confirm_draft", False)
            recording_session = value.get("recording_session", previous.get("recording_session", ""))
            if not isinstance(recording_session, str) or len(recording_session) > 100:
                raise web.HTTPBadRequest(text="Название записи должно содержать не более 100 символов.")
            if previous.get("review_sample") and recording_session.strip() != previous["recording_session"]:
                raise web.HTTPBadRequest(text="Окно закреплено за исходным эфиром.")
            focus_label = value.get("focus_label", previous.get("focus_label", ""))
            occasion = value.get("occasion_id", previous.get("occasion_id", ""))
            pattern = value.get("pattern", previous.get("pattern", ""))
            events = {row["id"]: row for row in snapshot["event_rows"] if row.get("in_window")}
            if "alternative_focus_labels" in value:
                alternatives = value["alternative_focus_labels"]
            elif verdict == "reply" and focus_label:
                alternatives = [event_id for event_id in previous.get("alternative_focus_labels", [])
                                if event_id != focus_label]
            else:
                alternatives = []
            if (queue not in _QUEUES or verdict not in ("", "reply", "no_reply")
                    or type(confirm_draft) is not bool
                    or not isinstance(child, str) or not isinstance(parent, str)
                    or not isinstance(focus_label, str) or focus_label and focus_label not in events
                    or not isinstance(occasion, str) or len(occasion) > 100
                    or not isinstance(pattern, str) or len(pattern) > 160
                    or subject and subject not in events
                    or child and child not in events
                    or parent and (parent not in events or not child
                                   or not events[parent].get("occurred_at")
                                   or not events[child].get("occurred_at")
                                   or events[parent]["occurred_at"] >= events[child]["occurred_at"])
                    or (preferred, rejected) != ("", "") and (
                        preferred not in ACTIONS or rejected not in ACTIONS or preferred == rejected)):
                raise web.HTTPBadRequest(text="Проверь действие, опорную реплику и порядок связи.")
            if (not isinstance(alternatives, list)
                    or any(not isinstance(event_id, str) or event_id not in events or event_id == focus_label
                           for event_id in alternatives)
                    or len(alternatives) != len(set(alternatives))
                    or alternatives and (verdict != "reply" or not focus_label)):
                raise web.HTTPBadRequest(text="Дополнительные опоры должны быть разными репликами из этого окна.")
            label_origin = previous.get("label_origin", "human")
            if label_origin == "assistant_draft" and confirm_draft:
                if not (verdict or child):
                    raise web.HTTPBadRequest(text="Укажи связь реплики или оцени уместность ответа.")
                label_origin = "human_reviewed_draft"
            saved[key] = dict(
                snapshot_id=snapshot_id, subject=subject, snapshot=snapshot, verdict=verdict,
                queue=queue, edge_child=child, edge_parent=parent, preferred=preferred, rejected=rejected,
                recording_session=recording_session.strip(), review_schema=1,
                focus_label=focus_label, alternative_focus_labels=alternatives,
                occasion_id=occasion.strip(), pattern=pattern.strip(),
                review_sample=bool(previous.get("review_sample")),
                label_origin=label_origin, draft_reason=previous.get("draft_reason", ""),
            )
            _save_reviews(path, saved)
            return web.json_response(saved[key])

    def local(handler):
        async def route(request):
            if request.headers.get("X-Local-UI-Token") != token:
                raise web.HTTPForbidden()
            return await handler(request)
        return route

    app.router.add_get("/lab", index)
    app.router.add_get("/lab/live", local(live))
    app.router.add_post("/lab/recordings", local(upload))
    app.router.add_post("/lab/decision", local(decision))
    app.router.add_post("/lab/replay", local(replay))
    app.router.add_get("/lab/branches", local(branches))
    app.router.add_post("/lab/branches", local(branches))
    app.router.add_get("/lab/reviews", local(reviews))
    app.router.add_post("/lab/reviews", local(reviews))
    if observer is not None:
        from .studio import register_studio
        register_studio(app, observer, local, public_snapshot, find_snapshot, lambda: _load_reviews(path))
