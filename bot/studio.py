"""Read-only auto-reply diagnostics for the local site."""

import asyncio
from functools import lru_cache

from aiohttp import web

from ml.evaluate_reviews import _timing_metrics, judgments_from_reviews
from ml.replay import read_recordings, replay_window
from ml.replay_reviews import _replay_snapshot, read_replay_sources
from .workbench import _digest, _payload, _replay_with_previous

BASE = "TF-IDF · обычный"
CAREFUL = "Смена с опорой"


def _decision(events, cursor, options):
    result = replay_window(events, cursor, **options, include_timeline=False)
    analysis = result["analysis"]
    score = analysis["reply_score"]
    return dict(focus=analysis["focus"], event_id=analysis["focus_event_id"], cause=score["cause_id"],
                score=result["score"], threshold=result["threshold"], action=analysis["action"],
                ready=score["ready"] and analysis["action"] not in ("wait", "skip"))


def compare(events, cursor, options):
    variants = [
        (BASE, {}),
        (CAREFUL, {"supported_fallback": True}),
        ("TF-IDF · мягкий", {"timing_mode": "soft"}),
        ("TF-IDF · строгий", {"timing_mode": "strict"}),
        ("Только чат", {"speech_priority": 0}),
        ("Только речь", {"chat_priority": 0}),
        ("Правила", {"analysis_method": "rules"}),
    ]
    return [dict(label=label, **_decision(events, cursor, options | change)) for label, change in variants]


def compare_range(events, cursor, options):
    """Count distinct occasions separately from repeated checks of the same occasion."""
    first = max(1, cursor - 119)
    rows = []
    baseline, changes = {}, []
    for label, supported in ((BASE, False), (CAREFUL, True)):
        settings = options | {"supported_fallback": supported}
        causes = {}
        for at in range(first, cursor + 1):
            decision = _decision(events, at, settings)
            identity = (decision["event_id"], decision["ready"])
            if not supported:
                baseline[at] = identity
            elif baseline[at] != identity:
                changes.append(at)
            if decision["ready"]:
                cause = causes.setdefault(decision["cause"], dict(cursor=at, focus=decision["focus"], count=0))
                cause["count"] += 1
        rows.append(dict(label=label, supported=supported, causes=list(causes.values()),
                         total=sum(c["count"] for c in causes.values())))
    return dict(first=first, last=cursor, rows=rows, changes=changes)


def compare_reviews(saved, files, pilot):
    """Re-run both policies on the same recorded inputs, never on a draft label."""
    grouped = {}
    for row in saved.values():
        snap = row["snapshot"]
        if (row.get("label_origin") == "assistant_draft" or row.get("subject")
                or not snap.get("recording_id") or not snap.get("replay_cursor")
                or row.get("verdict") not in ("reply", "no_reply")
                or row["verdict"] == "reply" and not row.get("focus_label")):
            continue
        if not (row.get("review_sample") if pilot else snap.get("observation_channel")):
            continue
        # A vote on two settings at the same moment must not count twice.
        key = snap["recording_id"], snap["replay_cursor"]
        grouped.setdefault(key, []).append(row)
    if not grouped:
        return dict(count=0, skipped=0)
    sources = read_replay_sources([[path] for path in files])
    samples, events = {}, {}
    for (recording, cursor), votes in grouped.items():
        if recording not in sources or len(votes) != 1:
            continue
        if recording not in events:
            events[recording] = read_recordings(sources[recording])
        samples[recording, cursor] = votes[0]
    rows = []
    for label, supported in ((BASE, False), (CAREFUL, True)):
        replayed = {}
        for key, row in samples.items():
            snap = row["snapshot"]
            settings = dict(snap["settings"], supported_fallback=supported, timing_mode="balanced")
            result = _replay_snapshot(dict(snap, settings=settings), events[key[0]], "lexical", None, autoplay=True)
            replayed[key] = dict(row, snapshot=result)
        judgments, _ = judgments_from_reviews(replayed)
        rows.append(dict(label=label, **_timing_metrics(judgments, 1.0)))
    return dict(count=len(samples), skipped=len(grouped)-len(samples), rows=rows,
                positives=sum(row["verdict"] == "reply" for row in samples.values()))


def register_studio(app, observer, local, public_snapshot, find_snapshot, load_reviews):
    from .studio_drafts import register_drafts

    remember_window = register_drafts(app, observer, local)
    scan_lock = asyncio.Lock()

    @lru_cache(maxsize=3)
    def load(name):
        events, files = observer.recording(name)
        return events, _digest(files)

    async def channels(request):
        if request.method == "POST":
            try:
                await observer.change(await _payload(request))
            except PermissionError as exc:
                raise web.HTTPForbidden(text=str(exc)) from exc
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            except OSError as exc:
                raise web.HTTPInternalServerError(text="Не удалось сохранить список каналов.") from exc
        return web.json_response(observer.status())

    async def evaluate(request):
        source = (await _payload(request)).get("source")
        if source not in ("pilot", "training"):
            raise web.HTTPBadRequest(text="Выбери набор проверенных окон.")
        if scan_lock.locked():
            raise web.HTTPConflict(text="Дождись завершения текущего сравнения.")
        async with scan_lock:
            pilot = source == "pilot"
            files = (list(observer.logs.parent.glob("ml-pilot-*/*/*_autoear_replay.jsonl"))
                     if pilot else list(observer.archives().values()))
            try:
                saved = load_reviews()
                if not pilot:
                    saved = {k: v for k, v in saved.items()
                             if observer.channels.get(v["snapshot"].get("observation_channel")) == "train"}
                report = await asyncio.to_thread(compare_reviews, saved, files, pilot)
            except (OSError, ValueError, KeyError) as exc:
                raise web.HTTPBadRequest(text="Не удалось сверить записи. Проверь файлы и метки разметки.") from exc
            if not pilot and files != list(observer.archives().values()):
                raise web.HTTPConflict(text="Доступные записи изменились. Повтори проверку.")
            return web.json_response(report)

    async def window(request):
        params = await _payload(request)
        source = params.get("source", "demo")
        cursor = params.get("cursor")
        login = params.get("login", "autobotico")
        speech = params.get("speech", True)
        supported = params.get("supported", False)
        timing = params.get("timing", "balanced")
        if (not isinstance(source, str) or type(speech) is not bool or type(supported) is not bool or not isinstance(login, str)
                or not login.isascii() or not 1 <= len(login) <= 25 or not login.replace("_", "a").isalnum()
                or timing not in ("balanced", "soft", "strict")
                or cursor is not None and (type(cursor) is not int or cursor < 1)):
            raise web.HTTPBadRequest(text="Проверь ник, событие и режим.")
        if source.startswith("snapshot:"):
            snapshot = find_snapshot(source[9:])
            if not snapshot:
                raise web.HTTPNotFound(text="Снимок устарел. Открой его повторно из стенда.")
            return web.json_response(dict(snapshot=snapshot, count=0))
        recording_id = None
        session = None
        if source.startswith("live:"):
            channel = source[5:]
            session = observer.active.get(channel)
            if session is None:
                raise web.HTTPNotFound(text="Наблюдение остановлено.")
            events = session.events
        elif source == "demo" or source in observer.archives():
            channel = "demo" if source == "demo" else source.split("-", 1)[0]
            try:
                events, recording_id = await asyncio.to_thread(load, source)
            except (OSError, ValueError, TypeError) as exc:
                raise web.HTTPBadRequest(text="Не удалось прочитать запись.") from exc
        else:
            raise web.HTTPForbidden(text="Источник не разрешён.")
        count = len(events)
        if not count:
            return web.json_response(dict(count=0, snapshot=None))
        cursor = cursor or count
        if cursor > count:
            raise web.HTTPBadRequest(text="Событие отсутствует в записи.")
        options = dict(profile_id="Наблюдение", channel=channel, bot_login=login.lower(),
                       window_mode="bot", analysis_method="lexical", unanswered_window=None,
                       action_model_path="")
        current = dict(options, speech_priority=2 if speech else 0, timing_mode=timing, supported_fallback=supported)
        # Work only on events already present at the chosen moment, even while the listener keeps appending.
        if "omit" in params:
            omit = params["omit"]
            if type(omit) is not int or not 1 <= omit <= cursor or cursor < 2:
                raise web.HTTPBadRequest(text="Выбери одно из полученных событий.")
            reduced = events[:omit-1] + events[omit:cursor]
            current["reference_time"] = events[cursor-1].available_at
            report = await asyncio.to_thread(_decision, reduced, cursor-1, current)
        elif params.get("scan") is True:
            if scan_lock.locked():
                raise web.HTTPConflict(text="Дождись завершения текущего сравнения.")
            async with scan_lock:
                report = await asyncio.to_thread(compare_range, events, cursor, options)
        else:
            snapshot = await asyncio.to_thread(_replay_with_previous, events, cursor, **current)
            snapshot["settings"]["autoplay_rules"] = True
            variants = None
            if params.get("compare") is True:
                variants = await asyncio.to_thread(compare, events, cursor, options)
        if session and observer.active.get(channel) is not session:
            raise web.HTTPConflict(text="Подключение изменилось.")
        if recording_id and source != "demo" and source not in observer.archives():
            raise web.HTTPForbidden(text="Нет доступа к записи.")
        if "omit" in params or params.get("scan") is True:
            return web.json_response(report)
        if recording_id and source != "demo":
            snapshot.update(recording_id=recording_id, observation_channel=channel)
            snapshot = public_snapshot(snapshot)
        positions = {events[i].id: i + 1 for i in range(max(0, cursor - 500), cursor)}
        return web.json_response(dict(snapshot=snapshot, positions=positions, count=count, compare=variants,
                                      attempted=bool(session and snapshot["analysis"]["reply_score"]["cause_id"] in session.auto_causes),
                                      reply_id=remember_window(source, session, snapshot)))

    app.router.add_get("/studio/channels", local(channels))
    app.router.add_post("/studio/channels", local(channels))
    app.router.add_post("/studio/window", local(window))
    app.router.add_post("/studio/evaluate", local(evaluate))
