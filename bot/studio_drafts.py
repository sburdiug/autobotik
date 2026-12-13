"""Use a selected profile's generator on a studio window, without a chat transport."""

import asyncio
from collections import OrderedDict
import secrets

from aiohttp import web

from config import load_settings
from db import Database
from ml.reply_scoring import ReplyScore
from ml.window_analysis import WindowAnalysis
from translator import OpenAIParseResponder
from .services.parse_service import ParseContext, ParseService, parse_mention_usernames
from .state import BotState
from .workbench import _digest, _payload, _remember


def _context(snapshot, settings, base_prompt):
    a = snapshot["analysis"]
    analysis = WindowAnalysis(**{**a, "reply_score": ReplyScore(**a["reply_score"])})
    chat = [r for r in snapshot["event_rows"] if r["source"] == "chat"]
    speech = sum(r["source"] == "speech" for r in snapshot["event_rows"])
    prompt = ParseService.build_runtime_prompt(
        base_prompt=base_prompt, user_prompt_text=settings.user_parse_prompt,
        send_channel=snapshot["channel"], emote_level=settings.emote_level,
        reply_frequency_level=settings.reply_frequency_level, response_length=settings.response_length,
        allow_punctuation=settings.allow_punctuation, allow_links=settings.allow_links,
        translation_tag="translation:off", translation_language_code=None,
        mention_usernames=parse_mention_usernames(reversed(chat)), reply_mood=settings.reply_mood,
        emote_hints=[], analysis=analysis,
    )
    return ParseContext(snapshot["channel"], settings, analysis, len(chat), speech,
                        "translation:off", None, prompt, bot_login=snapshot["bot_login"])


async def _open_generator():
    from .app import create_services

    cfg = load_settings(require_telegram_token=False)
    db = Database(cfg.database_url, cfg.data_encryption_key)
    svc = create_services(db, None, None, 0, OpenAIParseResponder(cfg.parse_openai_model),
                          cfg.parse_prompt_text, BotState())
    await db.connect()
    return svc


def register_drafts(app, observer, local):
    archive_windows, archive_drafts = OrderedDict(), OrderedDict()
    lock = asyncio.Lock()
    svc = None

    def remember(source, session, snapshot):
        windows = session.reply_windows if session else archive_windows
        key = _digest([source, snapshot["replay_cursor"], snapshot["checked_at"], snapshot["bot_login"],
                       snapshot["settings"], snapshot["analysis"]])
        if key not in windows:
            window = {field: snapshot[field] for field in ("analysis", "channel", "bot_login")}
            window["event_rows"] = [row for row in snapshot["event_rows"] if row["in_window"]]
            _remember(windows, key, (source, window, None, ()), 64)
        else:
            windows.move_to_end(key)
        return key

    async def close(_app):
        if svc:
            await svc.db.close()

    async def profiles(_request):
        nonlocal svc
        try:
            async with lock, asyncio.timeout(8):
                if svc is None:
                    svc = await _open_generator()
                return web.json_response(await svc.db.draft_profiles())
        except Exception as exc:
            raise web.HTTPConflict(text="Не удалось загрузить профили. Проверь локальную БД и настройки.") from exc

    async def draft(request):
        body = await _payload(request)
        source, key, uid = (body.get(k) for k in ("source", "reply_id", "profile"))
        auto, confirmed = body.get("auto", False), body.get("confirmed", False)
        if (not isinstance(uid, str) or not uid.isascii() or not uid.isdigit() or not 1 <= len(uid) <= 18
                or not isinstance(source, str) or not isinstance(key, str)
                or type(auto) is not bool or type(confirmed) is not bool or svc is None):
            raise web.HTTPBadRequest(text="Выбери профиль OpenAI и момент для ответа.")
        session = observer.active.get(source[5:]) if source.startswith("live:") else None
        windows = session.reply_windows if session else archive_windows
        drafts = session.reply_drafts if session else archive_drafts

        def check_access():
            if source.startswith("live:"):
                if not session or session.closed or observer.active.get(source[5:]) is not session:
                    raise web.HTTPConflict(text="Эфир изменился. Выбери момент заново.")
            elif source != "demo" and source not in observer.archives():
                raise web.HTTPForbidden()

        check_access()
        entry = drafts.get(key) or windows.get(key)
        if not entry or entry[0] != source:
            raise web.HTTPConflict(text="Окно устарело. Открой нужный момент заново.")
        _, snapshot, context, previous = entry
        a = snapshot["analysis"]
        score = a["reply_score"]
        ready = score["ready"] and a["action"] not in ("wait", "skip")
        if not a["focus"]:
            raise web.HTTPConflict(text="В этом окне нет реплики для ответа.")
        if auto and (not session or previous or not ready or not score["cause_id"]
                     or score["cause_id"] in session.auto_causes):
            raise web.HTTPConflict(text="Нет нового повода для автоответа.")
        if not ready and not previous and not confirmed:
            raise web.HTTPConflict(text="Бот предлагает подождать. Подтверди ручной запуск.")
        if context and context.settings.telegram_user_id != int(uid):
            raise web.HTTPConflict(text="Профиль изменился. Начни новый черновик.")
        if lock.locked():
            raise web.HTTPConflict(text="Дождись завершения текущего запроса.")
        async with lock:
            try:
                user = await svc.db.draft_user(int(uid))
                if not user or await svc.is_channel_blocked_for_non_mod(user, snapshot["channel"]):
                    raise web.HTTPForbidden()
                if not context:
                    settings = await svc.db.get_user_parse_settings(int(uid))
                    if not settings:
                        raise web.HTTPConflict(text="Не найдены настройки парса профиля.")
                    context = _context(snapshot, settings, svc.ctx.parse_prompt_text)
                check_access()
                if session and score["cause_id"]:
                    session.auto_causes.add(score["cause_id"])
                result = await svc.parse.run_parse_for_user(
                    user, context=context, previous_drafts=previous, snapshot_only=True,
                )
            except web.HTTPException:
                raise
            except Exception as exc:
                raise web.HTTPConflict(text="Не удалось создать черновик. Проверь профиль и доступ к модели.") from exc
            check_access()
            text = result["ai_text"]
            if not text:
                raise web.HTTPUnprocessableEntity(text=result["reason"])
            token = secrets.token_urlsafe(24)
            if previous:
                drafts.pop(key, None)
            _remember(drafts, token, (source, snapshot, context, (*previous[-4:], text)), 8)
            return web.json_response(dict(text=text, reply_id=token, openai=result["openai_used"]))

    app.router.add_get("/studio/profiles", local(profiles))
    app.router.add_post("/studio/draft", local(draft))
    app.on_cleanup.append(close)
    return remember
