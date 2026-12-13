from __future__ import annotations

import logging
import secrets
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiohttp import web
from db.constants import DEFAULT_PARSE_REPLY_MOOD

from .autoplay import AUTOPLAY_DRAFT_SOURCES
from .core_defs import PARSE_REPLY_MOOD_LABELS
from .local_settings import apply_setting, settings_forms
from .context_preview import context_preview, recent_voice_preview
from .workbench import register_workbench
from .observation import Observatory

if TYPE_CHECKING:
    from db import UserRecord

    from .autoplay import DryAutoplay
    from .services import BotServices

LOGGER = logging.getLogger(__name__)


async def start_local_ui(
    svc: BotServices | None, port: int, *, autoplay: DryAutoplay | None = None, observatory=None,
) -> web.AppRunner:
    token = secrets.token_urlsafe(32)
    observer = observatory or Observatory()
    mood_options = ''.join(
        f'<option value="{escape(mood)}">{escape(label)}</option>'
        for mood, label in PARSE_REPLY_MOOD_LABELS.items()
    )
    page = Path(__file__).with_name('studio.html').read_text(encoding='utf-8')
    page = page.replace('/*PALETTE*/', Path(__file__).with_name('palette.css').read_text(encoding='utf-8'))
    page = page.replace('/*STUDIO_CSS*/', Path(__file__).with_name('studio.css').read_text(encoding='utf-8'))
    page = page.replace('/*STUDIO_JS*/', Path(__file__).with_name('studio.js').read_text(encoding='utf-8'))
    if svc is not None:
        controls = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
        page = page.replace('<!--PROFILES-->', controls)
    page = page.replace('LOCAL_UI_TOKEN', token).replace('LOCAL_UI_MOOD_OPTIONS', mood_options)

    @web.middleware
    async def protect(request: web.Request, handler):
        # Reject DNS rebinding and require a same-origin page token for actions.
        bound_port = request.transport.get_extra_info('sockname')[1]
        hosts = {f'127.0.0.1:{bound_port}'}
        if bound_port == 80:
            hosts.add('127.0.0.1')
        if request.host not in hosts:
            raise web.HTTPForbidden()
        if request.method == 'POST' and request.headers.get('X-Local-UI-Token') != token:
            raise web.HTTPForbidden()
        response = await handler(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        parent = "'self'" if request.path == '/lab' else "'none'"
        response.headers['Content-Security-Policy'] = (
            f"default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-{token}'; "
            f"connect-src 'self'; frame-src 'self'; frame-ancestors {parent}; base-uri 'none'; form-action 'none'"
        )
        return response

    async def index(_request: web.Request) -> web.Response:
        return web.Response(text=page, content_type='text/html')

    async def profiles(_request: web.Request) -> web.Response:
        users = await svc.db.get_all_users()
        return web.json_response([
            {
                'id': str(user.telegram_user_id),
                'name': user.telegram_username or user.twitch_username,
                'channel': user.target_channel,
            }
            for user in users if svc.is_user_ready(user)
        ])

    def autoplay_status(user_id: int) -> dict[str, Any] | None:
        if autoplay is None:
            return None
        status = autoplay.status(user_id)
        return {key: status.get(key) for key in (
            'running', 'mode', 'action', 'reason', 'checked_at', 'eligible', 'checks', 'focus', 'policy_action', 'sample_id',
        )}

    async def profile_status(user: UserRecord) -> dict[str, Any]:
        user_id = user.telegram_user_id
        settings = await svc.get_parse_settings(user_id)
        presets = await svc.list_available_chat_presets()
        assignments = await svc.list_chat_preset_assignments(user_id)
        channel_preset = await svc.get_channel_chat_preset(user_id, user.target_channel) if user.target_channel else ''
        return {
            'active': user_id in svc.bot_state.activated_users,
            'can_force_parse': user.is_mod,
            'recording': svc.bot_state.logs.enabled(user_id, user.target_channel),
            'context_version': svc.bot_state.context_versions.get((user_id, user.target_channel), 0),
            'channel': user.target_channel,
            'voice_status': svc.ctx.voice_manager.backend_status(user.target_channel),
            'autoplay': autoplay_status(user_id),
            'autoplay_draft': autoplay.browser_draft(user_id) if autoplay is not None else None,
            'reply_mood': settings.reply_mood if settings else DEFAULT_PARSE_REPLY_MOOD,
            'chat_presets': presets,
            'chat_preset_assignments': assignments,
            'channel_chat_preset': channel_preset,
        }

    async def status(request: web.Request) -> web.Response:
        user_id = int(request.match_info['user_id'])
        user = await svc.db.get_user(user_id)
        if user is None or not svc.is_user_ready(user):
            return web.json_response({'error': 'Профиль недоступен.'}, status=404)
        if request.path.endswith('/settings'):
            return web.json_response(await settings_forms(svc, user))
        return web.json_response(await profile_status(user))

    def draft_is_current(user, token, pending):
        uid, channel = user.telegram_user_id, user.target_channel
        state = svc.bot_state
        return (state.pending_parse_confirms.get(token) is pending and pending['channel'] == channel
                and pending['result']['context'].version == state.context_versions.get((uid, channel), 0)
                and (not pending['result'].get('force') or user.is_mod)
                and uid in state.activated_users and not state.is_pending_parse_confirm_stale(pending))

    def stale_draft():
        return web.json_response({'error': 'Черновик устарел. Создай новый.', 'code': 'stale_draft'}, status=409)

    def draft_response(result, token, **extra):
        return web.json_response({
            'text': result['ai_text'] or result['reason'], 'draft_token': token,
            'chat_count': result['chat_count'], 'speech_count': result['speech_count'],
            'analysis_reason': result.get('analysis_reason', ''), **extra,
        })

    async def action(request: web.Request) -> web.Response:
        user_id = int(request.match_info['user_id'])
        action_name = request.match_info['action']
        user = await svc.db.get_user(user_id)
        if user is None or not svc.is_user_ready(user):
            return web.json_response({'error': 'Профиль недоступен.'}, status=404)

        try:
            if action_name == 'preference' and autoplay is not None:
                try:
                    payload = await request.json()
                    if not isinstance(payload, dict):
                        raise ValueError("Некорректная оценка.")
                    autoplay.record_preference(user_id, payload.get('sample_id'), payload.get('preferred'), payload.get('rejected'))
                except ValueError as exc:
                    return web.json_response({'error': str(exc)}, status=400)
                return web.json_response(await profile_status(user))
            if action_name == 'settings':
                try:
                    await apply_setting(svc, user, await request.json())
                except ValueError as exc:
                    return web.json_response({'error': str(exc)}, status=400)
                return web.json_response(await settings_forms(svc, await svc.db.get_user(user_id)))
            if action_name == 'preset':
                try:
                    payload = await request.json()
                    channel = payload.get('channel') if isinstance(payload, dict) else None
                    preset = payload.get('preset_id') if isinstance(payload, dict) else None
                    if not isinstance(channel, str) or not isinstance(preset, str):
                        raise ValueError
                    await svc.set_channel_chat_preset(user_id, channel, preset)
                except ValueError:
                    return web.json_response({'error': 'Укажи имя Twitch-канала и выбери доступный пресет.'}, status=400)
                return web.json_response(await profile_status(user))
            if action_name == 'mood':
                try:
                    payload = await request.json()
                    mood = payload.get('reply_mood') if isinstance(payload, dict) else None
                    if not isinstance(mood, str) or mood not in PARSE_REPLY_MOOD_LABELS:
                        raise ValueError
                    updated = await svc.set_parse_reply_mood(user_id, mood)
                except ValueError:
                    return web.json_response({'error': 'Выбери настроение из списка.'}, status=400)
                if updated is None:
                    return web.json_response({'error': 'Не удалось сохранить настроение.'}, status=409)
                return web.json_response(await profile_status(user))
            if action_name == 'disconnect':
                await svc.disconnect_user(user_id)
                if autoplay is not None:
                    await autoplay.stop(user_id)
                return web.json_response(await profile_status(user))
            if action_name in {'recording', 'clear'}:
                try:
                    payload = await request.json()
                except ValueError:
                    return web.json_response({'error': 'Ожидается JSON.'}, status=400)
                if not isinstance(payload, dict) or payload.get('channel') != user.target_channel:
                    return web.json_response({'error': 'Канал изменился. Обнови страницу.'}, status=409)
                if action_name == 'recording':
                    if type(payload.get('enabled')) is not bool:
                        return web.json_response({'error': 'Выбери состояние записи.'}, status=400)
                    try:
                        await svc.set_recording(user, payload['enabled'])
                    except ValueError as exc:
                        return web.json_response({'error': str(exc)}, status=409)
                    return web.json_response(await profile_status(user))
            if action_name == 'stop' and autoplay is not None:
                await autoplay.stop(user_id)
                return web.json_response(await profile_status(user))
            if not user.target_channel:
                return web.json_response({'error': 'Выбери Twitch-канал в настройках профиля.'}, status=409)
            if await svc.is_channel_blocked_for_non_mod(user, user.target_channel):
                return web.json_response({'error': 'Twitch-канал заблокирован для этого профиля.'}, status=403)
            if action_name == 'context':
                return web.json_response({'preview': await context_preview(svc, user)})
            if action_name == 'activate':
                await svc.activate_local_user(user)
                return web.json_response(await profile_status(user))
            if user_id not in svc.bot_state.activated_users:
                return web.json_response({'error': 'Сначала подключи профиль.'}, status=409)
            if action_name == 'voice-last':
                return web.json_response({'preview': await recent_voice_preview(svc, user)})
            if action_name == 'clear':
                await svc.clear_context(user, autoplay)
                return web.json_response(await profile_status(user))
            if action_name in {'start', 'start-active'} and autoplay is not None:
                await autoplay.start(user, active=action_name == 'start-active')
                return web.json_response(await profile_status(user))
            if action_name in {'parse', 'parse-force', 'reroll', 'send', 'reject'}:
                if action_name == 'parse-force' and not user.is_mod:
                    return web.json_response({'error': 'Принудительный черновик доступен модератору.'}, status=403)
                with svc.bot_state.parse_operation(user_id) as available:
                    if not available:
                        return web.json_response({'error': 'Парс или отправка уже выполняется.'}, status=409)
                    if action_name in {'reroll', 'send', 'reject'}:
                        try:
                            payload = await request.json()
                        except ValueError:
                            payload = None
                        draft_token = payload.get('draft_token') if isinstance(payload, dict) else None
                        if not isinstance(draft_token, str):
                            return web.json_response({'error': 'Выбери черновик.'}, status=400)
                        pending = svc.bot_state.pending_parse_confirms.get(draft_token)
                        sources = {
                            'send': {'browser', *AUTOPLAY_DRAFT_SOURCES},
                            'reject': AUTOPLAY_DRAFT_SOURCES,
                            'reroll': {'browser', *AUTOPLAY_DRAFT_SOURCES},
                        }[action_name]
                        if not pending or pending.get('source') not in sources or pending['user_id'] != user_id:
                            return stale_draft()
                        if not draft_is_current(user, draft_token, pending):
                            svc.bot_state.pending_parse_confirms.pop(draft_token)
                            return stale_draft()

                        result = pending['result']
                        context = result['context']
                        force_option = {'force': True} if result.get('force') else {}
                        if action_name == 'reroll':
                            auto = pending['source'] in AUTOPLAY_DRAFT_SOURCES
                            if auto and (autoplay is None or
                                         (autoplay.browser_draft(user_id) or {}).get('draft_token') != draft_token):
                                return stale_draft()
                            alternative = await svc.run_parse_for_user(
                                user, context=context, previous_drafts=pending['drafts'],
                                **force_option,
                            )
                            if not draft_is_current(user, draft_token, pending):
                                return stale_draft()
                            if not alternative['ai_text']:
                                return draft_response(result, draft_token, notice=alternative['reason'])
                            new_token = svc.bot_state.create_parse_confirm_token()
                            if auto and not autoplay.replace_browser_draft(user_id, draft_token, new_token):
                                return stale_draft()
                            svc.bot_state.pending_parse_confirms.pop(draft_token, None)
                            svc.bot_state.pending_parse_confirms[new_token] = {
                                **pending, 'result': alternative,
                                'source': 'autoplay_browser' if auto else 'browser',
                                'drafts': (*pending['drafts'][-4:], alternative['ai_text']),
                            }
                            if auto:
                                await autoplay.close_telegram_preview(pending, 'Вариант заменён. Подтверждение в браузере.')
                            return draft_response(alternative, new_token)

                        svc.bot_state.pending_parse_confirms.pop(draft_token)
                        if action_name == 'reject':
                            if autoplay is not None:
                                await autoplay.rejected(user_id, context)
                                await autoplay.close_telegram_preview(pending, 'Отправка отклонена.')
                            return web.json_response({'status': 'Черновик отклонён.'})
                        try:
                            status = await svc.parse.send_reply(user, context, result['ai_text'], **force_option)
                        except Exception:
                            LOGGER.exception('Could not confirm Twitch delivery for profile %s', user_id)
                            status = 'Не удалось подтвердить отправку в Twitch.'
                        if autoplay is not None and pending['source'] in AUTOPLAY_DRAFT_SOURCES:
                            await autoplay.record_delivery(user_id, context, status)
                            await autoplay.close_telegram_preview(pending, status)
                        return web.json_response({'status': status})
                    await svc.cancel_pending_parse_confirms_for_user(user_id, source='browser')
                    force_option = {'force': True} if action_name == 'parse-force' else {}
                    result = await svc.run_parse_for_user(user, **force_option)
                    draft_token = ''
                    if result['ai_text']:
                        draft_token = svc.bot_state.create_parse_confirm_token()
                        svc.bot_state.pending_parse_confirms[draft_token] = {
                            'source': 'browser', 'user_id': user_id, 'channel': user.target_channel,
                            'result': result, 'drafts': (result['ai_text'],), 'created_ts': datetime.now(timezone.utc).timestamp(),
                        }
                return draft_response(result, draft_token)
        except Exception:
            LOGGER.exception('Local UI %s failed for user %s', action_name, user_id)
            return web.json_response({'error': 'Не удалось выполнить действие. Подробности в консоли.'}, status=500)
        return web.json_response({'error': 'Действие недоступно.'}, status=404)

    app = web.Application(middlewares=[protect])
    register_workbench(app, token, autoplay.traces if autoplay is not None else None, observer=observer,
                       storage=observer.file.with_name("workbench_reviews.json"))
    app.on_cleanup.append(observer.close)
    app.router.add_get('/', index)
    if svc is not None:
        app.add_routes([
            web.get('/api/profiles', profiles),
            web.get(r'/api/profiles/{user_id:[0-9]{1,18}}', status),
            web.get(r'/api/profiles/{user_id:[0-9]{1,18}}/settings', status),
            web.post(r'/api/profiles/{user_id:[0-9]{1,18}}/{action:activate|disconnect|mood|parse|parse-force|reroll|send|reject|preset|start|start-active|stop|settings|preference|context|voice-last|recording|clear}', action),
        ])
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, '127.0.0.1', port).start()
    except BaseException:
        await runner.cleanup()
        raise
    return runner
