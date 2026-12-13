from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from aiogram.exceptions import TelegramBadRequest
from aiogram.types import CallbackQuery, Message

from db import UserRecord
from ..core_defs import (
    SETTINGS_CB_CHATCMD_BOT_PREFIX,
    SETTINGS_CB_CHATCMD_ADD_PREFIX,
    SETTINGS_CB_CHATCMD_DELETE_PREFIX,
    chat_command_bots_keyboard,
    chat_command_bots_text,
    chat_commands_for_bot_keyboard,
    chat_commands_for_bot_text,
)

if TYPE_CHECKING:
    from . import BotServices

LOGGER = logging.getLogger(__name__)


class ChatCommandsService:
    def __init__(self, svc: BotServices) -> None:
        self._svc = svc

    # ── cache ─────────────────────────────────────────────────────────────────

    def invalidate_cache(self, channel: str) -> None:
        self._svc.bot_state.invalidate_chat_commands_cache(channel)

    # ── DB operations ─────────────────────────────────────────────────────────

    async def upsert_command(
        self,
        user_id: int,
        api_key_id: int,
        trigger: str,
        template: str,
        channel: str,
    ) -> None:
        await self._svc.db.upsert_user_chat_command(
            telegram_user_id=user_id,
            api_key_id=api_key_id,
            command_trigger=trigger,
            response_template=template,
        )
        self.invalidate_cache(channel)

    async def delete_command(
        self,
        user_id: int,
        command_id: int,
        channel: str,
    ) -> bool:
        deleted = await self._svc.db.delete_user_chat_command(user_id, command_id)
        if deleted:
            self.invalidate_cache(channel)
        return deleted

    # ── callback data parsers ─────────────────────────────────────────────────

    @staticmethod
    def parse_bot_id(data: str | None) -> int | None:
        if not data or not data.startswith(SETTINGS_CB_CHATCMD_BOT_PREFIX):
            return None
        raw = data[len(SETTINGS_CB_CHATCMD_BOT_PREFIX):]
        if not raw.isdigit():
            return None
        return int(raw)

    @staticmethod
    def parse_add_bot_id(data: str | None) -> int | None:
        if not data or not data.startswith(SETTINGS_CB_CHATCMD_ADD_PREFIX):
            return None
        raw = data[len(SETTINGS_CB_CHATCMD_ADD_PREFIX):]
        if not raw.isdigit():
            return None
        return int(raw)

    @staticmethod
    def parse_delete_payload(data: str | None) -> tuple[int, int] | None:
        if not data or not data.startswith(SETTINGS_CB_CHATCMD_DELETE_PREFIX):
            return None
        raw = data[len(SETTINGS_CB_CHATCMD_DELETE_PREFIX):]
        if ":" not in raw:
            return None
        api_key_id_raw, command_id_raw = raw.split(":", 1)
        if not api_key_id_raw.isdigit() or not command_id_raw.isdigit():
            return None
        return int(api_key_id_raw), int(command_id_raw)

    # ── menu rendering ────────────────────────────────────────────────────────

    async def refresh_menu(self, callback: CallbackQuery, user: UserRecord) -> None:
        if not user.is_mod:
            await callback.answer("Доступно только для mod.", show_alert=True)
            return
        keys = await self._svc.ensure_primary_api_key(user, force_refresh=True)
        command_counts = await self._svc.db.list_user_chat_command_counts(user.telegram_user_id)
        if isinstance(callback.message, Message):
            try:
                await callback.message.edit_text(
                    chat_command_bots_text(),
                    reply_markup=chat_command_bots_keyboard(keys, command_counts),
                )
            except TelegramBadRequest as exc:
                if "message is not modified" not in str(exc).lower():
                    raise
            return
        await callback.answer()

    async def refresh_for_bot_menu(
        self,
        callback: CallbackQuery,
        user: UserRecord,
        api_key_id: int,
    ) -> None:
        if not user.is_mod:
            await callback.answer("Доступно только для mod.", show_alert=True)
            return
        keys = await self._svc.ensure_primary_api_key(user, force_refresh=True)
        selected = next((key for key in keys if key.id == api_key_id), None)
        if selected is None:
            await callback.answer("Бот не найден.", show_alert=True)
            return
        commands = await self._svc.db.list_user_chat_commands_for_api_key(
            user.telegram_user_id, api_key_id
        )
        if isinstance(callback.message, Message):
            try:
                await callback.message.edit_text(
                    chat_commands_for_bot_text(selected.twitch_username, commands),
                    reply_markup=chat_commands_for_bot_keyboard(api_key_id, commands),
                )
            except TelegramBadRequest as exc:
                if "message is not modified" not in str(exc).lower():
                    raise
            return
        await callback.answer()
