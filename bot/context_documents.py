import asyncio
import logging

from aiogram import BaseMiddleware
from aiogram.dispatcher.flags import get_flag
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.methods import DeleteMessage, DeleteMessages
from aiogram.types import CallbackQuery, Message

from .core_defs import BTN_API_KEYS_LEGACY, BTN_CHANGE_CHANNEL_PREFIX, menu_keyboard


LOGGER = logging.getLogger(__name__)
MENU_BUTTONS = {button.text for row in menu_keyboard("").keyboard for button in row}
MENU_BUTTONS.add(BTN_API_KEYS_LEGACY)


class ContextDocuments(BaseMiddleware):
    def __init__(self) -> None:
        self._messages: dict[tuple[int, int], list[int]] = {}
        self._retry: dict[tuple[int, int], set[int]] = {}
        self._cleanups: set[asyncio.Task] = set()

    async def __call__(self, handler, event, data):
        exporting = bool(get_flag(data, "context_document"))
        if isinstance(event, Message):
            text = (event.text or "").strip()
            is_command = any(entity.type == "bot_command" and entity.offset == 0 for entity in event.entities or ())
            if not (exporting or text in MENU_BUTTONS or text.startswith(BTN_CHANGE_CHANNEL_PREFIX) or is_command):
                return await handler(event, data)
            chat, user = event.chat, event.from_user
        elif isinstance(event, CallbackQuery) and event.message is not None:
            chat, user = event.message.chat, event.from_user
        else:
            return await handler(event, data)
        if user is None:
            return await handler(event, data)

        key = (chat.id, user.id)
        previous = self._messages.pop(key, [])
        to_delete = self._retry.pop(key, set()).union(previous)
        if to_delete:
            self._schedule_delete(event.bot, key, to_delete)
        if not exporting:
            return await handler(event, data)

        # An empty entry lets a later button invalidate an upload still in progress.
        current: list[int] = []
        self._messages[key] = current
        try:
            sent = await handler(event, data)
            if isinstance(sent, Message):
                current.extend((event.message_id, sent.message_id))
                if self._messages.get(key) is not current:
                    self._schedule_delete(event.bot, key, set(current))
            return sent
        finally:
            if not current and self._messages.get(key) is current:
                self._messages.pop(key)

    def _schedule_delete(self, bot, key: tuple[int, int], ids: set[int]) -> None:
        task = asyncio.create_task(self._delete(bot, key, ids))
        self._cleanups.add(task)
        task.add_done_callback(self._cleanups.discard)

    async def _delete(self, bot, key: tuple[int, int], ids: set[int]) -> None:
        chat_id, _ = key
        try:
            ordered = sorted(ids)
            for start in range(0, len(ordered), 100):
                batch = ordered[start:start + 100]
                try:
                    await bot(DeleteMessages(chat_id=chat_id, message_ids=batch), request_timeout=5)
                except TelegramBadRequest:
                    # In a group the bot may be allowed to delete only its own message.
                    for message_id in batch:
                        try:
                            await bot(DeleteMessage(chat_id=chat_id, message_id=message_id), request_timeout=5)
                        except TelegramBadRequest:
                            pass
                        ids.discard(message_id)
                ids.difference_update(batch)
        except TelegramAPIError:
            self._retry.setdefault(key, set()).update(ids)
            LOGGER.warning("Could not remove context messages in chat %s", chat_id, exc_info=True)

    async def close(self) -> None:
        await asyncio.gather(*self._cleanups)
