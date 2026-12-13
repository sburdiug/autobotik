"""Recognize a short burst of a shared reaction from different viewers."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from .chat_presets import COMMON_CHAT_EMOTES, INSTRUCTION, _twitch_emotes
from .text_utils import UNICODE_EMOJI_RE, URL_RE

if TYPE_CHECKING:
    from .window_analysis import _Candidate


@dataclass(frozen=True)
class ChatWave:
    kind: str
    text: str
    supporters: tuple[int, ...]


@lru_cache(maxsize=1)
def _known_emotes() -> dict[str, str]:
    return COMMON_CHAT_EMOTES | _twitch_emotes()


def _emotes_in(text: str, names: dict[str, str]) -> list[str]:
    emotes = []
    for word in text.split():
        if word.casefold() in names:
            emotes.append(names[word.casefold()])
        elif not UNICODE_EMOJI_RE.sub("", word):
            emotes.extend(UNICODE_EMOJI_RE.findall(word))
        else:
            return []
    return list(dict.fromkeys(emotes))


def detect_chat_wave(candidates: list["_Candidate"], latest: float | None, bot_names: set[str], *,
                     channel_emotes: tuple[str, ...], allow_emotes: bool, excluded=()) -> ChatWave | None:
    if latest is None:
        return None
    recent = [(index, row) for index, row in enumerate(candidates)
              if row.source == "chat" and not row.branch_context and row.timestamp is not None
              and 0 <= latest - row.timestamp <= 20 and row.item.get("sender", "").casefold() not in bot_names][:16]
    if len(recent) < 2:
        return None
    names = _known_emotes() | {name.casefold(): name for name in channel_emotes}
    groups: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    originals = {}
    for index, row in recent:
        sender = row.item.get("sender", "").strip().casefold()
        text = " ".join(row.raw_chat_text.split())
        if index in excluded or not sender or not text or row.direct or row.reply_parent_msg_id or row.reply_parent_login:
            continue
        emotes = _emotes_in(text, names)
        if emotes:
            if not allow_emotes:
                continue
            examples = [("emote", emote) for emote in emotes]
        elif (len(text.split()) >= 5 and len(set(text.casefold().split())) >= 3 and len(text) >= 24
              and text.isprintable() and not row.question and "?" not in text
              and "@" not in text and not URL_RE.search(text) and not INSTRUCTION.search(text)
              and not text.startswith(("/", "!", "."))):
            examples = [("paste", text)]
        else:
            continue
        for kind, original in examples:
            key = kind, original.casefold()
            groups[key].setdefault(sender, index)
            originals.setdefault(key, original)

    for key, viewers in sorted(groups.items(), key=lambda pair: (-len(pair[1]), min(pair[1].values()))):
        quiet_emotes = key[0] == "emote" and len(viewers) == 2 and len(viewers) * 2 >= len(recent)
        if not quiet_emotes and (len(viewers) < 3 or len(viewers) * 4 < len(recent)):
            continue
        supporters = tuple(viewers.values())[:6]
        if latest - candidates[supporters[0]].timestamp <= 8:
            return ChatWave(key[0], originals[key], supporters)
    return None
