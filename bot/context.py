import re
from dataclasses import dataclass

from .state import BotState
from db import Database
from ml.window_embeddings import LocalWindowEncoder
from translator import OpenAIParseResponder, OpenAITranslator
from twitch import TwitchManager
from voice import TwitchVoiceManager


@dataclass
class BotContext:
    db: Database
    bot_state: BotState
    twitch_manager: TwitchManager
    voice_manager: TwitchVoiceManager
    voice_max_retention_minutes: int
    parse_responder: OpenAIParseResponder
    parse_prompt_text: str
    translator: OpenAITranslator
    twitch_emote_pattern: re.Pattern[str] | None
    twitch_emote_prompt_hints: list[str]
    chat_presets_enabled: bool = False
    parse_encoder: LocalWindowEncoder | None = None
    parse_analysis_method: str = "lexical"
