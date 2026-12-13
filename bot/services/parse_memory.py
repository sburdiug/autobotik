from datetime import datetime, timezone
from difflib import SequenceMatcher
import re
from typing import Any

from ml.window_analysis import WindowAnalysis

_MENTION = re.compile(r"@[a-z0-9_]+", re.IGNORECASE)
_WORDS = re.compile(r"\w+", re.UNICODE)
_NUMBERS = re.compile(r"\d+")
_CONTEXT_FEEDBACK = frozenset("ага ахаха да лол ну о ой ок ого очень прямо реально прям".split())
_NEGATION = frozenset("не нет без никто never no not without".split())
_AUTO_SEND_DELAYS = (180, 120, 75, 45, 20, 0)
_MIN_STRENGTH = (1.0, 0.92, 0.80, 0.70, 0.60, 0.50)
_SAME_CONTEXT_SECONDS = 300


def _words(text: str) -> list[str]:
    return _WORDS.findall(_MENTION.sub("", text).casefold().replace("ё", "е"))


def similar_reply(first: str, second: str) -> bool:
    left, right = _words(first), _words(second)
    if not left or not right:
        return bool(first.strip()) and first.strip().casefold() == second.strip().casefold()
    if left == right:
        return True
    if min(len(left), len(right)) < 3:
        return False
    left_set, right_set = set(left), set(right)
    left_text, right_text = " ".join(left), " ".join(right)
    if _NUMBERS.findall(left_text) != _NUMBERS.findall(right_text) or (left_set ^ right_set) & _NEGATION:
        return False
    overlap = len(left_set & right_set) / len(left_set | right_set)
    return overlap >= 0.74 or SequenceMatcher(None, left_text, right_text).ratio() >= 0.86


def context_already_answered(history: list[dict[str, Any]], topic: str, focus: str) -> bool:
    if not topic or not focus:
        return False
    now = datetime.now(timezone.utc)
    return any(
        (now - row["sent_at"]).total_seconds() <= _SAME_CONTEXT_SECONDS
        and similar_reply(topic, row["topic"])
        and _same_focus(focus, row["focus"])
        for row in history
    )


def _same_focus(current: str, previous: str) -> bool:
    # Twitch display names are transport metadata and may differ across the same question.
    current = re.sub(r"^[a-z0-9_]{1,25}:\s+", "", current, flags=re.IGNORECASE)
    previous = re.sub(r"^[a-z0-9_]{1,25}:\s+", "", previous, flags=re.IGNORECASE)
    if not similar_reply(current, previous):
        return False
    left, right = set(_words(current)), set(_words(previous))
    changed = left ^ right
    if any(any(character.isdigit() for character in term) for term in changed):
        return False
    return all(
        term in _CONTEXT_FEEDBACK
        or any(SequenceMatcher(None, term, old).ratio() >= 0.86 for old in right if len(old) >= 4)
        for term in left - right
    )


def auto_send_wait_seconds(history: list[dict[str, Any]], frequency: int) -> int:
    if not history:
        return 0
    elapsed = (datetime.now(timezone.utc) - history[0]["sent_at"]).total_seconds()
    return max(0, int(_AUTO_SEND_DELAYS[frequency] - elapsed + 0.999))


def auto_reply_decision(
    analysis: WindowAnalysis, history: list[dict[str, Any]], frequency: int,
) -> tuple[str, str]:
    if context_already_answered(history, analysis.topic, analysis.focus):
        return "skip", "Эта реплика по теме уже обработана."
    if analysis.action in {"skip", "wait"}:
        return analysis.action, analysis.action_reason
    if analysis.chat_wave and not analysis.reply_score.ready:
        return "wait", f"Баллы реакции {analysis.reply_score.score:.2f} / {analysis.reply_score.threshold:.2f}"
    if (wait := auto_send_wait_seconds(history, frequency)) > 0:
        return "wait", f"До следующей реплики {wait} с."
    if not analysis.focus or analysis.strength < _MIN_STRENGTH[frequency]:
        detail = f" {analysis.reason}." if analysis.reason else ""
        return "wait", f"В окне пока недостаточно повода для ответа.{detail}"
    return "respond", analysis.action_reason or analysis.reason or analysis.guidance
