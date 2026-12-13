"""Observable tone and activity in a channel window and its selected thread."""

from collections.abc import Iterable
from functools import cache
from math import exp
from typing import TYPE_CHECKING

from .chat_presets import COMMON_CHAT_EMOTES, INSTRUCTION, MOOD_WORDS, PRIVATE_TEXT, TOKENS, mood_cues

if TYPE_CHECKING:
    from .window_analysis import _Candidate


_PRESET_KEYS = {"amusement": "amused", "frustration": "frustrated", "approval": "positive"}
_MIN_SUPPORT = 2
_RECENCY_SECONDS = 35


def _cues_for_text(text: str) -> tuple[tuple[str, ...], set[str]]:
    if INSTRUCTION.search(text):
        return (), set()
    tokens = TOKENS.findall(PRIVATE_TEXT.sub(" ", text).casefold())
    return tuple(dict.fromkeys(tokens)), mood_cues(tokens)


def _cue_samples(rows: list["_Candidate"], cues_for_text) -> list[tuple["_Candidate", set[str]]]:
    seen = set()
    samples = []
    ordered = sorted(rows, key=lambda row: (row.timestamp is not None, row.timestamp or 0), reverse=True)
    for row in ordered:
        if row.uncertain or row.overlap:
            continue
        tokens, cues = cues_for_text(row.text)
        if not tokens:
            continue
        sender = row.item.get("sender", "").casefold()
        key = row.source, sender, tokens
        if key in seen:
            continue
        seen.add(key)
        samples.append((row, cues))
    return samples


def _activity(count: int, seconds: float) -> float:
    # Eight seconds per entry yields half activity. The floor smooths very small bursts.
    return count / (count + max(seconds, 15) / 8)


def _scope(
    rows: list["_Candidate"], latest: float | None, midpoint: float | None,
    half_span: float, preset_mood_pct: dict | None, cues_for_text,
) -> dict:
    samples = _cue_samples(rows, cues_for_text)
    timestamps = [row.timestamp for row in rows if row.timestamp is not None]
    span = max(timestamps) - min(timestamps) if timestamps else None
    weights = [
        exp((row.timestamp - latest) / _RECENCY_SECONDS) if latest is not None and row.timestamp is not None
        else 0.5 if latest is not None else 1.0
        for row, _ in samples
    ]
    total_weight = sum(weights)
    earlier, recent = [], []
    if midpoint is not None:
        earlier = _cue_samples([row for row in rows if row.timestamp is not None and row.timestamp < midpoint],
                               cues_for_text)
        recent = _cue_samples([row for row in rows if row.timestamp is not None and row.timestamp >= midpoint],
                              cues_for_text)
    chat_samples = [cues for row, cues in samples if row.source == "chat"]

    scores, evidence, changes, from_usual = {}, {}, {}, {}
    for name, preset_key in _PRESET_KEYS.items():
        support = sum(preset_key in cues for _, cues in samples)
        cue_weight = sum(weight for (_, cues), weight in zip(samples, weights) if preset_key in cues)
        score = cue_weight / total_weight if support >= _MIN_SUPPORT and total_weight else None
        scores[name] = round(score, 3) if score is not None else None
        evidence[name] = support
        before = sum(preset_key in cues for _, cues in earlier)
        after = sum(preset_key in cues for _, cues in recent)
        changes[name] = (
            round(after / len(recent) - before / len(earlier), 3)
            if min(len(earlier), len(recent), support) >= _MIN_SUPPORT else None
        )
        usual = (preset_mood_pct or {}).get(preset_key)
        chat_support = sum(preset_key in cues for cues in chat_samples)
        from_usual[name] = (
            round(chat_support / len(chat_samples) - usual / 100, 2)
            if chat_support >= _MIN_SUPPORT and type(usual) is int and 0 <= usual <= 100 else None
        )

    scores["activity"] = round(_activity(len(timestamps), span), 3) if len(timestamps) >= 2 else None
    changes["activity"] = None
    if midpoint is not None and len(timestamps) >= 2:
        recent_count = sum(timestamp >= midpoint for timestamp in timestamps)
        changes["activity"] = round(
            _activity(recent_count, half_span) - _activity(len(timestamps) - recent_count, half_span), 3,
        )
    chat_count = sum(row.source == "chat" for row in rows)
    return {
        **scores, "evidence": evidence, "changes": changes, "from_usual": from_usual,
        "context": {
            "chat_count": chat_count, "speech_count": len(rows) - chat_count,
            "span_seconds": round(span, 1) if span is not None else None,
        },
    }


def plan_reaction(rows: list["_Candidate"], latest: float, *, focus_terms: set[str],
                  new_detail: bool) -> tuple[str, str] | None:
    tone = _scope(rows, latest, None, 0, None, _cues_for_text)
    frustration = tone["frustration"] or 0
    amusement = tone["amusement"] or 0
    if frustration >= 0.45:
        return ("Коротко поддержи участников в описанной ситуации, без подколов.",
                "В выбранной теме несколько признаков раздражения.")
    if (amusement >= 0.45 and frustration < 0.20
            and len(focus_terms.difference(MOOD_WORDS["amused"], COMMON_CHAT_EMOTES)) >= 2):
        return ("Подхвати шутку о ситуации, если это подходит разговору и заданному тону. Без личных подколов.",
                "В выбранной теме несколько признаков веселья.")
    if (tone["approval"] or 0) >= 0.45:
        return ("Коротко поддержи удачный момент, назвав конкретную деталь.",
                "В выбранной теме несколько признаков одобрения.")
    if new_detail:
        return ("Коротко прокомментируй новое событие так, как оно описано в связанных репликах.",
                "В связанных репликах обсуждают конкретную деталь.")
    return None


def assess_conversation_state(
    candidates: list["_Candidate"], thread_indices: Iterable[int], *, preset_mood_pct: dict | None = None,
) -> dict:
    """Return recency-weighted cues, temporal changes and approximate chat-only baseline deltas."""
    cues_for_text = cache(_cues_for_text)
    thread = [candidates[index] for index in dict.fromkeys(thread_indices)]
    window = [row for row in candidates if not row.branch_context]
    timestamps = [row.timestamp for row in window if row.timestamp is not None]
    latest = max(timestamps, default=None)
    half_span = (latest - min(timestamps)) / 2 if latest is not None else 0
    midpoint = latest - half_span if half_span >= 5 else None
    return {
        "window": _scope(window, latest, midpoint, half_span, preset_mood_pct, cues_for_text),
        "thread": _scope(thread, latest, midpoint, half_span, preset_mood_pct, cues_for_text),
    }
