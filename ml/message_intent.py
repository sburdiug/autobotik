"""Observable message roles and candidate evidence for a reply in the current window."""

import re

from .dialogue_threads import _CLOCK, _non_answer, _typed_answer, short_reaction
from .reply_scoring import content_words


_PERSONAL = re.compile(
    r"\b(?:сколько (?:тебе|вам) лет|скільки тобі років|how old are you|"
    r"работаешь|учишься|живёшь|живешь|играешь|ты можешь просто|"
    r"как вы познакомились|как тебя зовут|ты (?:видела?|женат|замужем|парень|девушка|мужик)|"
    r"ты (?:считаешь|думаешь|относишься)|ты мне (?:так и )?не ответил[аи]?|"
    r"за сколько (?:ты )?[а-яё]+шь|"
    r"у тебя (?:есть|был[оаи]?|не был[оаи]?)|where do you live|what is your name)\b", re.I,
)
_PUBLIC = re.compile(r"^(?:чат(?:ик)?|народ|ребята|друзья|парни|chat|guys)\b", re.I)
_GREETING_ONLY = re.compile(r"(?:ку|привет|здарова|даров[а]?|hi|hey|hello|привіт)(?: всем| чат)?[.!, )]*", re.I)
_QUANTITY = re.compile(r"\b(?:\d+(?:[.,]\d+)?|один|одна|одно|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять)\b", re.I)


def describe(row, turn, *, playback=False):
    if row.source == "speech":
        target = "speech"
    elif row.direct:
        target = "bot"
    elif row.reply_parent_login or row.text.startswith("@") and turn.mentions:
        target = "other"
    elif playback or row.question and not _PUBLIC.match(turn.body) and _PERSONAL.search(turn.body):
        target = "personal"
    else:
        target = "chat"

    if row.uncertain or row.overlap:
        kind = "uncertain"
    elif playback:
        kind = "playback"
    elif short_reaction(turn.body):
        kind = "reaction"
    elif turn.question:
        kind = turn.question
    elif _GREETING_ONLY.fullmatch(turn.body):
        kind = "greeting"
    elif row.reply_parent_msg_id or target == "other":
        kind = "reply"
    else:
        kind = "statement"
    return {"kind": kind, "recipient": target}


def fact_sources(candidates, turns, selected, links, parts, included):
    """Require a matching kind of detail as well as a connection to this question."""
    focus = turns[selected]
    topic = content_words(focus.terms)
    children = {link.child for link in links if link.parent == selected}
    contributing = {part["event_id"] for part in parts if part["kind"] in {"new_detail", "related_fact", "reaction"}}
    matches = []
    for i in dict.fromkeys(included):
        row, turn = candidates[i], turns[i]
        if (i == selected or row.uncertain or row.overlap or turn.question or _non_answer(turn.body.casefold())
                or i not in children and row.event_id not in contributing):
            continue
        shared = not topic.isdisjoint(turn.terms)
        if not shared and (i not in children or row.source != "chat"):
            continue
        if focus.question == "time":
            fits = _typed_answer(focus, turn, same_source=row.source == "chat")
        else:
            fits = _QUANTITY.search(_CLOCK.sub(" ", turn.body))
        if fits:
            matches.append(row.event_id)
    return matches


def tone_hint(state):
    # Keep a local thread separate from the rest of the chat.
    scope = "thread" if state["thread"]["context"]["chat_count"] + state["thread"]["context"]["speech_count"] else "window"
    signals = state[scope]
    tone = next((name for name in ("frustration", "amusement", "approval")
                 if (signals.get(name) or 0) >= 0.45), "")
    return {"tone": tone, "scope": scope, "count": signals["evidence"].get(tone, 0)}
