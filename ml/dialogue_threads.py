from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import ndarray

    from .window_analysis import _Candidate


_MAX_TURNS = 6
_MAX_GAP = 45
_MAX_RECIPROCAL_GAP = 90
_MIN_LINK = 0.55
_MIN_MARGIN = 0.09
_QUESTION_FORMS = {
    "time": re.compile(r"\b(?:когда|во сколько|в котором часу|коли|о котрій|when|what time)\b"),
    "quantity": re.compile(r"\b(?:сколько|скільки|how many|how much)\b"),
    "cause": re.compile(r"\b(?:почему|зачем|чому|чого|навіщо|why)\b"),
    "open": re.compile(r"\b(?:кто|кем|кого|кому|что|чем|где|куда|откуда|чей|како\w*|каку\w*|каки\w*|как|who|what|where|which|how)\b"),
}
_EXACT_TIME = re.compile(r"\b(?:во сколько|в котором часу|о котрій|what time)\b", re.I)
_CLOCK = re.compile(
    r"\b(?:(?:[01]?\d|2[0-3])[:.][0-5]\d|(?:в|к|о|at)\s+(?:[01]?\d|2[0-3])(?:[:.][0-5]\d)?|"
    r"(?:в|к|о|at)\s+(?:час|два|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|"
    r"полдень|полночь)|через \d+\s*(?:мин\w*|час\w*))\b", re.I,
)
_ANSWER_FORMS = {
    "time": re.compile(
        r"\b(?:сегодня|завтра|послезавтра|вчера|утром|вечером|в полдень|"
        r"(?:в|на) (?:понедельник|вторник|среду|четверг|пятницу|субботу|воскресенье)|"
        r"через \d+|(?:в|к) \d{1,2}|\d{1,2}:\d{2}|today|tomorrow|yesterday|"
        r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    ),
    "quantity": re.compile(r"^(?:около |примерно |about )?\d+\b"),
    "cause": re.compile(r"\b(?:потому что|из-за|тому що|бо|because)\b"),
    "polar": re.compile(r"^(?:(?:да|нет|ага|угу|неа|yes|no|yep|nope)\b|не[!.…]*$)"),
}
_REACTION = re.compile(r"^(?:а|ну|тогда|ого|понятно|всё ясно|oh|so|got it)\b", re.IGNORECASE)
_GREETING = re.compile(r"^(?:ку|привет|даров[а]?|здарова|hi|hey|hello)\b", re.IGNORECASE)
_BACKCHANNEL = re.compile(
    r"(?:ну\s+)?(?:хм+|мм+|мг+м?|h+m+|эм+|ого+|угу+|ага+|ясно|понятно|ок(?:ей)?|ладно|"
    r"спс|спасибо|дякую|thanks|ok(?:ay)?|лол|[ах]{4,}|lol+|lmao|x+d+|кек|плюсую|согл(?:асен|асна)?)"
    r"[\s.,!?…()]*|[+!?…]+", re.IGNORECASE,
)
_EXCLAMATION = re.compile(r"^(?:а\s+)?(?:как|како[йея]|какие|какую)\b.*(?:!|\bклянусь\b)", re.I)
_NON_ANSWER = re.compile(
    r"\b(?:не знаю|без понятия|хз|не уверен[а]?|может быть|don't know|no idea|maybe|"
    r"лол|кек|[ах]{4,}|lol|lmao|kappa|omegalul|пофиг|без разницы)\b"
    r"|^(?:спасибо|спс|пожалуйста|понятно|ясно|ок|ладно|ого|круто|интересный вопрос|"
    r"thanks|thank you|okay|ok|got it|good question)\b"
)


@dataclass(frozen=True)
class _Turn:
    sender: str
    mentions: frozenset[str]
    body: str
    terms: frozenset[str]
    question: str


@dataclass(frozen=True)
class ReplyLink:
    parent: int
    child: int
    confidence: float
    reason: str


def _turn(row: "_Candidate") -> _Turn:
    from .window_analysis import _MENTION, _question, _terms

    body = _MENTION.sub("", row.text).strip(" ,:—-")
    sender = row.item.get("sender", "").casefold().lstrip("@")
    mentions = frozenset(name.casefold() for name in _MENTION.findall(row.text))
    question = ""
    text = body.casefold()
    if row.question or _question(body) or text.startswith(("во сколько ", "а во сколько ")):
        # A dependent time clause (e.g. «он ждёт, когда начнётся матч?») is not a request for a time.
        main = re.split(r"\b(?:жд[её]т|ждут|жд[её]шь|ждал[аи]?|дождаться),?\s+когда\b", text, maxsplit=1)[0]
        question = next((form for form, rule in _QUESTION_FORMS.items() if rule.search(main)), "polar")
    return _Turn(sender, mentions, body, frozenset(_terms(body)), question)


def _typed_answer(question: _Turn, reply: _Turn, *, same_source: bool) -> bool:
    # A standalone yes/no or time in speech can belong to another conversation.
    if not same_source and question.terms.isdisjoint(reply.terms):
        return False
    text = reply.body.casefold()
    if reply.question or _non_answer(text):
        return False
    if question.question == "time":
        if _CLOCK.search(text):
            return True
        if _EXACT_TIME.search(question.body):
            return False
    if question.question == "quantity":
        text = _CLOCK.sub(" ", text)
    rule = _ANSWER_FORMS.get(question.question)
    return bool(rule and rule.search(text))


def short_reaction(text: str) -> bool:
    text = text.strip()
    return bool(_BACKCHANNEL.fullmatch(text) or "?" not in text and _EXCLAMATION.match(text))


def _non_answer(text: str) -> bool:
    return bool(_GREETING.match(text) or _NON_ANSWER.search(text)
                or short_reaction(text) and not _ANSWER_FORMS["polar"].match(text))


def _link_score(
    parent: "_Candidate", child: "_Candidate", previous: _Turn, current: _Turn,
    gap: float, similarity: float,
) -> float:
    if (parent.overlap or child.uncertain or child.overlap
            or (parent.source == child.source == "speech")
            or (previous.sender and previous.sender == current.sender)
            or not current.body):
        return 0.0
    if parent.uncertain and (parent.item.get("speaker") == "mixed" or gap > 12 or similarity < 0.50):
        return 0.0

    explicit = bool(previous.sender and current.mentions == {previous.sender})
    if current.mentions and not explicit:
        return 0.0
    reciprocal = bool(current.sender and current.sender in previous.mentions)
    answer = _typed_answer(previous, current, same_source=parent.source == child.source)
    if previous.mentions and not reciprocal and not parent.direct and not (explicit and answer):
        return 0.0
    if gap > _MAX_GAP and not (explicit and reciprocal):
        return 0.0

    proximity = max(0.0, 1 - gap / _MAX_GAP)
    if explicit:
        greeting = _GREETING.match(current.body)
        if not reciprocal and (
            (greeting and not _GREETING.match(previous.body))
            or (not greeting and similarity < 0.24 and (not previous.question or current.question))
        ):
            return 0.0
        mutual_bonus = 0.19 * reciprocal
        if gap > _MAX_GAP:
            mutual_bonus *= (_MAX_RECIPROCAL_GAP - gap) / (_MAX_RECIPROCAL_GAP - _MAX_GAP)
        return 0.78 + 0.30 * similarity + mutual_bonus + 0.15 * answer + 0.18 * proximity
    if not current.terms or current.terms == previous.terms:
        return 0.0
    if answer and gap <= (8 if previous.question == "polar" else 16):
        return 0.46 + 0.40 * similarity + 0.13 * proximity + 0.17 * reciprocal
    if similarity >= 0.33 and (previous.question or parent.source != child.source or _REACTION.match(current.body)):
        return 0.32 + 0.55 * similarity + 0.13 * proximity + 0.17 * reciprocal
    if reciprocal and gap <= 12 and _REACTION.match(current.body):
        return 0.49 + 0.15 * proximity
    return 0.0


def _unique_best(scored: list[tuple[float, int]]) -> tuple[float, int] | None:
    if scored:
        scored.sort(reverse=True)
        if len(scored) == 1 or scored[0][0] - scored[1][0] >= _MIN_MARGIN:
            return scored[0]
    return None


def reply_links(candidates: list["_Candidate"], similarities: "ndarray", *, turns=None) -> list[ReplyLink]:
    if turns is None:
        turns = [_turn(row) for row in candidates]
    links = []
    by_message_id = {
        row.twitch_message_id: index for index, row in enumerate(candidates)
        if row.twitch_message_id
    }
    # Candidates come from _align in descending order by completed timestamp.
    for index, child in enumerate(candidates):
        explicit = by_message_id.get(child.reply_parent_msg_id)
        if explicit is not None and explicit != index:
            parent = candidates[explicit]
            if parent.timestamp is None or child.timestamp is None or parent.timestamp <= child.timestamp:
                links.append(ReplyLink(explicit, index, 1.0, "twitch_reply"))
            continue
        if child.timestamp is None or child.branch_context:
            continue
        child_start = child.start if child.start is not None else child.timestamp
        scores = []
        for parent_index in range(index + 1, len(candidates)):
            parent = candidates[parent_index]
            if parent.timestamp is None or child_start - parent.timestamp > _MAX_RECIPROCAL_GAP:
                break
            if parent.branch_context:
                continue
            gap = child_start - parent.timestamp
            if gap <= 0:
                continue
            # The exact parent was already checked; only legacy chat rows may lack its ID.
            if child.reply_parent_msg_id and (parent.twitch_message_id or parent.source != "chat"):
                continue
            if child.reply_parent_login and child.reply_parent_login != turns[parent_index].sender:
                continue
            score = _link_score(
                parent, child, turns[parent_index], turns[index], gap, similarities[index, parent_index],
            )
            if score >= _MIN_LINK:
                scores.append((score, parent_index))
        best = _unique_best(scores)
        if best is not None:
            score, parent_index = best
            reason = "mention" if turns[parent_index].sender in turns[index].mentions else "inferred"
            links.append(ReplyLink(parent_index, index, score, reason))
    return links


def reconstruct_thread(
    candidates: list["_Candidate"], similarities: "ndarray", selected: int,
    links: list[ReplyLink] | None = None,
) -> list[int]:
    """Return the likely reply path around a selected row, from earliest to latest."""
    parent_for = {}
    replies_to = {}
    for link in reply_links(candidates, similarities) if links is None else links:
        parent_for[link.child] = link.parent
        rank = 2 if link.reason == "twitch_reply" else link.confidence
        replies_to.setdefault(link.parent, []).append((rank, link.child))

    thread = [selected]
    while len(thread) < _MAX_TURNS:
        best = _unique_best(replies_to.get(thread[-1], []))
        if best is None:
            break
        if best[1] in thread:
            break
        thread.append(best[1])
    while len(thread) < _MAX_TURNS and thread[0] in parent_for:
        if parent_for[thread[0]] in thread:
            break
        thread.insert(0, parent_for[thread[0]])
    return thread if len(thread) > 1 else []


def question_answered_in_thread(
    candidates: list["_Candidate"], thread_indices: list[int], selected: int,
    links: list[ReplyLink] | None = None,
) -> bool:
    """Check each direct reply to the focused question for a substantive answer."""
    if links is not None:
        return any(_substantive_answer(candidates[selected], candidates[link.child])
                   for link in links if link.parent == selected)
    if selected not in thread_indices:
        return False
    reply_position = thread_indices.index(selected) + 1
    if reply_position == len(thread_indices):
        return False
    return _substantive_answer(candidates[selected], candidates[thread_indices[reply_position]])


def viewer_answer_count(
    candidates: list["_Candidate"], selected: int, links: list[ReplyLink], bot_names: set[str],
) -> int:
    viewers = set()
    for link in links:
        if link.parent != selected:
            continue
        reply = candidates[link.child]
        sender = reply.item.get("sender", "").casefold().lstrip("@")
        if (reply.source == "chat" and sender and sender not in bot_names and sender not in viewers
                and _substantive_answer(candidates[selected], reply)):
            viewers.add(sender)
    return len(viewers)


def _substantive_answer(question_row: "_Candidate", reply_row: "_Candidate") -> bool:
    question = _turn(question_row)
    reply = _turn(reply_row)
    if (not question.question or question_row.uncertain or question_row.overlap
            or reply.question or reply_row.uncertain or reply_row.overlap
            or (question.sender and reply.sender == question.sender)
            or _non_answer(reply.body.casefold()) or short_reaction(reply.body) and question.question != "polar"):
        return False
    if _typed_answer(question, reply, same_source=question_row.source == reply_row.source):
        return True
    # shortcut: free-form answers need a topical word or explicit addressee; revisit with human labels.
    explicit = bool(question.sender and reply.mentions == {question.sender})
    shared = question.terms & reply.terms
    added = reply.terms - question.terms
    return question.question == "open" and bool(added) and (
        bool(shared) or (explicit and (len(added) >= 2 or reply.body[:1].isupper()))
    )
