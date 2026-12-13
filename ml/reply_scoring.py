"""Recompute reply timing from the focused branch of the current window."""

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from hashlib import sha256
import re
from typing import TYPE_CHECKING

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .dialogue_threads import _non_answer, _turn, question_answered_in_thread, short_reaction

if TYPE_CHECKING:
    from .window_analysis import _Candidate


THRESHOLDS = {"soft": 0.8, "balanced": 1.0, "strict": 1.15}
OPEN_QUESTION_SECONDS = 90
_FULL_WEIGHT_SECONDS = 15
_EXPIRES_SECONDS = 60
_OTHER_RECIPIENT = re.compile(r"^\s*@([a-z0-9_]{3,25})\b", re.IGNORECASE)
_NUMBERS = re.compile(r"\d+")
_TOPIC_STOP_WORDS = ENGLISH_STOP_WORDS | frozenset(
    "там тут про для уже еще тоже вот так вроде ведь прям если между или кроме при под без "
    "его ему она они оно мой твой меня тебя есть были быть кто куда".split()
)
BATCH_TRAFFIC_SAMPLE = 4
_QUIET_BATCH_DELAY = 0.15
_BUSY_TRAFFIC_SECONDS = 2.0


def content_words(terms):
    return {token for token in terms if len(token) >= 3 and token not in _TOPIC_STOP_WORDS}


def batch_delay(shared_profiles: int, sample_span: float | None = None) -> float:
    if sample_span is None or sample_span > _BUSY_TRAFFIC_SECONDS:
        return _QUIET_BATCH_DELAY
    return min(0.45, _QUIET_BATCH_DELAY + 0.035 * (max(1, shared_profiles) - 1))


@dataclass(frozen=True)
class ReplyScore:
    score: float = 0.0
    threshold: float = 1.0
    ready: bool = False
    cause_id: str = ""
    parts: list[dict] = field(default_factory=list)
    mode: str = "balanced"

    @classmethod
    def empty(cls, mode: str, cause_id: str = "") -> "ReplyScore":
        if mode not in THRESHOLDS:
            raise ValueError(f"Unknown timing mode: {mode}")
        return cls(threshold=THRESHOLDS[mode], cause_id=cause_id, mode=mode)


def _weight(row: "_Candidate", latest: float | None) -> float:
    if latest is None or row.timestamp is None:
        return 1.0
    age = latest - row.timestamp
    return max(0.0, min(1.0, (_EXPIRES_SECONDS - age) / (_EXPIRES_SECONDS - _FULL_WEIGHT_SECONDS)))


def score_chat_wave(rows: list["_Candidate"], kind: str, text: str, latest: float, mode: str) -> ReplyScore:
    cause = "chat-wave:" + sha256(f"{kind}:{text.casefold()}".encode()).hexdigest()[:24]
    threshold = THRESHOLDS[mode]
    parts = []
    base = 0.52 if kind == "emote" and len(rows) == 2 else 0.37
    for row in rows:
        weight = _weight(row, latest)
        parts.append({"event_id": row.event_id, "kind": f"{kind}_repeat", "base": base,
                      "weight": round(weight, 4), "value": round(base * weight, 4)})
    score = round(sum(part["value"] for part in parts), 4)
    return ReplyScore(score, threshold, score >= threshold, cause, parts, mode)


def _near_duplicate(left: str, right: str) -> bool:
    if left == right:
        return True
    # Even matching the whole shorter string cannot exceed this ratio.
    if 2 * min(len(left), len(right)) / (len(left) + len(right)) < 0.90:
        return False
    if _NUMBERS.findall(left) != _NUMBERS.findall(right):
        return False
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    return matcher.quick_ratio() >= 0.90 and matcher.ratio() >= 0.90


def score_reply(
    candidates, terms, similarities, links, selected, latest, mode,
    *, answered=False, addressed_elsewhere=False, open_question=False, excluded=(),
) -> ReplyScore:
    anchor = candidates[selected]
    anchor_weight = _weight(anchor, latest)
    anchor_terms = set(terms[selected])
    anchor_sender = anchor.item.get("sender", "").casefold()
    parents = {link.child: link.parent for link in links}
    branch = {selected}
    ancestors = []
    cursor = selected
    while cursor in parents and parents[cursor] not in branch:
        cursor = parents[cursor]
        branch.add(cursor)
        ancestors.append(cursor)
    cause_root = cursor
    if anchor.question and anchor_terms and ancestors:
        earlier_questions = [index for index in reversed(ancestors) if candidates[index].question]
        if any(question_answered_in_thread(candidates, [], index, links) for index in earlier_questions):
            question = " ".join(terms[selected])
            cause_root = next((index for index in earlier_questions
                               if _near_duplicate(question, " ".join(terms[index]))), selected)
    root = candidates[cause_root]
    root_text = " ".join(terms[cause_root])
    cause_row = next((
        row for index, row in reversed(list(enumerate(candidates)))
        if index > cause_root and not row.branch_context and row.source == root.source and row.direct == root.direct
        and row.question == root.question and row.item.get("sender") == root.item.get("sender")
        and row.reply_parent_login == root.reply_parent_login and _weight(row, latest) > 0
        and root_text and _near_duplicate(root_text, " ".join(terms[index]))
        and parents.get(index) == parents.get(cause_root)
    ), root)
    cause = cause_row.event_id
    if cause_root == selected:
        anchor_weight = _weight(cause_row, latest)
    if open_question:
        anchor_weight = 1.0
    result = ReplyScore.empty(mode, cause)
    if answered or addressed_elsewhere or anchor_weight == 0:
        return result
    if anchor.source == "speech" and (anchor.uncertain or anchor.overlap):
        return result
    topic = content_words(anchor_terms)

    descendants = {selected}
    for index in reversed(range(len(candidates))):
        if parents.get(index) in descendants:
            descendants.add(index)
    branch.update(descendants)
    competing = [
        index for index, row in enumerate(candidates)
        if index not in branch and index not in excluded and not row.branch_context and (row.direct or row.question)
    ]

    parts = []

    def add(row, kind, value, weight):
        parts.append({"event_id": row.event_id, "kind": kind, "base": value,
                      "weight": round(weight, 4), "value": round(value * weight, 4)})

    if anchor.direct:
        if anchor.question and anchor_terms and not _non_answer(_turn(anchor).body.casefold()):
            add(anchor, "direct_question", 0.85, anchor_weight)
        else:
            add(anchor, "direct", 0.50, anchor_weight)
    elif anchor.question:
        add(anchor, "question", 0.35, anchor_weight)
    elif anchor_terms:
        add(anchor, "reaction", 0.30 if len(anchor_terms) >= 3 else 0.20, anchor_weight)
    if open_question:
        age = latest - anchor.timestamp
        weight = 1.0 if anchor.direct else 0.55 + 0.45 * max(0.0, min(1.0, (OPEN_QUESTION_SECONDS - age) / 60))
        add(anchor, "open_question", 0.22 if anchor.direct else 0.68, weight)

    seen_ids = {anchor.event_id}
    seen_text = [" ".join(terms[selected])]
    seen_terms = set(anchor_terms)
    for index in reversed(range(len(candidates))):
        if index == selected or index in excluded:
            continue
        row = candidates[index]
        if row.uncertain or row.overlap or row.event_id in seen_ids:
            continue
        if row.branch_context and index not in branch:
            continue
        weight = min(anchor_weight, _weight(row, latest))
        if weight == 0:
            continue
        sender = row.item.get("sender", "").casefold()
        mention = _OTHER_RECIPIENT.match(row.text)
        recipient = row.reply_parent_login or (mention[1].casefold() if mention else "")
        if recipient and not row.direct and recipient != anchor_sender:
            continue
        shared = anchor_terms.intersection(terms[index])
        # A high lexical similarity from function words alone cannot substantiate a fact.
        topical = not topic.isdisjoint(shared) and (similarities[selected, index] >= 0.30 or len(shared) >= 2)
        if index not in branch:
            if index in parents or row.direct or row.question or not topical:
                continue
            relatedness = similarities[selected, index]
            if any(similarities[other, index] > relatedness + 0.06 for other in competing
                   if _weight(candidates[other], latest) > 0):
                continue
        text = " ".join(terms[index])
        if not text or any(_near_duplicate(text, other) for other in seen_text):
            continue
        new_terms = set(terms[index]) - seen_terms
        if not new_terms:
            continue
        turn = _turn(row)
        if short_reaction(turn.body) or _non_answer(turn.body.casefold()):
            continue
        seen_ids.add(row.event_id)
        seen_text.append(text)
        seen_terms.update(new_terms)
        related_fact = (
            not turn.question and not row.direct and sender != anchor_sender
            and len(terms[index]) >= 3 and len(new_terms) >= 2
            and topical
        )
        if related_fact:
            add(row, "related_fact", 0.40, weight)
        elif index < selected and (index in branch or sender == anchor_sender):
            add(row, "new_detail", 0.10, weight)
        elif index < selected and anchor_terms:
            add(row, "reaction", 0.30 if len(terms[index]) >= 3 else 0.20, weight)

    score = round(sum(part["value"] for part in parts), 4)
    return ReplyScore(score, result.threshold, score >= result.threshold, cause, parts, mode)
