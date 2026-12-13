from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cache, lru_cache
from hashlib import sha256
from math import ceil, exp
import re
from threading import Lock

import numpy as np
from db.normalizers import parse_source_priority
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from twitch import TWITCH_MAX_MESSAGE_LENGTH
from voice_autoear import VOICE_ID

from .text_utils import URL_RE, tokenize_chat_text
from .action_policy import choose_action
from .conversation_state import assess_conversation_state, plan_reaction
from .dialogue_threads import _turn, question_answered_in_thread, reconstruct_thread, reply_links, short_reaction, viewer_answer_count
from .message_intent import describe, fact_sources, tone_hint
from .reply_scoring import OPEN_QUESTION_SECONDS, THRESHOLDS, ReplyScore, content_words, score_chat_wave, score_reply
from .chat_waves import detect_chat_wave


_COMMON_WORDS = frozenset(
    "это этот эта эти такой какая какой какие очень вообще просто типа сейчас тогда "
    "который что чтобы потому можно надо давай когда где почему как the and this that "
    "what when where which have just really about your they".split()
)
_MENTION = re.compile(r"@([a-z0-9_]{3,25})\b", re.IGNORECASE)
_QUESTION_START = re.compile(
    r"^(?:а\s+)?(?:кто|что|где|когда|почему|зачем|куда|откуда|сколько|чей|"
    r"како[йея]|какие|какую|каком|каким|как|во сколько|можно ли|будет ли|коли|о котрій|скільки|"
    r"who|what|where|when|why|how|which|can (?:you|we)|do (?:you|we)|is (?:it|there))\b",
    re.IGNORECASE,
)
_MODAL_QUESTION_START = re.compile(
    r"^(?:can|could|will|would|should|(?:ca|could|wo|would|should)n['’]t)"
    r"\s+(?:i|you|he|she|it|we|they|there|anyone|anybody)\s+[a-z]",
    re.IGNORECASE,
)
_STATEMENT_START = re.compile(
    r"^(?:как (?:же|будто|обычно|всегда|раз)|что (?:за|ж)|сколько же|это же на\s*сколько (?:надо|нужно)|"
    r"(?:а\s+)?как\s+(?:в|во|на)\s+[\w-]+,\s+(?:а|и|ни|но|только)(?=[^?]*$)|"
    r"(?:а\s+)?что[-\s]+(?:то|либо|нибудь))\b",
    re.IGNORECASE,
)
_STREAM_PLAYBACK_REQUEST = re.compile(
    r"^(?:"
    r"(?:can|could)\s+we\s+watch\s+(?:the|this|that)\s+(?:clip|video|vod)\s+(?:now|next)"
    r"(?:\s+(?:please|pls))?\s*[?!.]*$"
    r"|(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?(?:"
    r"(?:play|show|pause|rewind|skip)\s+(?:us\s+)?(?:the|this|that|next)\s+"
    r"(?:[a-z0-9][\w'-]*\s+){0,3}(?:clip|video|vod)\b|show\s+(?:us\s+)?your\s+twitch\s+recap\b)"
    r"|(?:покажи(?:те)?|включи(?:те)?|поставь(?:те)?|перемотай(?:те)?"
    r"|(?:можешь|можете)\s+(?:сейчас\s+)?(?:показать|включить|поставить|перемотать)"
    r"|(?:можно(?:\s+ли)?|можем)\s+сейчас\s+посмотреть)\s+"
    r"(?:(?:этот|тот|следующий|это|то|следующее)\s+)?(?:клип|ролик|видео|видос)\b"
    r")",
    re.IGNORECASE,
)
_QUESTION_VOCATIVE = re.compile(r"^([A-ZА-ЯЁ][a-zа-яё]+),\s")
_QUESTION_TRAILING_REACTION = re.compile(r"(?<=\?)\s+(?:huh|lol|lmao|xd|лол|хм)[.!?]*$", re.IGNORECASE)
_CHAT_ADDRESSES = {"ребята", "народ", "чат", "всем", "слушай", "слушайте", "народец", "guys", "chat", "everyone", "hey"}
_FRESHNESS_DECAY_SECONDS = 35
_OPEN_QUESTION_CHAT_GRACE_SECONDS = 6
_RESPONSE_GRACE_SECONDS = 15
_AUTOPLAY_ANSWER_LIMIT = 3
_TFIDF_LOCK = Lock()
ANALYSIS_VERSION = 1


@dataclass(frozen=True)
class WindowAnalysis:
    topic: str
    focus: str
    guidance: str
    strength: float
    chat: list[dict[str, str]]
    speech: list[dict[str, str]]
    reason: str = ""
    source: str = ""
    thread: list[dict[str, str]] = field(default_factory=list)
    state: dict = field(default_factory=dict)
    action: str = ""
    action_reason: str = ""
    policy_inputs: dict = field(default_factory=dict)
    reply_score: ReplyScore = field(default_factory=ReplyScore)
    focus_event_id: str = ""
    evidence_event_ids: list[str] = field(default_factory=list)
    thread_edges: list[dict] = field(default_factory=list)
    focus_speaker: str = ""
    chat_wave: dict[str, str] = field(default_factory=dict)
    interpretation: dict = field(default_factory=dict)


@dataclass
class _Candidate:
    text: str
    item: dict[str, str]
    source: str
    timestamp: float | None
    start: float | None = None
    uncertain: bool = False
    direct: bool = False
    question: bool = False
    repeated: bool = False
    overlap: bool = False
    event_id: str = ""
    twitch_message_id: str = ""
    reply_parent_msg_id: str = ""
    reply_parent_login: str = ""
    branch_context: bool = False
    raw_chat_text: str = ""


def _timestamp(value: object) -> float | None:
    if not isinstance(value, datetime):
        return None
    return value.replace(tzinfo=value.tzinfo or timezone.utc).timestamp()


def event_id(row: dict[str, object], source: str) -> str:
    if row.get("event_id"):
        return str(row["event_id"])
    if source == "chat" and row.get("twitch_message_id"):
        return f"twitch:{row['twitch_message_id']}"
    if row.get("id") is not None:
        return f"{source}:{row['id']}"
    fields = ("created_at", "sender", "message_text") if source == "chat" else (
        "segment_started_at", "segment_ended_at", "speaker_label", "transcript",
    )
    identity = repr(tuple(row.get(key) for key in fields))
    return f"{source}:{sha256(identity.encode()).hexdigest()[:20]}"


def _terms(text: str) -> list[str]:
    body = _MENTION.sub("", URL_RE.sub(" ", text))
    return [
        token for token in tokenize_chat_text(body.replace("ё", "е"))
        if token[0].isalnum() and token not in _COMMON_WORDS
    ]


def addressed_logins(text: str, reply_parent_login: str = "") -> set[str]:
    logins = {name.casefold() for name in _MENTION.findall(text)}
    if reply_parent_login:
        logins.add(reply_parent_login.casefold().lstrip("@"))
    return logins


def _question(text: str) -> bool:
    body = _MENTION.sub("", URL_RE.sub(" ", text)).strip(" ,:—-")
    if short_reaction(body):
        return False
    return "?" in body or (
        len(body.split()) >= 2 and bool(_QUESTION_START.match(body))
        and not _STATEMENT_START.match(body)
    ) or bool(_MODAL_QUESTION_START.match(body))


def _addressed_elsewhere(row: _Candidate) -> bool:
    return row.source == "chat" and not row.direct and bool(
        row.reply_parent_login or _MENTION.match(row.text.lstrip())
    )


def open_question_window(chat: list[dict], reference_time: datetime, chat_limit: int, viewers: int | None = None) -> int:
    if viewers is not None:
        return min(chat_limit, max(10, min(30, ceil(viewers * 1.5))))
    now = reference_time.timestamp()
    recent_senders = {str(row["sender"]).casefold() for row in chat if not row.get("branch_context")
                      and (timestamp := _timestamp(row.get("created_at"))) is not None and 0 <= now - timestamp <= 60}
    return min(chat_limit, max(10, min(15, ceil(len(recent_senders) * 1.5))))


def _reply_identity(row: _Candidate, terms: list[str]) -> tuple[str, str]:
    topic = " ".join(list(dict.fromkeys(token for token in terms if len(token) >= 3))[:5])[:100]
    focus = f"{row.item['sender']}: {row.text}" if row.source == "chat" else row.text
    return topic, focus


def _open_questions(candidates, terms, is_answered, latest, recent_chat, *, allow_chat_grace, host_requests,
                    allow_trailing_reaction=False, has_corroborating_reply=False):
    for messages_since, index in enumerate(recent_chat):
        row = candidates[index]
        if not row.question or row.timestamp is None or index in host_requests or _addressed_elsewhere(row):
            continue
        age = latest - row.timestamp
        if not 0 <= age <= OPEN_QUESTION_SECONDS:
            continue
        body = _MENTION.sub("", URL_RE.sub(" ", row.text)).strip(" ,:—-")
        if not terms[index] or _STATEMENT_START.match(body):
            continue
        if not row.direct:
            vocative = _QUESTION_VOCATIVE.match(body)
            if _MENTION.search(row.text) or vocative and vocative[1].casefold() not in _CHAT_ADDRESSES:
                continue
            if allow_trailing_reaction:
                body = _QUESTION_TRAILING_REACTION.sub("", body)
            if "?" in body and (not body.rstrip(" !.,").endswith("?") or "?" in body.rstrip(" ?!.,")):
                continue
            topic = {token for token in terms[index] if len(token) >= 3 and token not in ENGLISH_STOP_WORDS}
            if not (_QUESTION_START.match(body) or _MODAL_QUESTION_START.match(body) or len(topic) >= 2):
                continue
            if (age < _OPEN_QUESTION_CHAT_GRACE_SECONDS and not has_corroborating_reply
                    and (not allow_chat_grace or messages_since < 3)):
                continue
        if not is_answered(index):
            yield index


def _align(
    chat: list[dict[str, object]], speech: list[dict[str, object]],
    bot_names: set[str], repeated_text: str,
) -> list[_Candidate]:
    candidates = []
    bot_names = {name.casefold().lstrip("@") for name in bot_names}
    senders_by_message = {
        str(row["twitch_message_id"]): str(row["sender"])
        for row in chat if row.get("twitch_message_id")
    }
    for row in chat:
        full_text = str(row["message_text"]).strip()
        body = full_text[:320]
        if body:
            parent_id = str(row.get("reply_parent_msg_id") or "")
            parent_login = str(row.get("reply_parent_login") or senders_by_message.get(parent_id, ""))
            parent_login = parent_login.casefold().lstrip("@")
            candidates.append(_Candidate(
                body, {"sender": str(row["sender"]), "message_text": body},
                "chat", _timestamp(row.get("created_at")),
                direct=parent_login in bot_names or any(name.casefold() in bot_names for name in _MENTION.findall(body)),
                question=_question(body),
                repeated=bool(repeated_text) and body.casefold() == repeated_text.casefold(),
                event_id=event_id(row, "chat"),
                twitch_message_id=str(row.get("twitch_message_id") or ""),
                reply_parent_msg_id=parent_id,
                reply_parent_login=parent_login,
                branch_context=bool(row.get("branch_context")),
                raw_chat_text=full_text if len(full_text) <= TWITCH_MAX_MESSAGE_LENGTH else "",
            ))
    for row in speech:
        body = str(row["transcript"]).strip()[:480]
        if not body:
            continue
        item = {"language": str(row["language"]), "transcript": body}
        speaker = row.get("speaker_label")
        identified = isinstance(speaker, str) and bool(VOICE_ID.fullmatch(speaker))
        if identified or speaker in {"single", "mixed", "unknown"}:
            item["speaker"] = str(speaker)
        coverage = row.get("speaker_coverage", row.get("coverage"))
        candidates.append(_Candidate(
            body, item, "speech", _timestamp(row.get("segment_ended_at")),
            start=_timestamp(row.get("segment_started_at")),
            uncertain=(not identified and speaker != "single") or (
                isinstance(coverage, (float, int)) and coverage < 0.7
            ),
            event_id=event_id(row, "speech"),
        ))

    unique = {}
    for row in candidates:
        unique.setdefault(row.event_id, row)
    candidates = list(unique.values())
    dated_speech = sorted(
        (row for row in candidates if row.start is not None and row.timestamp is not None),
        key=lambda row: row.start,
    )
    latest_end = None
    for row in dated_speech:
        if latest_end is not None and row.start < latest_end.timestamp:
            row.overlap = latest_end.overlap = True
        if latest_end is None or row.timestamp > latest_end.timestamp:
            latest_end = row
    return sorted(candidates, key=lambda row: (
        row.timestamp is not None, row.timestamp or 0,
    ), reverse=True)


def _fit_tfidf(documents: tuple[str, ...]) -> np.ndarray:
    if any(len(doc) >= 2 for doc in documents):
        vectors = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), max_features=8000,
        ).fit_transform(documents)
        scores = (vectors @ vectors.T).toarray()
    else:
        scores = np.zeros((len(documents), len(documents)))
    scores.setflags(write=False)
    return scores


_cached_tfidf = lru_cache(maxsize=24)(_fit_tfidf)


def _scores(
    candidates: list[_Candidate], embed_texts: Callable[[list[str]], np.ndarray | None] | None,
    terms: list[list[str]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ranking similarities and lexical similarities for scoring reply evidence."""
    if terms is None:
        terms = [_terms(row.text) for row in candidates]
    documents = tuple(" ".join(tokens) for tokens in terms)
    if len(documents) <= 160:
        with _TFIDF_LOCK:
            scores = _cached_tfidf(documents)
    else:
        scores = _fit_tfidf(documents)

    embeddings = embed_texts([row.text for row in candidates]) if embed_texts else None
    if embeddings is not None:
        vectors = np.asarray(embeddings, dtype=float)
        if vectors.ndim != 2 or len(vectors) != len(candidates) or not np.all(np.isfinite(vectors)):
            raise ValueError("Expected one finite embedding vector per window entry")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
        semantic = np.clip((vectors @ vectors.T - 0.5) / 0.5, 0, 1)
        return np.maximum(scores, 0.75 * semantic), scores
    return scores, scores


def _rank_candidates(candidates, similarities, terms, freshness, preferred_indices=(), *, focus_ranking=None,
                     chat_priority=2, speech_priority=2):
    """Score pairs in bounded blocks and keep evidence only for the best anchor."""
    if focus_ranking is not None:
        focus_ranking.clear()
    times = np.array([row.timestamp for row in candidates], dtype=float)
    starts = np.array([row.start if row.start is not None else row.timestamp for row in candidates], dtype=float)
    chat = np.array([row.source == "chat" for row in candidates])
    senders = np.array([row.item.get("sender", "") for row in candidates])
    reliability = np.array([0.7 if row.uncertain or row.overlap else 1.0 for row in candidates])
    base = np.array([0.28 + 0.06 * min(3, len(tokens)) + 0.68 * row.direct + 0.38 * row.question
                     for row, tokens in zip(candidates, terms)])
    repeated_hint = np.array([row.repeated for row in candidates])
    source_weight = np.where(~chat & (reliability < 1), 0.72, 1.0)
    if chat_priority and speech_priority and chat_priority != speech_priority:
        priorities = (0, 0.7, 1.0, 1.45)
        weight = np.where(chat, priorities[chat_priority], priorities[speech_priority])
        direct = np.array([row.direct for row in candidates])
        source_weight *= np.where(direct, np.maximum(weight, 1.0), weight)
    freshness = np.asarray(freshness)
    term_groups = {}
    ids = np.array([term_groups.setdefault(tuple(tokens), len(term_groups)) for tokens in terms])
    indices = np.arange(len(candidates))
    branch_context = np.array([row.branch_context for row in candidates])
    eligible = ~branch_context
    if preferred_indices:
        eligible &= np.isin(indices, preferred_indices)
    best_rank = -1.0
    for start in range(0, len(candidates), 64):
        block = indices[start:start + 64]
        left = block[:, None]
        mixed = chat[left] != chat
        delta = times[left] - times
        # Cross-source timing is relative to the spoken segment, whichever row is chat.
        chat_delay = np.where(chat[left], delta, -delta)
        before_speech = np.where(chat[left], times[left] < starts - 2, times < starts[left] - 2)
        cross_affinity = np.where(before_speech, 0.0, np.exp(-np.maximum(chat_delay, 0) / 20))
        affinity = np.where(mixed, cross_affinity, np.exp(-np.abs(delta) / 30))
        affinity[np.isnan(delta)] = 0.6
        related = similarities[block] * affinity
        related[:, branch_context] = 0.0
        spoken_weight = np.where(chat[left], reliability, reliability[left])
        cross = np.max(np.where(mixed, related * spoken_weight, 0), axis=1)
        burst = np.any((related >= 0.52) & chat[left] & chat & (senders[left] != senders), axis=1)
        echo = np.any((related >= 0.60) & ~mixed & (left < indices) & (ids[left] == ids), axis=1)
        repeated = repeated_hint[block] | burst
        ranks = (base[block] + 0.18 * repeated + 0.45 * cross - 0.08 * echo) * source_weight[block] * freshness[block]
        ranks = np.where(eligible[block], ranks, -1.0)
        offset = int(ranks.argmax())
        if ranks[offset] > best_rank:
            best_rank = ranks[offset]
            selected = start + offset
            support = related[offset] + 0.10 * affinity[offset]
            support[selected] = 1.0
            best = selected, cross[offset], bool(repeated[offset]), support
        if focus_ranking is not None:
            for position in np.argsort(-ranks, kind="stable")[:3]:
                if ranks[position] < 0:
                    break
                row = candidates[start + position]
                focus_ranking.append(dict(
                    event_id=row.event_id, score=float(ranks[position]),
                    freshness=round(float(freshness[start + position]), 3),
                    cross_source=round(float(cross[position]), 3),
                    direct=row.direct, question=row.question, repeated=bool(repeated[position]),
                    echo=bool(echo[position]), uncertain_speech=row.uncertain or row.overlap,
                ))
    if focus_ranking is not None:
        focus_ranking.sort(key=lambda candidate: candidate["score"], reverse=True)
        del focus_ranking[3:]
    return best


def _plan(
    anchor: _Candidate, corroborated: bool, repeated: bool, freshness: float, *, chat_supported: bool,
) -> tuple[str, str, float]:
    if anchor.direct:
        reason = "Прямое обращение к боту"
        guidance = "Ответь по сути прямого обращения и используй конкретную опору из окна."
        strength = 1.0
    elif anchor.question:
        reason = "Вопрос в чате"
        guidance = "Коротко ответь на вопрос. Если неясна деталь, задай один конкретный вопрос."
        strength = 0.80
    elif corroborated:
        reason = "В чате отреагировали на недавнюю речь"
        guidance = "Ответь на реакцию чата, опираясь на совпадающий фрагмент речи."
        strength = 0.74
    elif repeated:
        reason = "Совпадающие реакции нескольких зрителей"
        guidance = "Подхвати повторяющуюся реакцию чата свежей формулировкой."
        strength = 0.60
    elif chat_supported:
        reason = "Зрители добавили связанные детали"
        guidance = "Коротко подхвати обсуждение, опираясь на связанные детали из чата."
        strength = 0.74
    elif anchor.source == "speech":
        reason = "Свежий фрагмент речи"
        guidance = "Коротко отреагируй на услышанное, опираясь на сам фрагмент."
        strength = 0.35
    else:
        reason = "Свежая реплика чата"
        guidance = "Предложи спокойную реакцию на самый свежий связный момент разговора."
        strength = 0.35

    if corroborated and (anchor.direct or anchor.question):
        reason += " с совпадающей опорой в речи"
        strength = min(1.0, strength + 0.08)
    if freshness < 0.5:
        reason += ". Реплика уже не свежая"
    return guidance, reason, strength * freshness


def analyze_window(
    chat: list[dict[str, object]],
    speech: list[dict[str, object]],
    bot_names: set[str],
    repeated_text: str = "",
    *,
    reference_time: datetime | None = None,
    embed_texts: Callable[[list[str]], np.ndarray | None] | None = None,
    preset_mood_pct: dict[str, int] | None = None,
    timing_mode: str = "balanced",
    analysis_method: str = "hybrid",
    preferred_event_ids: Collection[str] = (),
    action_model_path: str | None = None,
    focus_ranking: list[dict] | None = None,
    chat_priority: int = 2,
    speech_priority: int = 2,
    channel_emotes: tuple[str, ...] = (),
    allow_emote_wave: bool = True,
    unanswered_window: int = 0,
    reply_available: Callable[[str, str, ReplyScore], bool] | None = None,
    allow_chat_grace: bool = True,
    supported_fallback: bool = False,
) -> WindowAnalysis:
    if analysis_method not in {"rules", "lexical", "hybrid"}:
        raise ValueError(f"Unknown analysis method: {analysis_method}")
    chat_priority = parse_source_priority(chat_priority)
    speech_priority = parse_source_priority(speech_priority)
    if not chat_priority:
        chat = []
    if not speech_priority:
        speech = []
    as_of = _timestamp(reference_time)
    if as_of is not None:
        chat = [row for row in chat if (_timestamp(row.get("created_at")) or as_of) <= as_of]
        speech = [row for row in speech if all(
            (_timestamp(row.get(key)) or as_of) <= as_of for key in ("created_at", "segment_ended_at")
        )]
    candidates = _align(chat, speech, bot_names, repeated_text)
    if not any(not row.branch_context for row in candidates):
        if focus_ranking is not None:
            focus_ranking.clear()
        return WindowAnalysis("", "", "", 0.0, [], [], "В доступных источниках нет реплик",
                              action="wait", action_reason="Нет данных для ответа.",
                              reply_score=ReplyScore.empty(timing_mode))

    terms = [_terms(row.text) for row in candidates]
    if analysis_method == "rules":
        documents = [set(tokens) for tokens in terms]
        similarities = np.array([
            [len(left & right) / max(1, len(left | right)) for right in documents]
            for left in documents
        ])
        lexical_similarities = similarities
    else:
        similarities, lexical_similarities = _scores(
            candidates, embed_texts if analysis_method == "hybrid" else None, terms,
        )
    latest = as_of
    if latest is None:
        latest = candidates[0].timestamp
    freshness = [
        exp(-max(0, latest - row.timestamp) / _FRESHNESS_DECAY_SECONDS)
        if latest is not None and row.timestamp is not None else max(0.5, 1 - index * 0.045)
        for index, row in enumerate(candidates)
    ]
    turns = [_turn(row) for row in candidates]
    links = reply_links(candidates, similarities, turns=turns)
    bot_logins = {name.casefold().lstrip("@") for name in bot_names}
    host_requests = set()
    if unanswered_window:
        host_requests = {
            index for index, row in enumerate(candidates)
            if row.source == "chat" and not row.direct and not row.branch_context
            and _STREAM_PLAYBACK_REQUEST.match(_MENTION.sub("", row.text).strip(" ,:—-"))
        }
    messages = {row.event_id: describe(row, turns[i], playback=i in host_requests)
                for i, row in enumerate(candidates)}
    personal = {i for i, row in enumerate(candidates) if messages[row.event_id]["recipient"] == "personal"}

    @cache
    def is_answered(index: int) -> bool:
        if unanswered_window and candidates[index].source == "chat":
            return viewer_answer_count(candidates, index, links, bot_logins) >= _AUTOPLAY_ANSWER_LIMIT
        return question_answered_in_thread(candidates, [], index, links)

    preferred = set(preferred_event_ids)
    preferred_indices = [
        index for index, row in enumerate(candidates)
        if not row.branch_context and row.direct and row.event_id in preferred
        and row.timestamp is not None and latest is not None
        and 0 <= latest - row.timestamp <= _RESPONSE_GRACE_SECONDS
        and not is_answered(index)
    ]
    ranking_options = dict(focus_ranking=focus_ranking, chat_priority=chat_priority, speech_priority=speech_priority)
    rankable = preferred_indices
    if host_requests and not rankable:
        rankable = [index for index, row in enumerate(candidates) if index not in host_requests and not row.branch_context]
    selected, cross, repeated, evidence = _rank_candidates(
        candidates, similarities, terms, freshness, rankable, **ranking_options,
    )

    def reselect(indices, reason):
        previous = list(focus_ranking) if focus_ranking else []
        choice = _rank_candidates(candidates, similarities, terms, freshness, indices, **ranking_options)
        if previous and focus_ranking and previous[0]["event_id"] != focus_ranking[0]["event_id"]:
            focus_ranking[0]["replaced"] = {"reason": reason, "candidates": previous}
        return choice

    host_requests.update(personal)
    answered = is_answered(selected)
    elsewhere = selected in host_requests or _addressed_elsewhere(candidates[selected])
    # In the supported variant let the scored fallback below check the replacement first.
    if latest is not None and (answered or elsewhere) and not (supported_fallback and selected in personal):
        open_questions = [
            index for index, row in enumerate(candidates)
            if not row.branch_context and row.question and row.timestamp is not None
            and 0 <= latest - row.timestamp <= _RESPONSE_GRACE_SECONDS
            and index not in host_requests
            and not _addressed_elsewhere(row)
            and not is_answered(index)
        ]
        if open_questions:
            reason = "На первую реплику уже ответили." if answered else "Первая реплика адресована другому участнику."
            selected, cross, repeated, evidence = reselect(open_questions, reason)
            answered = elsewhere = False
    questions = []
    if unanswered_window and latest is not None:
        recent_chat = [index for index, row in enumerate(candidates)
                       if row.source == "chat" and not row.branch_context][:unanswered_window]
        questions = list(_open_questions(candidates, terms, is_answered, latest, recent_chat,
                                         allow_chat_grace=allow_chat_grace, host_requests=host_requests))
    tracked_question = selected in questions
    # Embeddings retrieve context, but their similarity alone does not corroborate a fact.
    reply_score = score_reply(
        candidates, terms, lexical_similarities, links, selected, latest, timing_mode,
        answered=answered, addressed_elsewhere=elsewhere, open_question=tracked_question, excluded=host_requests,
    )
    focused = candidates[selected]
    if (unanswered_window and not tracked_question and latest is not None
            and focused.source == "chat" and focused.question and not focused.branch_context and focused.timestamp is not None
            and 0 <= latest - focused.timestamp <= _RESPONSE_GRACE_SECONDS and not reply_score.ready):
        fact_ids = {part["event_id"] for part in reply_score.parts if part["kind"] == "related_fact"}
        if fact_ids:
            focus_words = content_words(terms[selected])
            has_corroborating_reply = latest - focused.timestamp < _OPEN_QUESTION_CHAT_GRACE_SECONDS and any(
                row.event_id in fact_ids and row.source == "chat" and row.timestamp is not None
                and row.timestamp > focused.timestamp and len(focus_words.intersection(tokens)) >= 2
                for row, tokens in zip(candidates, terms)
            )
            if (has_corroborating_reply or reply_score.score >= THRESHOLDS["soft"]) and any(_open_questions(
                candidates, terms, is_answered, latest, (selected,), allow_chat_grace=False, host_requests=host_requests,
                allow_trailing_reaction=True, has_corroborating_reply=has_corroborating_reply,
            )):
                tracked_question = True
                reply_score = score_reply(candidates, terms, lexical_similarities, links, selected, latest, timing_mode,
                                          open_question=True, excluded=host_requests)
    if questions and (not reply_score.ready or reply_available and not reply_available(
        *_reply_identity(candidates[selected], terms[selected]), reply_score,
    )):
        for index in sorted(questions, key=lambda index: (not candidates[index].direct, index)):
            if index == selected:
                continue
            score = score_reply(candidates, terms, lexical_similarities, links, index, latest, timing_mode,
                                open_question=True, excluded=host_requests)
            if not score.ready or (reply_available and not reply_available(
                *_reply_identity(candidates[index], terms[index]), score,
            )):
                continue
            # Optional replay experiment. An unanswered question alone can score 1.03.
            if supported_fallback and not candidates[index].direct and not any(
                part["event_id"] != candidates[index].event_id and part["kind"] in {"new_detail", "related_fact"}
                for part in score.parts
            ):
                if focus_ranking:
                    focus_ranking[0].setdefault("unsupported", []).append(candidates[index].event_id)
                continue
            reason = ("Первый кандидат не достиг порога. Найден открытый вопрос."
                      if not reply_score.ready else "Первый повод уже обработан. Найден другой открытый вопрос.")
            selected, cross, repeated, evidence = reselect((index,), reason)
            reply_score = score
            tracked_question, answered, elsewhere = True, False, False
            break
    anchor = candidates[selected]
    direct_cross = anchor.source == "chat" and cross >= 0.25
    wave = None
    if latest is not None and not preferred_indices and not (
        reply_score.ready and (anchor.question or anchor.source == "speech" and speech_priority > chat_priority)
    ) and not any(row.direct and row.timestamp is not None and latest - row.timestamp <= _RESPONSE_GRACE_SECONDS
                  for row in candidates):
        wave = detect_chat_wave(candidates, latest, bot_logins,
                                channel_emotes=channel_emotes, allow_emotes=allow_emote_wave, excluded=host_requests)
    if wave is not None:
        supporters = [candidates[index] for index in wave.supporters]
        wave_score = score_chat_wave(supporters, wave.kind, wave.text, latest, timing_mode)
        if not reply_score.ready or wave_score.ready:
            focus = supporters[0]
            reason = "Волна эмоутов в чате" if wave.kind == "emote" else "Несколько зрителей повторяют пасту"
            guidance = "Коротко подхвати общую реакцию чата."
            state = assess_conversation_state(candidates, [], preset_mood_pct=preset_mood_pct)
            if focus_ranking is not None:
                previous = list(focus_ranking)
                focus_ranking[:] = [dict(event_id=focus.event_id, score=wave_score.score, direct=False,
                                        freshness=round(freshness[wave.supporters[0]], 3), cross_source=0.0,
                                        question=False, repeated=True, echo=False, uncertain_speech=False)]
                if previous and previous[0]["event_id"] != focus.event_id:
                    focus_ranking[0]["replaced"] = {"reason": reason, "candidates": previous}
            return WindowAnalysis(
                f"волна {wave.text.casefold()}"[:100], f"{focus.item['sender']}: {wave.text}", guidance, 0.80,
                [focus.item], [], reason, "chat", state=state, action="react", action_reason=reason,
                policy_inputs=dict(direct=False, question=False, strength=0.80, source="chat", thread_answered=False,
                                   addressed_elsewhere=False, uncertain_speech=False, state=state),
                reply_score=wave_score, focus_event_id=focus.event_id,
                evidence_event_ids=[row.event_id for row in supporters], chat_wave={"kind": wave.kind, "text": wave.text},
                interpretation=dict(kind=wave.kind, recipient="chat", messages=messages, **tone_hint(state)),
            )
    topic_words = {token for token in terms[selected] if len(token) >= 3 and token not in ENGLISH_STOP_WORDS}
    chat_supported = False
    if (reply_score.ready and anchor.source == "chat"
            and not (anchor.direct or anchor.question or direct_cross or repeated)):
        fact_ids = {part["event_id"] for part in reply_score.parts if part["kind"] == "related_fact"}
        viewers = {
            row.item["sender"].strip().casefold()
            for row, tokens in zip(candidates, terms)
            if row.event_id in fact_ids and row.source == "chat" and topic_words.intersection(tokens)
        }
        viewers.discard("")
        chat_supported = len(viewers) >= 2
    # Ranking reacts immediately, while response strength allows one autoplay polling interval.
    response_freshness = 1.0 if tracked_question else min(
        1.0, freshness[selected] * exp(_RESPONSE_GRACE_SECONDS / _FRESHNESS_DECAY_SECONDS),
    )
    guidance, reason, strength = _plan(anchor, direct_cross, repeated, response_freshness, chat_supported=chat_supported)
    if anchor.repeated and reason == "Совпадающие реакции нескольких зрителей":
        reason = "Повторяющаяся реакция чата"

    balance = chat_priority - speech_priority if chat_priority and speech_priority else 0
    evidence_limits = {"chat": 5 + balance, "speech": 3 - balance}
    selected_evidence = {"chat": [], "speech": []}
    for index in sorted(range(len(candidates)), key=evidence.__getitem__, reverse=True):
        row = candidates[index]
        rows = selected_evidence[row.source]
        if not row.branch_context and len(rows) < evidence_limits[row.source] and evidence[index] >= 0.025:
            rows.append(index)
    topic, focus = _reply_identity(anchor, terms[selected])
    thread = reconstruct_thread(candidates, similarities, selected, links)
    scoring_evidence = {part["event_id"] for part in reply_score.parts}
    for index, row in enumerate(candidates):
        rows = selected_evidence[row.source]
        if not row.branch_context and row.event_id in scoring_evidence and index not in rows:
            rows.insert(1 if rows and rows[0] == selected else 0, index)
            del rows[evidence_limits[row.source]:]
    state = assess_conversation_state(candidates, thread, preset_mood_pct=preset_mood_pct)
    reading = dict(messages[anchor.event_id], messages=messages, **tone_hint(state))
    if anchor.question and not thread and not direct_cross:
        content = _MENTION.sub("", anchor.text).strip(" ?!.,").lower()
        state["needs_clarification"] = content in {"почему", "зачем", "как", "что", "а это как", "what", "why", "how"}
    if anchor.question and not (elsewhere or answered) and reading["kind"] in {"time", "quantity"}:
        sources = fact_sources(candidates, turns, selected, links, reply_score.parts,
                               [*thread, *selected_evidence["chat"], *selected_evidence["speech"]])
        reading.update(grounding="found" if sources else "missing", support_ids=sources)
        state["needs_clarification"] = not sources
    inputs = dict(
        direct=anchor.direct, question=anchor.question, strength=strength, source=anchor.source,
        thread_answered=answered, addressed_elsewhere=elsewhere,
        uncertain_speech=anchor.uncertain or anchor.overlap, state=state,
    )
    action, action_reason = choose_action(**inputs, model_path=action_model_path, diagnostics=reading)
    if reading.get("grounding") == "missing" and action not in {"skip", "wait"}:
        detail = "время" if reading["kind"] == "time" else "количество"
        action, action_reason = "clarify", f"В связанных репликах не удалось найти {detail}."
        guidance = f"Уточни {detail} одним коротким вопросом. Не придумывай ответ и не повторяй вопрос дословно."
    elif reading.get("grounding") == "found" and action == "answer":
        guidance = "Ответь коротко по найденной детали. Не добавляй других чисел, дат или предположений."
    if action == "react" and latest is not None:
        related = dict.fromkeys([selected, *thread, *(
            index for indices in selected_evidence.values() for index in indices
            if lexical_similarities[selected, index] >= 0.35
        )])
        recent = [row for row in (candidates[index] for index in related)
                  if not row.branch_context and not row.uncertain and not row.overlap
                  and row.timestamp is not None and 0 <= latest - row.timestamp <= _FRESHNESS_DECAY_SECONDS]
        new_detail = chat_supported or direct_cross and any(row.source == "speech" for row in recent)
        if reaction := plan_reaction(recent, latest, focus_terms=topic_words, new_detail=new_detail):
            guidance, action_reason = reaction
    if any(candidates[index].uncertain or candidates[index].overlap for index in selected_evidence["speech"]):
        guidance += " Источник речи неоднозначен. Избегай выводов от имени ведущего."
        reason += ". Источник речи неоднозначен"
    if selected in host_requests:
        action_reason = ("Запрос на управление эфиром адресован ведущему." if reading["kind"] == "playback"
                         else "Личный вопрос, вероятно, адресован ведущему. Не отвечаем за него.")
        guidance = "Не говори от лица ведущего и не придумывай детали его жизни."
    if reading["tone"] == "frustration" and action in {"answer", "clarify"}:
        guidance += " Отвечай спокойно, без подколов."
    return WindowAnalysis(
        topic, focus, guidance, strength,
        [candidates[index].item for index in sorted(selected_evidence["chat"])],
        [candidates[index].item for index in sorted(selected_evidence["speech"])],
        reason, anchor.source, [candidates[index].item for index in thread], state, action, action_reason, inputs,
        reply_score=reply_score, interpretation=reading,
        focus_event_id=anchor.event_id,
        focus_speaker=anchor.item.get("speaker", ""),
        evidence_event_ids=list(dict.fromkeys(
            candidates[index].event_id for index in (*selected_evidence["chat"], *selected_evidence["speech"], *thread)
        )),
        thread_edges=[
            dict(parent_event_id=candidates[link.parent].event_id,
                 child_event_id=candidates[link.child].event_id, confidence=round(min(1.0, link.confidence), 3),
                 reason=link.reason)
            for link in links if candidates[link.parent].event_id != candidates[link.child].event_id
        ],
    )
