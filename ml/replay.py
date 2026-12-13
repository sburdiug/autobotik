"""Normalize archived chat and speech and replay the regular window analyzer."""

import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from db.constants import (
    DEFAULT_PARSE_CHAT_MESSAGES_LIMIT, DEFAULT_PARSE_SPEECH_WINDOW_MINUTES,
    PARSE_REPLY_PARENT_LIMIT, PARSE_REPLY_PARENT_WINDOW_SECONDS,
)
from db.normalizers import parse_source_priority
from voice_autoear import align_speech_times

from .window_analysis import ANALYSIS_VERSION, _terms, analyze_window, open_question_window


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ACKNOWLEDGMENT_WORDS = frozenset(
    "ok okay ty thanks thank thx lol lmao haha yea yeah yup yep nice got it "
    "ага ок окей спасибо спс лол ахаха хаха ясно понял поняла угу да не нет".split()
)


def _time(value):
    try:
        return _EPOCH + timedelta(seconds=float(value))
    except ValueError:
        timestamp = datetime.fromisoformat(value)
        return timestamp.replace(tzinfo=timestamp.tzinfo or timezone.utc).astimezone(timezone.utc)


@dataclass(frozen=True)
class ReplayEvent:
    id: str
    source: str
    text: str
    occurred_at: datetime
    available_at: datetime
    started_at: datetime
    sender: str = ""
    language: str = ""
    speaker: str | None = None
    coverage: float | None = None
    twitch_message_id: str | None = None
    reply_parent_msg_id: str | None = None
    reply_parent_login: str | None = None

    def analyzer_row(self, *, chat_by_arrival=False):
        if self.source == "chat":
            return dict(event_id=self.id, sender=self.sender, message_text=self.text,
                        created_at=self.available_at if chat_by_arrival else self.occurred_at,
                        received_at=self.available_at,
                        twitch_message_id=self.twitch_message_id, reply_parent_msg_id=self.reply_parent_msg_id,
                        reply_parent_login=self.reply_parent_login)
        return dict(event_id=self.id, transcript=self.text, language=self.language,
                    segment_started_at=self.started_at, segment_ended_at=self.occurred_at,
                    created_at=self.available_at, speaker_label=self.speaker,
                    speaker_coverage=self.coverage)


def read_recordings(files):
    """Read (filename, text) pairs in stable order, preserving delayed arrivals."""
    events = []
    seen_twitch_ids = set()
    for file_number, (name, body) in enumerate(files):
        body = body.lstrip("\ufeff")
        if name.lower().endswith(".csv"):
            reader = csv.DictReader(io.StringIO(body))
            if not {"time", "user_name", "message"}.issubset(reader.fieldnames or ()):
                raise ValueError(f"{name}: ожидаются столбцы time, user_name, message")
            rows = (
                dict(timestamp=row["time"], sender=row["user_name"], text=row["message"])
                for row in reader
            )
        elif name.lower().endswith(".jsonl"):
            rows = (json.loads(line) for line in body.splitlines() if line.strip())
        else:
            raise ValueError(f"{name}: поддерживаются только CSV и JSONL")

        fingerprint = sha256(body.encode()).hexdigest()[:16]
        for number, row in enumerate(rows, 1):
            try:
                if not isinstance(row, dict):
                    raise ValueError("ожидается объект JSON")
                source = row.get("source")
                end = row.get("ended_at", row.get("segment_ended_at"))
                if source is None:
                    source = "speech" if end is not None or "transcript" in row else "chat"
                source = {"audio": "speech", "text": "chat"}.get(source, source)
                if source not in ("chat", "speech", "reset"):
                    raise ValueError("неизвестный источник")
                stamp = row.get("timestamp", row.get("created_at", row.get("occurred_at")))
                occurred = _time(end if end is not None else stamp)
                started = _time(row.get("segment_started_at", row.get("started_at", stamp if stamp is not None else end)))
                arrival = row.get("available_at", row.get("received_at", row.get("arrived_at")))
                available = _time(arrival) if arrival is not None else occurred
                if source == "speech":
                    started, occurred = align_speech_times(started, occurred, available)
                if started > occurred or available < occurred:
                    raise ValueError("нарушен порядок начала, окончания и получения")
                text = row.get("text", row.get("message_text", row.get("transcript", "")))
                sender = row.get("sender", "")
                language = row.get("language", "")
                speaker = row.get("speaker", row.get("speaker_label"))
                coverage = row.get("coverage", row.get("speaker_coverage"))
                if coverage is not None:
                    coverage = float(coverage)
                if (not all(isinstance(value, str) for value in (text, sender, language))
                        or speaker is not None and not isinstance(speaker, str)
                        or coverage is not None and not 0 <= coverage <= 1):
                    raise ValueError("некорректный текст, автор, язык или метка речи")
                if text.strip() or source == "reset":
                    native = row.get("twitch_message_id") if source == "chat" else None
                    if native and native in seen_twitch_ids:
                        continue
                    if native:
                        seen_twitch_ids.add(native)
                    events.append(ReplayEvent(
                        f"twitch:{native}" if native else f"{fingerprint}-{file_number}-{number}",
                        source, text, occurred, available, started, sender, language, speaker, coverage,
                        native, row.get("reply_parent_msg_id") or row.get("twitch_reply_parent_id"),
                        row.get("reply_parent_login") or row.get("twitch_reply_parent_login"),
                    ))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name}, запись {number}: {exc}") from exc
    return sorted(events, key=lambda event: event.available_at)


def _reply_parents(observed, chat, now, reset):
    visible_ids = {row["twitch_message_id"] for row in chat}
    replies = [row for row in chat if row["reply_parent_msg_id"] and row["reply_parent_msg_id"] not in visible_ids]
    if not replies:
        return []

    cutoff = now - timedelta(seconds=PARSE_REPLY_PARENT_WINDOW_SECONDS)
    if reset is not None:
        cutoff = max(cutoff, reset)
    positions = {}
    by_native_id = {}
    for index in range(len(observed) - 1, -1, -1):
        event = observed[index]
        if event.available_at < cutoff:
            break
        if event.source == "chat" and event.available_at <= now:
            positions[event.id] = index
            if event.twitch_message_id:
                by_native_id[event.twitch_message_id] = event

    parents = []
    for row in replies:
        parent = by_native_id.pop(row["reply_parent_msg_id"], None)
        child_index = positions.get(row["event_id"])
        if parent is not None and child_index is not None and positions[parent.id] < child_index:
            parents.append(parent)
            if len(parents) == PARSE_REPLY_PARENT_LIMIT:
                break
    return parents


def replay_window(events, cursor, *, profile_id, channel, bot_login, window_seconds=90,
                  window_mode="time", chat_limit=DEFAULT_PARSE_CHAT_MESSAGES_LIMIT,
                  speech_seconds=DEFAULT_PARSE_SPEECH_WINDOW_MINUTES * 60,
                  chat_enabled=True, speech_enabled=True,
                  chat_priority=None, speech_priority=None,
                  channel_emotes=(), allow_emote_wave=True,
                  unanswered_window: int | None = 0,
                  analysis_method="hybrid", timing_mode="balanced", embed_texts=None,
                  reference_time=None, action_model_path: str | None = None, focus_ranking=None,
                  preferred_event_ids=(), allow_chat_grace=True, include_timeline=True, supported_fallback=False):
    """Replay the first cursor arrivals. None derives the autoplay window from chat activity."""
    if not 1 <= cursor <= len(events):
        raise ValueError("позиция повтора вне записи")
    chat_priority = parse_source_priority(chat_priority, chat_enabled)
    speech_priority = parse_source_priority(speech_priority, speech_enabled)
    chat_enabled, speech_enabled = chat_priority > 0, speech_priority > 0
    now = reference_time or events[cursor - 1].available_at
    bot_window = window_mode == "bot"
    cutoff = now - timedelta(seconds=speech_seconds if bot_window else window_seconds)
    observed = events[:cursor]
    reset = max((event.occurred_at for event in observed
                 if event.source == "reset" and event.available_at <= now), default=None)
    chat, speech, recent_chat = [], [], []
    reasons = {}
    visible = []
    remaining_chat = chat_limit
    for index in range(len(observed) - 1, -1, -1):
        event = observed[index]
        boundary = event.available_at if bot_window and event.source == "chat" else event.started_at
        if event.source == "reset":
            reason = "Сброс контекста"
        elif event.available_at > now:
            reason = "Ещё не получено на момент анализа"
        elif event.source == "chat" and not chat_enabled:
            reason = "Чат отключён"
        elif event.source == "speech" and not speech_enabled:
            reason = "Речь отключена"
        elif reset is not None and (boundary < reset or not bot_window and boundary == reset):
            reason = "До сброса контекста или пересекает его"
        elif bot_window and event.source == "chat" and remaining_chat == 0:
            reason = "За пределами лимита сообщений чата"
        elif event.occurred_at < cutoff and (not bot_window or event.source == "speech"):
            reason = "За пределами окна речи" if bot_window else "За пределами окна"
        elif event.source == "chat":
            remaining_chat -= 1
            reason = ""
            row = event.analyzer_row(chat_by_arrival=bot_window)
            if bot_window:
                recent_chat.append(row)
            if bot_login and event.sender.strip().casefold() == bot_login.casefold():
                reason = "Сообщение бота"
            else:
                chat.append(row)
        else:
            reason = ""
            speech.append(event)
        if include_timeline and (index >= len(observed) - 500 or not reason or reason == "Сообщение бота"
                                 or not bot_window and event.occurred_at >= cutoff):
            visible.append(event)
            reasons[event.id] = reason

    branch_context = set()
    if bot_window:
        referenced_parents = {row["reply_parent_msg_id"] for row in chat}
        for parent in _reply_parents(observed, recent_chat, now, reset):
            if (parent.twitch_message_id not in referenced_parents
                    or bot_login and parent.sender.strip().casefold() == bot_login.casefold()):
                continue
            if include_timeline:
                if parent.id not in reasons:
                    visible.append(parent)
                reasons[parent.id] = ""
                branch_context.add(parent.id)
            chat.append(dict(parent.analyzer_row(chat_by_arrival=True), branch_context=True))
        speech.sort(key=lambda event: event.occurred_at, reverse=True)
        # Match the runtime query limit after ordering by segment end.
        if include_timeline:
            for event in speech[2000:]:
                reasons[event.id] = "За пределами лимита сегментов речи"
        speech = speech[:2000]
    else:
        chat.reverse()
        chat.sort(key=lambda row: row["created_at"])
        speech.reverse()
        speech.sort(key=lambda event: event.occurred_at)
    if unanswered_window is None:
        unanswered_window = open_question_window(chat, now, chat_limit) if chat_enabled else 0
    timeline = []
    for event in sorted(reversed(visible), key=lambda row: row.occurred_at):
        reason = reasons[event.id]
        row = asdict(event)
        for key in ("occurred_at", "available_at", "started_at"):
            row[key] = row[key].isoformat()
        timeline.append(dict(row, in_window=not reason, excluded_reason=reason,
                             branch_context=event.id in branch_context))
    embeddings_used = False

    def checked_embeddings(texts):
        nonlocal embeddings_used
        vectors = embed_texts(texts)
        embeddings_used = vectors is not None
        return vectors

    analysis = analyze_window(
        chat, [event.analyzer_row() for event in speech], {bot_login} if bot_login else set(), reference_time=now,
        embed_texts=checked_embeddings if embed_texts else None,
        analysis_method=analysis_method, timing_mode=timing_mode, action_model_path=action_model_path,
        focus_ranking=focus_ranking, preferred_event_ids=preferred_event_ids,
        chat_priority=chat_priority, speech_priority=speech_priority,
        channel_emotes=channel_emotes, allow_emote_wave=allow_emote_wave,
        unanswered_window=unanswered_window, allow_chat_grace=allow_chat_grace,
        supported_fallback=supported_fallback,
    )
    result = asdict(analysis)
    return dict(
        profile_id=profile_id, channel=channel, bot_login=bot_login, checked_at=now.isoformat(),
        event_rows=timeline, analysis=result, action=analysis.action, reason=analysis.action_reason,
        score=analysis.reply_score.score if analysis.reply_score else None,
        threshold=analysis.reply_score.threshold if analysis.reply_score else None,
        replay_cursor=cursor, analysis_version=ANALYSIS_VERSION,
        settings=dict(window_mode=window_mode, window_seconds=window_seconds, chat_limit=chat_limit,
                      speech_seconds=speech_seconds, chat_enabled=chat_enabled, speech_enabled=speech_enabled,
                      chat_priority=chat_priority, speech_priority=speech_priority,
                      channel_emotes=list(channel_emotes), allow_emote_wave=allow_emote_wave,
                      unanswered_window=unanswered_window,
                      **({"supported_fallback": True} if supported_fallback else {}),
                      analysis_method=analysis_method, timing_mode=timing_mode, embeddings_used=embeddings_used),
    )


def compare_recordings(paths, *, encoder, bot_login="", window_seconds=90, max_windows=12, window_mode="time"):
    """Measure all methods on the same arrival windows, with each input kept separate."""
    methods = ("lexical", "hybrid", "rules")
    timings = {method: [] for method in methods}
    action_changes = dict.fromkeys(methods, 0)
    focus_changes = dict.fromkeys(methods, 0)
    ready = dict.fromkeys(methods, 0)
    eligible = dict.fromkeys(methods, 0)
    embeddings = 0
    for path in paths:
        rows = read_recordings([(path.name, path.read_text(encoding="utf-8-sig"))])
        windows = {}
        if not rows:
            continue
        start = rows[0].available_at
        for cursor, row in enumerate(rows, 1):
            elapsed = (row.available_at - start).total_seconds()
            windows[int(elapsed // window_seconds)] = cursor
        for cursor in list(windows.values())[:max_windows]:
            decisions = {}
            for method in methods:
                before = perf_counter()
                snapshot = replay_window(
                    rows, cursor, profile_id=path.stem, channel="", bot_login=bot_login,
                    window_seconds=window_seconds, window_mode=window_mode, analysis_method=method,
                    embed_texts=encoder if method == "hybrid" else None,
                )
                timings[method].append((perf_counter() - before) * 1000)
                decisions[method] = snapshot["analysis"]
                timing_ready = bool(decisions[method]["reply_score"]["ready"])
                ready[method] += timing_ready
                eligible[method] += timing_ready and decisions[method]["action"] not in {"wait", "skip"}
                embeddings += int(snapshot["settings"]["embeddings_used"])
            for method, decision in decisions.items():
                action_changes[method] += decision["action"] != decisions["lexical"]["action"]
                focus_changes[method] += decision["focus_event_id"] != decisions["lexical"]["focus_event_id"]
    output = {}
    for method, samples in timings.items():
        if samples:
            p95 = quantiles(samples, n=20, method="inclusive")[-1] if len(samples) > 1 else samples[0]
            output[method] = dict(windows=len(samples), median_ms=round(median(samples), 3),
                                  p95_ms=round(p95, 3), focus_changes=focus_changes[method],
                                  action_changes=action_changes[method], timing_ready=ready[method],
                                  timing_and_action_eligible=eligible[method])
    return {"window_mode": window_mode, "embedding_windows": embeddings, "methods": output}


def _reply_edge(snapshot, child_id):
    return next((edge for edge in snapshot["analysis"]["thread_edges"] if edge["child_event_id"] == child_id), None)


def _reply_link_outcome(edge, parent_id):
    if edge is None:
        return "unlinked"
    return "correct" if edge["parent_event_id"] == parent_id else "wrong"


def compare_reply_links(paths, *, encoder, bot_login="", window_mode="time", graph_chat_limit=None, drop_parent=False):
    """Use recorded Twitch parents as labels and optionally remove their messages from the input."""
    if graph_chat_limit is not None and (window_mode != "bot" or graph_chat_limit <= DEFAULT_PARSE_CHAT_MESSAGES_LIMIT):
        raise ValueError(f"Graph probe needs bot window mode and a chat limit above {DEFAULT_PARSE_CHAT_MESSAGES_LIMIT}")
    min_graph_confidence = 0.65
    methods = ("native", "rules", "lexical", "hybrid")
    recordings = []
    for path in paths:
        events = read_recordings([(path.name, path.read_text(encoding="utf-8-sig"))])
        observed = {}
        cases = 0
        counts = {method: dict.fromkeys(("parent_in_window", "correct", "wrong", "unlinked", "embedding_windows"), 0)
                  for method in methods}
        graph_counts = {method: dict.fromkeys(("correct", "wrong", "unlinked", "wider_searches"), 0)
                        for method in methods if method != "native"} if graph_chat_limit is not None else {}
        guarded_counts = {method: dict.fromkeys(("correct", "wrong", "unlinked"), 0) for method in graph_counts}
        for cursor, child in enumerate(events, 1):
            parent = observed.get(child.reply_parent_msg_id)
            if child.twitch_message_id:
                observed[child.twitch_message_id] = child
            if parent is None or not 0 <= (child.occurred_at - parent.occurred_at).total_seconds() <= 90:
                continue
            cases += 1
            history = events[:cursor - 1]
            if drop_parent:
                history = [event for event in history if event.id != parent.id]
            native = [*history, child]
            masked = [*history, replace(child, reply_parent_msg_id=None, reply_parent_login=None)]
            has_content = bool(set(_terms(child.text)) - _ACKNOWLEDGMENT_WORDS) if graph_counts else False
            for method in methods:
                settings = dict(
                    profile_id=path.stem, channel="",
                    bot_login=bot_login, window_mode=window_mode, analysis_method="lexical" if method == "native" else method,
                    embed_texts=encoder if method == "hybrid" else None, action_model_path="",
                )
                snapshot = replay_window(native if method == "native" else masked, len(native), **settings)
                found = _reply_edge(snapshot, child.id)
                visible = {row["id"] for row in snapshot["event_rows"] if row["in_window"]}
                counts[method][_reply_link_outcome(found, parent.id)] += 1
                counts[method]["parent_in_window"] += parent.id in visible
                counts[method]["embedding_windows"] += snapshot["settings"]["embeddings_used"]
                if method in graph_counts:
                    guarded = found
                    if found is None:
                        graph_counts[method]["wider_searches"] += 1
                        wider = replay_window(masked, len(masked), chat_limit=graph_chat_limit, **settings)
                        candidate = _reply_edge(wider, child.id)
                        if (candidate and candidate["parent_event_id"] not in visible
                                and candidate["confidence"] >= min_graph_confidence):
                            found = candidate
                            if has_content:
                                guarded = candidate
                    graph_counts[method][_reply_link_outcome(found, parent.id)] += 1
                    guarded_counts[method][_reply_link_outcome(guarded, parent.id)] += 1
        record = dict(recording=path.name, cases=cases, methods=counts)
        if graph_counts:
            record["older_parent_probe"] = dict(chat_limit=graph_chat_limit, min_confidence=min_graph_confidence,
                                                methods=graph_counts, excluding_acknowledgments=guarded_counts)
        recordings.append(record)
    return dict(window_mode=window_mode, max_parent_age_seconds=90, parent_removed=drop_parent, recordings=recordings)


if __name__ == "__main__":
    import argparse

    from .window_embeddings import LocalWindowEncoder

    parser = argparse.ArgumentParser(description="Compare offline analysis profiles on archival logs.")
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--e5-path", type=Path, required=True)
    parser.add_argument("--bot-login", default="")
    parser.add_argument("--window-mode", choices=("time", "bot"), default="time")
    parser.add_argument("--max-windows", type=int, default=12, help="windows per recording in the regular benchmark")
    parser.add_argument("--replies", action="store_true", help="compare inferred links against recorded Twitch Reply IDs")
    parser.add_argument("--graph-chat-limit", type=int, help="probe older parents with --replies --window-mode bot")
    parser.add_argument("--drop-parent", action="store_true", help="remove the known parent to probe false links with --replies")
    args = parser.parse_args()
    if args.max_windows < 1:
        parser.error("--max-windows must be positive")
    if args.graph_chat_limit is not None and (not args.replies or args.window_mode != "bot"
                                              or args.graph_chat_limit <= DEFAULT_PARSE_CHAT_MESSAGES_LIMIT):
        parser.error(f"--graph-chat-limit must exceed {DEFAULT_PARSE_CHAT_MESSAGES_LIMIT} and requires --replies --window-mode bot")
    if args.drop_parent and not args.replies:
        parser.error("--drop-parent requires --replies")
    options = dict(encoder=LocalWindowEncoder(str(args.e5_path)), bot_login=args.bot_login, window_mode=args.window_mode)
    report = (compare_reply_links(args.recordings, graph_chat_limit=args.graph_chat_limit, drop_parent=args.drop_parent,
                                  **options) if args.replies
              else compare_recordings(args.recordings, max_windows=args.max_windows, **options))
    print(json.dumps(report, indent=2))
