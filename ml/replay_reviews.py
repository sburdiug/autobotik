"""Compare local replay methods against the same human-reviewed recording windows."""

import argparse
import json
from pathlib import Path

from bot.workbench import _digest

from .evaluate_reviews import _alternative_focus_labels, evaluate, judgments_from_reviews
from .replay import _time, read_recordings, replay_window
from .window_embeddings import LocalWindowEncoder


_WINDOW_SETTINGS = ("window_seconds", "window_mode", "chat_limit", "speech_seconds",
                    "chat_enabled", "speech_enabled", "chat_priority", "speech_priority",
                    "channel_emotes", "allow_emote_wave", "unanswered_window", "timing_mode", "supported_fallback")
_LABELS = ("verdict", "focus_label", "alternative_focus_labels", "edge_child", "preferred", "rejected")


def read_replay_sources(groups):
    sources = {}
    for paths in groups:
        # Match the browser upload's decoded content, including its line endings.
        files = sorted((path.name, path.read_bytes().decode("utf-8-sig", errors="replace")) for path in paths)
        sources[_digest(files)] = files
    return sources


def _replay_snapshot(snapshot, events, method, encoder, *, autoplay=False, focus_ranking=None):
    saved_settings = snapshot.get("settings") or {}
    settings = {key: saved_settings[key] for key in _WINDOW_SETTINGS if key in saved_settings}
    if autoplay:
        settings["unanswered_window"] = None
    checked_at = snapshot.get("checked_at")
    return dict(replay_window(
        events, snapshot["replay_cursor"], profile_id=snapshot.get("profile_id", "Повтор"),
        channel=snapshot.get("channel", ""), bot_login=snapshot.get("bot_login", ""),
        analysis_method=method, embed_texts=encoder, action_model_path="", focus_ranking=focus_ranking,
        reference_time=_time(checked_at) if checked_at else None,
        **settings,
    ), recording_id=snapshot["recording_id"])


def replay_reviews(saved, sources, holdout, *, encoder=None, autoplay=False):
    if not isinstance(saved, dict):
        raise ValueError("Expected the workbench review store")
    labeled, unlabeled, live_skipped = {}, {}, 0
    for key, row in saved.items():
        snapshot = row["snapshot"]
        has_label = row.get("label_origin") != "assistant_draft" and any(row.get(field) for field in _LABELS)
        if not snapshot.get("recording_id") or snapshot.get("replay_cursor") is None:
            live_skipped += has_label
        elif has_label:
            labeled[key] = row
        else:
            unlabeled[key] = row

    if not labeled:
        raise ValueError(f"No labeled replay windows ({live_skipped} live reviews skipped)")
    needed = {row["snapshot"]["recording_id"] for row in labeled.values()}
    if missing := needed - sources.keys():
        raise ValueError(f"Original recording missing or changed for ID(s): {', '.join(sorted(missing))}")
    events = {key: read_recordings(sources[key]) for key in needed}

    methods = ("rules", "lexical", "hybrid") if encoder is not None else ("rules", "lexical")
    reports = {}
    hybrid = {"status": "excluded", "embedding_windows": 0, "fallback_windows": 0}
    for method in methods:
        variants = {}
        paired = dict(unlabeled)
        for key, row in labeled.items():
            original = row["snapshot"]
            recording_id = original["recording_id"]
            identity = recording_id, row["snapshot_id"]
            if identity not in variants:
                try:
                    window = _replay_snapshot(original, events[recording_id], method, encoder, autoplay=autoplay)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"Cannot replay snapshot {identity[1]} from recording {recording_id}: {exc}") from exc
                visible = {event["id"] for event in window["event_rows"] if event["in_window"]}
                variants[identity] = window, visible
            window, visible = variants[identity]
            if (any(row.get(field) and row[field] not in visible
                    for field in ("subject", "focus_label", "edge_child", "edge_parent"))
                    or not visible.issuperset(_alternative_focus_labels(row))):
                raise ValueError(f"Reviewed event missing from snapshot {identity[1]} of recording {recording_id}")
            paired[key] = dict(row, snapshot=window)

        if method == "hybrid":
            embedded = sum(window["settings"]["embeddings_used"] for window, _ in variants.values())
            fallback = len(variants) - embedded
            hybrid.update(embedding_windows=embedded, fallback_windows=fallback)
            if not embedded:
                continue
            hybrid["status"] = "partial_fallback" if fallback else "e5"
        judgments, omitted = judgments_from_reviews(paired)
        reports[method] = dict(evaluate(judgments, holdout), omitted_reviews=omitted)

    return {
        "paired_windows": len(variants), "paired_reviews": len(labeled), "live_reviews_skipped": live_skipped,
        "methods": reports, "hybrid": hybrid,
        "open_question_window": "chat_activity" if autoplay else "saved",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, default=Path("ml_artifacts/workbench_reviews.json"))
    parser.add_argument("--holdout", metavar="SESSION", nargs="+", required=True)
    parser.add_argument("--recording", type=Path, nargs="+", action="append", required=True, metavar="FILE",
                        help="Original files from one upload. Repeat for each recording.")
    parser.add_argument("--autoplay", action="store_true", help="Use the autoplay question window based on chat activity")
    parser.add_argument("--e5-model", type=Path, default=Path("ml_artifacts/parse-multilingual-e5-small"),
                        help="Local E5 model directory")
    args = parser.parse_args()
    try:
        reviews = json.loads(args.reviews.read_text(encoding="utf-8-sig"))
        encoder = LocalWindowEncoder(str(args.e5_model)) if args.e5_model.is_dir() else None
        report = replay_reviews(reviews, read_replay_sources(args.recording), args.holdout,
                                encoder=encoder, autoplay=args.autoplay)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
