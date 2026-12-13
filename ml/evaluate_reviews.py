"""Export labeled workbench reviews and evaluate on explicitly held-out sessions."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .action_policy import ACTIONS, _FEATURES, _baseline, _preference, train_preferences
from .replay import _time
from .reply_scoring import THRESHOLDS


def load_judgments(path):
    return judgments_from_reviews(json.loads(path.read_text(encoding="utf-8-sig")))


def _alternative_focus_labels(row):
    labels = row.get("alternative_focus_labels", [])
    primary = row.get("focus_label")
    if (not isinstance(labels, list)
            or any(not isinstance(label, str) or not label or label == primary for label in labels)
            or len(set(labels)) != len(labels)
            or labels and (row.get("verdict") != "reply" or not isinstance(primary, str) or not primary)):
        raise ValueError(f"Invalid alternative focus labels for snapshot {row['snapshot_id']}")
    if labels and not {event["id"] for event in row["snapshot"].get("event_rows", ())
                       if event.get("in_window")}.issuperset(labels):
        raise ValueError(f"Alternative focus event missing from snapshot {row['snapshot_id']}")
    return labels


def judgments_from_reviews(saved):
    if not isinstance(saved, dict):
        raise ValueError("Expected the workbench review store")
    aliases = {}
    for row in saved.values():
        recording = row["snapshot"].get("recording_id")
        session = row.get("recording_session")
        if recording and session:
            if aliases.setdefault(recording, session) != session:
                raise ValueError(f"Recording {recording} has conflicting session names")

    merged, omitted = {}, Counter()
    for row in saved.values():
        if row.get("label_origin") == "assistant_draft":
            omitted["unconfirmed_draft"] += 1
            continue
        snapshot = row["snapshot"]
        session = row.get("recording_session") or aliases.get(snapshot.get("recording_id")) or snapshot.get("recording_id")
        if not session:
            omitted["unassigned_session"] += 1
            continue
        analysis = snapshot.get("analysis") or {}
        subject = row.get("subject") or ""
        predicted_focus = analysis.get("focus_event_id") or ""
        focus_label = row.get("focus_label") or ""
        occasion_id = row.get("occasion_id") or ""
        if not isinstance(focus_label, str) or not isinstance(occasion_id, str):
            raise ValueError(f"Invalid focus label or occasion ID for snapshot {row['snapshot_id']}")
        alternatives = _alternative_focus_labels(row)
        verdict = row.get("verdict")
        same_subject = not subject or subject == predicted_focus
        pair_requested = row.get("preferred") or row.get("rejected")
        action_subject = subject or focus_label
        pair_matches = not action_subject or action_subject == predicted_focus
        timing_matches = bool(focus_label or same_subject)
        legacy_mismatch = not timing_matches and verdict == "reply"
        if (pair_requested and not pair_matches) or (verdict and not timing_matches):
            omitted["different_focus"] += 1
        pair = None
        if pair_requested and pair_matches:
            preference = dict(analysis.get("policy_inputs") or {}, preferred=row.get("preferred"), rejected=row.get("rejected"))
            try:
                _preference(preference)
            except ValueError:
                omitted["ineligible_action_pair"] += 1
            else:
                pair = preference
        # A live trace's final wait can already reflect the old threshold or cooldown.
        action = analysis.get("action") or snapshot.get("action")
        blocked = action in ("skip", "wait")
        timing = None
        if timing_matches and verdict in ("reply", "no_reply"):
            score = (analysis.get("reply_score") or {}).get("score")
            if blocked:
                timing = None, verdict == "reply"
            elif type(score) not in (int, float) or not math.isfinite(score) or score < 0:
                omitted["missing_timing_score"] += 1
            else:
                timing = score, verdict == "reply"
        child = row.get("edge_child")
        if pair is None and timing is None and not child and not focus_label and not legacy_mismatch:
            continue

        # A window can be reviewed under its anchor or as a whole; count it once.
        key = (session, row["snapshot_id"])
        method = (snapshot.get("settings") or {}).get("analysis_method", "live")
        judgment = merged.setdefault(key, {
            "session": session, "pair": None, "timing": None, "edges": {}, "method": method,
            "focus_label": None, "predicted_focus": predicted_focus, "legacy_mismatch": False,
            "alternative_focus_labels": set(),
            "occasion_id": None, "checked_at": snapshot.get("checked_at"), "blocked": blocked,
            "label_origin": row.get("label_origin", "human"),
        })
        judgment["legacy_mismatch"] |= legacy_mismatch
        if child:
            expected = row.get("edge_parent") or ""
            predicted = next((edge.get("parent_event_id") for edge in analysis.get("thread_edges", ())
                              if edge.get("child_event_id") == child), "")
            if judgment["edges"].setdefault(child, (expected, predicted)) != (expected, predicted):
                raise ValueError(f"Conflicting parent labels for child {child} in snapshot {key[1]}")
        for field, value in (("pair", pair), ("timing", timing), ("focus_label", focus_label or None),
                             ("occasion_id", occasion_id or None)):
            if value is not None:
                if judgment[field] is not None and judgment[field] != value:
                    raise ValueError(f"Conflicting {field} labels for snapshot {key[1]}")
                judgment[field] = value
        judgment["alternative_focus_labels"].update(alternatives)
    for judgment in merged.values():
        judgment["alternative_focus_labels"] = sorted(judgment["alternative_focus_labels"])
    return list(merged.values()), dict(omitted)


def _action_metrics(rows, model=None):
    counts = dict.fromkeys(("pairs", "preferred_above_rejected", "ties", "chose_preferred",
                            "chose_rejected", "chose_other"), 0)
    for pair in rows:
        features, preferred, rejected = _preference(pair)
        scores = _baseline(features)
        if model is not None:
            for action in ACTIONS:
                scores[action] += sum(features[name] * weight for name, weight in zip(
                    _FEATURES, model["weights"][action], strict=True,
                ))
        counts["pairs"] += 1
        counts["preferred_above_rejected"] += scores[preferred] > scores[rejected]
        counts["ties"] += scores[preferred] == scores[rejected]
        picked = max(ACTIONS, key=scores.__getitem__)
        group = "preferred" if picked == preferred else "rejected" if picked == rejected else "other"
        counts["chose_" + group] += 1
    return counts


def _alternative_focus(row):
    return row.get("predicted_focus") in row.get("alternative_focus_labels", ())


def _wrong_focus(row, *, primary_only=False):
    expected = row.get("focus_label")
    return bool(expected and expected != row.get("predicted_focus")
                and (primary_only or not _alternative_focus(row)))


def _triggers(row, threshold):
    return not row.get("blocked") and row["timing"][0] >= threshold


def _timing_metrics(rows, threshold):
    counts = dict.fromkeys(("true_triggers", "alternative_triggers", "true_waits"), 0)
    false_by_reason = dict.fromkeys(("wrong_focus", "no_reply_expected"), 0)
    missed_by_reason = dict.fromkeys(("wrong_focus", "action_blocked", "below_threshold"), 0)
    for row in rows:
        trigger = _triggers(row, threshold)
        if not row["timing"][1]:
            if trigger:
                false_by_reason["no_reply_expected"] += 1
            else:
                counts["true_waits"] += 1
        elif _wrong_focus(row):
            missed_by_reason["wrong_focus"] += 1
            if trigger:
                false_by_reason["wrong_focus"] += 1
        elif row.get("blocked"):
            missed_by_reason["action_blocked"] += 1
        elif trigger:
            counts["true_triggers"] += 1
            counts["alternative_triggers"] += _alternative_focus(row)
        else:
            missed_by_reason["below_threshold"] += 1
    return dict(counts, false_triggers=sum(false_by_reason.values()), missed_triggers=sum(missed_by_reason.values()),
                false_by_reason=false_by_reason, missed_by_reason=missed_by_reason)


def _calibrate(rows):
    # Calibration holds each window's selected focus fixed.
    matching = sum(row["timing"][1] and not _wrong_focus(row) for row in rows)
    remaining = len(rows) - matching
    if not matching or not remaining:
        return "balanced", False

    def loss(mode):
        counts = _timing_metrics(rows, THRESHOLDS[mode])
        return ((matching - counts["true_triggers"]) / matching + counts["false_triggers"] / remaining,
                mode != "balanced")

    return min(THRESHOLDS, key=loss), True


def _focus_metrics(judgments):
    results = {}
    for row in judgments:
        label = row.get("focus_label")
        legacy_mismatch = row.get("legacy_mismatch", False)
        if not label and not legacy_mismatch:
            continue
        counts = results.setdefault(row["method"], dict.fromkeys((
            "labels", "correct_focus", "alternative_focus", "wrong_focus", "missed_focus", "legacy_mismatches",
        ), 0))
        if not label:
            counts["legacy_mismatches"] += 1
        else:
            counts["labels"] += 1
            if not row["predicted_focus"]:
                counts["missed_focus"] += 1
            elif _alternative_focus(row):
                counts["alternative_focus"] += 1
            elif row["predicted_focus"] != label:
                counts["wrong_focus"] += 1
            else:
                counts["correct_focus"] += 1
    return results


def _delay_metrics(rows, threshold):
    occasions = {}
    for row in rows:
        if row.get("occasion_id") and row["timing"][1]:
            key = row["session"], row["method"], row["occasion_id"]
            occasions.setdefault(key, []).append(row)

    results = {}
    for (_, method, _), windows in occasions.items():
        counts = results.setdefault(method, {"occasions": 0, "missed": 0, "missing_timestamps": 0, "delays": []})
        counts["occasions"] += 1
        try:
            times = [_time(row["checked_at"]) for row in windows]
        except (ValueError, TypeError, OverflowError):
            counts["missing_timestamps"] += 1
            continue
        triggered = [time for row, time in zip(windows, times, strict=True)
                     if _triggers(row, threshold) and not _wrong_focus(row, primary_only=True)]
        if triggered:
            counts["delays"].append((min(triggered) - min(times)).total_seconds())
        else:
            counts["missed"] += 1
    for counts in results.values():
        delays = counts.pop("delays")
        counts["triggered"] = len(delays)
        counts["median_delay_seconds"] = median(delays) if delays else None
    return results


def _edge_metrics(judgments):
    results = {}
    for row in judgments:
        for expected, predicted in row.get("edges", {}).values():
            counts = results.setdefault(row["method"], dict.fromkeys((
                "labels", "correct_parent", "wrong_parent", "missed_parent", "extra_parent", "correct_unlinked",
            ), 0))
            counts["labels"] += 1
            if expected == predicted:
                counts["correct_parent" if expected else "correct_unlinked"] += 1
            elif not expected:
                counts["extra_parent"] += 1
            elif not predicted:
                counts["missed_parent"] += 1
            else:
                counts["wrong_parent"] += 1
    return results


def evaluate(judgments, holdout, *, export_path=None):
    sessions = {row["session"] for row in judgments}
    holdout = set(holdout)
    if not holdout or not holdout.issubset(sessions) or not sessions - holdout:
        raise ValueError("Choose known held-out sessions and leave at least one separate training session")
    training = [row for row in judgments if row["session"] not in holdout]
    testing = [row for row in judgments if row["session"] in holdout]
    train_pairs = [row["pair"] for row in training if row["pair"] is not None]
    test_pairs = [row["pair"] for row in testing if row["pair"] is not None]
    train_timing = [row for row in training if row["timing"] is not None and not row.get("blocked")]
    test_timing = [row for row in testing if row["timing"] is not None]

    exported = "".join(json.dumps(pair, ensure_ascii=False, allow_nan=False) + "\n" for pair in train_pairs)
    candidate = None
    if train_pairs:
        with TemporaryDirectory() as temporary:
            preferences, model = (Path(temporary) / name for name in ("preferences.jsonl", "model.json"))
            preferences.write_text(exported, encoding="utf-8")
            train_preferences(preferences, model)
            candidate = json.loads(model.read_text(encoding="utf-8"))
    if export_path is not None:
        if not train_pairs:
            raise ValueError("No training action preferences to export")
        with export_path.open("x", encoding="utf-8") as handle:
            handle.write(exported)

    mode, calibrated = _calibrate(train_timing)
    return {
        "train_sessions": sorted(sessions - holdout),
        "heldout_sessions": sorted(holdout),
        "label_origins": {
            "train": dict(Counter(row.get("label_origin", "human") for row in training)),
            "heldout": dict(Counter(row.get("label_origin", "human") for row in testing)),
        },
        "action": {
            "train_pairs": len(train_pairs),
            "baseline": _action_metrics(test_pairs),
            "candidate": _action_metrics(test_pairs, candidate) if candidate is not None else None,
        },
        "timing": {
            "train_windows": len(train_timing), "heldout_windows": len(test_timing),
            "baseline": {"mode": "balanced", "threshold": THRESHOLDS["balanced"],
                         "delay_by_method": _delay_metrics(test_timing, THRESHOLDS["balanced"]),
                         **_timing_metrics(test_timing, THRESHOLDS["balanced"])},
            "candidate": {"mode": mode, "threshold": THRESHOLDS[mode], "calibrated": calibrated,
                          "delay_by_method": _delay_metrics(test_timing, THRESHOLDS[mode]),
                          **_timing_metrics(test_timing, THRESHOLDS[mode])},
        },
        "focus": _focus_metrics(testing),
        "edges": _edge_metrics(testing),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, default=Path("ml_artifacts/workbench_reviews.json"))
    parser.add_argument("--holdout", metavar="SESSION", nargs="+", help="Session names or replay recording IDs")
    parser.add_argument("--export", type=Path, help="New trainer-compatible JSONL file with training pairs only")
    args = parser.parse_args()
    try:
        judgments, omitted = load_judgments(args.reviews)
        if args.export and not args.holdout:
            parser.error("--export requires --holdout")
        if args.holdout:
            report = evaluate(judgments, args.holdout, export_path=args.export)
        else:
            report = {"sessions": dict(Counter(row["session"] for row in judgments))}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({**report, "omitted_reviews": omitted}, indent=2))


if __name__ == "__main__":
    main()
