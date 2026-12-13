"""Rank parse actions and fit a local linear model from JSONL preferences."""

import argparse
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile


LOGGER = logging.getLogger(__name__)
ACTIONS = ("wait", "skip", "answer", "clarify", "react")
_FEATURES = (
    "direct", "question", "strength", "speech", "uncertain_speech",
    "needs_clarification", "amusement", "frustration", "approval", "activity",
)
_MAX_MODEL_BYTES = 16_384
_WEIGHT_LIMIT = 16
_VERSION = 1

_REASONS = {
    "answer": "В окне есть вопрос, на который уместно ответить.",
    "clarify": "Вопросу не хватает деталей для точного ответа.",
    "react": "В чате есть повод для короткой реакции.",
    "wait": "В окне пока мало поводов для реплики.",
    "skip": "Эту реплику можно пропустить.",
}
_PREFERENCE_REASONS = {
    "answer": "ответить", "clarify": "уточнить вопрос", "react": "отреагировать",
    "wait": "подождать", "skip": "пропустить реплику",
}


def _unit(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1


def _features(
    *, direct: bool, question: bool, strength: float, source: str,
    uncertain_speech: bool, state: dict,
) -> dict[str, float]:
    thread = state.get("thread", {})
    window = state.get("window", {})
    metadata = thread.get("context", {})
    no_thread = not thread or (isinstance(metadata, dict) and metadata.get("chat_count") == 0
                               and metadata.get("speech_count") == 0)
    mood = window if no_thread else thread
    activity = thread.get("activity")
    if activity is None:
        activity = window.get("activity")
    return {
        "direct": float(direct),
        "question": float(question),
        "strength": float(strength),
        "speech": float(source == "speech"),
        "uncertain_speech": float(uncertain_speech),
        "needs_clarification": float(state.get("needs_clarification", False)),
        "amusement": mood.get("amusement") or 0.0,
        "frustration": mood.get("frustration") or 0.0,
        "approval": mood.get("approval") or 0.0,
        "activity": activity or 0.0,
    }


def _baseline(features: dict[str, float]) -> dict[str, float]:
    direct = features["direct"]
    question = features["question"]
    strength = features["strength"]
    speech = features["speech"]
    missing = features["needs_clarification"]
    frustration = features["frustration"]
    return {
        "wait": 0.68 + 0.15 * frustration + 0.25 * speech * features["uncertain_speech"]
        - 0.04 * features["activity"],
        "skip": 0.12,
        "answer": strength + 0.33 * question + 0.32 * direct - 0.45 * (not (question or direct))
        - 0.75 * speech - 0.55 * missing,
        "clarify": 0.55 * strength + 0.28 * direct + 0.18 * question + 0.65 * missing - 0.75 * speech,
        "react": 1.45 * strength - 0.55 * question - 0.45 * direct - 0.75 * speech
        + 0.09 * features["amusement"] + 0.08 * features["approval"] - 0.15 * frustration,
    }


@lru_cache(maxsize=8)
def _read_model(path: Path, size: int, identity: tuple[int, int]) -> dict[str, list[float]] | None:
    try:
        if size > _MAX_MODEL_BYTES:
            raise ValueError("model file exceeds size limit")
        with path.open("rb") as handle:
            data = handle.read(_MAX_MODEL_BYTES + 1)
        if len(data) > _MAX_MODEL_BYTES:
            raise ValueError("model file exceeds size limit")
        model = json.loads(data)
        if (not isinstance(model, dict) or type(model.get("version")) is not int
                or model["version"] != _VERSION or model.get("features") != list(_FEATURES)):
            raise ValueError("unexpected model schema")
        weights = model.get("weights")
        if not isinstance(weights, dict) or set(weights) != set(ACTIONS):
            raise ValueError("unexpected model actions")
        for row in weights.values():
            if not isinstance(row, list) or len(row) != len(_FEATURES) or not all(
                type(value) in (int, float) and -_WEIGHT_LIMIT <= value <= _WEIGHT_LIMIT
                for value in row
            ):
                raise ValueError("invalid model weights")
        return weights
    except (OSError, ValueError, RecursionError) as exc:
        LOGGER.warning("Parse action model unavailable, using baseline: %s (%s)", path, exc)
        return None


def choose_action(
    *, direct: bool, question: bool, strength: float, source: str, thread_answered: bool,
    uncertain_speech: bool, state: dict, addressed_elsewhere: bool = False, model_path: str | Path | None = None,
    diagnostics: dict | None = None,
) -> tuple[str, str]:
    if not source:
        return "wait", "В доступных источниках нет реплик."
    if thread_answered:
        return "skip", "В этой ветке уже дали ответ по существу."
    if addressed_elsewhere:
        return "skip", "Реплика адресована другому участнику."

    features = _features(
        direct=direct, question=question, strength=strength, source=source,
        uncertain_speech=uncertain_speech, state=state,
    )
    scores = _baseline(features)
    if diagnostics is not None:
        diagnostics.update(scores=scores, learned=False)
    baseline = max(ACTIONS, key=scores.__getitem__)
    if model_path is None:
        model_path = os.getenv("PARSE_ACTION_MODEL_PATH", "").strip()
    if model_path:
        weights = None
        try:
            path = Path(model_path).expanduser().absolute()
            info = path.stat()
            if S_ISREG(info.st_mode):
                weights = _read_model(path, info.st_size, (info.st_ino, info.st_mtime_ns))
        except (OSError, RuntimeError, ValueError):
            pass
        if weights is not None:
            if diagnostics is not None:
                diagnostics["learned"] = True
            for action in ACTIONS:
                scores[action] += sum(
                    features[name] * weight for name, weight in zip(_FEATURES, weights[action], strict=True)
                )
            selected = max(ACTIONS, key=scores.__getitem__)
            if selected != baseline:
                return selected, f"По размеченным предпочтениям здесь лучше {_PREFERENCE_REASONS[selected]}."
    if baseline == "answer" and direct:
        return baseline, "В чате обратились напрямую к боту."
    if baseline == "wait" and source == "speech" and uncertain_speech:
        return baseline, "По распознанной речи пока трудно определить, кто говорит."
    return baseline, _REASONS[baseline]


def _preference(row: object) -> tuple[dict[str, float], str, str]:
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    preferred, rejected = row.get("preferred"), row.get("rejected")
    if preferred not in ACTIONS or rejected not in ACTIONS or preferred == rejected:
        raise ValueError("preferred and rejected must name two different actions")
    for key in ("direct", "question", "uncertain_speech"):
        if type(row.get(key)) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if row.get("source") not in ("chat", "speech") or not _unit(row.get("strength")):
        raise ValueError("source must be chat or speech and strength must be between 0 and 1")
    if row.get("thread_answered", False) is not False or row.get("addressed_elsewhere", False) is not False:
        raise ValueError("preferences require a branch open for response")
    state = row.get("state", {})
    if not isinstance(state, dict) or type(state.get("needs_clarification", False)) is not bool:
        raise ValueError("state must be an object with an optional boolean needs_clarification")
    for scope in ("thread", "window"):
        signals = state.get(scope, {})
        if not isinstance(signals, dict) or any(
            signals.get(key) is not None and not _unit(signals[key])
            for key in ("amusement", "frustration", "approval", "activity")
        ):
            raise ValueError(f"state.{scope} must contain numeric signals between 0 and 1 or null")
    features = _features(
        direct=row["direct"], question=row["question"], strength=row["strength"],
        source=row["source"], uncertain_speech=row["uncertain_speech"], state=state,
    )
    return features, preferred, rejected


def train_preferences(preferences: Path, output: Path) -> int:
    """Fit a deterministic residual to the baseline with pairwise logistic loss."""
    import numpy as np

    if preferences.resolve() == output.resolve():
        raise ValueError("preferences and output must be separate files")
    offsets, pairs = [], []
    with preferences.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                features, preferred, rejected = _preference(json.loads(line))
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{preferences}:{number}: {exc}") from exc
            baseline = _baseline(features)
            values = np.array([features[key] for key in _FEATURES])
            pair = np.zeros((len(ACTIONS), len(_FEATURES)))
            pair[ACTIONS.index(preferred)] = values
            pair[ACTIONS.index(rejected)] = -values
            pairs.append(pair.ravel())
            offsets.append(baseline[preferred] - baseline[rejected])
    if not pairs:
        raise ValueError("preferences must contain at least one labeled pair")

    matrix = np.stack(pairs)
    initial_margin = np.asarray(offsets)
    weights = np.zeros(matrix.shape[1])
    for _ in range(100):
        margin = initial_margin + matrix @ weights
        error = 1.0 / (1.0 + np.exp(np.clip(margin, -60, 60)))
        gradient = -(matrix.T @ error) / len(pairs) + 0.15 * weights
        weights -= 0.25 * gradient

    model = {
        "version": _VERSION,
        "features": list(_FEATURES),
        "weights": dict(zip(ACTIONS, weights.reshape(len(ACTIONS), -1).tolist(), strict=True)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(model, handle, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preferences", type=Path, required=True, help="Labeled preferences in JSONL format")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the trained JSON model")
    args = parser.parse_args()
    try:
        count = train_preferences(args.preferences, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Trained from {count} preference pairs: {args.output}")


if __name__ == "__main__":
    main()
