import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from .text_utils import tokenize_chat_text

LOGGER = logging.getLogger(__name__)

DEFAULT_SUPERVISED_ROOT = "supervised_artifacts"
DEFAULT_UNSUPERVISED_ROOT = "ml_artifacts"
SUPERVISED_FILENAME = "supervised_model.joblib"
UNSUPERVISED_FILENAME = "cluster_model.joblib"


@dataclass(slots=True)
class SupervisedArtifact:
    """Нормализованный результат загрузки supervised-артефакта."""

    pipeline: Any
    classes: list[str]
    no_reply_classes: set[str]
    reply_threshold: float
    meta: dict[str, Any]


@dataclass(slots=True)
class UnsupervisedArtifact:
    """Нормализованный результат загрузки unsupervised-артефакта."""

    clusterer: Any
    model_name: str
    method: str
    summary_by_cluster: dict[int, dict[str, Any]]
    meta: dict[str, Any]


class MLArtifactLoader:
    """Загружает, валидирует и кэширует ML-артефакты из файловой системы.

    Каждый уникальный путь кэшируется в памяти — повторная загрузка одного и
    того же файла не производится, пока не запрошен force_reload.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._supervised_cache: dict[str, SupervisedArtifact] = {}
        self._unsupervised_cache: dict[str, UnsupervisedArtifact] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_supervised(
        self,
        configured_path: str,
        *,
        force_reload: bool = False,
    ) -> SupervisedArtifact | None:
        """Загрузить supervised-артефакт по пути или директории.

        Returns None, если файл не найден или payload невалиден.
        """
        path = self._resolve_joblib_path(
            configured_path=configured_path,
            default_root=DEFAULT_SUPERVISED_ROOT,
            filename=SUPERVISED_FILENAME,
        )
        if path is None:
            LOGGER.warning(
                "Supervised model not found. Path=%s",
                configured_path or DEFAULT_SUPERVISED_ROOT,
            )
            return None

        cache_key = str(path)
        with self._lock:
            if not force_reload and cache_key in self._supervised_cache:
                return self._supervised_cache[cache_key]

        artifact = self._load_supervised_from_path(path)
        if artifact is not None:
            with self._lock:
                self._supervised_cache[cache_key] = artifact
        return artifact

    def load_unsupervised(
        self,
        configured_path: str,
        *,
        force_reload: bool = False,
    ) -> UnsupervisedArtifact | None:
        """Загрузить unsupervised-артефакт по пути или директории.

        Returns None, если файл не найден или payload невалиден.
        """
        path = self._resolve_joblib_path(
            configured_path=configured_path,
            default_root=DEFAULT_UNSUPERVISED_ROOT,
            filename=UNSUPERVISED_FILENAME,
        )
        if path is None:
            LOGGER.warning(
                "Unsupervised model not found. Path=%s",
                configured_path or DEFAULT_UNSUPERVISED_ROOT,
            )
            return None

        cache_key = str(path)
        with self._lock:
            if not force_reload and cache_key in self._unsupervised_cache:
                return self._unsupervised_cache[cache_key]

        artifact = self._load_unsupervised_from_path(path)
        if artifact is not None:
            with self._lock:
                self._unsupervised_cache[cache_key] = artifact
        return artifact

    # ------------------------------------------------------------------
    # Internal loaders
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_supervised_pickle_compat() -> None:
        # Compatibility for artifacts trained by running chat_supervised.py directly,
        # where tokenizer function is pickled as __main__.tokenize_chat_text.
        # New artifacts trained from ml/training/supervised.py pickle the function
        # as ml.text_utils.tokenize_chat_text, which is directly importable.
        # This shim is kept for backward compat with old artifacts only.
        try:
            import __main__  # type: ignore
            if hasattr(__main__, "tokenize_chat_text"):
                return
            setattr(__main__, "tokenize_chat_text", tokenize_chat_text)
        except Exception:
            LOGGER.debug("Supervised pickle compat shim was not applied", exc_info=True)

    def _load_supervised_from_path(self, model_path: Path) -> SupervisedArtifact | None:
        self._ensure_supervised_pickle_compat()
        try:
            payload = joblib.load(model_path)
        except Exception:
            LOGGER.exception("Failed to load supervised model: %s", model_path)
            return None

        pipeline = payload.get("pipeline")
        if pipeline is None or not hasattr(pipeline, "predict"):
            LOGGER.warning("Invalid supervised payload (pipeline missing): %s", model_path)
            return None

        clf = getattr(pipeline, "named_steps", {}).get("clf")
        classes_attr = getattr(clf, "classes_", None)
        if classes_attr is None:
            classes_attr = getattr(pipeline, "classes_", None)
        classes = [str(item) for item in classes_attr] if classes_attr is not None else []

        no_reply_classes = {
            str(item).strip()
            for item in payload.get("no_reply_classes", [])
            if str(item).strip()
        }
        threshold = payload.get("reply_threshold", 0.45)
        try:
            reply_threshold = float(threshold)
        except Exception:
            reply_threshold = 0.45
        reply_threshold = max(0.0, min(1.0, reply_threshold))

        meta: dict[str, Any] = {
            "path": str(model_path),
            "model": payload.get("model", ""),
            "effective_model": payload.get("effective_model", ""),
            "effective_model_reason": payload.get("effective_model_reason"),
            "created_at_utc": payload.get("created_at_utc"),
        }
        LOGGER.info("Loaded supervised model: %s", model_path)
        return SupervisedArtifact(
            pipeline=pipeline,
            classes=classes,
            no_reply_classes=no_reply_classes,
            reply_threshold=reply_threshold,
            meta=meta,
        )

    @staticmethod
    def _load_unsupervised_from_path(model_path: Path) -> UnsupervisedArtifact | None:
        try:
            payload = joblib.load(model_path)
        except Exception:
            LOGGER.exception("Failed to load unsupervised model: %s", model_path)
            return None

        clusterer = payload.get("clusterer")
        model_name = str(payload.get("model_name") or "").strip()
        method = str(payload.get("method") or "").strip().lower()
        if clusterer is None or not model_name:
            LOGGER.warning(
                "Invalid unsupervised payload (clusterer/model_name missing): %s", model_path
            )
            return None

        summary_path = model_path.parent / "cluster_summary.json"
        summary_by_cluster: dict[int, dict[str, Any]] = {}
        if summary_path.exists():
            try:
                data = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    for item in data:
                        if not isinstance(item, dict):
                            continue
                        try:
                            cluster_id = int(item.get("cluster"))
                        except Exception:
                            continue
                        summary_by_cluster[cluster_id] = item
            except Exception:
                LOGGER.exception("Failed to load cluster_summary.json: %s", summary_path)

        meta: dict[str, Any] = {
            "path": str(model_path),
            "created_at_utc": payload.get("created_at_utc"),
            "platform_safety": payload.get("platform_safety"),
            "summary_path": str(summary_path),
        }
        LOGGER.info("Loaded unsupervised model: %s", model_path)
        return UnsupervisedArtifact(
            clusterer=clusterer,
            model_name=model_name,
            method=method,
            summary_by_cluster=summary_by_cluster,
            meta=meta,
        )

    # ------------------------------------------------------------------
    # Path resolution (shared logic)
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_joblib_path(
        configured_path: str,
        default_root: str,
        filename: str,
    ) -> Path | None:
        raw = (configured_path or "").strip()
        if raw:
            candidate = Path(raw).expanduser()
        else:
            candidate = Path(default_root)

        if candidate.is_file():
            return candidate if candidate.name.endswith(".joblib") else None

        if not candidate.exists() or not candidate.is_dir():
            return None

        direct = candidate / filename
        paths: list[Path] = [direct] if direct.exists() else []
        for child in candidate.iterdir():
            if not child.is_dir():
                continue
            file_candidate = child / filename
            if file_candidate.exists():
                paths.append(file_candidate)
        if not paths:
            return None
        return max(paths, key=lambda path: path.stat().st_mtime)
