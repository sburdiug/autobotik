from __future__ import annotations

import asyncio
import logging
from collections import Counter
from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from .analysis_result import MLAnalysisResult, build_ml_analysis_result
from .artifact_loader import MLArtifactLoader, SupervisedArtifact, UnsupervisedArtifact
from .profile import MLProfileConfig

LOGGER = logging.getLogger(__name__)

# Singleton loader — кэширует артефакты между всеми экземплярами ChatMLRuntime.
_DEFAULT_LOADER = MLArtifactLoader()


class ChatMLRuntime:
    def __init__(
        self,
        profile: MLProfileConfig,
        *,
        loader: MLArtifactLoader | None = None,
    ) -> None:
        self._profile = profile
        self._loader = loader if loader is not None else _DEFAULT_LOADER

        self._supervised: SupervisedArtifact | None = None
        self._unsupervised: UnsupervisedArtifact | None = None
        self._sentence_model: SentenceTransformer | None = None

    async def warmup(self) -> None:
        await asyncio.to_thread(self._load_models_sync)

    async def analyze_chat(self, chat_messages: list[dict[str, Any]]) -> MLAnalysisResult:
        texts = [
            str(item.get("message_text", "")).strip()
            for item in chat_messages
            if str(item.get("message_text", "")).strip()
        ]
        if not texts:
            return build_ml_analysis_result(
                total_messages=0,
                raw_supervised={"available": False, "reason": "empty-chat"},
                raw_unsupervised={"available": False, "reason": "empty-chat"},
            )
        return await asyncio.to_thread(self._analyze_chat_sync, texts)

    # ------------------------------------------------------------------
    # Internal: loading
    # ------------------------------------------------------------------

    def _load_models_sync(self) -> None:
        if self._profile.supervised_enabled:
            self._supervised = self._loader.load_supervised(self._profile.supervised_path)
        else:
            LOGGER.info("Supervised disabled by profile '%s'", self._profile.profile_id)

        if self._profile.unsupervised_enabled:
            self._unsupervised = self._loader.load_unsupervised(self._profile.unsupervised_path)
        else:
            LOGGER.info("Unsupervised disabled by profile '%s'", self._profile.profile_id)

    # ------------------------------------------------------------------
    # Internal: inference
    # ------------------------------------------------------------------

    def _analyze_chat_sync(self, texts: list[str]) -> MLAnalysisResult:
        return build_ml_analysis_result(
            total_messages=len(texts),
            raw_supervised=self._infer_supervised_sync(texts),
            raw_unsupervised=self._infer_unsupervised_sync(texts),
        )

    def _infer_supervised_sync(self, texts: list[str]) -> dict[str, Any]:
        if not self._profile.supervised_enabled:
            return {"available": False, "reason": "disabled-by-profile"}
        if self._supervised is None:
            return {"available": False, "reason": "model-not-loaded"}

        artifact = self._supervised
        reply_threshold = (
            self._profile.reply_threshold_override
            if self._profile.reply_threshold_override is not None
            else artifact.reply_threshold
        )

        try:
            predicted_labels = [str(item) for item in artifact.pipeline.predict(texts)]
        except Exception:
            LOGGER.exception("Supervised predict failed")
            return {"available": False, "reason": "predict-failed"}

        probs: np.ndarray | None = None
        if hasattr(artifact.pipeline, "predict_proba"):
            try:
                probs = artifact.pipeline.predict_proba(texts)
            except Exception:
                LOGGER.exception("Supervised predict_proba failed")

        predicted_confidence: list[float] = []
        if probs is not None and artifact.classes:
            class_index = {label: idx for idx, label in enumerate(artifact.classes)}
            for row_idx, label in enumerate(predicted_labels):
                idx = class_index.get(label)
                predicted_confidence.append(
                    float(probs[row_idx, idx]) if idx is not None else 0.0
                )
        else:
            predicted_confidence = [1.0] * len(predicted_labels)

        should_reply: list[bool] = []
        for idx, label in enumerate(predicted_labels):
            conf = predicted_confidence[idx] if idx < len(predicted_confidence) else 0.0
            should_reply.append(
                bool(
                    (label not in artifact.no_reply_classes)
                    and (conf >= reply_threshold)
                )
            )

        counts = Counter(predicted_labels)
        top_classes = []
        for label, count in counts.most_common(8):
            idxs = [i for i, predicted in enumerate(predicted_labels) if predicted == label]
            avg_conf = float(np.mean([predicted_confidence[i] for i in idxs])) if idxs else 0.0
            top_classes.append(
                {
                    "label": label,
                    "count": int(count),
                    "rate": round(float(count / max(1, len(predicted_labels))), 4),
                    "avg_confidence": round(avg_conf, 4),
                }
            )

        return {
            "available": True,
            "meta": artifact.meta,
            "no_reply_classes": sorted(artifact.no_reply_classes),
            "reply_threshold": reply_threshold,
            "class_counts": {label: int(count) for label, count in counts.items()},
            "top_classes": top_classes,
            "avg_confidence": round(float(np.mean(predicted_confidence)), 4) if predicted_confidence else 0.0,
            "should_reply_count": int(sum(1 for item in should_reply if item)),
            "should_reply_rate": round(float(np.mean(should_reply)), 4) if should_reply else 0.0,
        }

    def _infer_unsupervised_sync(self, texts: list[str]) -> dict[str, Any]:
        if not self._profile.unsupervised_enabled:
            return {"available": False, "reason": "disabled-by-profile"}
        if self._unsupervised is None:
            return {"available": False, "reason": "model-not-loaded"}
        if not self._unsupervised.model_name:
            return {"available": False, "reason": "model-name-empty"}

        artifact = self._unsupervised
        try:
            sentence_model = self._ensure_sentence_model_sync(artifact.model_name)
            embeddings = sentence_model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            embeddings = np.asarray(embeddings, dtype=np.float32)
        except Exception:
            LOGGER.exception("Unsupervised embeddings failed")
            return {"available": False, "reason": "embeddings-failed"}

        labels: np.ndarray
        if hasattr(artifact.clusterer, "predict"):
            try:
                labels = np.asarray(artifact.clusterer.predict(embeddings), dtype=np.int64)
            except Exception:
                LOGGER.exception("Unsupervised predict failed")
                return {"available": False, "reason": "predict-failed"}
        else:
            labels = np.full(shape=(len(texts),), fill_value=-1, dtype=np.int64)

        cluster_counts = Counter(int(value) for value in labels.tolist())
        top_clusters: list[dict[str, Any]] = []
        semantic_tags: list[str] = []
        risk_tags: list[str] = []

        for cluster_id, count in cluster_counts.most_common(8):
            summary = artifact.summary_by_cluster.get(cluster_id, {})
            semantic_tag = str(summary.get("semantic_signal_tag") or "unknown")
            risk_tag = str((summary.get("platform_risk") or {}).get("platform_risk_tag") or "unknown")
            semantic_tags.extend([semantic_tag] * int(count))
            if self._profile.include_risk_tags:
                risk_tags.extend([risk_tag] * int(count))

            cluster_entry: dict[str, Any] = {
                "cluster": int(cluster_id),
                "count": int(count),
                "rate": round(float(count / max(1, len(texts))), 4),
                "semantic_signal_tag": semantic_tag,
            }
            if self._profile.include_risk_tags:
                cluster_entry["platform_risk_tag"] = risk_tag
            if self._profile.include_cluster_summary:
                cluster_entry["top_terms"] = list((summary.get("top_terms") or [])[:5])
            top_clusters.append(cluster_entry)

        result: dict[str, Any] = {
            "available": True,
            "meta": {
                **artifact.meta,
                "model_name": artifact.model_name,
                "method": artifact.method,
            },
            "cluster_counts": {str(cluster_id): int(count) for cluster_id, count in cluster_counts.items()},
            "top_clusters": top_clusters,
            "semantic_signal_tag_counts": dict(Counter(semantic_tags)),
        }
        if self._profile.include_risk_tags:
            result["platform_risk_tag_counts"] = dict(Counter(risk_tags))
        return result

    def _ensure_sentence_model_sync(self, model_name: str) -> SentenceTransformer:
        if self._sentence_model is not None:
            return self._sentence_model
        from sentence_transformers import SentenceTransformer

        self._sentence_model = SentenceTransformer(model_name)
        return self._sentence_model
