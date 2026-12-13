from dataclasses import dataclass
from typing import Any


# ── Semantic hint types ────────────────────────────────────────────────────────

@dataclass(slots=True)
class MLReplyHints:
    """Supervised-ветка: нужна ли реакция и на что (communication type).

    Отвечает на вопрос «стоит ли боту что-то ответить на этот чат и на что».
    """

    should_reply_rate: float      # 0..1 — доля сообщений, которым показана реакция
    reply_threshold: float        # использованный порог
    top_label: str                # доминирующий класс (например "question", "emoji")
    top_label_rate: float         # его доля в потоке
    top_classes: list[dict[str, Any]]   # полный список топовых классов


@dataclass(slots=True)
class MLTopicHints:
    """Unsupervised-ветка: о чём говорит чат (semantic signal).

    Отвечает на вопрос «какова тема/настроение чата прямо сейчас».
    """

    dominant_tag: str                   # доминирующий semantic_signal_tag
    tag_distribution: dict[str, int]    # распределение всех тегов
    top_clusters: list[dict[str, Any]]  # топовые кластеры с деталями


@dataclass(slots=True)
class MLRiskHints:
    """Unsupervised-ветка: сигналы риска платформы.

    Отвечает на вопрос «есть ли в чате опасный контент».
    """

    dominant_tag: str                   # доминирующий platform_risk_tag
    tag_distribution: dict[str, int]    # распределение рисков


# ── Unified result ─────────────────────────────────────────────────────────────

@dataclass(slots=True)
class MLAnalysisResult:
    """Единый контракт результата ML-анализа чата.

    Семантические поля (reply_hints, topic_hints, risk_hints) — это то,
    что используют потребители. Сырые словари (raw_supervised,
    raw_unsupervised) — для отладки и включения в AI-промпт.
    """

    total_messages: int

    # Semantic fields — смыслы на верхнем уровне
    reply_hints: MLReplyHints | None
    topic_hints: MLTopicHints | None
    risk_hints: MLRiskHints | None

    # Raw inference output — для AI и логов
    raw_supervised: dict[str, Any]
    raw_unsupervised: dict[str, Any]

    def to_ai_payload(self) -> dict[str, Any]:
        """Компактный словарь для включения в AI-промпт."""
        result: dict[str, Any] = {"total_messages": self.total_messages}
        if self.reply_hints:
            result["reply_hints"] = {
                "should_reply_rate": self.reply_hints.should_reply_rate,
                "top_label": self.reply_hints.top_label,
                "top_label_rate": self.reply_hints.top_label_rate,
                "top_classes": self.reply_hints.top_classes,
            }
        if self.topic_hints:
            result["topic_hints"] = {
                "dominant_tag": self.topic_hints.dominant_tag,
                "tag_distribution": self.topic_hints.tag_distribution,
                "top_clusters": self.topic_hints.top_clusters,
            }
        if self.risk_hints:
            result["risk_hints"] = {
                "dominant_tag": self.risk_hints.dominant_tag,
                "tag_distribution": self.risk_hints.tag_distribution,
            }
        return result


# ── Factory ────────────────────────────────────────────────────────────────────

def _build_reply_hints(supervised: dict[str, Any]) -> MLReplyHints | None:
    if not supervised.get("available"):
        return None
    top_classes: list[dict[str, Any]] = list(supervised.get("top_classes") or [])
    first = top_classes[0] if top_classes else {}
    return MLReplyHints(
        should_reply_rate=float(supervised.get("should_reply_rate", 0.0)),
        reply_threshold=float(supervised.get("reply_threshold", 0.45)),
        top_label=str(first.get("label", "-")),
        top_label_rate=float(first.get("rate", 0.0)),
        top_classes=top_classes,
    )


def _build_topic_hints(unsupervised: dict[str, Any]) -> MLTopicHints | None:
    if not unsupervised.get("available"):
        return None
    raw_dist: dict[str, Any] = unsupervised.get("semantic_signal_tag_counts") or {}
    tag_distribution = {k: int(v) for k, v in raw_dist.items()}
    dominant = max(tag_distribution, key=lambda k: tag_distribution[k]) if tag_distribution else "unknown"
    return MLTopicHints(
        dominant_tag=dominant,
        tag_distribution=tag_distribution,
        top_clusters=list(unsupervised.get("top_clusters") or []),
    )


def _build_risk_hints(unsupervised: dict[str, Any]) -> MLRiskHints | None:
    if not unsupervised.get("available"):
        return None
    raw_dist: dict[str, Any] = unsupervised.get("platform_risk_tag_counts") or {}
    tag_distribution = {k: int(v) for k, v in raw_dist.items()}
    if not tag_distribution:
        return None
    dominant = max(tag_distribution, key=lambda k: tag_distribution[k])
    return MLRiskHints(
        dominant_tag=dominant,
        tag_distribution=tag_distribution,
    )


def build_ml_analysis_result(
    total_messages: int,
    raw_supervised: dict[str, Any],
    raw_unsupervised: dict[str, Any],
) -> MLAnalysisResult:
    """Собрать MLAnalysisResult из сырых словарей supervised/unsupervised."""
    return MLAnalysisResult(
        total_messages=total_messages,
        reply_hints=_build_reply_hints(raw_supervised),
        topic_hints=_build_topic_hints(raw_unsupervised),
        risk_hints=_build_risk_hints(raw_unsupervised),
        raw_supervised=raw_supervised,
        raw_unsupervised=raw_unsupervised,
    )
