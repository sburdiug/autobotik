from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class MLProfileConfig:
    """ML-профиль: описывает набор артефактов и runtime-флаги для одного профиля анализа чата."""

    profile_id: str
    profile_name: str

    # Пути к артефактам (файл .joblib или директория)
    supervised_path: str
    unsupervised_path: str

    # Включённость каждой ветки
    supervised_enabled: bool = True
    unsupervised_enabled: bool = True

    # Переопределение порога ответа (None — использовать значение из артефакта)
    reply_threshold_override: float | None = None

    # Флаги вывода
    include_risk_tags: bool = True
    include_cluster_summary: bool = True

    # Произвольные дополнительные runtime-флаги
    extra_flags: dict[str, Any] = field(default_factory=dict)


def make_default_profile(
    supervised_path: str = "",
    unsupervised_path: str = "",
) -> MLProfileConfig:
    """Создаёт профиль «по умолчанию» из двух путей — удобная фабрика для простых случаев."""
    return MLProfileConfig(
        profile_id="default",
        profile_name="Default",
        supervised_path=supervised_path,
        unsupervised_path=unsupervised_path,
    )


def ml_profile_from_db_record(record: Any) -> MLProfileConfig:
    """Преобразует MLProfileRecord из БД в runtime MLProfileConfig.

    Разделение трёх сущностей:
    - Артефакт  = физический файл на диске (.joblib, cluster_summary.json).
    - Модель    = логика инференса (ChatMLRuntime + MLArtifactLoader).
    - Профиль   = пользовательская настройка; хранится в БД как MLProfileRecord,
                  передаётся runtime как MLProfileConfig.

    Пользователь Telegram выбирает понятный именованный пресет, а не joblib-файл.
    """
    return MLProfileConfig(
        profile_id=str(record.id),
        profile_name=record.profile_name,
        supervised_path=record.supervised_artifact_key,
        unsupervised_path=record.unsupervised_artifact_key,
        supervised_enabled=record.use_supervised,
        unsupervised_enabled=record.use_unsupervised,
        reply_threshold_override=record.reply_threshold,
        include_risk_tags=record.use_risk_tags,
        include_cluster_summary=record.use_cluster_summary,
        extra_flags={},
    )
