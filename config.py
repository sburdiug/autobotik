from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


DEFAULT_PARSE_OPENAI_MODEL = "gpt-6-luna"


@dataclass(slots=True)
class Settings:
    telegram_bot_token: str
    database_url: str
    data_encryption_key: str
    console_secret: str
    supervised_model_path: str
    unsupervised_model_path: str
    parse_openai_model: str
    parse_prompt_text: str
    voice_stt_backend: str
    voice_fastwhisper_model: str
    voice_openai_model: str
    voice_chunk_seconds: int
    voice_silence_threshold: int
    voice_default_retention_minutes: int
    voice_max_retention_minutes: int
    voice_temp_dir: str
    voice_autoear_channel: str = ""
    voice_autoear_python: str = ""
    voice_autoear_root: str = ""
    voice_autoear_diar_model: str = ""
    parse_embedding_model: str = ""
    parse_analysis_method: str = "lexical"
    twitch_helix_client_id: str = ""
    twitch_helix_access_token: str = ""
    voice_autoear_shared: bool = False


def load_settings(*, require_telegram_token: bool = True) -> Settings:
    load_dotenv()

    telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    database_url = os.getenv("DATABASE_URL", "").strip()
    data_encryption_key = os.getenv("DATA_ENCRYPTION_KEY", "").strip()
    console_secret = os.getenv("CONSOLE_SECRET", "").strip()
    supervised_model_path = os.getenv("SUPERVISED_MODEL_PATH", "").strip()
    unsupervised_model_path = os.getenv("UNSUPERVISED_MODEL_PATH", "").strip()
    parse_openai_model = os.getenv("PARSE_OPENAI_MODEL", "").strip() or DEFAULT_PARSE_OPENAI_MODEL
    parse_analysis_method = os.getenv("PARSE_ANALYSIS_METHOD", "lexical").strip().lower()
    if parse_analysis_method not in {"rules", "lexical", "hybrid"}:
        parse_analysis_method = "lexical"
    parse_prompt_file = os.getenv("PARSE_PROMPT_FILE", "ml_config/parse_prompt.txt").strip() or "ml_config/parse_prompt.txt"
    parse_prompt_text = os.getenv("PARSE_PROMPT_TEXT", "").strip()
    if not parse_prompt_text:
        prompt_path = Path(parse_prompt_file).expanduser()
        if prompt_path.exists() and prompt_path.is_file():
            try:
                parse_prompt_text = prompt_path.read_text(encoding="utf-8").strip()
            except Exception:
                parse_prompt_text = ""
    voice_stt_backend = os.getenv("VOICE_STT_BACKEND", "fastwhisper").strip().lower()
    voice_fastwhisper_model = os.getenv("VOICE_FASTWHISPER_MODEL", "small").strip()
    voice_openai_model = os.getenv("VOICE_OPENAI_MODEL", "whisper-1").strip()
    voice_chunk_seconds = _as_int(os.getenv("VOICE_CHUNK_SECONDS"), default=10, min_value=1, max_value=30)
    voice_silence_threshold = _as_int(
        os.getenv("VOICE_SILENCE_THRESHOLD"),
        default=250,
        min_value=1,
        max_value=5000,
    )
    voice_default_retention_minutes = _as_int(
        os.getenv("VOICE_DEFAULT_RETENTION_MINUTES"),
        default=1,
        min_value=1,
        max_value=5,
    )
    voice_max_retention_minutes = _as_int(
        os.getenv("VOICE_MAX_RETENTION_MINUTES"),
        default=5,
        min_value=1,
        max_value=30,
    )
    voice_temp_dir = os.getenv("VOICE_TEMP_DIR", ".voice_tmp").strip() or ".voice_tmp"

    if voice_default_retention_minutes > voice_max_retention_minutes:
        voice_default_retention_minutes = voice_max_retention_minutes

    if require_telegram_token and not telegram_bot_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is required")
    if not database_url:
        raise RuntimeError("DATABASE_URL is required")
    if not data_encryption_key:
        raise RuntimeError("DATA_ENCRYPTION_KEY is required")

    return Settings(
        telegram_bot_token=telegram_bot_token,
        database_url=database_url,
        data_encryption_key=data_encryption_key,
        console_secret=console_secret,
        supervised_model_path=supervised_model_path,
        unsupervised_model_path=unsupervised_model_path,
        parse_openai_model=parse_openai_model,
        parse_prompt_text=parse_prompt_text,
        voice_stt_backend=voice_stt_backend,
        voice_fastwhisper_model=voice_fastwhisper_model,
        voice_openai_model=voice_openai_model,
        voice_chunk_seconds=voice_chunk_seconds,
        voice_silence_threshold=voice_silence_threshold,
        voice_default_retention_minutes=voice_default_retention_minutes,
        voice_max_retention_minutes=voice_max_retention_minutes,
        voice_temp_dir=voice_temp_dir,
        voice_autoear_channel=os.getenv("VOICE_AUTOEAR_CHANNEL", "").strip().lower(),
        voice_autoear_python=os.getenv("VOICE_AUTOEAR_PYTHON", "").strip(),
        voice_autoear_root=os.getenv("VOICE_AUTOEAR_ROOT", "").strip(),
        voice_autoear_diar_model=os.getenv("VOICE_AUTOEAR_DIAR_MODEL", "").strip(),
        voice_autoear_shared=os.getenv("VOICE_AUTOEAR_SHARED", "").strip() == "1",
        parse_embedding_model=os.getenv("PARSE_EMBEDDING_MODEL", "ml_artifacts/parse-multilingual-e5-small").strip(),
        parse_analysis_method=parse_analysis_method,
        twitch_helix_client_id=os.getenv("TWITCH_HELIX_CLIENT_ID", "").strip(),
        twitch_helix_access_token=os.getenv("TWITCH_HELIX_ACCESS_TOKEN", "").strip(),
    )


def _as_int(raw_value: str | None, default: int, min_value: int, max_value: int) -> int:
    try:
        parsed = int((raw_value or "").strip())
    except Exception:
        parsed = default
    if parsed < min_value:
        return min_value
    if parsed > max_value:
        return max_value
    return parsed
