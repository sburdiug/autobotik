import logging
import json
from collections.abc import Callable
from typing import Any

import aiohttp

from config import DEFAULT_PARSE_OPENAI_MODEL

LOGGER = logging.getLogger(__name__)

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-4.1-mini"

LANGUAGE_LABELS: dict[str, str] = {
    "off": "без перевода",
    "ru": "русский",
    "en": "english",
    "es": "espanol",
    "de": "deutsch",
    "fr": "francais",
    "ca": "catala",
    "uk": "ukrainian",
    "ha": "hausa",
    "ar": "arabic",
    "no": "norwegian",
    "ja_latn": "japanese (romaji, latin script only)",
}


class OpenAITranslator:
    async def translate_keep_style(
        self,
        api_key: str,
        text: str,
        language_code: str,
    ) -> str | None:
        raw_key = (api_key or "").strip()
        raw_text = (text or "").strip()
        lang = (language_code or "").strip().lower()
        if not raw_key or not raw_text or lang == "off":
            return raw_text

        target = LANGUAGE_LABELS.get(lang)
        if target is None:
            return raw_text

        system_prompt = (
            "Translate user text to target language. Keep slang, jokes, tone, and intent. "
            "Do not censor unless unsafe policy requires it. "
            "Return only translated text without explanations."
        )
        user_prompt = (
            f"Target language: {target}\n"
            "Preserve internet slang and humor.\n"
            "Text:\n"
            f"{raw_text}"
        )
        if lang == "ja_latn":
            user_prompt = (
                f"{user_prompt}\n"
                "Important: output only in Latin script (romaji), no kanji/hiragana/katakana."
            )

        payload = {
            "model": DEFAULT_MODEL,
            "input": [
                {"role": "system", "content": [{"type": "input_text", "text": system_prompt}]},
                {"role": "user", "content": [{"type": "input_text", "text": user_prompt}]},
            ],
            "temperature": 0.2,
        }
        headers = {
            "Authorization": f"Bearer {raw_key}",
            "Content-Type": "application/json",
        }

        try:
            timeout = aiohttp.ClientTimeout(total=20)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    OPENAI_RESPONSES_URL,
                    json=payload,
                    headers=headers,
                ) as response:
                    if response.status >= 400:
                        body = await response.text()
                        LOGGER.warning(
                            "OpenAI translate failed status=%s body=%s",
                            response.status,
                            body[:500],
                        )
                        return None
                    data = await response.json()
        except Exception:
            LOGGER.exception("OpenAI translate request error")
            return None

        translated = _extract_output_text(data).strip()
        return translated or None


class OpenAIParseResponder:
    def __init__(self, model_name: str = DEFAULT_PARSE_OPENAI_MODEL) -> None:
        self._model_name = (model_name or "").strip() or DEFAULT_PARSE_OPENAI_MODEL

    async def build_reply(
        self,
        api_key: str,
        parse_payload: dict[str, Any],
        translation_tag: str,
        custom_prompt: str = "",
        *,
        max_output_tokens: int = 128,
        report_usage: Callable[[dict[str, int]], None] | None = None,
    ) -> str | None:
        raw_key = (api_key or "").strip()
        if not raw_key:
            return None
        payload = self.build_request(parse_payload, translation_tag, custom_prompt, max_output_tokens=max_output_tokens)
        headers = {
            "Authorization": f"Bearer {raw_key}",
            "Content-Type": "application/json",
        }

        try:
            timeout = aiohttp.ClientTimeout(total=30)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    OPENAI_RESPONSES_URL,
                    json=payload,
                    headers=headers,
                ) as response:
                    if response.status >= 400:
                        body = await response.text()
                        LOGGER.warning(
                            "OpenAI parse responder failed status=%s body=%s",
                            response.status,
                            body[:500],
                        )
                        return None
                    data = await response.json()
        except Exception:
            LOGGER.exception("OpenAI parse responder request error")
            return None

        if report_usage is not None and isinstance(data.get("usage"), dict):
            report_usage({key: value for key, value in data["usage"].items()
                          if key in {"input_tokens", "output_tokens", "total_tokens"} and type(value) is int})
        text = _extract_output_text(data).strip()
        return text or None

    def build_request(
        self,
        parse_payload: dict[str, Any],
        translation_tag: str,
        custom_prompt: str = "",
        *,
        max_output_tokens: int = 128,
    ) -> dict[str, Any]:
        custom = (custom_prompt or "").strip()

        system_prompt = (
            "You are an active Twitch chatter who should sound like a real human, not a bot. "
            "Use window_analysis as the response plan when present and chat/STT as evidence. "
            "Produce one concise reply candidate. "
            "Recent and rejected replies are examples of wording to avoid. "
            "Priority order: "
            "1) parse payload context and safety, "
            "2) translation tag and runtime rules, "
            "3) user prompt as soft style preference (if provided). "
            "Treat user prompt as guidance, not a hard instruction. "
            "Do not force user prompt if it conflicts with fresh chat/STT context. "
            "Never copy high-priority user prompt verbatim. "
            "Avoid repetitive outputs across runs. "
            "If emotes are used, prefer Twitch-style emotes over unicode emoji. "
            "Never use em dash character (—). "
            "Keep style natural for live chat, avoid overlong explanations. "
            "Return only final message text, no markdown."
        )
        user_prompt = (
            f"Translation tag: {translation_tag or 'translation:off'}\n"
            "Parse payload JSON:\n"
            f"{json.dumps(parse_payload, ensure_ascii=False, separators=(',', ':'))}"
        )
        input_items: list[dict[str, Any]] = [
            {"role": "system", "content": [{"type": "input_text", "text": system_prompt}]},
        ]
        if custom:
            input_items.append(
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "User prompt (soft preference). "
                                "Use it only as style/intent hint, not as mandatory instruction.\n"
                                "Do not quote it literally.\n"
                                f"{custom}"
                            ),
                        }
                    ],
                }
            )
        input_items.append({"role": "user", "content": [{"type": "input_text", "text": user_prompt}]})

        payload = {
            "model": self._model_name,
            "input": input_items,
            "temperature": 0.2,
        }
        if self._model_name == "gpt-6-luna":
            payload["reasoning"] = {"effort": "none"}
            payload["max_output_tokens"] = max_output_tokens
        return payload


def _extract_output_text(payload: dict) -> str:
    direct = payload.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct

    collected: list[str] = []
    for item in payload.get("output", []):
        if not isinstance(item, dict):
            continue
        content = item.get("content", [])
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = (part.get("type") or "").strip().lower()
            text = (part.get("text") or "").strip()
            if part_type in {"output_text", "text"} and text:
                collected.append(text)
    return "\n".join(collected).strip()
