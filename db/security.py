from cryptography.fernet import Fernet, InvalidToken

from .constants import ENC_PREFIX


class SecretCipher:
    def __init__(self, key: str) -> None:
        self._fernet = Fernet(key.encode("utf-8"))

    def is_encrypted(self, value: str) -> bool:
        return value.startswith(ENC_PREFIX)

    def encrypt(self, value: str) -> str:
        token = self._fernet.encrypt(value.encode("utf-8")).decode("utf-8")
        return f"{ENC_PREFIX}{token}"

    def decrypt(self, value: str) -> str:
        if not self.is_encrypted(value):
            return value
        payload = value[len(ENC_PREFIX):]
        try:
            return self._fernet.decrypt(payload.encode("utf-8")).decode("utf-8")
        except InvalidToken as exc:
            raise RuntimeError("Failed to decrypt secret. Check DATA_ENCRYPTION_KEY.") from exc
