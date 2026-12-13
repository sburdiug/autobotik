from collections import OrderedDict
import logging
from threading import Lock

import numpy as np

LOGGER = logging.getLogger(__name__)


class LocalWindowEncoder:
    """Lazy local E5 encoder. Overlapping windows reuse vectors for unchanged text."""

    def __init__(self, model_path: str) -> None:
        self._path = model_path
        self._model = None
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = Lock()
        self._inference_lock = Lock()
        self._failed = False

    def __call__(self, texts: list[str]) -> np.ndarray | None:
        if not texts:
            return None
        with self._lock:
            if all(text in self._cache for text in texts):
                return self._cached_result(texts)
        with self._inference_lock:
            if self._failed:
                return None
            try:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self._path, device="cpu", local_files_only=True)
                    self._model.max_seq_length = min(self._model.max_seq_length, 128)
                with self._lock:
                    missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
                if missing:
                    vectors = self._model.encode(
                        [f"query: {text}" for text in missing], show_progress_bar=False,
                        normalize_embeddings=True,
                    )
                with self._lock:
                    if missing:
                        self._cache.update(zip(missing, vectors, strict=True))
                    result = self._cached_result(texts)
                    while len(self._cache) > 1024:
                        self._cache.popitem(last=False)
                    return result
            except (ImportError, OSError, RuntimeError, ValueError):
                LOGGER.warning("Local embedding model unavailable. Reverting to lexical ranking.", exc_info=True)
                self._failed = True
                self._model = None
                with self._lock:
                    self._cache.clear()
                return None

    def _cached_result(self, texts: list[str]) -> np.ndarray:
        for text in texts:
            self._cache.move_to_end(text)
        return np.stack([self._cache[text] for text in texts])
