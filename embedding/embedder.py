"""SentenceTransformers wrapper: lazy loading, batches, normalised vectors."""
from __future__ import annotations

import threading

import numpy as np


class Embedder:
    def __init__(self, model_name: str, batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.RLock()  # fast tokenizers are not safe across threads

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            vectors = self.model.encode(
                texts, batch_size=self.batch_size, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )
        return np.asarray(vectors, dtype="float32")

    def count_tokens(self, text: str) -> int:
        with self._lock:
            return len(self.model.tokenizer.tokenize(text))
