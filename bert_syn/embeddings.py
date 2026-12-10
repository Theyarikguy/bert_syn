"""Эмбеддинги с дисковым кэшем и реранкинг пар толкований."""

import logging
import pickle
from pathlib import Path

import numpy as np

from bert_syn.senses import sense_text

log = logging.getLogger("bert_syn")


class SentenceEmbeddingMatcher:
    def __init__(self, model_name, cache_path=None, device=None,
                 model_kwargs=None, tokenizer_kwargs=None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            model_name,
            device=device,
            model_kwargs=model_kwargs or {},
            tokenizer_kwargs=tokenizer_kwargs or {},
        )
        self._cache: dict = {}
        self._prompt_availability: dict = {}
        self._cache_path = cache_path
        self._dirty = False

        if cache_path and Path(cache_path).is_file():
            try:
                with open(cache_path, "rb") as f:
                    self._cache = pickle.load(f)
                dims = {tuple(v.shape) for v in self._cache.values()
                        if hasattr(v, "shape")}
                log.info("Кэш эмбеддингов загружен: %d записей, размерности: %s",
                         len(self._cache), dims or "?")
            except Exception as e:
                log.warning("Не удалось загрузить кэш %s: %s", cache_path, e)
                self._cache = {}

    # --- служебное ---

    def _has_prompt(self, prompt_name) -> bool:
        if prompt_name in self._prompt_availability:
            return self._prompt_availability[prompt_name]
        try:
            prompts = getattr(self.model, "prompts", None)
            available = bool(prompts) and prompt_name in prompts
        except Exception:
            available = False
        self._prompt_availability[prompt_name] = available
        if not available:
            log.warning(
                "Модель не определяет prompt_name=%r — кодирую без инструкции",
                prompt_name,
            )
        return available

    def _text(self, sense) -> str:
        return sense_text(sense)

    def _encode_batch(self, texts, prompt_name) -> np.ndarray:
        if prompt_name is not None and not self._has_prompt(prompt_name):
            prompt_name = None

        results: list = [None] * len(texts)
        missing_texts: list[str] = []
        missing_idx: list[int] = []

        for i, t in enumerate(texts):
            key = (prompt_name, t)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                missing_texts.append(t)
                missing_idx.append(i)

        if missing_texts:
            new_vecs = self.model.encode(
                missing_texts,
                prompt_name=prompt_name,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            new_vecs = np.asarray(new_vecs, dtype=np.float32)
            for i, v in zip(missing_idx, new_vecs):
                key = (prompt_name, texts[i])
                self._cache[key] = v
                results[i] = v
            self._dirty = True

        return np.asarray(results, dtype=np.float32)

    # --- публичный интерфейс (как у SBERTMatcher) ---

    def encode_sense(self, sense, prompt_name=None) -> np.ndarray:
        return self._encode_batch([self._text(sense)], prompt_name)[0]

    def encode_senses(self, senses, prompt_name=None) -> np.ndarray:
        return self._encode_batch([self._text(s) for s in senses], prompt_name)

    def save_cache(self) -> None:
        if self._cache_path and self._dirty:
            Path(self._cache_path).parent.mkdir(parents=True, exist_ok=True)
            with open(self._cache_path, "wb") as f:
                pickle.dump(self._cache, f)
            log.info("Кэш сохранён: %d записей", len(self._cache))
            self._dirty = False


class CrossReranker:
    """Ленивая обёртка: создаётся, только если задан RERANK_MODEL."""

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder
        log.info("Загружаю реранкер %s", model_name)
        self.model = CrossEncoder(model_name)

    def predict(self, pairs: list[list[str]]) -> list[float]:
        preds = self.model.predict(pairs, show_progress_bar=False)
        return [float(p) for p in np.atleast_1d(preds)]
