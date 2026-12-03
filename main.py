"""
main.py: пакетная обработка word;word_gloss;synonym;synonym_gloss
на CPU с Qwen/Qwen3-Embedding-0.6B.

Не требует правек в mpnet_f.py: SBERTMatcher/EmbeddingCache не используются.
Кэш эмбеддингов встроен в QwenMatcher (pickle, ключ = (prompt_name, text)).

Вход:   data.txt       word;word_gloss;synonym;synonym_gloss
Выход:
  result.csv    word;word_gloss;synonym;candidate_gloss
  rejected.csv  word;word_gloss;synonym;
  scores.csv    word;word_gloss;synonym;synonym_gloss;оценка
                (оценка = SBERT-косинус между двумя толкованиями
                 + LEX_WEIGHT * лексическое перекрытие (Dice); см. CONFIG)

НОВОЕ в этой версии (см. IMPROVEMENTS.md):
  1. Гибридная оценка: к SBERT-косинусу добавляется лексическое
     перекрытие (коэффициент Dice) толкований. На gold (137 ключей):
     rubert-large-uncased-sts top1 0.876 -> 0.898 при LEX_WEIGHT=0.1
     (плато весов 0.05–0.15, +2.2 п.п.).
  2. Опциональный реранкинг топ-K кандидатов кросс-энкодером
     (RERANK_MODEL, по умолчанию выключен).
  3. SCORES_TOP_K — писать в scores.csv только топ-K кандидатов на ключ
     (0 = все, как раньше).

Запуск:  python main.py
"""

from __future__ import annotations

import csv
import logging
import pickle
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from database.connection import SessionLocal
from mpnet_f import SenseRepository
try:
    from mpnet_f import pos_compatible
except ImportError:
    def pos_compatible(a, b):
        return a == b

log = logging.getLogger("bert_syn")


# =========================================================================
# КОНФИГ — правь здесь
# =========================================================================


# CPU-вариант: 0.6B. Для GPU смените на 4B и включите USE_GPU.
# MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
# MODEL_NAME =  "sergeyzh/rubert-large-uncased-sts"
MODEL_NAME =  "sberbank-ai/sbert_large_nlu_ru"

def _model_slug(name: str) -> str:
    """Qwen/Qwen3-Embedding-4B → Qwen_Qwen3-Embedding-4B.

    Оставляем [A-Za-z0-9._-], всё остальное (включая '/') → '_'.
    Слаг идемпотентен: одна и та же модель даёт один и тот же путь.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


MODEL_SLUG = _model_slug(MODEL_NAME)

INPUT_PATH    = "data.txt"
CACHE_PATH    = f"cache_store/{MODEL_SLUG}_embeddings_cache.pkl"
RESULT_PATH   = f"file_store/{MODEL_NAME}_result.csv"
REJECTED_PATH = f"file_store/{MODEL_NAME}_rejected.csv"
SCORES_PATH   = f"file_store/{MODEL_NAME}_scores.csv"

USE_GPU        = False
TORCH_DTYPE    = "float32"     # None → SentenceTransformer выберет float32 на CPU
USE_FLASH_ATTN = False      # осмысленно только на GPU Ampere+

# Instruction-aware: target — query, candidates — без промпта.
USE_QUERY_PROMPT_FOR_TARGET = True
QUERY_PROMPT_NAME           = "query"

# Пороги для Qwen3-Embedding: начните с 0.30, калибруйте на gold.
SBERT_MIN_SCORE = 0.6
FINAL_MIN_SCORE = 0.6

POS_FILTER    = True
POS_NORMALIZE = True

# --- Гибрид: лексическое перекрытие (Dice) поверх SBERT-косинуса ---
# Эмпирика на gold (137 ключей): rubert top1 0.876 → 0.898 при LEX_WEIGHT=0.1
# (плато весов 0.05–0.15, разница внутри плато — в пределах шума). 0 = выключить.
LEX_WEIGHT            = 0.1
LEX_USE_IN_SCORES     = True   # применять в scores.csv (оценка пары толкований)
LEX_USE_IN_CANDIDATES = True   # применять при ранжировании кандидатов из БД

# --- Опциональный реранкинг кросс-энкодером (только топ-K кандидатов) ---
# None = выключен. Рекомендуемые мультиязычные реранкеры:
#   "BAAI/bge-reranker-v2-m3"  (сильный, ~2.3 ГБ)
#   "BAAI/bge-reranker-base"   (легче, слабее на русском)
RERANK_MODEL = None
RERANK_TOP_K = 5               # реранжить только топ-K кандидатов

# --- Сколько кандидатов на ключ писать в scores.csv (0 = все) ---
# Позволяет поднять cand_p (per-candidate precision), жертвуя recall_all.
SCORES_TOP_K = 0

VERBOSE = True

# =========================================================================


_POS_ALIASES = {
    "n": "NOUN", "noun": "NOUN", "сущ": "NOUN", "существительное": "NOUN",
    "v": "VERB", "verb": "VERB", "глаг": "VERB", "глагол": "VERB",
    "adj": "ADJ", "a": "ADJ", "прил": "ADJ", "прилагательное": "ADJ",
    "adv": "ADV", "нареч": "ADV", "adverb": "ADV",
    "num": "NUM", "числ": "NUM",
}


def pos_norm(pos: Optional[str]) -> Optional[str]:
    if pos is None:
        return None
    p = str(pos).strip()
    return _POS_ALIASES.get(p.lower(), p.upper())


def pos_ok(pos_a, pos_b) -> bool:
    if not POS_FILTER:
        return True
    if POS_NORMALIZE:
        pos_a, pos_b = pos_norm(pos_a), pos_norm(pos_b)
    try:
        return pos_compatible(pos_a, pos_b)
    except Exception:
        return pos_a == pos_b


# -------------------------------------------------------------------------
# Лексическое перекрытие (Dice) — дешёвый сигнал поверх эмбеддингов
# -------------------------------------------------------------------------

# Минимальный русский стоп-словарь: служебные слова есть почти во всех
# толкованиях и не несут различительного сигнала.
_LEX_STOP = frozenset(
    "и или в во не ни на с со о об обо от до для про по за из без через "
    "при у к что чтобы как также тоже а но же ли бы либо или иной другой "
    "некоторый который".split()
)
_LEX_WORD_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)


def lex_tokens(text: str) -> set[str]:
    """Токены толкования без стоп-слов (в нижнем регистре)."""
    return {
        t.lower()
        for t in _LEX_WORD_RE.findall(text or "")
        if t.lower() not in _LEX_STOP
    }


def dice_overlap(a: str, b: str) -> float:
    """Коэффициент Dice по множествам токенов: 2|A∩B| / (|A|+|B|)."""
    A, B = lex_tokens(a), lex_tokens(b)
    if not A or not B:
        return 0.0
    return 2.0 * len(A & B) / (len(A) + len(B))


# -------------------------------------------------------------------------
# Доменная модель
# -------------------------------------------------------------------------

@dataclass
class SenseData:
    sense_id: int | str
    word: str
    gloss: str
    examples: list[str] = field(default_factory=list)
    pos: Optional[str] = None


def sense_text(sense) -> str:
    """Текстовое представление смысла для кодирования: 'слово (POS) gloss'."""
    parts = []
    if getattr(sense, "word", ""):
        parts.append(sense.word)
    if getattr(sense, "pos", None):
        parts.append(f"({sense.pos})")
    if getattr(sense, "gloss", ""):
        parts.append(sense.gloss)
    return " ".join(parts) if parts else (getattr(sense, "gloss", "") or "")


# -------------------------------------------------------------------------
# QwenMatcher: обёртка над SentenceTransformer с кэшем эмбеддингов
# -------------------------------------------------------------------------

class QwenMatcher:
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


def build_matcher() -> QwenMatcher:
    device = None
    if USE_GPU:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit(
                "USE_GPU=True, но CUDA недоступна. Поставьте USE_GPU=False."
            )
        device = "cuda"

    model_kwargs: dict = {}
    if TORCH_DTYPE is not None:
        model_kwargs["torch_dtype"] = TORCH_DTYPE
    if USE_GPU:
        model_kwargs["device_map"] = "auto"

    tokenizer_kwargs: dict = {}
    if USE_FLASH_ATTN and USE_GPU:
        try:
            import flash_attn  # noqa: F401
            model_kwargs["attn_implementation"] = "flash_attention_2"
            tokenizer_kwargs["padding_side"] = "left"
        except ImportError:
            log.warning("flash_attn не установлен — отключаю flash_attention_2")

    log.info("Загружаю %s (device=%s)", MODEL_NAME, device or "auto")
    return QwenMatcher(
        MODEL_NAME,
        cache_path=CACHE_PATH,
        device=device,
        model_kwargs=model_kwargs,
        tokenizer_kwargs=tokenizer_kwargs,
    )


# -------------------------------------------------------------------------
# Реранкер на кросс-энкодере (опционально)
# -------------------------------------------------------------------------

class CrossReranker:
    """Ленивая обёртка: создаётся, только если задан RERANK_MODEL."""

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder
        log.info("Загружаю реранкер %s", model_name)
        self.model = CrossEncoder(model_name)

    def predict(self, pairs: list[list[str]]) -> list[float]:
        preds = self.model.predict(pairs, show_progress_bar=False)
        return [float(p) for p in np.atleast_1d(preds)]


def build_reranker() -> Optional[CrossReranker]:
    if not RERANK_MODEL:
        return None
    return CrossReranker(RERANK_MODEL)


# -------------------------------------------------------------------------
# Чтение входа
# -------------------------------------------------------------------------

def read_rows(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            try:
                parts = next(csv.reader([line], delimiter=";"))
            except csv.Error as e:
                log.warning("line %d: csv error: %s", line_no, e)
                continue
            if len(parts) != 4:
                log.warning("line %d: %d columns (need 4), skip",
                            line_no, len(parts))
                continue
            word, wg, syn, sg = [p.strip() for p in parts]
            if not word or not syn:
                log.warning("line %d: empty word/synonym, skip", line_no)
                continue
            rows.append({
                "line_no": line_no,
                "word": word,
                "word_gloss": wg,
                "synonym": syn,
                "synonym_gloss": sg,
                "skip": sg == "?",
            })
    return rows


# -------------------------------------------------------------------------
# gloss_similarity (для scores.csv) — SBERT-косинус + лексический Dice
# -------------------------------------------------------------------------

def gloss_similarity(gloss_a: str, gloss_b: str,
                     matcher: QwenMatcher) -> Optional[float]:
    if not gloss_a or not gloss_b:
        return None
    try:
        a = SenseData(sense_id="a", word="", gloss=gloss_a)
        b = SenseData(sense_id="b", word="", gloss=gloss_b)
        va = matcher.encode_sense(a, prompt_name=None)
        vb = matcher.encode_sense(b, prompt_name=None)
        score = float(np.dot(va, vb))
        if LEX_USE_IN_SCORES:
            # Гибридная оценка: эмпирически top1 на gold 0.876 → 0.898
            # для rubert-large-uncased-sts при LEX_WEIGHT=0.1.
            score += LEX_WEIGHT * dice_overlap(gloss_a, gloss_b)
        return score
    except Exception as e:
        log.debug("gloss_similarity failed: %s", e)
        return None


# -------------------------------------------------------------------------
# Отбор кандидатов
# -------------------------------------------------------------------------

def gloss_match(a: str, b: str) -> bool:
    if not a or not b:
        return False
    return " ".join(str(a).split()) == " ".join(str(b).split())


def guess_pos(word: str, word_gloss: str, repo) -> Optional[str]:
    try:
        for s in repo.get_senses(word):
            if gloss_match(getattr(s, "gloss", ""), word_gloss):
                return getattr(s, "pos", None)
    except Exception:
        pass
    return None


def score_row(row: dict, repo, matcher: QwenMatcher,
              reranker: Optional[CrossReranker] = None):
    word = row["word"]
    wg = row["word_gloss"]
    syn = row["synonym"]

    target = SenseData(
        sense_id=f"input:{word}",
        word=word,
        gloss=wg,
        pos=guess_pos(word, wg, repo),
    )

    try:
        syn_senses = repo.get_senses(syn)
    except Exception as e:
        log.debug("db error %r: %s", syn, e)
        return [], "db_error"

    if not syn_senses:
        return [], "no_senses_in_db"

    if POS_FILTER and target.pos:
        syn_senses = [
            s for s in syn_senses
            if pos_ok(target.pos, getattr(s, "pos", None))
        ]
        if not syn_senses:
            return [], "pos_filtered"

    try:
        target_prompt = QUERY_PROMPT_NAME if USE_QUERY_PROMPT_FOR_TARGET else None
        v_t = matcher.encode_sense(target, prompt_name=target_prompt)
        v_c = matcher.encode_senses(syn_senses, prompt_name=None)
        sbert = np.asarray(v_c @ v_t).flatten().tolist()
    except Exception as e:
        log.debug("sbert error: %s", e)
        return [], "sbert_error"

    candidates: list[tuple[object, float]] = []
    for s, sc in zip(syn_senses, sbert):
        sc = float(sc)
        # Гибридная оценка кандидата: SBERT-косинус + Dice по токенам.
        if LEX_USE_IN_CANDIDATES:
            sc += LEX_WEIGHT * dice_overlap(wg, getattr(s, "gloss", "") or "")
        if sc < SBERT_MIN_SCORE:
            continue
        if sc < FINAL_MIN_SCORE:
            continue
        candidates.append((s, sc))

    if not candidates:
        return [], "rejected"

    candidates.sort(key=lambda x: -x[1])

    # Опциональный реранкинг топ-K кросс-энкодером: меняет порядок.
    # У топ-K вторым элементом пары становится оценка реранкера,
    # у хвоста остаётся гибридная оценка (порядок хвоста не меняется).
    if reranker is not None and len(candidates) > 1:
        head = candidates[:RERANK_TOP_K]
        tail = candidates[RERANK_TOP_K:]
        query_text = sense_text(target)
        pairs = [[query_text, sense_text(s)] for s, _ in head]
        try:
            ce_scores = reranker.predict(pairs)
            head = sorted(
                ((s, ce) for (s, _), ce in zip(head, ce_scores)),
                key=lambda t: -float(t[1]),
            )
            candidates = head + tail
        except Exception as e:
            log.debug("reranker failed, оставляю порядок SBERT: %s", e)

    return candidates, "ok"


# -------------------------------------------------------------------------
# Запись CSV
# -------------------------------------------------------------------------

RESULT_HEADER = ["слово", "значение_слова", "синоним", "значение_синонима"]
SCORES_HEADER = RESULT_HEADER + ["оценка"]


def _write_csv(path: str, header: list[str], rows: list[list]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=";", quoting=csv.QUOTE_MINIMAL)
        w.writerow(header)
        w.writerows(rows)


def trim_scores_top_k(score_rows: list[list], top_k: int) -> list[list]:
    """Оставить top_k кандидатов на ключ (по оценке), если top_k > 0.

    Строки без оценки (пропущенные '?') сохраняются всегда.
    Порядок строк соответствует исходному порядку файла.
    """
    if top_k <= 0:
        return score_rows

    def _score(row):
        try:
            return float(row[4].replace(",", ".")) if row[4] else None
        except (ValueError, TypeError):
            return None

    keep: set[int] = set()
    by_key: dict[tuple[str, str, str], list[tuple[float, int]]] = {}
    for i, row in enumerate(score_rows):
        sc = _score(row)
        if sc is None:
            keep.add(i)
            continue
        by_key.setdefault((row[0], row[1], row[2]), []).append((sc, i))
    for idxs in by_key.values():
        idxs.sort(key=lambda t: -t[0])
        keep.update(i for _, i in idxs[:top_k])
    return [r for i, r in enumerate(score_rows) if i in keep]


# -------------------------------------------------------------------------
# Пакетный прогон
# -------------------------------------------------------------------------

def run() -> None:
    if not Path(INPUT_PATH).is_file():
        raise SystemExit(f"Не найден входной файл: {INPUT_PATH}")

    rows = read_rows(INPUT_PATH)
    log.info("Прочитано %d валидных строк из %s", len(rows), INPUT_PATH)
    log.info("LEX_WEIGHT=%s (scores=%s, candidates=%s), RERANK_MODEL=%s, "
             "SCORES_TOP_K=%s", LEX_WEIGHT, LEX_USE_IN_SCORES,
             LEX_USE_IN_CANDIDATES, RERANK_MODEL, SCORES_TOP_K)

    result_rows: list[list] = []
    rejected_rows: list[list] = []
    score_rows: list[list] = []
    seen: set[tuple[str, str, str, str]] = set()

    stats = {
        "total": len(rows), "accepted": 0, "rejected": 0, "skipped": 0,
        "scored": 0, "unscored": 0,
    }

    matcher = build_matcher()
    reranker = build_reranker()
    t0 = time.time()

    try:
        with SessionLocal() as db:
            repo = SenseRepository(db, lang="ru")

            for i, row in enumerate(rows, 1):
                if i % 50 == 0 or i == len(rows):
                    elapsed = time.time() - t0
                    rate = i / elapsed if elapsed > 0 else 0
                    eta = (len(rows) - i) / rate if rate > 0 else 0
                    log.info("прогресс: %d/%d (%.1f строк/с, ETA %.0f с)",
                             i, len(rows), rate, eta)

                # ---- scores.csv ----
                score_str = ""
                if row["skip"]:
                    stats["skipped"] += 1
                else:
                    sc = gloss_similarity(
                        row["word_gloss"], row["synonym_gloss"], matcher,
                    )
                    if sc is None:
                        stats["unscored"] += 1
                    else:
                        score_str = f"{sc:.4f}"
                        stats["scored"] += 1

                score_rows.append([
                    row["word"], row["word_gloss"],
                    row["synonym"], row["synonym_gloss"],
                    score_str,
                ])

                # ---- result.csv / rejected.csv ----
                if row["skip"]:
                    continue

                candidates, _ = score_row(row, repo, matcher, reranker)

                if not candidates:
                    stats["rejected"] += 1
                    rejected_rows.append(
                        [row["word"], row["word_gloss"], row["synonym"], ""]
                    )
                    continue

                stats["accepted"] += 1
                for sense, _ in candidates:
                    g = getattr(sense, "gloss", "")
                    key = (row["word"], row["word_gloss"], row["synonym"], g)
                    if key in seen:
                        continue
                    seen.add(key)
                    result_rows.append(list(key))
    finally:
        matcher.save_cache()

    score_rows = trim_scores_top_k(score_rows, SCORES_TOP_K)

    _write_csv(RESULT_PATH, RESULT_HEADER, result_rows)
    _write_csv(REJECTED_PATH, RESULT_HEADER, rejected_rows)
    _write_csv(SCORES_PATH, SCORES_HEADER, score_rows)

    log.info("=" * 60)
    log.info("Готово за %.1f с", time.time() - t0)
    log.info("result.csv:   %d строк", len(result_rows))
    log.info("rejected.csv: %d строк", len(rejected_rows))
    log.info("scores.csv:   %d строк (вход: %d)",
             len(score_rows), len(rows))
    log.info("принято:      %d", stats["accepted"])
    log.info("отклонено:    %d", stats["rejected"])
    log.info("пропущено '?': %d", stats["skipped"])
    log.info("с оценкой:    %d, без оценки: %d",
             stats["scored"], stats["unscored"])


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG if VERBOSE else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    run()
