"""Пакетная оценка пар толкований и поиск кандидатов в словаре."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np

from bert_syn.batch_csv import (
    InputRow,
    RESULT_HEADER,
    SCORES_HEADER,
    read_rows,
    trim_scores_top_k,
    write_csv as _write_csv,
)
from bert_syn.embeddings import CrossReranker, SentenceEmbeddingMatcher
from bert_syn.senses import (
    SenseData,
    dice_overlap,
    gloss_match,
    lex_tokens,
    pos_compatible,
    sense_text,
)
from database.connection import SessionLocal
from database.sense_repository import SenseRepository

# Сохраняем имя класса для существующих импортов.
QwenMatcher = SentenceEmbeddingMatcher
log = logging.getLogger("bert_syn")


# =========================================================================
# КОНФИГ — правь здесь
# =========================================================================


# CPU-вариант: 0.6B. Для GPU смените на 4B и включите USE_GPU.
# MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
MODEL_NAME = "ai-forever/ru-en-RoSBERTa"
# MODEL_NAME =  "sergeyzh/rubert-large-uncased-sts"
# MODEL_NAME =  "sberbank-ai/sbert_large_nlu_ru"

def _model_slug(name: str) -> str:
    """Qwen/Qwen3-Embedding-4B → Qwen_Qwen3-Embedding-4B.

    Оставляем [A-Za-z0-9._-], всё остальное (включая '/') → '_'.
    Слаг идемпотентен: одна и та же модель даёт один и тот же путь.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


MODEL_SLUG = _model_slug(MODEL_NAME)

INPUT_PATH    = "data/data.txt"
CACHE_PATH    = f"cache_store/{MODEL_SLUG}_embeddings_cache.pkl"
RESULT_PATH   = f"results/file_store/{MODEL_NAME}_result.csv"
REJECTED_PATH = f"results/file_store/{MODEL_NAME}_rejected.csv"
SCORES_PATH   = f"results/file_store/{MODEL_NAME}_scores.csv"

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
    return pos_compatible(pos_a, pos_b)


def build_matcher() -> SentenceEmbeddingMatcher:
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
    return SentenceEmbeddingMatcher(
        MODEL_NAME,
        cache_path=CACHE_PATH,
        device=device,
        model_kwargs=model_kwargs,
        tokenizer_kwargs=tokenizer_kwargs,
    )


def build_reranker() -> Optional[CrossReranker]:
    if not RERANK_MODEL:
        return None
    return CrossReranker(RERANK_MODEL)


# -------------------------------------------------------------------------
# gloss_similarity (для scores.csv) — SBERT-косинус + лексический Dice
# -------------------------------------------------------------------------

def gloss_similarity(gloss_a: str, gloss_b: str,
                     matcher: SentenceEmbeddingMatcher) -> Optional[float]:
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

def guess_pos(word: str, word_gloss: str, repo: SenseRepository) -> Optional[str]:
    try:
        for s in repo.get_senses(word):
            if gloss_match(getattr(s, "gloss", ""), word_gloss):
                return getattr(s, "pos", None)
    except Exception:
        pass
    return None


def score_row(
    row: InputRow,
    repo: SenseRepository,
    matcher: SentenceEmbeddingMatcher,
    reranker: Optional[CrossReranker] = None,
) -> tuple[list[tuple[SenseData, float]], str]:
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
        target_vector = matcher.encode_sense(target, prompt_name=target_prompt)
        candidate_vectors = matcher.encode_senses(syn_senses, prompt_name=None)
        cosine_scores = np.asarray(candidate_vectors @ target_vector).flatten().tolist()
    except Exception as e:
        log.debug("sbert error: %s", e)
        return [], "sbert_error"

    candidates: list[tuple[SenseData, float]] = []
    for s, sc in zip(syn_senses, cosine_scores):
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
        "accepted": 0, "rejected": 0, "skipped": 0,
        "scored": 0, "unscored": 0,
    }

    matcher = build_matcher()
    reranker = build_reranker()
    t0 = time.time()

    try:
        with SessionLocal() as db:
            repo = SenseRepository(db, lang="ru")

            for i, row in enumerate(rows, 1):
                input_key = (row["word"], row["word_gloss"], row["synonym"])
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
                    *input_key, row["synonym_gloss"], score_str,
                ])

                # ---- result.csv / rejected.csv ----
                if row["skip"]:
                    continue

                candidates, _ = score_row(row, repo, matcher, reranker)

                if not candidates:
                    stats["rejected"] += 1
                    rejected_rows.append([*input_key, ""])
                    continue

                stats["accepted"] += 1
                for sense, _ in candidates:
                    key = (*input_key, sense.gloss)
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
