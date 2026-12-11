"""
Упрощённая версия: без CLI, только SBERT, все настройки — в коде.

Вход:   data.txt       word;word_gloss;synonym;synonym_gloss
                        (#-строки и пустые игнорируются)

Выход:
  result.csv    word;word_gloss;synonym;candidate_gloss
  rejected.csv  word;word_gloss;synonym;        (пустой 4-й столбец)

  scores.csv    word;word_gloss;synonym;synonym_gloss;оценка
                — построчный «снимок» data.txt с оценкой для каждого примера.
                Оценка = SBERT-косинус между word_gloss и synonym_gloss.
                Для строк с '?' в 4-й колонке оценка пустая (синоним не
                оценивается). Строки с пустым значением одного из толкований
                тоже получают пустую оценку.

Запуск:  python -m examples.test_ver
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from database.connection import SessionLocal
from bert_syn.mpnet_f import (
    pos_compatible,
    EmbeddingCache,
    SBERTMatcher,
    SenseRepository,
)

log = logging.getLogger("bert_syn")


# =========================================================================
# КОНФИГ — правь здесь
# =========================================================================

INPUT_PATH    = "data/data.txt"
RESULT_PATH   = "results/file_store/result.csv"
REJECTED_PATH = "results/file_store/rejected.csv"
SCORES_PATH   = "results/file_store/scores.csv"

MODEL_NAME = "sergeyzh/rubert-large-uncased-sts"
CACHE_PATH = "cache_store/sergeyzh_embeddings_cache.pkl"

SBERT_MIN_SCORE = 0.6
FINAL_MIN_SCORE = 0.6

POS_FILTER    = True
POS_NORMALIZE = True
    
VERBOSE = True

# =========================================================================


# -------------------------------------------------------------------------
# POS-нормализация
# -------------------------------------------------------------------------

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
# Доменная модель
# -------------------------------------------------------------------------

@dataclass
class SenseData:
    sense_id: int | str
    word: str
    gloss: str
    examples: list[str] = field(default_factory=list)
    pos: Optional[str] = None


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
# Оценка пары толкований (для scores.csv)
# -------------------------------------------------------------------------

def gloss_similarity(gloss_a: str, gloss_b: str,
                     matcher) -> Optional[float]:
    """SBERT-косинус между двумя толкованиями как строками.

    Не зависит от БД и от выбора кандидата — это чистая оценка
    того, насколько модель считает пару толкований близкой.
    Возвращает None, если одно из толкований пустое или была ошибка.
    """
    if not gloss_a or not gloss_b:
        return None
    try:
        a = SenseData(sense_id="a", word="", gloss=gloss_a)
        b = SenseData(sense_id="b", word="", gloss=gloss_b)
        va = matcher.encode_sense(a)
        vb = matcher.encode_sense(b)
        return float(va @ vb)
    except Exception as e:
        log.debug("gloss_similarity failed: %s", e)
        return None


# -------------------------------------------------------------------------
# Пайплайн выбора кандидатов (для result.csv / rejected.csv)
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


def score_row(row: dict, repo, matcher):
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
        v_t = matcher.encode_sense(target)
        v_c = matcher.encode_senses(syn_senses)
        sbert = np.asarray(v_c @ v_t).flatten().tolist()
    except Exception as e:
        log.debug("sbert error: %s", e)
        return [], "sbert_error"

    candidates: list[tuple[object, float]] = []
    for s, sc in zip(syn_senses, sbert):
        sc = float(sc)
        if sc < SBERT_MIN_SCORE:
            continue
        if sc < FINAL_MIN_SCORE:
            continue
        candidates.append((s, sc))

    if not candidates:
        return [], "rejected"

    candidates.sort(key=lambda x: -x[1])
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


# -------------------------------------------------------------------------
# Пакетный прогон
# -------------------------------------------------------------------------

def run() -> None:
    if not Path(INPUT_PATH).is_file():
        raise SystemExit(f"Не найден входной файл: {INPUT_PATH}")

    rows = read_rows(INPUT_PATH)
    log.info("Прочитано %d валидных строк из %s", len(rows), INPUT_PATH)

    result_rows: list[list] = []
    rejected_rows: list[list] = []
    score_rows: list[list] = []
    seen: set[tuple[str, str, str, str]] = set()

    stats = {
        "total": len(rows), "accepted": 0, "rejected": 0, "skipped": 0,
        "scored": 0, "unscored": 0,
    }

    cache = EmbeddingCache(CACHE_PATH)
    matcher = SBERTMatcher(MODEL_NAME, cache=cache, config=None)

    try:
        with SessionLocal() as db:
            repo = SenseRepository(db, lang="ru")

            for i, row in enumerate(rows, 1):
                if i % 100 == 0:
                    log.info("прогресс: %d/%d", i, len(rows))

                # ---- 1. Оценка для scores.csv (независимо от БД) ----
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

                # ---- 2. Отбор кандидатов для result/rejected ----
                if row["skip"]:
                    continue

                candidates, _ = score_row(row, repo, matcher)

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
        cache.save()

    _write_csv(RESULT_PATH, RESULT_HEADER, result_rows)
    _write_csv(REJECTED_PATH, RESULT_HEADER, rejected_rows)
    _write_csv(SCORES_PATH, SCORES_HEADER, score_rows)

    log.info("=" * 60)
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