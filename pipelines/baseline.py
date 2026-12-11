"""
baseline_first_sense.py — baseline «первое значение синонима из БД».

Для каждой валидной строки data.txt (word;word_gloss;synonym;synonym_gloss):
  * берём все senses синонима из БД (SenseRepository.get_senses);
  * выбираем ПЕРВЫЙ (порядок, в котором их отдаёт БД — обычно порядок
    вставки, часто совпадает с порядком значений в словарной статье);
  * пишем в result.csv одну строку: word;word_gloss;synonym;first_gloss.

Строки, где 4-я колонка == '?', игнорируются.
Строки, где у синонима нет senses в БД, уходят в rejected.csv с пустой
4-й колонкой.

Формат result.csv/rejected.csv совместим с compare_with_gold.py: путь
строится по MODEL_NAME, поэтому details_baseline_first_sense.csv появится
автоматически.

Ограничение baseline: «первый sense» — это НЕ обязательно самое частотное
значение. Он показывает нижнюю границу: «насколько хорошо угадывать первое
значение из БД». Если ваша модель не бьёт этот baseline — проблема либо в
модели, либо в gold.

Запуск: python -m pipelines.baseline
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Optional

from database.connection import SessionLocal
from database.sense_repository import SenseRepository

log = logging.getLogger("baseline")


# =========================================================================
# CONFIG
# =========================================================================

MODEL_NAME    = "baseline_first_sense"
INPUT_PATH    = "data/data.txt"
RESULT_PATH   = f"results/file_store/{MODEL_NAME}_result.csv"
REJECTED_PATH = f"results/file_store/{MODEL_NAME}_rejected.csv"

# Если True — фильтровать senses синонима по POS целевого значения.
# POS берётся эвристикой: точное совпадение word_gloss в БД. Для чисто
# «тупого» baseline оставьте False.
POS_FILTER    = False
POS_NORMALIZE = True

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


def pos_ok(a, b) -> bool:
    if not POS_FILTER:
        return True
    if POS_NORMALIZE:
        a, b = pos_norm(a), pos_norm(b)
    return a == b


# -------------------------------------------------------------------------
# Чтение / запись CSV (как в main.py)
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


HEADER = ["слово", "значение_слова", "синоним", "значение_синонима"]


def _write_csv(path: str, header: list[str], rows: list[list]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=";", quoting=csv.QUOTE_MINIMAL)
        w.writerow(header)
        w.writerows(rows)


# -------------------------------------------------------------------------
# Вспомогательные функции
# -------------------------------------------------------------------------

def _gloss_match(a: str, b: str) -> bool:
    if not a or not b:
        return False
    return " ".join(str(a).split()) == " ".join(str(b).split())


def guess_pos(word: str, word_gloss: str, repo) -> Optional[str]:
    try:
        for s in repo.get_senses(word):
            if _gloss_match(getattr(s, "gloss", ""), word_gloss):
                return getattr(s, "pos", None)
    except Exception:
        pass
    return None


# -------------------------------------------------------------------------
# Прогон baseline
# -------------------------------------------------------------------------

def run() -> None:
    if not Path(INPUT_PATH).is_file():
        raise SystemExit(f"Не найден входной файл: {INPUT_PATH}")

    rows = read_rows(INPUT_PATH)
    log.info("Прочитано %d валидных строк из %s", len(rows), INPUT_PATH)

    result_rows: list[list] = []
    rejected_rows: list[list] = []
    seen: set[tuple[str, str, str, str]] = set()

    stats = {
        "total": len(rows),
        "skipped_qmark": 0,
        "accepted": 0,
        "rejected_no_senses": 0,
        "rejected_pos_filtered": 0,
    }

    with SessionLocal() as db:
        repo = SenseRepository(db, lang="ru")

        for i, row in enumerate(rows, 1):
            if i % 100 == 0:
                log.info("прогресс: %d/%d", i, len(rows))

            if row["skip"]:
                stats["skipped_qmark"] += 1
                continue

            word, wg, syn = row["word"], row["word_gloss"], row["synonym"]

            try:
                senses = repo.get_senses(syn)
            except Exception as e:
                log.debug("db error %r: %s", syn, e)
                senses = []

            if not senses:
                stats["rejected_no_senses"] += 1
                rejected_rows.append([word, wg, syn, ""])
                continue

            # опциональный POS-фильтр
            if POS_FILTER:
                target_pos = guess_pos(word, wg, repo)
                if target_pos:
                    filtered = [
                        s for s in senses
                        if pos_ok(target_pos, getattr(s, "pos", None))
                    ]
                    if not filtered:
                        stats["rejected_pos_filtered"] += 1
                        rejected_rows.append([word, wg, syn, ""])
                        continue
                    senses = filtered

            # берём ПЕРВЫЙ sense
            first = senses[0]
            g = getattr(first, "gloss", "")
            if not g:
                stats["rejected_no_senses"] += 1
                rejected_rows.append([word, wg, syn, ""])
                continue

            key = (word, wg, syn, g)
            if key in seen:
                continue
            seen.add(key)
            result_rows.append(list(key))
            stats["accepted"] += 1

    _write_csv(RESULT_PATH, HEADER, result_rows)
    _write_csv(REJECTED_PATH, HEADER, rejected_rows)

    log.info("=" * 60)
    log.info("baseline: %s", MODEL_NAME)
    log.info("result.csv:   %s (%d строк)",
             RESULT_PATH, len(result_rows))
    log.info("rejected.csv: %s (%d строк)",
             REJECTED_PATH, len(rejected_rows))
    log.info("принято:      %d", stats["accepted"])
    log.info("отклонено:    %d (нет senses: %d, POS-фильтр: %d)",
             stats["rejected_no_senses"] + stats["rejected_pos_filtered"],
             stats["rejected_no_senses"],
             stats["rejected_pos_filtered"])
    log.info("пропущено '?': %d", stats["skipped_qmark"])


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG if VERBOSE else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    run()
