"""
compare_with_gold.py — сравнение result.csv с gold.csv.

gold.csv содержит только ЧАСТЬ примеров. Программа оценивает качество
искусственно только на тех ключах (word, word_gloss, synonym), которые
присутствуют в gold. Остальные строки result.csv в метрики не идут,
но их количество выводится в сводке.

Вход:
  result.csv   слово;значение_слова;синоним;candidate_gloss
               (может быть несколько строк на один ключ; порядок строк
               отражает порядок предсказаний — top-1 = первая строка)
  gold.csv     слово;значение_слова;синоним;gold_gloss

Выход:
  stdout:
    coverage, top-1 accuracy, precision@1, recall@all, per-candidate precision,
    количество ключей вне gold
  details.csv        — по строке на каждый ключ из gold:
    слово;значение_слова;синоним;gold;predicted_top1;n_кандидатов;
    top1_совпал;gold_среди_кандидатов;все_кандидаты
  missing_in_result.csv — ключи из gold, для которых нет ни одного
                          предсказания в result.csv

Настройки — в блоке CONFIG ниже.

Запуск:
  python compare_with_gold.py
"""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path

log = logging.getLogger("compare")


# =========================================================================
# CONFIG — правь здесь
# =========================================================================

RESULT_PATH = "result.csv"
GOLD_PATH   = "gold.csv"
DETAILS_PATH  = "details.csv"
MISSING_PATH  = "missing_in_result.csv"

SKIP_HEADER = True     # первая строка каждого файла — заголовок

# Сравнение толкований:
#   "exact"      — побайтово (после strip)
#   "normalized" — схлопывание пробелов (default, самый разумный)
#   "lower"      — normalized + lowercase
GLOSS_MATCH = "normalized"

VERBOSE = True

# =========================================================================


def norm_gloss(s, mode: str) -> str:
    if s is None:
        return ""
    s = str(s)
    if mode == "exact":
        return s
    s = " ".join(s.split())
    if mode == "lower":
        s = s.lower()
    return s


def make_key(word: str, word_gloss: str, synonym: str) -> tuple:
    """Ключ, по которому сравниваем. Полная тройка, а не только слово:
    у одного слова может быть несколько значений, и задача решается для
    конкретной пары значений."""
    return (word, word_gloss, synonym)


def read_rows(path: str) -> list[list[str]]:
    rows: list[list[str]] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for i, parts in enumerate(csv.reader(f, delimiter=";")):
            if i == 0 and SKIP_HEADER:
                continue
            if not parts or all(not p.strip() for p in parts):
                continue
            while len(parts) < 4:
                parts.append("")
            rows.append([p.strip() for p in parts[:4]])
    return rows


def load_result(path: str):
    """dict[key] -> list of candidate_glosses в файловом порядке.
    Также возвращает общее число прочитанных строк."""
    by_key: dict[tuple, list[str]] = defaultdict(list)
    rows = read_rows(path)
    for word, wg, syn, cand in rows:
        if not cand:
            continue
        by_key[make_key(word, wg, syn)].append(cand)
    return by_key, len(rows)


def load_gold(path: str):
    """dict[key] -> gold_gloss (первое встретившееся значение).
    Конфликты (один ключ — разные gold) логируются; берётся первое."""
    gold: dict[tuple, str] = {}
    conflicts = 0
    for word, wg, syn, g in read_rows(path):
        if not g:
            continue
        key = make_key(word, wg, syn)
        if key in gold and gold[key] != g:
            conflicts += 1
            log.warning("конфликт gold для %s: %r vs %r — оставляю первое",
                        key, gold[key], g)
            continue
        gold.setdefault(key, g)
    return gold, conflicts


def write_csv(path: str, header: list[str], rows: list[list]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=";", quoting=csv.QUOTE_MINIMAL)
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    logging.basicConfig(
        level=logging.DEBUG if VERBOSE else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if not Path(RESULT_PATH).is_file():
        raise SystemExit(f"Не найден {RESULT_PATH}")
    if not Path(GOLD_PATH).is_file():
        raise SystemExit(f"Не найден {GOLD_PATH}")

    result_by_key, n_result_rows = load_result(RESULT_PATH)
    gold_by_key, n_conflicts = load_gold(GOLD_PATH)

    log.info("result.csv: %d строк, %d уникальных ключей",
             n_result_rows, len(result_by_key))
    log.info("gold.csv:   %d ключей%s",
             len(gold_by_key),
             f" (конфликтов: {n_conflicts})" if n_conflicts else "")

    # --- оцениваем только ключи из gold ---
    n_gold = len(gold_by_key)
    n_covered = 0
    n_top1_correct = 0
    n_any_correct = 0
    n_pred_rows_in_gold = 0
    n_pred_rows_correct = 0

    extra_keys = set(result_by_key) - set(gold_by_key)
    n_extra_rows = sum(len(result_by_key[k]) for k in extra_keys)

    details: list[list] = []
    missing: list[list] = []

    for key, gold_gloss in gold_by_key.items():
        word, wg, syn = key
        preds = result_by_key.get(key, [])
        gold_n = norm_gloss(gold_gloss, GLOSS_MATCH)

        if preds:
            n_covered += 1
            top1 = preds[0]
            top1_match = norm_gloss(top1, GLOSS_MATCH) == gold_n
            if top1_match:
                n_top1_correct += 1

            gold_in_preds = any(
                norm_gloss(p, GLOSS_MATCH) == gold_n for p in preds
            )
            if gold_in_preds:
                n_any_correct += 1

            n_pred_rows_in_gold += len(preds)
            n_pred_rows_correct += sum(
                1 for p in preds
                if norm_gloss(p, GLOSS_MATCH) == gold_n
            )
            predicted_all = " || ".join(preds)
        else:
            top1 = ""
            top1_match = False
            gold_in_preds = False
            predicted_all = ""
            missing.append([word, wg, syn, gold_gloss])

        details.append([
            word, wg, syn, gold_gloss,
            top1, len(preds),
            int(top1_match), int(gold_in_preds),
            predicted_all,
        ])

    # --- метрики ---
    coverage = n_covered / n_gold if n_gold else 0.0
    top1_acc = n_top1_correct / n_gold if n_gold else 0.0
    precision_at1 = n_top1_correct / n_covered if n_covered else 0.0
    recall_any = n_any_correct / n_gold if n_gold else 0.0
    cand_precision = (
        n_pred_rows_correct / n_pred_rows_in_gold
        if n_pred_rows_in_gold else 0.0
    )

    # --- запись ---
    details_header = [
        "слово", "значение_слова", "синоним", "gold",
        "predicted_top1", "n_кандидатов",
        "top1_совпал", "gold_среди_кандидатов",
        "все_кандидаты",
    ]
    write_csv(DETAILS_PATH, details_header, details)
    write_csv(
        MISSING_PATH,
        ["слово", "значение_слова", "синоним", "gold"],
        missing,
    )

    # --- сводка ---
    print("=" * 62)
    print(f"Оценено ключей из gold:  {n_gold}")
    print(f"  с предсказаниями:      {n_covered}")
    print(f"  без предсказаний:      {n_gold - n_covered}")
    print()
    print("Метрики на gold-ключах:")
    print(f"  coverage               = {coverage:6.3f}   "
          f"({n_covered}/{n_gold})")
    print(f"  top-1 accuracy         = {top1_acc:6.3f}   "
          f"({n_top1_correct}/{n_gold})")
    print(f"  precision@1 (на покрытых) = {precision_at1:6.3f}   "
          f"({n_top1_correct}/{n_covered})")
    print(f"  recall@all кандидатов  = {recall_any:6.3f}   "
          f"({n_any_correct}/{n_gold})")
    print(f"  per-candidate precision = {cand_precision:6.3f}   "
          f"({n_pred_rows_correct}/{n_pred_rows_in_gold})")
    print()
    print(f"В result.csv ключей вне gold: {len(extra_keys)}  "
          f"(строк: {n_extra_rows}) — в метрики не входят")
    print()
    print(f"Подробности: {DETAILS_PATH}")
    print(f"Пропущено:   {MISSING_PATH} ({len(missing)})")


if __name__ == "__main__":
    main()