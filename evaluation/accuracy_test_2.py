"""
compare_with_gold.py — сравнение result/scores-файлов (по одной модели на файл)
с gold.csv.

Что исправлено по сравнению с предыдущей версией:
  1. АВТООПРЕДЕЛЕНИЕ РАЗДЕЛИТЕЛЯ. Раньше все файлы читались строго с
     delimiter=";", но scores-файлы приходят в формате
        слово,"толкование, с запятыми",синоним,"толкование",0.9967
     (запятая-разделитель, поля в кавычках, 5 колонок). Из-за этого каждая
     строка разбиралась как ОДНА колонка, ключи не совпадали с gold и
     сравнение выдавало мусор. Теперь разделитель (';' / ',' / tab)
     определяется отдельно для каждого файла.
  2. TOP-1 ПО ОЦЕНКЕ. Если в файле есть 5-я колонка (оценка), top-1 —
     это кандидат с МАКСИМАЛЬНОЙ оценкой, а не первая строка файла.
     Кандидаты в details сортируются по убыванию оценки.
  3. АВТООПРЕДЕЛЕНИЕ ЗАГОЛОВКА вместо жёсткого SKIP_HEADER.
  4. Проверка числа колонок теперь работает по реально найденному
     разделителю, поэтому предупреждение про scores-файл больше не
     теряется.
  5. ДОБАВЛЕНЫ TOP-2/TOP-3 ACCURACY: gold среди первых двух/трёх
     кандидатов по убыванию оценки. Мотивация: у лучших моделей gold
     почти всегда на 2-м месте (near-miss) — это видно только по top-2.

Особенности:
  * gold.csv поддерживает НЕСКОЛЬКО правильных вариантов на один ключ
    (word, word_gloss, synonym): несколько строк с разными gold_gloss
    считаются множеством допустимых ответов.
  * Для каждой модели генерируются СВОИ файлы рядом с её result-файлом:
      details_<slug>.csv
      missing_<slug>.csv
  * В конце печатается сводка по всем моделям и сохраняется summary.csv.
  * Метрики:
      coverage                 — доля gold-ключей, где есть предсказания
      top-1 accuracy           — top-1 совпал хотя бы с одним gold
      top-2 / top-3 accuracy  — gold среди первых k кандидатов
      precision@1 (покрытых)
      recall_any               — хотя бы один gold среди предсказаний
      recall_all               — ВСЕ gold-ы среди предсказаний
      per-candidate precision  — доля предсказанных строк, попавших
                                  в множество gold

Вход:
  result-файл(ы)   слово;толкование;синоним;кандидат[;оценка]
                   (разделитель определяется автоматически; при наличии
                   колонки оценки top-1 = кандидат с максимальной оценкой)
  gold.csv         слово;толкование_слова;синоним;gold_толкование
                   (может быть несколько строк на ключ — multi-gold)

Запуск:
  python -m evaluation.accuracy_test_2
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

GOLD_PATH = "data/gold.csv"

# Один или несколько result-файлов (по одному на модель). Дубликаты
# игнорируются. Для каждого файла свои details_/missing_ рядом с ним.
MODEL_FILES = [
    "results/file_store/sberbank-ai/sbert_large_nlu_ru_scores.csv",
    "results/file_store/sergeyzh/rubert-large-uncased-sts_scores.csv",
    "results/file_store/Qwen/Qwen3-Embedding-4B_scores.csv",
    "results/file_store/ai-forever/ru-en-RoSBERTa_scores.csv",
]

# Путь для сводки по всем моделям (в текущей директории).
SUMMARY_PATH = "results/summary.csv"

# Заголовок: True — всегда пропускать первую строку, False — никогда,
# "auto" — определять по содержимому (рекомендуется).
SKIP_HEADER = "auto"

GLOSS_MATCH = "normalized"     # "exact" | "normalized" | "lower"
VERBOSE = True

# =========================================================================


HEADER_TOKENS = {
    "word", "слово",
    "word_gloss", "значение", "толкование",
    "synonym", "синоним",
    "gloss", "candidate_gloss", "gold_gloss",
    "candidate", "gold", "score", "оценка", "similarity",
}

DELIMS = (";", ",", "\t")


# -------------------------------------------------------------------------
# Разбор CSV
# -------------------------------------------------------------------------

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
    return (word, word_gloss, synonym)


def _looks_broken(rows: list[list[str]]) -> bool:
    """True, если в ячейках остались висячие кавычки — признак того,
    что разделитель выбран неверно (кавычки не были обработаны)."""
    for row in rows:
        for cell in row:
            c = cell.strip()
            if len(c) >= 2 and (c[0] == '"' or c[-1] == '"'):
                return True
    return False


def detect_delimiter(path: str) -> tuple[str, int]:
    """Определяет разделитель файла и типичное число колонок.

    Возвращает (delimiter, n_columns). Проверяются ';', ',' и tab;
    выбирается разделитель, при котором типичное число колонок >= 4
    и в ячейках не остаётся висячих кавычек. При равенстве предпочитается
    вариант с БОЛЬШИМ числом колонок."""
    best: tuple[str, int] | None = None
    for d in DELIMS:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.reader(f, delimiter=d)
                    if r and any(c.strip() for c in r)]
        if not rows:
            continue
        lens = [len(r) for r in rows]
        typical = max(set(lens), key=lens.count)
        if typical < 4:
            continue
        if _looks_broken(rows):
            continue
        if best is None or typical > best[1]:
            best = (d, typical)
    if best is None:
        # ни один разделитель не дал >= 4 колонок — вернём ';' и 1 колонку,
        # вызывающий код предупредит о странном формате
        return ";", 1
    return best


def _is_header(row: list[str]) -> bool:
    cells = {c.strip().lower() for c in row if c.strip()}
    return bool(cells & HEADER_TOKENS)


def _parse_float(s: str) -> float | None:
    try:
        return float(str(s).strip().replace(",", "."))
    except (ValueError, TypeError):
        return None


def read_rows(path: str) -> tuple[list[list[str]], str, int]:
    """Читает файл с автоопределением разделителя и заголовка.

    Возвращает (rows, delimiter, n_columns), где rows — строки данных
    без заголовка, выровненные минимум до 4 колонок."""
    delim, n_cols = detect_delimiter(path)
    with open(path, encoding="utf-8-sig", newline="") as f:
        parsed = [r for r in csv.reader(f, delimiter=delim)
                 if r and any(c.strip() for c in r)]

    if not parsed:
        return [], delim, n_cols

    if SKIP_HEADER is True:
        start = 1
    elif SKIP_HEADER is False:
        start = 0
    else:  # auto
        start = 1 if _is_header(parsed[0]) else 0
        if start:
            log.debug("%s: обнаружен заголовок, пропускаю", path)

    rows: list[list[str]] = []
    for parts in parsed[start:]:
        while len(parts) < 4:
            parts.append("")
        rows.append([p.strip() for p in parts])
    return rows, delim, n_cols


def model_slug(path: str) -> str:
    """sbert_large_nlu_ru_scores.csv → sbert_large_nlu_ru."""
    stem = Path(path).stem
    for suf in ("_scores", "_result", "_pred", "_preds"):
        if stem.endswith(suf):
            return stem[: -len(suf)]
    return stem


def load_result(path: str) -> tuple[dict[tuple, list[tuple[str, float | None]]], int]:
    """dict[key] -> список пар (candidate_gloss, score) в порядке файла.

    Оценка берётся из 5-й колонки, если она есть и парсится как число."""
    by_key: dict[tuple, list[tuple[str, float | None]]] = defaultdict(list)
    rows, _delim, _ncols = read_rows(path)
    for row in rows:
        word, wg, syn, cand = row[:4]
        score = _parse_float(row[4]) if len(row) >= 5 else None
        if not cand:
            continue
        by_key[make_key(word, wg, syn)].append((cand, score))
    return by_key, len(rows)


def order_candidates(items: list[tuple[str, float | None]]) -> list[tuple[str, float | None]]:
    """Кандидаты по убыванию оценки (top-1 первым).

    Если оценок нет ни у одного кандидата — сохраняется порядок файла.
    Кандидаты без оценки при наличии оценок уходят в конец."""
    if not any(s is not None for _, s in items):
        return list(items)
    return sorted(items, key=lambda t: (t[1] is None, -(t[1] or 0.0)))


def load_gold(path: str) -> dict[tuple, list[str]]:
    """dict[key] -> список допустимых gold_gloss (в порядке появления,
    без дублей). Несколько строк на один ключ = несколько верных ответов."""
    gold: dict[tuple, list[str]] = defaultdict(list)
    rows, _delim, _ncols = read_rows(path)
    for row in rows:
        word, wg, syn, g = row[:4]
        if not g:
            continue
        key = make_key(word, wg, syn)
        if g not in gold[key]:
            gold[key].append(g)
    return gold


def write_csv(path: str, header: list[str], rows: list[list]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=";", quoting=csv.QUOTE_MINIMAL)
        w.writerow(header)
        w.writerows(rows)


# -------------------------------------------------------------------------
# Сравнение одной модели с gold
# -------------------------------------------------------------------------

def compare_one(result_path: str,
                gold_by_key: dict[tuple, list[str]]) -> dict:
    if not Path(result_path).is_file():
        raise SystemExit(f"Не найден {result_path}")

    result_by_key, n_result_rows = load_result(result_path)
    n_gold = len(gold_by_key)

    # диагностика формата: число колонок и наличие оценок
    n_cols = detect_delimiter(result_path)[1]
    has_scores = any(
        s is not None
        for items in result_by_key.values()
        for _, s in items
    )
    if n_cols >= 5:
        if has_scores:
            log.info("%s: %d колонок — scores-файл; top-1 выбирается по "
                     "максимальной оценке", result_path, n_cols)
        else:
            log.warning("%s: %d колонок, но пятая не похожа на число — "
                        "проверьте формат файла", result_path, n_cols)

    slug = model_slug(result_path)
    out_dir = Path(result_path).parent
    details_path = str(out_dir / f"details_{slug}.csv")
    missing_path = str(out_dir / f"missing_{slug}.csv")

    n_covered = 0
    n_top1_correct = 0
    n_top2_correct = 0
    n_top3_correct = 0
    n_recall_any_correct = 0
    n_recall_all_correct = 0
    n_pred_rows_in_gold = 0
    n_pred_rows_correct = 0

    extra_keys = set(result_by_key) - set(gold_by_key)
    n_extra_rows = sum(len(result_by_key[k]) for k in extra_keys)

    details: list[list] = []
    missing: list[list] = []

    for key, gold_list in gold_by_key.items():
        word, wg, syn = key
        preds_raw = result_by_key.get(key, [])
        gold_norm = [norm_gloss(g, GLOSS_MATCH) for g in gold_list]
        gold_set = set(gold_norm)

        if preds_raw:
            n_covered += 1
            ordered = order_candidates(preds_raw)      # top-1 первым
            preds = [cand for cand, _score in ordered]
            preds_norm = [norm_gloss(p, GLOSS_MATCH) for p in preds]
            preds_set = set(preds_norm)

            top1 = preds[0]
            top1_match = norm_gloss(top1, GLOSS_MATCH) in gold_set

            # top-2 / top-3: gold среди первых k кандидатов по убыванию оценки
            top2_match = any(norm_gloss(p, GLOSS_MATCH) in gold_set for p in preds[:2])
            top3_match = any(norm_gloss(p, GLOSS_MATCH) in gold_set for p in preds[:3])

            any_hit = bool(gold_set & preds_set)
            all_hit = gold_set.issubset(preds_set)
            if top1_match:
                n_top1_correct += 1
            if top2_match:
                n_top2_correct += 1
            if top3_match:
                n_top3_correct += 1
            if any_hit:
                n_recall_any_correct += 1
            if all_hit:
                n_recall_all_correct += 1

            n_pred_rows_in_gold += len(preds)
            n_pred_rows_correct += sum(
                1 for p in preds_norm if p in gold_set
            )
            predicted_all = " || ".join(preds)
        else:
            top1 = ""
            top1_match = False
            any_hit = False
            all_hit = False
            predicted_all = ""
            missing.append([word, wg, syn, " || ".join(gold_list)])

        details.append([
            word, wg, syn,
            " || ".join(gold_list),   # все допустимые gold
            top1, len(preds_raw),
            int(top1_match), int(any_hit), int(all_hit),
            predicted_all,
        ])

    coverage = n_covered / n_gold if n_gold else 0.0
    top1_acc = n_top1_correct / n_gold if n_gold else 0.0
    top2_acc = n_top2_correct / n_gold if n_gold else 0.0
    top3_acc = n_top3_correct / n_gold if n_gold else 0.0
    precision_at1 = n_top1_correct / n_covered if n_covered else 0.0
    recall_any = n_recall_any_correct / n_gold if n_gold else 0.0
    recall_all = n_recall_all_correct / n_gold if n_gold else 0.0
    cand_precision = (
        n_pred_rows_correct / n_pred_rows_in_gold
        if n_pred_rows_in_gold else 0.0
    )

    details_header = [
        "слово", "значение_слова", "синоним", "gold_все",
        "predicted_top1", "n_кандидатов",
        "top1_совпал", "gold_any_в_кандидатах", "gold_all_в_кандидатах",
        "все_кандидаты",
    ]
    write_csv(details_path, details_header, details)
    write_csv(
        missing_path,
        ["слово", "значение_слова", "синоним", "gold"],
        missing,
    )

    return {
        "slug": slug,
        "path": str(result_path),
        "n_result_rows": n_result_rows,
        "n_unique_keys": len(result_by_key),
        "n_gold": n_gold,
        "n_covered": n_covered,
        "n_missing": len(missing),
        "n_top1_correct": n_top1_correct,
        "n_top2_correct": n_top2_correct,
        "n_top3_correct": n_top3_correct,
        "n_recall_any_correct": n_recall_any_correct,
        "n_recall_all_correct": n_recall_all_correct,
        "n_pred_rows_in_gold": n_pred_rows_in_gold,
        "n_pred_rows_correct": n_pred_rows_correct,
        "coverage": coverage,
        "top1_acc": top1_acc,
        "top2_acc": top2_acc,
        "top3_acc": top3_acc,
        "precision_at1": precision_at1,
        "recall_any": recall_any,
        "recall_all": recall_all,
        "cand_precision": cand_precision,
        "n_extra_keys": len(extra_keys),
        "n_extra_rows": n_extra_rows,
        "has_scores": has_scores,
        "multi_gold_keys": sum(1 for v in gold_by_key.values() if len(v) > 1),
        "details_path": details_path,
        "missing_path": missing_path,
    }


# -------------------------------------------------------------------------
# Вывод
# -------------------------------------------------------------------------

def print_summary(r: dict) -> None:
    print()
    print("=" * 62)
    print(f"Модель: {r['slug']}")
    print(f"  результат:   {r['path']}")
    print(f"  оценки:      "
          f"{'есть, top-1 по максимальной оценке' if r['has_scores'] else 'нет, top-1 = первая строка файла'}")
    print(f"  details:     {r['details_path']}")
    print(f"  missing:     {r['missing_path']}")
    print()
    print(f"Оценено ключей из gold:  {r['n_gold']}")
    print(f"  multi-gold ключей:     {r['multi_gold_keys']}")
    print(f"  с предсказаниями:      {r['n_covered']}")
    print(f"  без предсказаний:      {r['n_missing']}")
    print()
    print("Метрики на gold-ключах:")
    print(f"  coverage                = {r['coverage']:6.3f}   "
          f"({r['n_covered']}/{r['n_gold']})")
    print(f"  top-1 accuracy          = {r['top1_acc']:6.3f}   "
          f"({r['n_top1_correct']}/{r['n_gold']})")
    print(f"  top-2 accuracy          = {r['top2_acc']:6.3f}   "
          f"({r['n_top2_correct']}/{r['n_gold']})")
    print(f"  top-3 accuracy          = {r['top3_acc']:6.3f}   "
          f"({r['n_top3_correct']}/{r['n_gold']})")
    print(f"  precision@1 (покрытых)  = {r['precision_at1']:6.3f}   "
          f"({r['n_top1_correct']}/{r['n_covered']})")
    print(f"  recall_any (>=1 gold)   = {r['recall_any']:6.3f}   "
          f"({r['n_recall_any_correct']}/{r['n_gold']})")
    print(f"  recall_all (все gold)   = {r['recall_all']:6.3f}   "
          f"({r['n_recall_all_correct']}/{r['n_gold']})")
    print(f"  per-candidate precision = {r['cand_precision']:6.3f}   "
          f"({r['n_pred_rows_correct']}/{r['n_pred_rows_in_gold']})")
    print()
    print(f"В result ключей вне gold: {r['n_extra_keys']}  "
          f"(строк: {r['n_extra_rows']}) — в метрики не входят")


def print_side_by_side(results: list[dict]) -> None:
    if len(results) < 2:
        return
    print()
    print("=" * 98)
    print("Сводка по моделям")
    print("=" * 98)
    cols = [
        ("coverage", "cov"),
        ("top1_acc", "top1"),
        ("top2_acc", "top2"),
        ("top3_acc", "top3"),
        ("precision_at1", "p@1"),
        ("recall_any", "r_any"),
        ("recall_all", "r_all"),
        ("cand_precision", "cand_p"),
    ]
    header = f"{'модель':<40s}" + "".join(f"{c[1]:>9s}" for c in cols)
    print(header)
    print("-" * len(header))
    for r in results:
        row = f"{r['slug']:<40s}"
        for k, _ in cols:
            row += f"{r[k]:>9.3f}"
        print(row)


def write_summary(results: list[dict], path: str) -> None:
    header = [
        "модель", "n_gold", "n_covered", "n_missing",
        "coverage", "top1_acc", "top2_acc", "top3_acc", "precision_at1",
        "recall_any", "recall_all", "cand_precision",
        "n_extra_keys", "n_extra_rows",
        "details", "missing",
    ]
    rows = []
    for r in results:
        rows.append([
            r["slug"],
            r["n_gold"], r["n_covered"], r["n_missing"],
            f"{r['coverage']:.4f}",
            f"{r['top1_acc']:.4f}",
            f"{r['top2_acc']:.4f}",
            f"{r['top3_acc']:.4f}",
            f"{r['precision_at1']:.4f}",
            f"{r['recall_any']:.4f}",
            f"{r['recall_all']:.4f}",
            f"{r['cand_precision']:.4f}",
            r["n_extra_keys"], r["n_extra_rows"],
            r["details_path"], r["missing_path"],
        ])
    write_csv(path, header, rows)


# -------------------------------------------------------------------------
# main
# -------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.DEBUG if VERBOSE else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if not Path(GOLD_PATH).is_file():
        raise SystemExit(f"Не найден {GOLD_PATH}")

    gold_by_key = load_gold(GOLD_PATH)
    n_multi = sum(1 for v in gold_by_key.values() if len(v) > 1)
    log.info("gold.csv: %d ключей, из них multi-gold: %d",
             len(gold_by_key), n_multi)

    # дедуп списка моделей, сохраняя порядок
    seen, unique_files = set(), []
    for f in MODEL_FILES:
        if f not in seen:
            seen.add(f)
            unique_files.append(f)

    # пропускаем отсутствующие файлы с предупреждением (не падаем)
    results: list[dict] = []
    for path in unique_files:
        if not Path(path).is_file():
            log.warning("Не найден %s — пропускаю (сгенерируйте scores-файл)", path)
            continue
        log.info("Обрабатываю: %s", path)
        r = compare_one(path, gold_by_key)
        print_summary(r)
        results.append(r)

    print_side_by_side(results)

    if results:
        write_summary(results, SUMMARY_PATH)
        print()
        print(f"Сводка: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
