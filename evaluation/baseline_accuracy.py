#!/usr/bin/env python3
"""
Подсчёт точности baseline для данных вида:
    слово;значение_слова;синоним;значение_синонима
(разделитель — точка с запятой, без заголовка или с заголовком).

Логика оценки:
  1. Строка gold считается верной, если такая же строка есть в baseline
     (по умолчанию сравниваются все 4 поля; можно задать subset через --columns).
  2. Синонимы группируются по полю «синоним» (3-я колонка).
  3. Синоним считается распознанным, если в его группе есть ХОТЯ БЫ ОДНА
     верная строка gold.
  4. Точность = (число распознанных синонимов) / (общее число синонимов в gold).

Дополнительно выводится доля верных строк (match / всего строк gold).
"""
import argparse
import csv
import sys
from collections import defaultdict

GOLD_DEFAULT = "data/gold.csv"
BASE_DEFAULT = "results/file_store/baseline_first_sense_result.csv"

# Названия колонок по формату: слово;значение_слова;синоним;значение_синонима
FIELDS = ["word", "word_sense", "synonym", "synonym_sense"]
SYN_FIELD = "synonym"  # поле группировки


def norm(value: str) -> str:
    """Нормализация значения: срез пробелов по краям, нижний регистр."""
    return (value or "").strip().lower()


def read_rows(path: str) -> list[dict]:
    """Читает CSV с разделителем ';' и возвращает список словарей
    {word, word_sense, synonym, synonym_sense}."""
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter=";")
        for i, row in enumerate(reader):
            if not row or all(not cell.strip() for cell in row):
                continue  # пустые строки
            # пропуск заголовка: первая строка, содержащая служебные слова
            if i == 0 and any(
                norm(c) in ("слово", "word", "синоним", "synonym",
                            "значение_слова", "значение_синонима")
                for c in row
            ):
                continue
            # если строка ровно из 4 полей — берём как есть
            if len(row) != len(FIELDS):
                print(f"ПРЕДУПРЕЖДЕНИЕ: {path}: строка с {len(row)} полями "
                      f"(ожидалось {len(FIELDS)}): {row} — пропущена",
                      file=sys.stderr)
                continue
            rows.append({f: norm(v) for f, v in zip(FIELDS, row)})
    return rows


def row_key(row: dict, columns: list[str]) -> str:
    return "|".join(row.get(c, "") for c in columns)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Точность baseline: синоним верен, если хотя бы одна "
                    "его строка из gold есть в baseline")
    ap.add_argument("--gold", default=GOLD_DEFAULT, help="путь к gold.csv")
    ap.add_argument("--baseline", default=BASE_DEFAULT,
                    help="путь к baseline-файлу")
    ap.add_argument("--columns", default="word,word_sense,synonym,synonym_sense",
                    help="через запятую поля, по которым строка gold "
                         "считается совпавшей (по умолчанию все 4)")
    ap.add_argument("--show-missed", action="store_true",
                    help="показать синонимы, у которых нет ни одного совпадения")
    args = ap.parse_args()

    gold_rows = read_rows(args.gold)
    base_rows = read_rows(args.baseline)

    columns = [c.strip() for c in args.columns.split(",") if c.strip()]
    for c in columns:
        if c not in FIELDS:
            ap.error(f"Неизвестная колонка '{c}'. Доступны: {', '.join(FIELDS)}")

    # 1. Совпадение строк: строка gold верна, если её ключ есть в baseline
    base_keys = {row_key(r, columns) for r in base_rows}
    for r in gold_rows:
        r["_match"] = row_key(r, columns) in base_keys

    # 2-3. Группировка по синониму: верен, если есть >=1 совпавшая строка
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in gold_rows:
        groups[r[SYN_FIELD]].append(r)

    total_rows = len(gold_rows)
    matched_rows = sum(1 for r in gold_rows if r["_match"])
    total_syns = len(groups)
    hit_syns = sum(1 for g in groups.values() if any(r["_match"] for r in g))

    row_pct = (matched_rows / total_rows * 100) if total_rows else 0.0
    syn_pct = (hit_syns / total_syns * 100) if total_syns else 0.0

    print(f"Файл gold:      {args.gold}")
    print(f"Файл baseline:  {args.baseline}")
    print(f"Критерий совпадения строки: {', '.join(columns)}")
    print("-" * 50)
    print(f"Строк в gold:                 {total_rows}")
    print(f"Верных строк (есть в baseline): {matched_rows} "
          f"({row_pct:.2f}% строк)")
    print("-" * 50)
    print(f"Уникальных синонимов в gold:  {total_syns}")
    print(f"Синонимов с >=1 верной строкой: {hit_syns}")
    print(f"ТОЧНОСТЬ BASELINE: {hit_syns}/{total_syns} = {syn_pct:.2f}%")

    if args.show_missed:
        missed = sorted(s for s, g in groups.items()
                        if not any(r["_match"] for r in g))
        if missed:
            print(f"\nСинонимы без единого совпадения ({len(missed)}):")
            for s in missed:
                print(f"  {s}")
        else:
            print("\nВсе синонимы имеют хотя бы одно совпадение.")


if __name__ == "__main__":
    main()