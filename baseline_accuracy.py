"""
Сравнение двух CSV: сколько строк из gold.csv совпадает со строками
baseline_first_sense_result.csv.

Режимы сравнения:
  * по умолчанию — строки сравниваются целиком (после нормализации
    пробелов), порядок строк не важен;
  * --columns col1,col2 — сравнивать только по указанным колонкам
    (например, слово и sense_id), имена берутся из заголовка gold.csv;
  * --positional — построчное сравнение (i-я строка gold с i-й строкой
    baseline), порядок важен.

Вывод: число строк в gold / число совпадений / процент.
"""
import argparse
import csv

GOLD_DEFAULT = "gold.csv"
BASE_DEFAULT = "file_store/baseline_first_sense_result.csv"


def norm(value: str) -> str:
    """Нормализация значения: срез пробелов, унификация регистра."""
    return " ".join((value or "").split()).lower()


def read_rows(path: str) -> tuple[list[str], list[dict]]:
    """Читает CSV: возвращает список «сырых» строк (для позиционного
    сравнения) и список словарей {колонка: значение}."""
    raw_rows: list[str] = []
    dict_rows: list[dict] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if not row or all(not cell.strip() for cell in row):
                continue  # пропускаем пустые строки
            raw_rows.append(norm(",".join(row)))
            dict_rows.append(
                {header[i]: row[i] if i < len(row) else "" for i in range(len(header or []))}
            )
    return raw_rows, dict_rows


def keys_of(dict_rows: list[dict], columns: list[str]) -> list[str]:
    out = []
    for row in dict_rows:
        out.append(norm("|".join(row.get(c, "") for c in columns)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Сравнение строк двух CSV-файлов")
    ap.add_argument("--gold", default=GOLD_DEFAULT, help="путь к gold.csv")
    ap.add_argument("--baseline", default=BASE_DEFAULT, help="путь к baseline-файлу")
    ap.add_argument("--columns", default="",
                    help="через запятую имена колонок для сравнения (по заголовку)")
    ap.add_argument("--positional", action="store_true",
                    help="сравнивать построчно (порядок строк важен)")
    args = ap.parse_args()

    gold_raw, gold_dict = read_rows(args.gold)
    base_raw, base_dict = read_rows(args.baseline)

    columns = [c.strip() for c in args.columns.split(",") if c.strip()]

    if args.positional:
        n = min(len(gold_raw), len(base_raw))
        matches = sum(1 for i in range(n) if gold_raw[i] == base_raw[i])
        mode = "построчное сравнение (порядок важен)"
    elif columns:
        gold_keys = keys_of(gold_dict, columns)
        base_keys = set(keys_of(base_dict, columns))
        matches = sum(1 for k in gold_keys if k in base_keys)
        mode = f"сравнение по колонкам: {', '.join(columns)}"
    else:
        base_set = set(base_raw)
        matches = sum(1 for line in gold_raw if line in base_set)
        mode = "полное совпадение строки, порядок не важен"

    total = len(gold_raw)
    pct = (matches / total * 100) if total else 0.0

    print(f"Файл gold:      {args.gold}")
    print(f"Файл baseline:  {args.baseline}")
    print(f"Режим:          {mode}")
    print("-" * 40)
    print(f"Строк в gold:        {total}")
    print(f"Совпадающих строк:   {matches}")
    print(f"Процент совпадений:  {pct:.2f}%")


if __name__ == "__main__":
    main()