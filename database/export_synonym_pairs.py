#!/usr/bin/env python3
"""Дополняет исходные CSV парами из локального словаря SQLite."""

import argparse
import csv
import sqlite3
from contextlib import closing
from pathlib import Path


LOOP_HEADER = ("слово", "значение_слова", "синоним", "значение_синонима")
SAME_DEF_HEADER = ("слово", "синоним", "общее_значение")

# Обходим связи от синонима к значениям, используя индексы SQLite.
LINKED_SENSES = """
    FROM synonym AS link
    CROSS JOIN sense AS source_sense ON source_sense.id = link.sense_id
    CROSS JOIN word AS source_word ON source_word.id = source_sense.word_id
    CROSS JOIN word AS target_word
        ON target_word.title = link.synonym AND target_word.lang = source_word.lang
    CROSS JOIN sense AS target_sense ON target_sense.word_id = target_word.id
"""

LOOP_QUERY = f"""
    SELECT DISTINCT source_word.title, source_sense.definition,
                    target_word.title, target_sense.definition
    {LINKED_SENSES}
    WHERE EXISTS (
        SELECT 1
        FROM synonym AS reverse_link
        WHERE reverse_link.sense_id = target_sense.id
          AND reverse_link.synonym = source_word.title
    )
    ORDER BY 1, 2, 3, 4
"""

SAME_DEF_QUERY = f"""
    SELECT DISTINCT source_word.title, target_word.title, source_sense.definition
    {LINKED_SENSES}
    WHERE source_sense.definition = target_sense.definition
    ORDER BY 1, 2, 3
"""


def load_seed_rows(path: Path, header: tuple[str, ...]) -> list[tuple[str, ...]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, delimiter=";")
        if tuple(next(reader, ())) != header:
            raise ValueError(f"{path}: неожиданные названия столбцов")

        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path}:{reader.line_num}: ожидалось {len(header)} столбца")
            rows.append(tuple(row))
        return rows


def export_queries(db: sqlite3.Connection, seed_dir: Path, output_dir: Path) -> None:
    exports = (
        ("syn_loop.csv", LOOP_HEADER, LOOP_QUERY),
        ("syn_same_def.csv", SAME_DEF_HEADER, SAME_DEF_QUERY),
    )
    if seed_dir.resolve() == output_dir.resolve():
        raise ValueError("Укажите отдельную папку для результатов")

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, header, query in exports:
        seed_path = seed_dir / name
        output_path = output_dir / name
        original = load_seed_rows(seed_path, header)
        original_keys = set(original)
        additional = [row for row in db.execute(query) if row not in original_keys]

        if output_path.exists() and output_path.samefile(seed_path):
            raise ValueError(f"{output_path}: файл результатов совпадает с исходным CSV")
        with output_path.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination, delimiter=";")
            writer.writerow(header)
            writer.writerows(original)
            writer.writerows(additional)
        print(f"{output_path}: {len(original)} исходных + {len(additional)} новых")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("app.db"))
    parser.add_argument("--seed-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/synonym_exports"))
    args = parser.parse_args()

    database_uri = args.db.resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(database_uri, uri=True)) as db:
            export_queries(db, args.seed_dir, args.output_dir)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
