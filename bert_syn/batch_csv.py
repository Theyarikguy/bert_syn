"""Чтение входных пар и запись результатов пакетного запуска."""

import csv
import logging
from pathlib import Path
from typing import TypedDict

log = logging.getLogger("bert_syn")


class InputRow(TypedDict):
    line_no: int
    word: str
    word_gloss: str
    synonym: str
    synonym_gloss: str
    skip: bool


def read_rows(path: str) -> list[InputRow]:
    rows: list[InputRow] = []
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
            word, word_gloss, synonym, synonym_gloss = [part.strip() for part in parts]
            if not word or not synonym:
                log.warning("line %d: empty word/synonym, skip", line_no)
                continue
            rows.append({
                "line_no": line_no,
                "word": word,
                "word_gloss": word_gloss,
                "synonym": synonym,
                "synonym_gloss": synonym_gloss,
                "skip": synonym_gloss == "?",
            })
    return rows


RESULT_HEADER = ["слово", "значение_слова", "синоним", "значение_синонима"]
SCORES_HEADER = RESULT_HEADER + ["оценка"]


def write_csv(path: str, header: list[str], rows: list[list]) -> None:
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
