"""Значения слов и функции сравнения толкований."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class SenseData:
    sense_id: int | str
    word: str
    gloss: str
    examples: list[str] = field(default_factory=list)
    pos: str | None = None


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


def pos_compatible(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return True
    return a == b


def gloss_match(a: str, b: str) -> bool:
    if not a or not b:
        return False
    return " ".join(str(a).split()) == " ".join(str(b).split())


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
