"""Запросы значений и синонимов для пайплайнов сопоставления."""

from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from bert_syn.senses import SenseData
from database.database_models import Sense, Synonym, Word


class SenseRepository:
    """
    Репозиторий над Word/Sense/Synonym.
    Внутри кэширует результаты get_senses/get_synonyms,
    чтобы не ходить в БД повторно для одного и того же слова.
    """

    def __init__(self, session: Session, lang: Optional[str] = 'ru'):
        self._session = session
        self._lang = lang
        self._sense_cache: dict[str, list[SenseData]] = {}
        self._synonym_cache: dict[int, list[str]] = {}

    def get_senses(self, word: str) -> list[SenseData]:
        """Все значения, у которых Word.title == word."""
        if word in self._sense_cache:
            return self._sense_cache[word]

        stmt = (
            select(Sense.id, Word.title, Word.pos, Sense.definition)
            .join(Word, Word.id == Sense.word_id)
            .where(Word.title == word)
            .order_by(Sense.id)
        )
        if self._lang is not None:
            stmt = stmt.where(Word.lang == self._lang)

        rows = self._session.execute(stmt).all()
        result = [
            SenseData(
                sense_id=sense_id,
                word=title,
                gloss=(definition or '').strip(),
                examples=[],
                pos=(pos.lower() if pos else None),
            )
            for sense_id, title, pos, definition in rows
        ]
        self._sense_cache[word] = result
        return result

    def get_synonyms(self, word: str, sense: SenseData) -> list[str]:
        """Синонимы, привязанные к данному sense_id."""
        if sense.sense_id in self._synonym_cache:
            return self._synonym_cache[sense.sense_id]

        stmt = (
            select(Synonym.synonym)
            .where(Synonym.sense_id == sense.sense_id)
            .distinct()
        )
        rows = self._session.scalars(stmt).all()
        result = [s for s in rows if s]
        self._synonym_cache[sense.sense_id] = result
        return result
