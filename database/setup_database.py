"""Создание и удаление таблиц в настроенной базе данных."""

from database.connection import engine
from database.database_models import Base


def init_db() -> None:
    """Создать таблицы, которых ещё нет."""
    Base.metadata.create_all(bind=engine)


def drop_db() -> None:
    """Удалить таблицы словаря."""
    Base.metadata.drop_all(bind=engine)
