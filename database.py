"""
database.py — Настройка подключения к локальной БД SQLite через SQLAlchemy.

Предоставляет:
  - engine: движок SQLAlchemy для файла guitar_kb.db
  - SessionLocal: фабрика сессий (autocommit=False, autoflush=False)
  - Base: декларативная база для ORM-моделей
  - init_db(): функция создания всех таблиц в БД 
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///guitar_kb.db"

engine = create_engine(
    DATABASE_URL,
    echo=False,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
)

Base = declarative_base()


def init_db() -> None:
    """Создаёт все таблицы, описанные в ORM-моделях."""
    from models import (  # noqa: F401 — импорт нужен для регистрации моделей
        GuitarClass,
        PossibleValue,
        Property,
        PropertyForGuitar,
        ValueForGuitar,
    )
    Base.metadata.create_all(bind=engine)


def get_session():
    """Контекстный менеджер для получения сессии БД."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
