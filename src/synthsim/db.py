"""Database wiring: SQLAlchemy engine, sessions, and schema initialisation.

Defaults to local SQLite (``sqlite:///synthsim.db``) so experiments and tests
run with zero external database infrastructure. Any SQLAlchemy-compatible URL
may be passed via ``DATABASE_URL``.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from . import config as config_module
from .models import Base

log = logging.getLogger(__name__)

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def make_engine(database_url: str, echo: bool = False) -> Engine:
    """Build a SQLAlchemy engine with safe backend-specific defaults."""
    if database_url.startswith("sqlite"):
        engine = create_engine(
            database_url,
            echo=echo,
            future=True,
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - driver hook
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA journal_mode=WAL")
            cur.close()

        return engine

    return create_engine(
        database_url,
        echo=echo,
        future=True,
        pool_pre_ping=True,
    )


def init_engine(database_url: str | None = None, echo: bool | None = None) -> Engine:
    """Initialise the process-wide SQLAlchemy engine."""
    global _engine, _SessionLocal
    settings = config_module.get_settings()
    url = database_url or settings.database_url
    _engine = make_engine(url, echo if echo is not None else settings.sql_echo)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    log.info("database engine initialised (%s)", url.split(":", 1)[0])
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        return init_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    if _SessionLocal is None:
        init_engine()
    if _SessionLocal is None:  # pragma: no cover
        raise RuntimeError("session factory is unavailable after init_engine()")
    return _SessionLocal


def create_all(engine: Engine | None = None) -> None:
    """Create all research ORM tables if they do not exist."""
    Base.metadata.create_all(bind=engine or get_engine())


def drop_all(engine: Engine | None = None) -> None:
    """Drop all research ORM tables."""
    Base.metadata.drop_all(bind=engine or get_engine())


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional session scope for CLI commands, scripts, and tests."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_engine() -> None:
    """Testing hook: dispose and drop the cached engine."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
