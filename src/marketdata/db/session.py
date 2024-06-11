"""Async engine and session management.

One engine per process, created lazily and disposed on shutdown. The engine owns the
connection pool, so constructing a second one silently doubles the number of Postgres
backends the service holds — a common and expensive mistake.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool, StaticPool

from marketdata.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None


def create_engine_from_settings(settings: Settings) -> AsyncEngine:
    """Build the async engine with pool settings appropriate to the backend."""
    kwargs: dict[str, object] = {"echo": settings.db_echo, "future": True}

    if settings.is_sqlite:
        if ":memory:" in settings.database_url:
            # An in-memory SQLite database lives inside a single connection, so every
            # session must share one. StaticPool does that; the default pool would give
            # each session its own empty database and the tests would be nonsense.
            kwargs["poolclass"] = StaticPool
            kwargs["connect_args"] = {"check_same_thread": False}
        else:
            kwargs["poolclass"] = NullPool
    else:
        kwargs.update(
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            # Recycle below any upstream idle timeout (pgbouncer, cloud proxies) so the
            # pool never hands out a connection the server has already closed.
            pool_recycle=1800,
            # Cheap liveness check on checkout; without it the first query after an
            # upstream restart fails instead of transparently reconnecting.
            pool_pre_ping=True,
        )

    return create_async_engine(settings.database_url, **kwargs)


def get_engine() -> AsyncEngine:
    """Return the process-wide engine, creating it on first use."""
    global _engine
    if _engine is None:
        _engine = create_engine_from_settings(get_settings())
        logger.info("database engine created")
    return _engine


def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Return the process-wide session factory."""
    global _sessionmaker
    if _sessionmaker is None:
        _sessionmaker = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            # Objects stay usable after commit. With the default True, every attribute
            # access after a commit triggers a refresh — which in async code means IO
            # from attribute access, and a MissingGreenlet error.
            expire_on_commit=False,
            autoflush=False,
        )
    return _sessionmaker


async def dispose_engine() -> None:
    """Close every pooled connection. Called from the app's shutdown hook."""
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
        logger.info("database engine disposed")
    _engine = None
    _sessionmaker = None


def override_sessionmaker(factory: async_sessionmaker[AsyncSession] | None) -> None:
    """Swap the session factory. Used by the test suite."""
    global _sessionmaker
    _sessionmaker = factory


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Transactional scope: commit on success, roll back on any exception.

    The rollback is not optional. A session left dirty after an error returns to the
    pool in a broken transaction state, and the *next* unrelated request inherits it —
    a bug that presents as random failures elsewhere in the service.
    """
    factory = get_sessionmaker()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding a request-scoped session.

    Read endpoints get a session without an implicit commit; write endpoints commit
    explicitly. That keeps transaction boundaries visible in the endpoint rather than
    hidden in a dependency.
    """
    factory = get_sessionmaker()
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


__all__ = [
    "create_engine_from_settings",
    "dispose_engine",
    "get_engine",
    "get_session",
    "get_sessionmaker",
    "override_sessionmaker",
    "session_scope",
]
