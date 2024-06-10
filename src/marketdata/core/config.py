"""Application configuration.

Settings come from the environment (or a ``.env`` file) rather than module-level
constants, so the same image runs in every environment and secrets never enter the
repository.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, validated at startup rather than at first use.

    Failing fast on a malformed database URL at import time is far kinder than
    discovering it inside the first request that happens to touch the database.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="MARKETDATA_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="postgresql+asyncpg://marketdata:marketdata@127.0.0.1:5432/marketdata",
        description="SQLAlchemy async URL. Must use an async driver.",
    )

    # Pool sizing is deliberately explicit. The default of 5 is almost always wrong:
    # too small and requests queue behind connections, too large and Postgres runs out
    # of backends (each one is a process, not a thread).
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=5, ge=0, le=100)
    db_echo: bool = False

    scraper_max_workers: int = Field(default=8, ge=1, le=64)
    scraper_timeout_seconds: float = Field(default=10.0, gt=0)
    scraper_requests_per_second: float = Field(default=5.0, gt=0)
    scraper_user_agent: str = "market-data-platform/1.0 (+https://example.invalid/bot)"

    cache_ttl_seconds: float = Field(default=30.0, gt=0)
    api_rate_limit_per_minute: int = Field(default=120, ge=1)

    stream_chunk_size: int = Field(default=1_000, ge=1)

    @field_validator("database_url")
    @classmethod
    def _require_async_driver(cls, value: str) -> str:
        """Reject a sync driver early.

        ``postgresql://`` silently selects psycopg2, which blocks the event loop on
        every query. The symptom is a service that works fine under test and collapses
        under concurrency, so it is worth catching here.
        """
        if value.startswith("sqlite") and "+aiosqlite" not in value:
            raise ValueError("sqlite URLs must use the aiosqlite driver: sqlite+aiosqlite://")
        if value.startswith("postgresql") and "+asyncpg" not in value:
            raise ValueError(
                "postgresql URLs must use the asyncpg driver: postgresql+asyncpg://"
            )
        return value

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def sync_database_url(self) -> str:
        """Synchronous URL for Alembic, which does not drive migrations through asyncio.

        asyncpg has no sync mode, so the Postgres URL is rewritten to psycopg (v3).
        Deriving it from the same setting means there is one database URL in the system,
        not two that can disagree.
        """
        if self.database_url.startswith("postgresql"):
            return self.database_url.replace("+asyncpg", "+psycopg")
        return self.database_url.replace("+aiosqlite", "")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor so configuration is parsed once per process.

    Cached rather than a module-level singleton so tests can clear it:
    ``get_settings.cache_clear()``.
    """
    return Settings()
