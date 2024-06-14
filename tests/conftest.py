"""Shared pytest fixtures.

The suite runs against PostgreSQL when one is reachable and falls back to in-memory
SQLite otherwise, so ``pytest`` works on a laptop with nothing installed while CI still
exercises the real database. Postgres-specific behaviour is marked and skipped on the
fallback rather than silently passing against a different engine.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from marketdata.api.main import create_app
from marketdata.core.config import Settings, get_settings
from marketdata.db.models import Base, Instrument
from marketdata.db.session import get_session, override_sessionmaker
from marketdata.ingest.scraper import MarketDataScraper, SyntheticFetcher

POSTGRES_URL = os.environ.get(
    "MARKETDATA_TEST_DATABASE_URL",
    "postgresql+asyncpg://marketdata:marketdata@127.0.0.1:5432/marketdata_test",
)
SQLITE_URL = "sqlite+aiosqlite:///:memory:"


def _postgres_available() -> bool:
    """Probe the test database once, in its own event loop."""

    async def probe() -> bool:
        engine = create_async_engine(POSTGRES_URL)
        try:
            async with engine.connect():
                return True
        except Exception:
            return False
        finally:
            await engine.dispose()

    try:
        return asyncio.run(probe())
    except Exception:
        return False


HAS_POSTGRES = _postgres_available()
DATABASE_URL = POSTGRES_URL if HAS_POSTGRES else SQLITE_URL

requires_postgres = pytest.mark.skipif(
    not HAS_POSTGRES, reason="PostgreSQL test database is not reachable"
)


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


@pytest_asyncio.fixture
async def engine() -> AsyncIterator:
    """A fresh schema per test.

    Dropping and recreating rather than truncating keeps tests independent of each
    other's constraint state, and means a migration mistake cannot leave a stale column
    behind between tests.
    """
    from marketdata.db.session import create_engine_from_settings

    settings = Settings(database_url=DATABASE_URL)
    eng = create_engine_from_settings(settings)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield eng
    finally:
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await eng.dispose()


@pytest_asyncio.fixture
async def session_factory(engine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)


@pytest_asyncio.fixture
async def session(session_factory) -> AsyncIterator[AsyncSession]:
    async with session_factory() as s:
        yield s


@pytest.fixture
def synthetic_fetcher() -> SyntheticFetcher:
    return SyntheticFetcher(days=90)


@pytest.fixture
def scraper(synthetic_fetcher: SyntheticFetcher) -> MarketDataScraper:
    """A scraper with the rate limit wound right up.

    The limiter itself is tested directly elsewhere; throttling every test that merely
    needs data would add real seconds to the suite for no coverage.
    """
    return MarketDataScraper(
        fetcher=synthetic_fetcher, max_workers=4, requests_per_second=1_000.0, attempts=2
    )


@pytest_asyncio.fixture
async def client(session_factory, scraper) -> AsyncIterator[AsyncClient]:
    """HTTP client wired to the app with the test database injected.

    ``dependency_overrides`` replaces the session dependency so requests hit the test
    schema, and the scraper is placed on ``app.state`` directly — the lifespan hook is
    bypassed, so nothing reaches for the real network or the production database.
    """
    get_settings.cache_clear()
    app = create_app(Settings(database_url=DATABASE_URL))
    app.state.scraper = scraper
    app.state.rate_buckets = None  # disable API throttling inside tests

    async def override_get_session() -> AsyncIterator[AsyncSession]:
        async with session_factory() as s:
            yield s

    app.dependency_overrides[get_session] = override_get_session
    override_sessionmaker(session_factory)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.clear()
    override_sessionmaker(None)
    get_settings.cache_clear()


def make_bars(
    instrument_id: int,
    *,
    count: int = 100,
    start: datetime | None = None,
    seed: int = 42,
    start_price: float = 100.0,
) -> list[dict]:
    """Deterministic OHLCV rows for tests.

    Seeded so assertions on computed statistics are stable across runs; a random walk
    with a fresh seed each time would make any numeric assertion flaky.
    """
    rng = np.random.default_rng(seed)
    start = start or datetime(2024, 1, 1, tzinfo=UTC)
    prices = start_price * np.exp(np.cumsum(rng.normal(0.0005, 0.012, count)))

    rows = []
    for i, price in enumerate(prices):
        close = round(float(price), 4)
        rows.append(
            {
                "instrument_id": instrument_id,
                "ts": start + timedelta(days=i),
                "open": Decimal(str(round(close * 0.999, 4))),
                "high": Decimal(str(round(close * 1.01, 4))),
                "low": Decimal(str(round(close * 0.99, 4))),
                "close": Decimal(str(close)),
                "volume": int(1_000_000 + i * 137),
                "source": "test",
            }
        )
    return rows


@pytest_asyncio.fixture
async def seeded_instrument(session: AsyncSession) -> Instrument:
    """An instrument with 200 bars already stored."""
    from marketdata.db.repository import PriceRepository

    instrument = Instrument(symbol="TEST", name="Test Corp", exchange="XTST")
    session.add(instrument)
    await session.flush()
    await PriceRepository(session).bulk_upsert(make_bars(instrument.id, count=200))
    await session.commit()
    return instrument
