"""Data access layer.

Queries live here rather than in the endpoints, so the API layer stays thin and the SQL
is testable without an HTTP client.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterable, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from marketdata.db.models import Instrument, PriceBar, ScrapeRun

logger = logging.getLogger(__name__)

# Postgres caps a statement at 65535 bound parameters. With 8 columns per bar that is
# ~8000 rows; 1000 leaves generous headroom and keeps each statement's memory bounded.
UPSERT_CHUNK_SIZE = 1_000


class InstrumentRepository:
    """Reads and writes for :class:`~marketdata.db.models.Instrument`."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_symbol(self, symbol: str) -> Instrument | None:
        result = await self.session.execute(
            select(Instrument).where(Instrument.symbol == symbol.upper())
        )
        return result.scalar_one_or_none()

    async def get_by_id(self, instrument_id: int) -> Instrument | None:
        return await self.session.get(Instrument, instrument_id)

    async def list_all(
        self, *, active_only: bool = True, limit: int = 100, offset: int = 0
    ) -> Sequence[Instrument]:
        stmt = select(Instrument).order_by(Instrument.symbol).limit(limit).offset(offset)
        if active_only:
            stmt = stmt.where(Instrument.is_active.is_(True))
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def count(self, *, active_only: bool = True) -> int:
        stmt = select(func.count()).select_from(Instrument)
        if active_only:
            stmt = stmt.where(Instrument.is_active.is_(True))
        return int((await self.session.execute(stmt)).scalar_one())

    async def create(self, **fields: Any) -> Instrument:
        fields["symbol"] = str(fields["symbol"]).upper()
        instrument = Instrument(**fields)
        self.session.add(instrument)
        await self.session.flush()
        return instrument

    async def get_or_create(self, symbol: str, **defaults: Any) -> tuple[Instrument, bool]:
        """Fetch by symbol, inserting if absent.

        Still racy under concurrency — two workers can both miss and both insert. The
        unique constraint on ``symbol`` is what actually guarantees correctness; this is
        the fast path, and the constraint is the backstop.
        """
        existing = await self.get_by_symbol(symbol)
        if existing is not None:
            return existing, False
        return await self.create(symbol=symbol, **defaults), True


class PriceRepository:
    """Reads and writes for :class:`~marketdata.db.models.PriceBar`."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    @property
    def _is_postgres(self) -> bool:
        return self.session.bind.dialect.name == "postgresql"  # type: ignore[union-attr]

    async def bulk_upsert(self, rows: Iterable[dict[str, Any]]) -> int:
        """Insert bars, updating any that already exist.

        Uses ``INSERT ... ON CONFLICT DO UPDATE`` — one round trip per chunk, executed
        by the database. The ORM alternative (select each bar, compare, update) is one
        round trip per row and is orders of magnitude slower on a real dataset.

        Idempotent by construction: re-running the same scrape overwrites rather than
        duplicating, which is what makes retrying a failed ingestion safe.

        Postgres and SQLite spell the conflict clause differently, hence the dialect
        branch; SQLite support exists so the test suite can run without a server.
        """
        rows = list(rows)
        if not rows:
            return 0

        insert_stmt = pg_insert if self._is_postgres else sqlite_insert
        written = 0

        for start in range(0, len(rows), UPSERT_CHUNK_SIZE):
            chunk = rows[start : start + UPSERT_CHUNK_SIZE]
            stmt = insert_stmt(PriceBar).values(chunk)
            stmt = stmt.on_conflict_do_update(
                index_elements=["instrument_id", "ts"],
                set_={
                    "open": stmt.excluded.open,
                    "high": stmt.excluded.high,
                    "low": stmt.excluded.low,
                    "close": stmt.excluded.close,
                    "volume": stmt.excluded.volume,
                    "source": stmt.excluded.source,
                },
            )
            await self.session.execute(stmt)
            written += len(chunk)

        logger.debug("upserted %d price bars", written)
        return written

    async def get_bars(
        self,
        instrument_id: int,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
        ascending: bool = True,
    ) -> Sequence[PriceBar]:
        stmt = select(PriceBar).where(PriceBar.instrument_id == instrument_id)
        if start is not None:
            stmt = stmt.where(PriceBar.ts >= start)
        if end is not None:
            stmt = stmt.where(PriceBar.ts <= end)
        stmt = stmt.order_by(PriceBar.ts.asc() if ascending else PriceBar.ts.desc())
        if limit is not None:
            stmt = stmt.limit(limit)
        return (await self.session.execute(stmt)).scalars().all()

    async def stream_bars(
        self,
        instrument_id: int,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        chunk_size: int = 1_000,
    ) -> AsyncIterator[Sequence[PriceBar]]:
        """Yield bars in chunks without loading the whole result set.

        ``stream_results`` puts a server-side cursor behind the query, so memory stays
        flat whether the range covers a thousand bars or ten million. This is what the
        streaming endpoints sit on top of; without it, exporting a large date range
        would materialise every row in the worker process first.
        """
        stmt = select(PriceBar).where(PriceBar.instrument_id == instrument_id)
        if start is not None:
            stmt = stmt.where(PriceBar.ts >= start)
        if end is not None:
            stmt = stmt.where(PriceBar.ts <= end)
        stmt = stmt.order_by(PriceBar.ts.asc()).execution_options(
            stream_results=True, yield_per=chunk_size
        )

        result = await self.session.stream(stmt)
        async for partition in result.scalars().partitions(chunk_size):
            yield partition

    async def latest_bar(self, instrument_id: int) -> PriceBar | None:
        stmt = (
            select(PriceBar)
            .where(PriceBar.instrument_id == instrument_id)
            .order_by(PriceBar.ts.desc())
            .limit(1)
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def count_bars(self, instrument_id: int) -> int:
        stmt = (
            select(func.count())
            .select_from(PriceBar)
            .where(PriceBar.instrument_id == instrument_id)
        )
        return int((await self.session.execute(stmt)).scalar_one())

    async def date_range(self, instrument_id: int) -> tuple[datetime | None, datetime | None]:
        stmt = select(func.min(PriceBar.ts), func.max(PriceBar.ts)).where(
            PriceBar.instrument_id == instrument_id
        )
        first, last = (await self.session.execute(stmt)).one()
        return first, last

    async def delete_range(
        self, instrument_id: int, *, start: datetime, end: datetime
    ) -> int:
        result = await self.session.execute(
            delete(PriceBar).where(
                PriceBar.instrument_id == instrument_id,
                PriceBar.ts >= start,
                PriceBar.ts <= end,
            )
        )
        return int(result.rowcount or 0)

    async def summary_by_symbol(self, symbols: Sequence[str]) -> list[dict[str, Any]]:
        """Aggregate per symbol in one query.

        Deliberately a single grouped query rather than a loop of per-symbol queries:
        the loop is the N+1 pattern, and it is the most common performance bug in an
        ORM-backed service.
        """
        stmt = (
            select(
                Instrument.symbol,
                func.count(PriceBar.id).label("bar_count"),
                func.min(PriceBar.ts).label("first_ts"),
                func.max(PriceBar.ts).label("last_ts"),
                func.avg(PriceBar.close).label("avg_close"),
                func.sum(PriceBar.volume).label("total_volume"),
            )
            .join(PriceBar, PriceBar.instrument_id == Instrument.id)
            .where(Instrument.symbol.in_([s.upper() for s in symbols]))
            .group_by(Instrument.symbol)
            .order_by(Instrument.symbol)
        )
        rows = (await self.session.execute(stmt)).all()
        return [
            {
                "symbol": row.symbol,
                "bar_count": row.bar_count,
                "first_ts": row.first_ts,
                "last_ts": row.last_ts,
                "avg_close": Decimal(str(row.avg_close)) if row.avg_close is not None else None,
                "total_volume": int(row.total_volume or 0),
            }
            for row in rows
        ]


class ScrapeRunRepository:
    """Audit trail for ingestion runs."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def start(self, source: str, symbols_requested: int) -> ScrapeRun:
        run = ScrapeRun(source=source, symbols_requested=symbols_requested, status="running")
        self.session.add(run)
        await self.session.flush()
        return run

    async def finish(
        self,
        run: ScrapeRun,
        *,
        status: str,
        symbols_succeeded: int = 0,
        bars_written: int = 0,
        error: str | None = None,
    ) -> ScrapeRun:
        from marketdata.db.models import utcnow

        run.finished_at = utcnow()
        run.status = status
        run.symbols_succeeded = symbols_succeeded
        run.bars_written = bars_written
        run.error = error[:1024] if error else None
        await self.session.flush()
        return run

    async def recent(self, limit: int = 20) -> Sequence[ScrapeRun]:
        stmt = select(ScrapeRun).order_by(ScrapeRun.started_at.desc()).limit(limit)
        return (await self.session.execute(stmt)).scalars().all()


__all__ = ["UPSERT_CHUNK_SIZE", "InstrumentRepository", "PriceRepository", "ScrapeRunRepository"]
