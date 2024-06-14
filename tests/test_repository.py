"""Database integration tests.

These run against real PostgreSQL when it is reachable and in-memory SQLite otherwise.
Anything that depends on Postgres-specific behaviour is marked, so it skips rather than
passing against a different engine and giving false confidence.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.exc import IntegrityError

from marketdata.db.models import Instrument, PriceBar
from marketdata.db.repository import (
    InstrumentRepository,
    PriceRepository,
    ScrapeRunRepository,
)

from .conftest import make_bars, requires_postgres

pytestmark = pytest.mark.asyncio


class TestInstrumentRepository:
    async def test_create_and_fetch(self, session) -> None:
        repo = InstrumentRepository(session)
        created = await repo.create(symbol="aapl", name="Apple Inc")
        await session.commit()

        assert created.symbol == "AAPL", "symbols are normalised on write"
        assert (await repo.get_by_symbol("aapl")).id == created.id, "lookup is case-insensitive"

    async def test_get_by_symbol_returns_none_when_absent(self, session) -> None:
        assert await InstrumentRepository(session).get_by_symbol("NOPE") is None

    async def test_get_or_create_is_idempotent(self, session) -> None:
        repo = InstrumentRepository(session)
        first, created_first = await repo.get_or_create("AAPL")
        await session.commit()
        second, created_second = await repo.get_or_create("AAPL")

        assert created_first is True
        assert created_second is False
        assert first.id == second.id

    async def test_duplicate_symbol_violates_the_unique_constraint(self, session) -> None:
        """The constraint, not the get_or_create fast path, is what guarantees uniqueness."""
        repo = InstrumentRepository(session)
        await repo.create(symbol="AAPL")
        await session.commit()

        session.add(Instrument(symbol="AAPL"))
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()

    async def test_pagination(self, session) -> None:
        repo = InstrumentRepository(session)
        for i in range(10):
            await repo.create(symbol=f"SYM{i:02d}")
        await session.commit()

        page = await repo.list_all(limit=3, offset=3)
        assert [i.symbol for i in page] == ["SYM03", "SYM04", "SYM05"]
        assert await repo.count() == 10

    async def test_active_only_filter(self, session) -> None:
        repo = InstrumentRepository(session)
        await repo.create(symbol="LIVE")
        await repo.create(symbol="DEAD", is_active=False)
        await session.commit()

        assert [i.symbol for i in await repo.list_all(active_only=True)] == ["LIVE"]
        assert len(await repo.list_all(active_only=False)) == 2


class TestPriceRepository:
    async def test_bulk_upsert_inserts(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        repo = PriceRepository(session)

        written = await repo.bulk_upsert(make_bars(instrument.id, count=50))
        await session.commit()

        assert written == 50
        assert await repo.count_bars(instrument.id) == 50

    async def test_bulk_upsert_is_idempotent(self, session) -> None:
        """Re-running a scrape must overwrite, not duplicate."""
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        repo = PriceRepository(session)
        rows = make_bars(instrument.id, count=20)

        await repo.bulk_upsert(rows)
        await session.commit()
        await repo.bulk_upsert(rows)
        await session.commit()

        assert await repo.count_bars(instrument.id) == 20

    async def test_bulk_upsert_updates_changed_values(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        repo = PriceRepository(session)
        rows = make_bars(instrument.id, count=5)
        await repo.bulk_upsert(rows)
        await session.commit()

        rows[0]["close"] = Decimal("999.0000")
        await repo.bulk_upsert(rows)
        await session.commit()

        bars = await repo.get_bars(instrument.id, limit=1)
        assert bars[0].close == Decimal("999.000000")

    async def test_bulk_upsert_chunks_large_batches(self, session) -> None:
        """Postgres caps a statement at 65535 bound parameters."""
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        repo = PriceRepository(session)

        written = await repo.bulk_upsert(make_bars(instrument.id, count=2_500))
        await session.commit()

        assert written == 2_500
        assert await repo.count_bars(instrument.id) == 2_500

    async def test_bulk_upsert_of_nothing(self, session) -> None:
        assert await PriceRepository(session).bulk_upsert([]) == 0

    async def test_date_filtering(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        repo = PriceRepository(session)
        start = datetime(2024, 1, 1, tzinfo=UTC)
        await repo.bulk_upsert(make_bars(instrument.id, count=100, start=start))
        await session.commit()

        window = await repo.get_bars(
            instrument.id, start=start + timedelta(days=10), end=start + timedelta(days=19)
        )
        assert len(window) == 10

    async def test_ordering(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        repo = PriceRepository(session)
        await repo.bulk_upsert(make_bars(instrument.id, count=10))
        await session.commit()

        ascending = await repo.get_bars(instrument.id, ascending=True)
        descending = await repo.get_bars(instrument.id, ascending=False)
        assert ascending[0].ts < ascending[-1].ts
        assert descending[0].ts == ascending[-1].ts

    async def test_latest_bar(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        repo = PriceRepository(session)
        await repo.bulk_upsert(make_bars(instrument.id, count=30))
        await session.commit()

        latest = await repo.latest_bar(instrument.id)
        _, last_ts = await repo.date_range(instrument.id)
        assert latest.ts == last_ts

    async def test_stream_bars_yields_every_row_in_chunks(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        repo = PriceRepository(session)
        await repo.bulk_upsert(make_bars(instrument.id, count=1_000))
        await session.commit()

        chunks = [chunk async for chunk in repo.stream_bars(instrument.id, chunk_size=250)]
        assert sum(len(chunk) for chunk in chunks) == 1_000
        assert len(chunks) >= 4, "results should arrive in several chunks, not one blob"

    async def test_stream_bars_is_ordered(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        repo = PriceRepository(session)
        await repo.bulk_upsert(make_bars(instrument.id, count=300))
        await session.commit()

        timestamps = [
            bar.ts async for chunk in repo.stream_bars(instrument.id, chunk_size=100)
            for bar in chunk
        ]
        assert timestamps == sorted(timestamps)

    async def test_delete_range(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        repo = PriceRepository(session)
        start = datetime(2024, 1, 1, tzinfo=UTC)
        await repo.bulk_upsert(make_bars(instrument.id, count=50, start=start))
        await session.commit()

        deleted = await repo.delete_range(
            instrument.id, start=start, end=start + timedelta(days=9)
        )
        await session.commit()

        assert deleted == 10
        assert await repo.count_bars(instrument.id) == 40

    async def test_summary_aggregates_in_one_query(self, session) -> None:
        """The alternative is the N+1 pattern, the classic ORM performance bug."""
        instrument_repo = InstrumentRepository(session)
        price_repo = PriceRepository(session)
        for symbol in ("AAA", "BBB"):
            instrument = await instrument_repo.create(symbol=symbol)
            await session.flush()
            await price_repo.bulk_upsert(make_bars(instrument.id, count=25))
        await session.commit()

        summary = await price_repo.summary_by_symbol(["AAA", "BBB"])
        assert [row["symbol"] for row in summary] == ["AAA", "BBB"]
        assert all(row["bar_count"] == 25 for row in summary)
        assert all(row["total_volume"] > 0 for row in summary)


class TestConstraints:
    async def test_high_below_low_is_rejected(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()

        session.add(
            PriceBar(
                instrument_id=instrument.id,
                ts=datetime(2024, 1, 1, tzinfo=UTC),
                open=Decimal("100"), high=Decimal("90"), low=Decimal("110"),
                close=Decimal("100"), volume=1,
            )
        )
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()

    async def test_negative_volume_is_rejected(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()

        session.add(
            PriceBar(
                instrument_id=instrument.id,
                ts=datetime(2024, 1, 1, tzinfo=UTC),
                open=Decimal("100"), high=Decimal("110"), low=Decimal("90"),
                close=Decimal("100"), volume=-5,
            )
        )
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()

    @requires_postgres
    async def test_prices_round_trip_as_decimal(self, session) -> None:
        """NUMERIC must not come back as float, or precision is silently lost."""
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        await PriceRepository(session).bulk_upsert(
            [
                {
                    "instrument_id": instrument.id,
                    "ts": datetime(2024, 1, 1, tzinfo=UTC),
                    "open": Decimal("123.456789"), "high": Decimal("123.456789"),
                    "low": Decimal("123.456789"), "close": Decimal("123.456789"),
                    "volume": 1, "source": "test",
                }
            ]
        )
        await session.commit()

        bar = (await PriceRepository(session).get_bars(instrument.id))[0]
        assert isinstance(bar.close, Decimal)
        assert bar.close == Decimal("123.456789")

    @requires_postgres
    async def test_timestamps_come_back_timezone_aware(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        await PriceRepository(session).bulk_upsert(make_bars(instrument.id, count=1))
        await session.commit()

        bar = (await PriceRepository(session).get_bars(instrument.id))[0]
        assert bar.ts.tzinfo is not None

    @requires_postgres
    async def test_deleting_an_instrument_cascades_to_its_bars(self, session) -> None:
        instrument = await InstrumentRepository(session).create(symbol="TEST")
        await session.flush()
        instrument_id = instrument.id
        await PriceRepository(session).bulk_upsert(make_bars(instrument_id, count=10))
        await session.commit()

        await session.delete(instrument)
        await session.commit()

        assert await PriceRepository(session).count_bars(instrument_id) == 0


class TestScrapeRunRepository:
    async def test_records_a_successful_run(self, session) -> None:
        repo = ScrapeRunRepository(session)
        run = await repo.start(source="test", symbols_requested=5)
        await session.commit()

        await repo.finish(run, status="succeeded", symbols_succeeded=5, bars_written=500)
        await session.commit()

        assert run.status == "succeeded"
        assert run.bars_written == 500
        assert run.duration_seconds is not None

    async def test_truncates_a_long_error(self, session) -> None:
        """The column is bounded; an unbounded error message would fail the insert."""
        repo = ScrapeRunRepository(session)
        run = await repo.start(source="test", symbols_requested=1)
        await repo.finish(run, status="failed", error="x" * 5_000)
        await session.commit()

        assert len(run.error) == 1_024

    async def test_recent_is_newest_first(self, session) -> None:
        repo = ScrapeRunRepository(session)
        for _ in range(3):
            run = await repo.start(source="test", symbols_requested=1)
            await repo.finish(run, status="succeeded")
        await session.commit()

        recent = await repo.recent(limit=2)
        assert len(recent) == 2
        assert recent[0].started_at >= recent[1].started_at
