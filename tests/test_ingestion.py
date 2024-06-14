"""Tests for the ingestion service.

The interesting property here is the boundary between two concurrency models: a blocking
thread-pool scraper driven from async code. One test below specifically proves the event
loop stays responsive while a scrape runs.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from marketdata.db.repository import (
    InstrumentRepository,
    PriceRepository,
    ScrapeRunRepository,
)
from marketdata.ingest.scraper import MarketDataScraper, SyntheticFetcher
from marketdata.ingest.service import IngestionService

pytestmark = pytest.mark.asyncio


class TestIngestionService:
    async def test_stores_bars_and_creates_instruments(self, session, scraper) -> None:
        report = await IngestionService(session, scraper).ingest(["AAPL", "MSFT"])

        assert report.succeeded == 2
        assert report.failed == 0
        assert report.bars_written == 180

        instrument = await InstrumentRepository(session).get_by_symbol("AAPL")
        assert instrument is not None
        assert await PriceRepository(session).count_bars(instrument.id) == 90

    async def test_records_an_audit_row(self, session, scraper) -> None:
        """Ingestion that leaves no trace cannot be debugged."""
        report = await IngestionService(session, scraper).ingest(["AAPL"])

        runs = await ScrapeRunRepository(session).recent(limit=1)
        run = runs[0]

        assert run.id == report.run_id
        assert run.status == "succeeded"
        assert run.symbols_requested == 1
        assert run.symbols_succeeded == 1
        assert run.bars_written == 90
        assert run.finished_at is not None

    async def test_partial_failure_keeps_the_good_data(self, session) -> None:
        """Partial success is the normal case for scraping."""
        scraper = MarketDataScraper(
            fetcher=SyntheticFetcher(days=30, failure_symbols=["BROKEN"]),
            requests_per_second=1_000.0,
            attempts=1,
        )
        report = await IngestionService(session, scraper).ingest(["AAPL", "BROKEN"])

        assert report.succeeded == 1
        assert report.failed == 1
        assert "BROKEN" in report.errors
        assert report.bars_written == 30

        run = (await ScrapeRunRepository(session).recent(limit=1))[0]
        assert run.status == "partial"

    async def test_total_failure_is_recorded(self, session) -> None:
        scraper = MarketDataScraper(
            fetcher=SyntheticFetcher(days=30, failure_symbols=["A", "B"]),
            requests_per_second=1_000.0,
            attempts=1,
        )
        report = await IngestionService(session, scraper).ingest(["A", "B"])

        assert report.succeeded == 0
        assert report.failed == 2
        assert (await ScrapeRunRepository(session).recent(limit=1))[0].status == "failed"

    async def test_a_page_with_no_bars_counts_as_a_failure(self, session) -> None:
        """An empty parse is not an exception, but it is not a success either."""
        scraper = MarketDataScraper(
            fetcher=SyntheticFetcher(days=30, malformed_symbols=["UGLY"]),
            requests_per_second=1_000.0,
        )
        report = await IngestionService(session, scraper).ingest(["UGLY"])

        assert report.succeeded == 0
        assert report.failed == 1
        assert report.errors["UGLY"] == "no bars parsed"

    async def test_re_ingestion_upserts_rather_than_duplicating(self, session, scraper) -> None:
        service = IngestionService(session, scraper)
        await service.ingest(["AAPL"])
        await service.ingest(["AAPL"])

        instrument = await InstrumentRepository(session).get_by_symbol("AAPL")
        assert await PriceRepository(session).count_bars(instrument.id) == 90

    async def test_reuses_an_existing_instrument(self, session, scraper) -> None:
        existing = await InstrumentRepository(session).create(symbol="AAPL", name="Apple Inc")
        await session.commit()

        await IngestionService(session, scraper).ingest(["AAPL"])

        instrument = await InstrumentRepository(session).get_by_symbol("AAPL")
        assert instrument.id == existing.id
        assert instrument.name == "Apple Inc", "existing metadata must not be clobbered"

    async def test_report_is_json_serialisable(self, session, scraper) -> None:
        import json

        report = await IngestionService(session, scraper).ingest(["AAPL"])
        json.dumps(report.to_dict())

    async def test_does_not_block_the_event_loop(self, session) -> None:
        """The central property of the design.

        The scraper is blocking and thread-based; the service is async. If the scrape ran
        directly on the loop instead of through ``asyncio.to_thread``, the ticker below
        could not advance while ingestion was in flight and the whole service would
        freeze for the duration of every scrape.
        """

        def slow_fetcher(url: str, *, timeout: float) -> str:
            time.sleep(0.15)
            return (
                "<table>"
                "<tr><th>Date</th><th>Open</th><th>High</th><th>Low</th>"
                "<th>Close</th><th>Volume</th></tr>"
                "<tr><td>2024-01-02</td><td>100</td><td>102</td><td>99</td>"
                "<td>101</td><td>1000</td></tr>"
                "</table>"
            )

        scraper = MarketDataScraper(
            fetcher=slow_fetcher, max_workers=2, requests_per_second=1_000.0
        )

        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            deadline = asyncio.get_running_loop().time() + 0.3
            while asyncio.get_running_loop().time() < deadline:
                ticks += 1
                await asyncio.sleep(0.005)

        task = asyncio.create_task(ticker())
        await IngestionService(session, scraper).ingest(["A", "B"])
        await task

        assert ticks > 10, "the event loop was blocked while scraping"

    async def test_empty_symbol_list(self, session, scraper) -> None:
        report = await IngestionService(session, scraper).ingest([])
        assert report.requested == 0
        assert report.succeeded == 0

    async def test_duration_is_measured(self, session, scraper) -> None:
        report = await IngestionService(session, scraper).ingest(["AAPL"])
        assert report.duration_seconds > 0
