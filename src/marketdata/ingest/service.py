"""Ingestion: drive the thread-pool scraper from async code and persist the results.

This module is the bridge between two concurrency models. The scraper is blocking and
thread-based; the database layer is async. :func:`asyncio.to_thread` is what joins them —
without it, a blocking ``requests.get`` on the event loop would freeze every other request
in the process for the duration of the call.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from marketdata.db.repository import (
    InstrumentRepository,
    PriceRepository,
    ScrapeRunRepository,
)
from marketdata.ingest.scraper import MarketDataScraper, ScrapeResult

logger = logging.getLogger(__name__)


@dataclass
class IngestionReport:
    """Outcome of one ingestion run."""

    source: str
    requested: int
    succeeded: int = 0
    failed: int = 0
    bars_written: int = 0
    errors: dict[str, str] = field(default_factory=dict)
    duration_seconds: float = 0.0
    run_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "requested": self.requested,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "bars_written": self.bars_written,
            "errors": self.errors,
            "duration_seconds": round(self.duration_seconds, 3),
            "run_id": self.run_id,
        }


class IngestionService:
    """Scrape symbols and write the results, recording an audit row for the run."""

    def __init__(self, session: AsyncSession, scraper: MarketDataScraper) -> None:
        self.session = session
        self.scraper = scraper
        self.instruments = InstrumentRepository(session)
        self.prices = PriceRepository(session)
        self.runs = ScrapeRunRepository(session)

    async def ingest(self, symbols: Sequence[str], *, source: str = "scraper") -> IngestionReport:
        """Scrape and persist a batch of symbols.

        The whole scrape runs in one worker thread via :func:`asyncio.to_thread`, and
        that thread internally fans out across the scraper's own pool. The event loop
        stays free throughout, so the API keeps serving requests while ingestion runs.

        A run is committed even when some symbols fail. Partial success is the normal
        case for scraping, and discarding good data because one symbol 404'd would be
        the wrong trade.
        """
        loop = asyncio.get_running_loop()
        started = loop.time()

        run = await self.runs.start(source=source, symbols_requested=len(symbols))
        await self.session.commit()

        report = IngestionReport(source=source, requested=len(symbols), run_id=run.id)

        try:
            results: list[ScrapeResult] = await asyncio.to_thread(
                self.scraper.scrape_all, list(symbols)
            )
        except Exception as exc:
            logger.exception("ingestion run %s failed outright", run.id)
            await self.runs.finish(run, status="failed", error=repr(exc))
            await self.session.commit()
            report.failed = len(symbols)
            report.duration_seconds = loop.time() - started
            report.errors["*"] = repr(exc)
            return report

        for result in results:
            if not result.ok:
                report.failed += 1
                report.errors[result.symbol] = result.error or "unknown error"
                continue
            if not result.bars:
                report.failed += 1
                report.errors[result.symbol] = "no bars parsed"
                continue

            instrument, _ = await self.instruments.get_or_create(result.symbol)
            rows = [bar.as_row(instrument.id) for bar in result.bars]
            written = await self.prices.bulk_upsert(rows)
            report.bars_written += written
            report.succeeded += 1

        status = "succeeded" if report.failed == 0 else (
            "partial" if report.succeeded else "failed"
        )
        await self.runs.finish(
            run,
            status=status,
            symbols_succeeded=report.succeeded,
            bars_written=report.bars_written,
            error="; ".join(f"{k}: {v}" for k, v in list(report.errors.items())[:5]) or None,
        )
        await self.session.commit()

        report.duration_seconds = loop.time() - started
        logger.info(
            "ingestion run %s finished: %d/%d symbols, %d bars in %.2fs",
            run.id, report.succeeded, report.requested, report.bars_written,
            report.duration_seconds,
        )
        return report


__all__ = ["IngestionReport", "IngestionService"]
