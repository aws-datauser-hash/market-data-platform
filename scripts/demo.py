"""Seed the database and print a demonstration of the whole pipeline.

Run with::

    python scripts/demo.py

Uses the synthetic fetcher, so it needs no network access and produces the same data
every time.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from marketdata.analytics.indicators import (  # noqa: E402
    bars_to_frame,
    compute_statistics,
    correlation_matrix,
    enrich,
    resample_ohlcv,
)
from marketdata.core.config import get_settings  # noqa: E402
from marketdata.db.models import Base  # noqa: E402
from marketdata.db.repository import InstrumentRepository, PriceRepository  # noqa: E402
from marketdata.db.session import get_engine, session_scope  # noqa: E402
from marketdata.ingest.scraper import MarketDataScraper, SyntheticFetcher  # noqa: E402
from marketdata.ingest.service import IngestionService  # noqa: E402

SYMBOLS = ["AAPL", "MSFT", "GOOG", "AMZN", "NVDA", "BROKEN"]


def heading(text: str) -> None:
    print()
    print("=" * 78)
    print(text)
    print("=" * 78)


async def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(name)s: %(message)s")
    settings = get_settings()
    print(f"database: {settings.database_url.split('@')[-1]}")

    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)

    # BROKEN always fails, to show that one bad symbol does not sink the batch.
    scraper = MarketDataScraper(
        fetcher=SyntheticFetcher(days=400, failure_symbols=["BROKEN"]),
        max_workers=6,
        requests_per_second=50.0,
        attempts=2,
    )

    heading("1. Ingest on a thread pool, with retry and per-symbol isolation")
    async with session_scope() as session:
        report = await IngestionService(session, scraper).ingest(SYMBOLS)
    print(f"  requested   : {report.requested}")
    print(f"  succeeded   : {report.succeeded}")
    print(f"  failed      : {report.failed}")
    print(f"  bars written: {report.bars_written:,}")
    print(f"  duration    : {report.duration_seconds:.2f}s")
    for symbol, error in report.errors.items():
        print(f"  ! {symbol}: {error[:70]}")

    heading("2. Bulk upsert is idempotent - re-ingesting does not duplicate")
    async with session_scope() as session:
        instrument = await InstrumentRepository(session).get_by_symbol("AAPL")
        before = await PriceRepository(session).count_bars(instrument.id)
    async with session_scope() as session:
        await IngestionService(session, scraper).ingest(["AAPL"])
    async with session_scope() as session:
        after = await PriceRepository(session).count_bars(instrument.id)
    print(f"  AAPL bars before re-ingest: {before:,}")
    print(f"  AAPL bars after re-ingest : {after:,}   (ON CONFLICT DO UPDATE)")

    heading("3. Vectorised analytics")
    async with session_scope() as session:
        repo = PriceRepository(session)
        instrument = await InstrumentRepository(session).get_by_symbol("AAPL")
        bars = await repo.get_bars(instrument.id)

    frame = bars_to_frame(bars)
    enriched = enrich(frame)
    stats = compute_statistics(enriched, "AAPL")

    print(f"  bars              : {stats.bar_count:,}")
    print(f"  period            : {stats.first_ts:%Y-%m-%d} to {stats.last_ts:%Y-%m-%d}")
    print(f"  total return      : {stats.total_return:+.2%}")
    print(f"  annualised return : {stats.annualised_return:+.2%}")
    print(f"  annualised vol    : {stats.annualised_volatility:.2%}")
    print(f"  sharpe ratio      : {stats.sharpe_ratio:+.2f}")
    print(f"  max drawdown      : {stats.max_drawdown:.2%}")
    print(f"  best / worst day  : {stats.best_day:+.2%} / {stats.worst_day:+.2%}")

    print("\n  last 5 rows of the indicator frame:")
    columns = ["close", "sma_20", "rsi", "volatility", "drawdown"]
    print(enriched[columns].tail(5).to_string(float_format=lambda v: f"{v:,.4f}"))

    heading("4. Resampling aggregates each column correctly")
    weekly = resample_ohlcv(frame, "W")
    print(f"  {len(frame)} daily bars -> {len(weekly)} weekly bars")
    print(f"  volume conserved: {int(frame['volume'].sum()) == int(weekly['volume'].sum())}")
    print(weekly.tail(3).to_string(float_format=lambda v: f"{v:,.2f}"))

    heading("5. Correlation of daily log returns")
    series = {}
    async with session_scope() as session:
        instrument_repo = InstrumentRepository(session)
        price_repo = PriceRepository(session)
        for symbol in ("AAPL", "MSFT", "GOOG", "AMZN", "NVDA"):
            found = await instrument_repo.get_by_symbol(symbol)
            if found is None:
                continue
            symbol_frame = bars_to_frame(await price_repo.get_bars(found.id))
            if not symbol_frame.empty:
                series[symbol] = symbol_frame["close"]

    print(correlation_matrix(series).to_string(float_format=lambda v: f"{v:+.3f}"))

    heading("6. Streaming with a server-side cursor - memory stays flat")
    async with session_scope() as session:
        repo = PriceRepository(session)
        instrument = await InstrumentRepository(session).get_by_symbol("AAPL")
        chunks = 0
        rows = 0
        async for chunk in repo.stream_bars(instrument.id, chunk_size=100):
            chunks += 1
            rows += len(chunk)
    print(f"  streamed {rows:,} bars in {chunks} chunks of at most 100")
    print("  the full result set is never resident in the worker process")

    heading("7. Aggregate summary in a single grouped query (no N+1)")
    async with session_scope() as session:
        summary = await PriceRepository(session).summary_by_symbol(
            ["AAPL", "MSFT", "GOOG", "AMZN", "NVDA"]
        )
    print(f"  {'symbol':<8}{'bars':>8}{'avg close':>14}{'total volume':>18}")
    for row in summary:
        print(
            f"  {row['symbol']:<8}{row['bar_count']:>8,}"
            f"{float(row['avg_close']):>14,.2f}{row['total_volume']:>18,}"
        )

    await engine.dispose()
    print("\nDone. Start the API with: uvicorn marketdata.api.main:app --reload")


if __name__ == "__main__":
    asyncio.run(main())
