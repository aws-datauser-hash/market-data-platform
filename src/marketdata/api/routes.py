"""HTTP routes.

Endpoints stay thin: validate, delegate to a repository or service, shape the response.
Business logic lives in the service layer where it can be tested without an HTTP client.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from marketdata import __version__
from marketdata.analytics.indicators import (
    bars_to_frame,
    compute_statistics,
    correlation_matrix,
    enrich,
    iter_frame_records,
    resample_ohlcv,
)
from marketdata.api.schemas import (
    CorrelationOut,
    CorrelationRequest,
    HealthOut,
    IngestRequest,
    IngestResponse,
    InstrumentCreate,
    InstrumentOut,
    PaginatedInstruments,
    PriceBarOut,
    PriceSeriesOut,
    StatisticsOut,
)
from marketdata.core.config import Settings, get_settings
from marketdata.db.repository import InstrumentRepository, PriceRepository
from marketdata.db.session import get_session
from marketdata.ingest.scraper import MarketDataScraper
from marketdata.ingest.service import IngestionService

logger = logging.getLogger(__name__)

router = APIRouter()

SessionDep = Annotated[AsyncSession, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_scraper(request: Request) -> MarketDataScraper:
    """Take the scraper from application state.

    Built once at startup and reused, so the thread pool and — critically — the shared
    rate-limit bucket persist across requests. Constructing one per request would reset
    the budget every time and enforce no limit at all.
    """
    scraper = getattr(request.app.state, "scraper", None)
    if scraper is None:  # pragma: no cover - defensive
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="scraper not initialised"
        )
    return scraper


ScraperDep = Annotated[MarketDataScraper, Depends(get_scraper)]


async def _resolve_instrument(session: AsyncSession, symbol: str) -> Any:
    instrument = await InstrumentRepository(session).get_by_symbol(symbol)
    if instrument is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"unknown symbol: {symbol.upper()}"
        )
    return instrument


# ---------------------------------------------------------------------------
# health
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthOut, tags=["ops"])
async def health(session: SessionDep) -> HealthOut:
    """Liveness plus a real database round trip.

    A health check that only confirms the process is running will happily report healthy
    while every query fails. ``SELECT 1`` is cheap and actually proves the dependency.
    """
    try:
        await session.execute(text("SELECT 1"))
        database = "ok"
    except Exception as exc:
        logger.error("health check failed: %r", exc)
        database = "unavailable"
    return HealthOut(
        status="ok" if database == "ok" else "degraded", database=database, version=__version__
    )


# ---------------------------------------------------------------------------
# instruments
# ---------------------------------------------------------------------------


@router.get("/instruments", response_model=PaginatedInstruments, tags=["instruments"])
async def list_instruments(
    session: SessionDep,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    active_only: bool = Query(default=True),
) -> PaginatedInstruments:
    repo = InstrumentRepository(session)
    items = await repo.list_all(active_only=active_only, limit=limit, offset=offset)
    total = await repo.count(active_only=active_only)
    return PaginatedInstruments(
        total=total,
        limit=limit,
        offset=offset,
        items=[InstrumentOut.model_validate(item) for item in items],
    )


@router.post(
    "/instruments",
    response_model=InstrumentOut,
    status_code=status.HTTP_201_CREATED,
    tags=["instruments"],
)
async def create_instrument(payload: InstrumentCreate, session: SessionDep) -> InstrumentOut:
    repo = InstrumentRepository(session)
    if await repo.get_by_symbol(payload.symbol) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"instrument already exists: {payload.symbol}",
        )
    instrument = await repo.create(**payload.model_dump())
    await session.commit()
    return InstrumentOut.model_validate(instrument)


@router.get("/instruments/{symbol}", response_model=InstrumentOut, tags=["instruments"])
async def get_instrument(symbol: str, session: SessionDep) -> InstrumentOut:
    return InstrumentOut.model_validate(await _resolve_instrument(session, symbol))


# ---------------------------------------------------------------------------
# prices
# ---------------------------------------------------------------------------


@router.get("/prices/{symbol}", response_model=PriceSeriesOut, tags=["prices"])
async def get_prices(
    symbol: str,
    session: SessionDep,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = Query(default=500, ge=1, le=5_000),
) -> PriceSeriesOut:
    """Return a bounded page of bars.

    The limit is capped rather than optional: an unbounded endpoint over a table this
    shape is a denial-of-service waiting to happen. Callers who need everything use the
    streaming endpoints below.
    """
    instrument = await _resolve_instrument(session, symbol)
    bars = await PriceRepository(session).get_bars(
        instrument.id, start=start, end=end, limit=limit
    )
    return PriceSeriesOut(
        symbol=instrument.symbol,
        count=len(bars),
        bars=[PriceBarOut.model_validate(bar) for bar in bars],
    )


@router.get("/prices/{symbol}/stream", tags=["prices"])
async def stream_prices(
    symbol: str,
    session: SessionDep,
    settings: SettingsDep,
    start: datetime | None = None,
    end: datetime | None = None,
) -> StreamingResponse:
    """Stream an unbounded range as newline-delimited JSON.

    NDJSON rather than a JSON array because a client can parse it incrementally: one
    object per line, no need to wait for a closing bracket. That property is what makes
    the format worth using for large exports.

    The async generator pulls chunks from a server-side cursor, so peak memory is one
    chunk regardless of range size. Nothing here materialises the full result — not the
    database, not the service, not the response.
    """
    instrument = await _resolve_instrument(session, symbol)
    repo = PriceRepository(session)
    chunk_size = settings.stream_chunk_size

    async def generate() -> AsyncIterator[bytes]:
        exported = 0
        async for chunk in repo.stream_bars(
            instrument.id, start=start, end=end, chunk_size=chunk_size
        ):
            lines = []
            for bar in chunk:
                lines.append(
                    json.dumps(
                        {
                            "ts": bar.ts.isoformat(),
                            "open": float(bar.open),
                            "high": float(bar.high),
                            "low": float(bar.low),
                            "close": float(bar.close),
                            "volume": bar.volume,
                        }
                    )
                )
            exported += len(chunk)
            yield ("\n".join(lines) + "\n").encode()
        logger.info("streamed %d bars for %s", exported, instrument.symbol)

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"X-Symbol": instrument.symbol},
    )


@router.get("/prices/{symbol}/export.csv", tags=["prices"])
async def export_csv(
    symbol: str,
    session: SessionDep,
    settings: SettingsDep,
    start: datetime | None = None,
    end: datetime | None = None,
) -> StreamingResponse:
    """Stream the same data as CSV.

    Rows are written through :class:`io.StringIO` and the buffer is truncated after each
    chunk, so the module handles quoting and escaping correctly while memory stays flat.
    Hand-rolled ``",".join(...)`` breaks the moment a field contains a comma.
    """
    instrument = await _resolve_instrument(session, symbol)
    repo = PriceRepository(session)

    async def generate() -> AsyncIterator[str]:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["ts", "open", "high", "low", "close", "volume"])
        yield buffer.getvalue()
        buffer.seek(0)
        buffer.truncate(0)

        async for chunk in repo.stream_bars(
            instrument.id, start=start, end=end, chunk_size=settings.stream_chunk_size
        ):
            for bar in chunk:
                writer.writerow(
                    [bar.ts.isoformat(), bar.open, bar.high, bar.low, bar.close, bar.volume]
                )
            yield buffer.getvalue()
            buffer.seek(0)
            buffer.truncate(0)

    return StreamingResponse(
        generate(),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{instrument.symbol}_prices.csv"'
        },
    )


# ---------------------------------------------------------------------------
# analytics
# ---------------------------------------------------------------------------


@router.get("/analytics/{symbol}/statistics", response_model=StatisticsOut, tags=["analytics"])
async def get_statistics(
    symbol: str,
    session: SessionDep,
    start: datetime | None = None,
    end: datetime | None = None,
) -> StatisticsOut:
    """Summary risk and return statistics for a symbol."""
    instrument = await _resolve_instrument(session, symbol)
    bars = await PriceRepository(session).get_bars(instrument.id, start=start, end=end)
    frame = bars_to_frame(bars)
    stats = compute_statistics(frame, instrument.symbol)
    return StatisticsOut(**stats.to_dict())


@router.get("/analytics/{symbol}/indicators", tags=["analytics"])
async def get_indicators(
    symbol: str,
    session: SessionDep,
    settings: SettingsDep,
    start: datetime | None = None,
    end: datetime | None = None,
    resample: str | None = Query(default=None, pattern="^(D|W|ME|QE)$"),
) -> StreamingResponse:
    """Stream the enriched indicator frame as NDJSON.

    The pandas work happens up front, then the frame is emitted in chunks by a
    generator. Indicators need the whole series to compute — a 200-day moving average
    cannot be produced from a 1000-row window — so the computation is not streamable
    even though the response is.
    """
    instrument = await _resolve_instrument(session, symbol)
    bars = await PriceRepository(session).get_bars(instrument.id, start=start, end=end)
    frame = bars_to_frame(bars)
    if resample:
        frame = resample_ohlcv(frame, resample)
    enriched = enrich(frame)

    def generate() -> Any:
        for records in iter_frame_records(enriched, chunk_size=settings.stream_chunk_size):
            for record in records:
                yield (json.dumps(record) + "\n").encode()

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"X-Symbol": instrument.symbol, "X-Row-Count": str(len(enriched))},
    )


@router.post("/analytics/correlation", response_model=CorrelationOut, tags=["analytics"])
async def get_correlation(payload: CorrelationRequest, session: SessionDep) -> CorrelationOut:
    """Correlation matrix of daily log returns across symbols."""
    repo = PriceRepository(session)
    instrument_repo = InstrumentRepository(session)

    series: dict[str, pd.Series] = {}
    for symbol in payload.symbols:
        instrument = await instrument_repo.get_by_symbol(symbol)
        if instrument is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=f"unknown symbol: {symbol}"
            )
        bars = await repo.get_bars(instrument.id)
        frame = bars_to_frame(bars)
        if not frame.empty:
            series[instrument.symbol] = frame["close"]

    if len(series) < 2:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="at least two symbols with price history are required",
        )

    matrix = correlation_matrix(series)
    observations = int(pd.DataFrame(series).dropna().shape[0])
    return CorrelationOut(
        symbols=list(matrix.columns),
        matrix={
            column: {
                other: (None if pd.isna(value) else round(float(value), 6))
                for other, value in matrix[column].items()
            }
            for column in matrix.columns
        },
        observations=observations,
    )


# ---------------------------------------------------------------------------
# ingestion
# ---------------------------------------------------------------------------


@router.post("/ingest", response_model=IngestResponse, tags=["ingest"])
async def trigger_ingest(
    payload: IngestRequest, session: SessionDep, scraper: ScraperDep
) -> IngestResponse:
    """Scrape and store price history for the requested symbols.

    Runs inline and returns a report. A production deployment would hand this to a task
    queue and return ``202 Accepted`` with a run id — scraping fifty symbols can outlast
    any sensible HTTP timeout. It is synchronous here so the whole path is observable in
    one request, and the ``ScrapeRun`` audit row is already the seam where a queue would
    attach.
    """
    service = IngestionService(session, scraper)
    report = await service.ingest(payload.symbols, source=payload.source)
    return IngestResponse(**report.to_dict())


__all__ = ["router"]
