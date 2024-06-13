"""Pydantic v2 schemas for the API boundary.

ORM models and API schemas are kept separate on purpose. Returning ORM objects directly
couples the wire format to the database schema, so a column rename becomes a breaking API
change, and it makes it easy to leak internal fields by accident.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

SymbolStr = Annotated[str, Field(min_length=1, max_length=32)]


class InstrumentCreate(BaseModel):
    symbol: SymbolStr
    name: str | None = Field(default=None, max_length=255)
    exchange: str | None = Field(default=None, max_length=64)
    currency: str = Field(default="USD", max_length=8)
    sector: str | None = Field(default=None, max_length=128)

    @field_validator("symbol")
    @classmethod
    def _normalise_symbol(cls, value: str) -> str:
        """Normalise at the edge so ``aapl`` and ``AAPL`` are the same instrument."""
        cleaned = value.strip().upper()
        if not cleaned.replace(".", "").replace("-", "").isalnum():
            raise ValueError("symbol may contain only letters, digits, '.' and '-'")
        return cleaned


class InstrumentOut(BaseModel):
    # from_attributes lets FastAPI build this straight from an ORM object.
    model_config = ConfigDict(from_attributes=True)

    id: int
    symbol: str
    name: str | None
    exchange: str | None
    currency: str
    sector: str | None
    is_active: bool
    created_at: datetime


class PriceBarOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    ts: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int


class PriceSeriesOut(BaseModel):
    symbol: str
    count: int
    bars: list[PriceBarOut]


class StatisticsOut(BaseModel):
    symbol: str
    bar_count: int
    first_ts: datetime | None = None
    last_ts: datetime | None = None
    first_close: float | None = None
    last_close: float | None = None
    total_return: float | None = None
    annualised_return: float | None = None
    annualised_volatility: float | None = None
    sharpe_ratio: float | None = None
    max_drawdown: float | None = None
    average_volume: float | None = None
    best_day: float | None = None
    worst_day: float | None = None


class IngestRequest(BaseModel):
    symbols: list[SymbolStr] = Field(min_length=1, max_length=50)
    source: str = Field(default="scraper", max_length=64)

    @field_validator("symbols")
    @classmethod
    def _normalise(cls, values: list[str]) -> list[str]:
        """Upper-case and de-duplicate while preserving order.

        De-duplicating here rather than in the scraper means a caller who sends the same
        symbol twice does not pay for two fetches against the upstream rate limit.
        """
        seen: dict[str, None] = {}
        for value in values:
            seen.setdefault(value.strip().upper(), None)
        return list(seen)


class IngestResponse(BaseModel):
    source: str
    requested: int
    succeeded: int
    failed: int
    bars_written: int
    errors: dict[str, str]
    duration_seconds: float
    run_id: int | None


class CorrelationRequest(BaseModel):
    symbols: list[SymbolStr] = Field(min_length=2, max_length=20)


class CorrelationOut(BaseModel):
    symbols: list[str]
    matrix: dict[str, dict[str, float | None]]
    observations: int


class HealthOut(BaseModel):
    status: str
    database: str
    version: str


class ErrorOut(BaseModel):
    detail: str
    code: str | None = None


class PaginatedInstruments(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[InstrumentOut]


__all__ = [
    "CorrelationOut",
    "CorrelationRequest",
    "ErrorOut",
    "HealthOut",
    "IngestRequest",
    "IngestResponse",
    "InstrumentCreate",
    "InstrumentOut",
    "PaginatedInstruments",
    "PriceBarOut",
    "PriceSeriesOut",
    "StatisticsOut",
]
