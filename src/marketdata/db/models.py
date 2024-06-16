"""SQLAlchemy 2.0 ORM models.

Written in the 2.0 style throughout: :class:`~sqlalchemy.orm.DeclarativeBase` rather than
``declarative_base()``, and :func:`~sqlalchemy.orm.mapped_column` with
``Mapped[...]`` annotations rather than untyped ``Column``. The annotations are not
decoration — SQLAlchemy reads them to infer nullability and type, and mypy checks
attribute access against them.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator


def utcnow() -> datetime:
    """Timezone-aware UTC now.

    ``datetime.utcnow()`` returns a *naive* datetime that merely happens to hold UTC.
    Comparing one of those against an aware datetime raises ``TypeError``, and storing
    one loses the offset. Everything in this codebase is aware and in UTC.
    """
    return datetime.now(UTC)


class UtcDateTime(TypeDecorator):
    """A ``DateTime`` that is always timezone-aware and always UTC.

    PostgreSQL round-trips ``TIMESTAMPTZ`` correctly on its own, but SQLite has no
    timezone-aware type and hands back a naive datetime. Comparing one of those against
    an aware datetime raises ``TypeError``, so the same code passes on Postgres and
    fails on SQLite - exactly the sort of difference that surfaces in CI rather than in
    development.

    Normalising in one place means the rest of the codebase can assume every datetime it
    reads is aware, whichever backend is underneath.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: object) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            # A naive value on the way in is assumed to be UTC rather than rejected;
            # rejecting would break on any caller that used datetime.utcnow().
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: object) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class Base(DeclarativeBase):
    """Declarative base with a shared naming convention.

    The convention matters for Alembic: without it, autogenerate emits constraints with
    database-assigned names, and a later migration that tries to drop one has no stable
    name to reference. Naming them explicitly makes migrations reversible.
    """

    metadata = __import__("sqlalchemy").MetaData(
        naming_convention={
            "ix": "ix_%(column_0_label)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


class Instrument(Base):
    """A tradable instrument."""

    __tablename__ = "instruments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, unique=True, index=True)
    name: Mapped[str | None] = mapped_column(String(255))
    exchange: Mapped[str | None] = mapped_column(String(64), index=True)
    currency: Mapped[str] = mapped_column(String(8), default="USD", nullable=False)
    sector: Mapped[str | None] = mapped_column(String(128), index=True)
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime, server_default=func.now(), onupdate=utcnow, nullable=False
    )

    prices: Mapped[list[PriceBar]] = relationship(
        back_populates="instrument",
        cascade="all, delete-orphan",
        # Never lazy-load from async code: a lazy load on an expired attribute emits IO
        # from attribute access, which cannot be awaited and raises MissingGreenlet.
        lazy="raise",
    )

    def __repr__(self) -> str:
        return f"<Instrument {self.symbol}>"


class PriceBar(Base):
    """One OHLCV bar for an instrument.

    Prices are ``Numeric``, never ``Float``. Binary floating point cannot represent
    0.10 exactly, so float money accumulates error and fails equality comparisons — the
    same reason the matching engine uses integer ticks. ``Numeric`` maps to Postgres
    ``NUMERIC`` and round-trips as :class:`decimal.Decimal`.
    """

    __tablename__ = "price_bars"
    __table_args__ = (
        # A bar is uniquely identified by instrument + timestamp. The constraint makes
        # ingestion idempotent: re-running a scrape upserts rather than duplicating.
        UniqueConstraint("instrument_id", "ts", name="uq_price_bars_instrument_ts"),
        # Composite index ordered (instrument, ts DESC) because every query filters by
        # instrument and then sorts by time descending. A plain index on ts alone would
        # not serve those queries.
        Index("ix_price_bars_instrument_ts", "instrument_id", "ts"),
        CheckConstraint("high >= low", name="high_ge_low"),
        CheckConstraint("volume >= 0", name="volume_non_negative"),
    )

    # BigInteger because a bar table grows without bound; a 32-bit id runs out.
    # SQLite only auto-increments a plain INTEGER primary key, so the variant keeps the
    # test-suite fallback working without weakening the Postgres schema.
    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    )
    instrument_id: Mapped[int] = mapped_column(
        ForeignKey("instruments.id", ondelete="CASCADE"), nullable=False
    )
    ts: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False)
    open: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False)
    high: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False)
    low: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False)
    close: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    source: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime, server_default=func.now(), nullable=False
    )

    instrument: Mapped[Instrument] = relationship(back_populates="prices", lazy="raise")

    def __repr__(self) -> str:
        return f"<PriceBar {self.instrument_id} @ {self.ts.isoformat()} close={self.close}>"


class ScrapeRun(Base):
    """Audit record for one ingestion run.

    Ingestion that leaves no trace is ingestion you cannot debug. Recording the counts
    and the error turns "the data looks wrong" into an answerable question.
    """

    __tablename__ = "scrape_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    started_at: Mapped[datetime] = mapped_column(
        UtcDateTime, default=utcnow, nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    status: Mapped[str] = mapped_column(String(16), default="running", nullable=False)
    symbols_requested: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    symbols_succeeded: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    bars_written: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error: Mapped[str | None] = mapped_column(String(1024))

    @property
    def duration_seconds(self) -> float | None:
        if self.finished_at is None:
            return None
        return (self.finished_at - self.started_at).total_seconds()

    def __repr__(self) -> str:
        return f"<ScrapeRun {self.source} {self.status} bars={self.bars_written}>"


__all__ = ["Base", "Instrument", "PriceBar", "ScrapeRun", "UtcDateTime", "utcnow"]
