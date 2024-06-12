"""Analytics over price series, using pandas and numpy.

Everything here is vectorised. A ``for`` loop or ``df.apply`` over a price series runs
Python-level per row; the numpy equivalent runs one pass in C over contiguous memory and
is typically 50-100x faster. On a few hundred bars nobody notices, which is exactly why
the habit has to be formed before the dataset is large.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


def bars_to_frame(bars: Iterable[Any]) -> pd.DataFrame:
    """Build a time-indexed OHLCV frame from ORM rows or dicts.

    Prices arrive as :class:`decimal.Decimal` (correct for storage, unusable for maths —
    numpy treats Decimal as ``object`` dtype and every operation falls back to slow
    Python). They are converted to float exactly once, here at the boundary. Rounding
    error is irrelevant for a volatility estimate and fatal for a ledger, which is why
    the conversion happens on the way *out* of the database, never on the way in.
    """
    records: list[dict[str, Any]] = []
    for bar in bars:
        if isinstance(bar, dict):
            records.append(bar)
        else:
            records.append(
                {
                    "ts": bar.ts,
                    "open": bar.open,
                    "high": bar.high,
                    "low": bar.low,
                    "close": bar.close,
                    "volume": bar.volume,
                }
            )

    if not records:
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([], name="ts"),
        )

    frame = pd.DataFrame.from_records(records)
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    frame = frame.set_index("ts").sort_index()

    for column in ("open", "high", "low", "close"):
        frame[column] = frame[column].astype(float)
    frame["volume"] = frame["volume"].astype("int64")

    # Duplicate timestamps would break every rolling window silently; keep the last.
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame


def add_returns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add simple and log returns.

    Log returns are included because they are additive across time — summing daily log
    returns gives the period return, which simple returns do not do — and because they
    are the input every volatility model expects.
    """
    out = frame.copy()
    close = out["close"].to_numpy(dtype=float)

    simple = np.empty_like(close)
    simple[0] = np.nan
    # Vectorised: no loop over rows.
    np.divide(close[1:], close[:-1], out=simple[1:])
    simple[1:] -= 1.0
    out["return_simple"] = simple

    with np.errstate(divide="ignore", invalid="ignore"):
        log_returns = np.full_like(close, np.nan)
        log_returns[1:] = np.log(close[1:] / close[:-1])
    out["return_log"] = log_returns
    return out


def add_moving_averages(
    frame: pd.DataFrame, windows: Sequence[int] = (20, 50, 200)
) -> pd.DataFrame:
    """Add simple and exponential moving averages.

    ``min_periods=window`` so an average is emitted only once the window is genuinely
    full. Pandas would otherwise happily produce a "200-day average" from three points
    at the head of the series, which is worse than no value at all because it looks
    valid.
    """
    out = frame.copy()
    for window in windows:
        out[f"sma_{window}"] = out["close"].rolling(window=window, min_periods=window).mean()
        out[f"ema_{window}"] = out["close"].ewm(span=window, adjust=False).mean()
    return out


def add_volatility(frame: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Add rolling realised volatility, annualised.

    Uses log returns and scales by ``sqrt(252)`` — volatility grows with the square root
    of time, not linearly, so multiplying a daily figure by 252 overstates annual risk
    by about 16x.
    """
    out = frame.copy() if "return_log" in frame.columns else add_returns(frame)
    out["volatility"] = out["return_log"].rolling(window=window, min_periods=window).std(
        ddof=1
    ) * np.sqrt(TRADING_DAYS_PER_YEAR)
    return out


def add_rsi(frame: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Add Wilder's Relative Strength Index.

    Wilder's smoothing is an EMA with ``alpha = 1/window``, which is why ``ewm`` is used
    rather than a rolling mean; a rolling mean gives the "cutler's RSI" variant and
    different numbers.
    """
    out = frame.copy()
    delta = out["close"].diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)

    avg_gain = gains.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    # A flat or purely rising series makes avg_loss zero; RSI is 100 by definition there,
    # and the guard stops it becoming inf or NaN.
    relative_strength = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + relative_strength))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    out["rsi"] = rsi
    return out


def add_bollinger_bands(
    frame: pd.DataFrame, window: int = 20, num_std: float = 2.0
) -> pd.DataFrame:
    """Add Bollinger bands and %B."""
    out = frame.copy()
    rolling = out["close"].rolling(window=window, min_periods=window)
    middle = rolling.mean()
    std = rolling.std(ddof=1)
    upper = middle + num_std * std
    lower = middle - num_std * std

    out["bb_middle"] = middle
    out["bb_upper"] = upper
    out["bb_lower"] = lower
    width = (upper - lower).replace(0.0, np.nan)
    out["bb_percent_b"] = (out["close"] - lower) / width
    return out


def add_drawdown(frame: pd.DataFrame) -> pd.DataFrame:
    """Add running peak and drawdown from it.

    ``cummax`` is the vectorised form of "highest close seen so far"; the naive version
    is a Python loop carrying a running maximum.
    """
    out = frame.copy()
    peak = out["close"].cummax()
    out["peak"] = peak
    out["drawdown"] = out["close"] / peak - 1.0
    return out


def enrich(frame: pd.DataFrame, *, ma_windows: Sequence[int] = (20, 50)) -> pd.DataFrame:
    """Apply the full indicator pipeline in one pass."""
    if frame.empty:
        return frame
    out = add_returns(frame)
    out = add_moving_averages(out, ma_windows)
    out = add_volatility(out)
    out = add_rsi(out)
    out = add_bollinger_bands(out)
    out = add_drawdown(out)
    return out


@dataclass(slots=True)
class SeriesStatistics:
    """Summary statistics for one price series."""

    symbol: str
    bar_count: int
    first_ts: datetime | None
    last_ts: datetime | None
    first_close: float | None
    last_close: float | None
    total_return: float | None
    annualised_return: float | None
    annualised_volatility: float | None
    sharpe_ratio: float | None
    max_drawdown: float | None
    average_volume: float | None
    best_day: float | None
    worst_day: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_statistics(
    frame: pd.DataFrame, symbol: str, *, risk_free_rate: float = 0.0
) -> SeriesStatistics:
    """Summarise a price series.

    Every field is ``None`` rather than ``NaN`` when there is not enough data. ``NaN``
    survives JSON serialisation as the literal ``NaN``, which is not valid JSON and
    breaks strict parsers on the client side.
    """
    if frame.empty:
        return SeriesStatistics(
            symbol=symbol, bar_count=0, first_ts=None, last_ts=None, first_close=None,
            last_close=None, total_return=None, annualised_return=None,
            annualised_volatility=None, sharpe_ratio=None, max_drawdown=None,
            average_volume=None, best_day=None, worst_day=None,
        )

    enriched = frame if "return_log" in frame.columns else add_returns(frame)
    close = enriched["close"].to_numpy(dtype=float)
    log_returns = enriched["return_log"].to_numpy(dtype=float)
    finite = log_returns[np.isfinite(log_returns)]

    first_close = float(close[0])
    last_close = float(close[-1])
    total_return = last_close / first_close - 1.0 if first_close else None

    annualised_return: float | None = None
    annualised_volatility: float | None = None
    sharpe: float | None = None

    if finite.size >= 2:
        mean_daily = float(finite.mean())
        std_daily = float(finite.std(ddof=1))
        annualised_return = float(np.expm1(mean_daily * TRADING_DAYS_PER_YEAR))
        annualised_volatility = std_daily * np.sqrt(TRADING_DAYS_PER_YEAR)
        if annualised_volatility > 1e-12:
            sharpe = (annualised_return - risk_free_rate) / annualised_volatility

    peak = np.maximum.accumulate(close)
    max_drawdown = float((close / peak - 1.0).min())

    return SeriesStatistics(
        symbol=symbol,
        bar_count=len(enriched),
        first_ts=enriched.index[0].to_pydatetime(),
        last_ts=enriched.index[-1].to_pydatetime(),
        first_close=first_close,
        last_close=last_close,
        total_return=_clean(total_return),
        annualised_return=_clean(annualised_return),
        annualised_volatility=_clean(annualised_volatility),
        sharpe_ratio=_clean(sharpe),
        max_drawdown=_clean(max_drawdown),
        average_volume=float(enriched["volume"].mean()),
        best_day=_clean(float(finite.max())) if finite.size else None,
        worst_day=_clean(float(finite.min())) if finite.size else None,
    )


def _clean(value: float | None) -> float | None:
    """Convert NaN/inf to None so the result is JSON-safe."""
    if value is None:
        return None
    if not np.isfinite(value):
        return None
    return float(value)


def correlation_matrix(series_by_symbol: dict[str, pd.Series]) -> pd.DataFrame:
    """Correlation of daily log returns across symbols.

    Returns are computed on each series' *own* index and only then aligned. The order
    matters: aligning prices first inserts NaN on any date a symbol did not trade, and
    every return that touches a NaN becomes NaN too, so a single gap wipes out two
    observations and can leave two symbols with no usable overlap at all.

    Computing per series first means a gap simply produces one return spanning the gap,
    which is the honest treatment — the symbol really did move that much between its
    consecutive observations.

    Correlation then uses pairwise deletion, so two symbols still correlate over their
    common dates even if a third has a gap that would otherwise drop those rows for
    everyone.
    """
    if not series_by_symbol:
        return pd.DataFrame()

    returns_by_symbol: dict[str, pd.Series] = {}
    for symbol, prices in series_by_symbol.items():
        ordered = prices.sort_index()
        ordered = ordered[~ordered.index.duplicated(keep="last")]
        with np.errstate(divide="ignore", invalid="ignore"):
            returns_by_symbol[symbol] = np.log(ordered / ordered.shift(1)).dropna()

    aligned = pd.DataFrame(returns_by_symbol).sort_index()
    return aligned.corr(min_periods=2)


def resample_ohlcv(frame: pd.DataFrame, rule: str = "W") -> pd.DataFrame:
    """Downsample bars to a coarser interval.

    Each column aggregates differently and getting it wrong is a classic error: the
    weekly open is the *first* open, the high is the max of highs, and volume sums.
    Taking ``mean`` across the board would produce a plausible-looking, entirely wrong
    series.
    """
    if frame.empty:
        return frame
    return (
        frame.resample(rule)
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna(subset=["open"])
    )


def iter_frame_records(
    frame: pd.DataFrame, chunk_size: int = 1_000
) -> Iterator[list[dict[str, Any]]]:
    """Yield JSON-safe records from a frame in chunks.

    A generator so a large frame is serialised incrementally instead of building one
    enormous list; this is what the streaming endpoints consume.
    """
    if frame.empty:
        return
    reset = frame.reset_index()
    total = len(reset)
    for start in range(0, total, chunk_size):
        chunk = reset.iloc[start : start + chunk_size]
        # NaN is not valid JSON; convert to None before serialising.
        records = chunk.replace({np.nan: None}).to_dict(orient="records")
        for record in records:
            if isinstance(record.get("ts"), pd.Timestamp):
                record["ts"] = record["ts"].isoformat()
        yield records


__all__ = [
    "TRADING_DAYS_PER_YEAR",
    "SeriesStatistics",
    "add_bollinger_bands",
    "add_drawdown",
    "add_moving_averages",
    "add_returns",
    "add_rsi",
    "add_volatility",
    "bars_to_frame",
    "compute_statistics",
    "correlation_matrix",
    "enrich",
    "iter_frame_records",
    "resample_ohlcv",
]
