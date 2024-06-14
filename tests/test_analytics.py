"""Tests for the pandas/numpy analytics.

Where possible these check computed values against hand-verifiable inputs rather than
merely asserting a column exists. An indicator test that only checks the column is
present will pass with an entirely wrong formula.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from marketdata.analytics.indicators import (
    TRADING_DAYS_PER_YEAR,
    add_bollinger_bands,
    add_drawdown,
    add_moving_averages,
    add_returns,
    add_rsi,
    add_volatility,
    bars_to_frame,
    compute_statistics,
    correlation_matrix,
    enrich,
    iter_frame_records,
    resample_ohlcv,
)


def build_frame(closes: list[float], *, volumes: list[int] | None = None) -> pd.DataFrame:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    volumes = volumes or [1_000_000] * len(closes)
    records = [
        {
            "ts": start + timedelta(days=i),
            "open": Decimal(str(close)),
            "high": Decimal(str(close * 1.01)),
            "low": Decimal(str(close * 0.99)),
            "close": Decimal(str(close)),
            "volume": volumes[i],
        }
        for i, close in enumerate(closes)
    ]
    return bars_to_frame(records)


class TestBarsToFrame:
    def test_converts_decimal_to_float(self) -> None:
        """Decimal columns become object dtype in numpy and kill vectorisation."""
        frame = build_frame([100.0, 101.0, 102.0])
        assert frame["close"].dtype == np.float64
        assert frame["volume"].dtype == np.int64

    def test_indexes_and_sorts_by_timestamp(self) -> None:
        start = datetime(2024, 1, 1, tzinfo=UTC)
        def record(offset: int, value: float) -> dict:
            return {
                "ts": start + timedelta(days=offset),
                "open": value, "high": value, "low": value,
                "close": value, "volume": 1,
            }

        records = [record(2, 3), record(0, 1), record(1, 2)]
        frame = bars_to_frame(records)
        assert list(frame["close"]) == [1.0, 2.0, 3.0]
        assert frame.index.is_monotonic_increasing

    def test_drops_duplicate_timestamps(self) -> None:
        """Duplicates would silently corrupt every rolling window."""
        ts = datetime(2024, 1, 1, tzinfo=UTC)
        records = [
            {"ts": ts, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
            {"ts": ts, "open": 2, "high": 2, "low": 2, "close": 2, "volume": 1},
        ]
        frame = bars_to_frame(records)
        assert len(frame) == 1
        assert frame["close"].iloc[0] == 2.0, "the later row should win"

    def test_empty_input_gives_an_empty_frame_with_columns(self) -> None:
        frame = bars_to_frame([])
        assert frame.empty
        assert "close" in frame.columns


class TestReturns:
    def test_simple_returns_are_exact(self) -> None:
        frame = add_returns(build_frame([100.0, 110.0, 99.0]))
        assert np.isnan(frame["return_simple"].iloc[0]), "first bar has no prior close"
        assert frame["return_simple"].iloc[1] == pytest.approx(0.10)
        assert frame["return_simple"].iloc[2] == pytest.approx(-0.10)

    def test_log_returns_are_additive(self) -> None:
        """The property that makes log returns worth using."""
        frame = add_returns(build_frame([100.0, 110.0, 121.0]))
        total = np.log(121.0 / 100.0)
        assert frame["return_log"].iloc[1:].sum() == pytest.approx(total)


class TestMovingAverages:
    def test_sma_matches_a_hand_computed_mean(self) -> None:
        frame = add_moving_averages(build_frame([1.0, 2.0, 3.0, 4.0, 5.0]), windows=(3,))
        assert frame["sma_3"].iloc[2] == pytest.approx(2.0)
        assert frame["sma_3"].iloc[4] == pytest.approx(4.0)

    def test_no_value_before_the_window_is_full(self) -> None:
        """A '200-day average' from 3 points is worse than no value at all."""
        frame = add_moving_averages(build_frame([1.0, 2.0, 3.0, 4.0]), windows=(3,))
        assert frame["sma_3"].iloc[:2].isna().all()
        assert not np.isnan(frame["sma_3"].iloc[2])

    def test_ema_weights_recent_values_more(self) -> None:
        frame = add_moving_averages(build_frame([10.0] * 10 + [20.0]), windows=(5,))
        assert frame["ema_5"].iloc[-1] > frame["sma_5"].iloc[-1]


class TestVolatility:
    def test_zero_for_a_constant_series(self) -> None:
        frame = add_volatility(build_frame([100.0] * 30), window=20)
        assert frame["volatility"].iloc[-1] == pytest.approx(0.0, abs=1e-12)

    def test_annualisation_uses_the_square_root_of_time(self) -> None:
        rng = np.random.default_rng(0)
        closes = list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))))
        frame = add_volatility(build_frame(closes), window=250)

        daily_std = float(frame["return_log"].iloc[-250:].std(ddof=1))
        expected = daily_std * np.sqrt(TRADING_DAYS_PER_YEAR)
        assert frame["volatility"].iloc[-1] == pytest.approx(expected, rel=1e-9)


class TestRsi:
    def test_is_100_for_a_monotonically_rising_series(self) -> None:
        frame = add_rsi(build_frame([float(100 + i) for i in range(40)]), window=14)
        assert frame["rsi"].iloc[-1] == pytest.approx(100.0)

    def test_is_low_for_a_monotonically_falling_series(self) -> None:
        frame = add_rsi(build_frame([float(200 - i) for i in range(40)]), window=14)
        assert frame["rsi"].iloc[-1] < 1.0

    def test_stays_within_bounds(self) -> None:
        rng = np.random.default_rng(3)
        closes = list(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300))))
        rsi = add_rsi(build_frame(closes))["rsi"].dropna()
        assert rsi.between(0, 100).all()

    def test_flat_series_gives_the_neutral_value(self) -> None:
        """No gains and no losses is 0/0; the guard must return 50, not NaN."""
        frame = add_rsi(build_frame([100.0] * 40), window=14)
        assert frame["rsi"].iloc[-1] == pytest.approx(50.0)


class TestBollinger:
    def test_bands_are_symmetric_about_the_middle(self) -> None:
        rng = np.random.default_rng(1)
        closes = list(100 + rng.normal(0, 2, 60))
        frame = add_bollinger_bands(build_frame(closes), window=20)
        row = frame.iloc[-1]
        assert row["bb_upper"] - row["bb_middle"] == pytest.approx(
            row["bb_middle"] - row["bb_lower"]
        )

    def test_percent_b_is_half_at_the_middle_band(self) -> None:
        rng = np.random.default_rng(2)
        closes = list(100 + rng.normal(0, 2, 60))
        frame = add_bollinger_bands(build_frame(closes), window=20)
        row = frame.iloc[-1]
        implied = (row["close"] - row["bb_lower"]) / (row["bb_upper"] - row["bb_lower"])
        assert row["bb_percent_b"] == pytest.approx(implied)


class TestDrawdown:
    def test_is_zero_while_making_new_highs(self) -> None:
        frame = add_drawdown(build_frame([100.0, 110.0, 120.0]))
        assert (frame["drawdown"] == 0.0).all()

    def test_measures_the_fall_from_the_running_peak(self) -> None:
        frame = add_drawdown(build_frame([100.0, 200.0, 150.0, 100.0]))
        assert frame["drawdown"].iloc[2] == pytest.approx(-0.25)
        assert frame["drawdown"].iloc[3] == pytest.approx(-0.50)

    def test_peak_never_decreases(self) -> None:
        frame = add_drawdown(build_frame([100.0, 200.0, 50.0, 60.0]))
        assert list(frame["peak"]) == [100.0, 200.0, 200.0, 200.0]


class TestStatistics:
    def test_total_return_is_exact(self) -> None:
        stats = compute_statistics(build_frame([100.0, 150.0]), "TEST")
        assert stats.total_return == pytest.approx(0.5)
        assert stats.first_close == 100.0
        assert stats.last_close == 150.0
        assert stats.bar_count == 2

    def test_empty_frame_returns_nones_not_nans(self) -> None:
        """NaN is not valid JSON and breaks strict client parsers."""
        stats = compute_statistics(bars_to_frame([]), "EMPTY")
        assert stats.bar_count == 0
        assert stats.total_return is None
        assert stats.sharpe_ratio is None

    def test_no_field_is_nan(self) -> None:
        stats = compute_statistics(build_frame([100.0] * 30), "FLAT")
        for name, value in stats.to_dict().items():
            if isinstance(value, float):
                assert np.isfinite(value), f"{name} is not JSON-safe"

    def test_sharpe_is_none_when_volatility_is_zero(self) -> None:
        """Zero volatility would divide by zero and produce inf."""
        stats = compute_statistics(build_frame([100.0] * 30), "FLAT")
        assert stats.sharpe_ratio is None

    def test_max_drawdown_is_negative_after_a_fall(self) -> None:
        stats = compute_statistics(build_frame([100.0, 200.0, 100.0]), "TEST")
        assert stats.max_drawdown == pytest.approx(-0.5)


class TestCorrelation:
    def test_identical_series_correlate_at_one(self) -> None:
        rng = np.random.default_rng(5)
        closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 100)))
        frame = build_frame(list(closes))
        matrix = correlation_matrix({"A": frame["close"], "B": frame["close"]})
        assert matrix.loc["A", "B"] == pytest.approx(1.0)

    def test_diagonal_is_one(self) -> None:
        rng = np.random.default_rng(6)
        a = build_frame(list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 80)))))
        b = build_frame(list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 80)))))
        matrix = correlation_matrix({"A": a["close"], "B": b["close"]})
        assert matrix.loc["A", "A"] == pytest.approx(1.0)
        assert matrix.loc["B", "B"] == pytest.approx(1.0)

    def test_aligns_on_dates_rather_than_position(self) -> None:
        """Different holiday calendars would otherwise compare Monday to Tuesday."""
        start = datetime(2024, 1, 1, tzinfo=UTC)
        a = pd.Series(
            [100.0, 101.0, 102.0, 103.0],
            index=pd.DatetimeIndex([start + timedelta(days=i) for i in range(4)]),
        )
        b = pd.Series(
            [50.0, 51.0, 52.0],
            index=pd.DatetimeIndex([start + timedelta(days=i) for i in (0, 2, 3)]),
        )
        matrix = correlation_matrix({"A": a, "B": b})
        assert matrix.shape == (2, 2)
        assert not np.isnan(matrix.loc["A", "B"])

    def test_empty_input(self) -> None:
        assert correlation_matrix({}).empty


class TestResample:
    def test_aggregates_each_column_correctly(self) -> None:
        closes = [float(i) for i in range(1, 15)]
        frame = build_frame(closes, volumes=[100] * 14)
        weekly = resample_ohlcv(frame, "W")

        assert weekly["volume"].sum() == frame["volume"].sum(), "volume must be conserved"
        assert weekly["high"].max() <= frame["high"].max()
        assert weekly["open"].iloc[0] == frame["open"].iloc[0], "first open of the period"
        assert weekly["close"].iloc[-1] == frame["close"].iloc[-1], "last close of the period"

    def test_empty_frame_passes_through(self) -> None:
        assert resample_ohlcv(bars_to_frame([]), "W").empty


class TestIterFrameRecords:
    def test_yields_chunks_of_the_requested_size(self) -> None:
        frame = build_frame([float(i) for i in range(250)])
        chunks = list(iter_frame_records(frame, chunk_size=100))
        assert [len(c) for c in chunks] == [100, 100, 50]

    def test_output_is_json_serialisable(self) -> None:
        import json

        frame = enrich(build_frame([float(100 + i) for i in range(60)]))
        for chunk in iter_frame_records(frame, chunk_size=25):
            json.dumps(chunk)  # raises if NaN or Timestamp leaked through

    def test_nan_becomes_none(self) -> None:
        """Early indicator rows are NaN by design; they must serialise as null."""
        frame = enrich(build_frame([float(100 + i) for i in range(60)]))
        first = next(iter_frame_records(frame, chunk_size=10))[0]
        assert first["sma_20"] is None

    def test_empty_frame_yields_nothing(self) -> None:
        assert list(iter_frame_records(bars_to_frame([]))) == []


class TestEnrich:
    def test_adds_every_indicator_column(self) -> None:
        frame = enrich(build_frame([float(100 + i % 7) for i in range(120)]))
        for column in (
            "return_simple", "return_log", "sma_20", "ema_20",
            "volatility", "rsi", "bb_upper", "bb_lower", "drawdown",
        ):
            assert column in frame.columns

    def test_does_not_mutate_the_input(self) -> None:
        """Silent mutation of a caller's frame is a nasty class of bug."""
        original = build_frame([float(100 + i) for i in range(60)])
        before = list(original.columns)
        enrich(original)
        assert list(original.columns) == before

    def test_empty_frame_passes_through(self) -> None:
        assert enrich(bars_to_frame([])).empty
