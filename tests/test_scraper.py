"""Tests for the thread-pool scraper and the HTML parser."""

from __future__ import annotations

import threading
import time
from decimal import Decimal

import pytest

from marketdata.ingest.scraper import (
    MarketDataScraper,
    SyntheticFetcher,
    parse_price_table,
)

GOOD_TABLE = """
<html><body><table>
<tr><th>Date</th><th>Open</th><th>High</th><th>Low</th><th>Close</th><th>Volume</th></tr>
<tr><td>2024-01-02</td><td>100.50</td><td>102.00</td><td>99.75</td><td>101.25</td><td>1,234,567</td></tr>
<tr><td>2024-01-03</td><td>101.25</td><td>103.50</td><td>101.00</td><td>103.00</td><td>2,345,678</td></tr>
</table></body></html>
"""


class TestParser:
    def test_parses_a_well_formed_table(self) -> None:
        bars = parse_price_table(GOOD_TABLE, "AAPL")
        assert len(bars) == 2
        first = bars[0]
        assert first.symbol == "AAPL"
        assert first.open == Decimal("100.50")
        assert first.close == Decimal("101.25")
        assert first.volume == 1_234_567, "thousands separators must be stripped"

    def test_prices_stay_decimal(self) -> None:
        """Parsing to float here would lose precision before it ever reaches the DB."""
        bars = parse_price_table(GOOD_TABLE, "AAPL")
        assert isinstance(bars[0].close, Decimal)

    def test_timestamps_are_timezone_aware(self) -> None:
        bars = parse_price_table(GOOD_TABLE, "AAPL")
        assert bars[0].ts.tzinfo is not None

    def test_reads_columns_by_name_not_position(self) -> None:
        """Reordered columns must not silently swap high and low."""
        reordered = """
        <table>
        <tr><th>Date</th><th>Close</th><th>Open</th><th>Low</th><th>High</th><th>Volume</th></tr>
        <tr><td>2024-01-02</td><td>101.25</td><td>100.50</td><td>99.75</td><td>102.00</td><td>1000</td></tr>
        </table>
        """
        bar = parse_price_table(reordered, "AAPL")[0]
        assert bar.open == Decimal("100.50")
        assert bar.close == Decimal("101.25")
        assert bar.high == Decimal("102.00")
        assert bar.low == Decimal("99.75")

    def test_skips_unparseable_rows_but_keeps_the_rest(self) -> None:
        """One bad row must not cost the whole page."""
        mixed = """
        <table>
        <tr><th>Date</th><th>Open</th><th>High</th><th>Low</th><th>Close</th><th>Volume</th></tr>
        <tr><td>2024-01-02</td><td>100</td><td>102</td><td>99</td><td>101</td><td>1000</td></tr>
        <tr><td>2024-01-03</td><td>-</td><td>N/A</td><td>-</td><td>-</td><td>-</td></tr>
        <tr><td>2024-01-04</td><td>103</td><td>105</td><td>102</td><td>104</td><td>2000</td></tr>
        </table>
        """
        bars = parse_price_table(mixed, "AAPL")
        assert len(bars) == 2

    def test_rejects_rows_where_high_is_below_low(self) -> None:
        impossible = """
        <table>
        <tr><th>Date</th><th>Open</th><th>High</th><th>Low</th><th>Close</th><th>Volume</th></tr>
        <tr><td>2024-01-02</td><td>100</td><td>90</td><td>110</td><td>101</td><td>1000</td></tr>
        </table>
        """
        assert parse_price_table(impossible, "AAPL") == []

    def test_missing_table_returns_empty(self) -> None:
        assert parse_price_table("<html><body>nothing</body></html>", "AAPL") == []

    def test_missing_required_columns_returns_empty(self) -> None:
        incomplete = "<table><tr><th>Date</th><th>Close</th></tr></table>"
        assert parse_price_table(incomplete, "AAPL") == []

    @pytest.mark.parametrize(
        "date_text",
        ["2024-01-02", "Jan 02, 2024", "02/01/2024", "2024-01-02 00:00:00"],
    )
    def test_accepts_several_date_formats(self, date_text: str) -> None:
        html = f"""
        <table>
        <tr><th>Date</th><th>Open</th><th>High</th><th>Low</th><th>Close</th><th>Volume</th></tr>
        <tr><td>{date_text}</td><td>100</td><td>102</td><td>99</td><td>101</td><td>1000</td></tr>
        </table>
        """
        assert len(parse_price_table(html, "AAPL")) == 1

    def test_missing_volume_column_defaults_to_zero(self) -> None:
        html = """
        <table>
        <tr><th>Date</th><th>Open</th><th>High</th><th>Low</th><th>Close</th></tr>
        <tr><td>2024-01-02</td><td>100</td><td>102</td><td>99</td><td>101</td></tr>
        </table>
        """
        assert parse_price_table(html, "AAPL")[0].volume == 0


class TestScrapedBar:
    def test_is_immutable(self) -> None:
        bar = parse_price_table(GOOD_TABLE, "AAPL")[0]
        with pytest.raises(AttributeError):
            bar.close = Decimal("999")  # type: ignore[misc]

    def test_as_row_shapes_for_bulk_upsert(self) -> None:
        row = parse_price_table(GOOD_TABLE, "AAPL")[0].as_row(instrument_id=7)
        assert row["instrument_id"] == 7
        assert set(row) == {
            "instrument_id", "ts", "open", "high", "low", "close", "volume", "source"
        }


class TestScraper:
    def test_scrapes_every_symbol(self) -> None:
        scraper = MarketDataScraper(
            fetcher=SyntheticFetcher(days=30), requests_per_second=1_000.0
        )
        results = scraper.scrape_all(["AAPL", "MSFT", "GOOG"])
        assert len(results) == 3
        assert all(result.ok for result in results)
        assert all(len(result.bars) == 30 for result in results)

    def test_one_failure_does_not_kill_the_batch(self) -> None:
        """Per-symbol isolation is the whole point of catching inside the worker."""
        scraper = MarketDataScraper(
            fetcher=SyntheticFetcher(days=10, failure_symbols=["BAD"]),
            requests_per_second=1_000.0,
            attempts=1,
        )
        results = {r.symbol: r for r in scraper.scrape_all(["AAPL", "BAD", "MSFT"])}

        assert results["AAPL"].ok
        assert results["MSFT"].ok
        assert not results["BAD"].ok
        assert results["BAD"].error is not None

    def test_retries_a_failing_symbol(self) -> None:
        fetcher = SyntheticFetcher(days=10, failure_symbols=["BAD"])
        scraper = MarketDataScraper(
            fetcher=fetcher, requests_per_second=1_000.0, attempts=3
        )
        scraper.scrape_all(["BAD"])
        assert fetcher.call_count == 3, "each attempt should hit the fetcher"

    def test_malformed_page_yields_no_bars_without_raising(self) -> None:
        scraper = MarketDataScraper(
            fetcher=SyntheticFetcher(days=10, malformed_symbols=["UGLY"]),
            requests_per_second=1_000.0,
        )
        result = scraper.scrape_all(["UGLY"])[0]
        assert result.ok, "an empty page is not an error"
        assert result.bars == []

    def test_empty_symbol_list(self) -> None:
        scraper = MarketDataScraper(fetcher=SyntheticFetcher(), requests_per_second=1_000.0)
        assert scraper.scrape_all([]) == []

    def test_scrape_is_a_generator(self) -> None:
        """Results stream out as they complete rather than in one batch at the end."""
        scraper = MarketDataScraper(
            fetcher=SyntheticFetcher(days=5), requests_per_second=1_000.0
        )
        stream = scraper.scrape(["AAPL", "MSFT"])
        assert hasattr(stream, "__next__")
        assert next(stream).symbol in {"AAPL", "MSFT"}
        list(stream)  # drain so the executor shuts down cleanly

    def test_actually_uses_multiple_threads(self) -> None:
        """Confirms the pool is real, not an accidental serial loop."""
        seen: set[int] = set()
        lock = threading.Lock()

        def slow_fetcher(url: str, *, timeout: float) -> str:
            with lock:
                seen.add(threading.get_ident())
            time.sleep(0.05)
            return GOOD_TABLE

        scraper = MarketDataScraper(
            fetcher=slow_fetcher, max_workers=4, requests_per_second=1_000.0
        )
        started = time.monotonic()
        scraper.scrape_all(["A", "B", "C", "D"])
        elapsed = time.monotonic() - started

        assert len(seen) > 1, "work should be spread across threads"
        assert elapsed < 0.18, "four 50ms fetches on 4 threads should not serialise"

    def test_shares_one_rate_budget_across_all_workers(self) -> None:
        """Per-thread limiting would multiply the intended rate by the worker count."""
        scraper = MarketDataScraper(
            fetcher=lambda url, *, timeout: GOOD_TABLE,
            max_workers=4,
            requests_per_second=20.0,
        )
        started = time.monotonic()
        scraper.scrape_all(["A", "B", "C", "D", "E", "F", "G", "H"])
        elapsed = time.monotonic() - started

        # capacity 20 then 20/s: 8 calls fit inside the initial burst, so the useful
        # assertion is that the shared bucket exists and was drawn down by every worker.
        assert scraper.bucket.try_acquire(tokens=13.0) is False
        assert elapsed < 2.0


class TestSyntheticFetcher:
    def test_is_deterministic_per_symbol(self) -> None:
        """Stable data keeps numeric assertions in other tests from flaking."""
        first = parse_price_table(SyntheticFetcher(days=20)("x/AAPL/history", timeout=1), "AAPL")
        second = parse_price_table(SyntheticFetcher(days=20)("x/AAPL/history", timeout=1), "AAPL")
        assert [b.close for b in first] == [b.close for b in second]

    def test_different_symbols_differ(self) -> None:
        fetcher = SyntheticFetcher(days=20)
        aapl = parse_price_table(fetcher("x/AAPL/history", timeout=1), "AAPL")
        msft = parse_price_table(fetcher("x/MSFT/history", timeout=1), "MSFT")
        assert [b.close for b in aapl] != [b.close for b in msft]

    def test_generates_valid_bars(self) -> None:
        bars = parse_price_table(SyntheticFetcher(days=50)("x/AAPL/history", timeout=1), "AAPL")
        assert len(bars) == 50
        assert all(bar.high >= bar.low for bar in bars)
        assert all(bar.volume >= 0 for bar in bars)
