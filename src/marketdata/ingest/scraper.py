"""Web scraping on a thread pool.

Threads, not asyncio, and the reason is worth stating precisely: the GIL is released
around blocking IO, so while one thread waits on a socket the others run. Scraping is
almost entirely socket wait, so threads give real parallelism here. They would give
nothing for CPU-bound work, where the GIL is held and processes are the answer.

The pool runs inside :func:`asyncio.to_thread` from the async ingestion service, so
blocking ``requests`` calls never touch the event loop.
"""

from __future__ import annotations

import logging
import random
import threading
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Protocol

from bs4 import BeautifulSoup

from marketdata.core.decorators import TokenBucket, retry

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ScrapedBar:
    """One parsed OHLCV row.

    ``slots=True`` because a large scrape produces a lot of these and slots drop the
    per-instance ``__dict__``; ``frozen=True`` because a parsed bar is a value, and
    making it immutable removes a whole class of accidental-mutation bugs when the same
    object is handed to several consumers.
    """

    symbol: str
    ts: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int
    source: str = "scraper"

    def as_row(self, instrument_id: int) -> dict[str, Any]:
        """Shape for :meth:`PriceRepository.bulk_upsert`."""
        return {
            "instrument_id": instrument_id,
            "ts": self.ts,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "source": self.source,
        }


@dataclass
class ScrapeResult:
    symbol: str
    bars: list[ScrapedBar] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class HtmlFetcher(Protocol):
    """Anything that turns a URL into HTML.

    A Protocol rather than a concrete class so tests inject a fake without patching the
    network, and so a different transport can be swapped in without touching the parser.
    """

    def __call__(self, url: str, *, timeout: float) -> str: ...


class RequestsFetcher:
    """Real HTTP fetcher backed by ``requests``.

    One :class:`requests.Session` per thread, kept in a :class:`threading.local`.
    ``Session`` is not documented as thread-safe, and sharing one across a pool
    produces rare, unreproducible connection errors. Per-thread sessions still reuse
    connections — which is the point of using a Session at all — without the sharing.
    """

    def __init__(self, user_agent: str) -> None:
        self.user_agent = user_agent
        self._local = threading.local()

    @property
    def session(self) -> Any:
        import requests

        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": self.user_agent})
            self._local.session = session
        return session

    def __call__(self, url: str, *, timeout: float) -> str:
        response = self.session.get(url, timeout=timeout)
        response.raise_for_status()
        return response.text


def parse_price_table(html: str, symbol: str, *, source: str = "scraper") -> list[ScrapedBar]:
    """Parse an OHLCV table out of an HTML page.

    Tolerant on purpose. Scraped HTML is not an API: columns get reordered, thousands
    separators appear, cells go missing. A parser that raises on the first malformed row
    loses the entire page, so rows that cannot be parsed are logged and skipped while the
    rest are kept.

    Expects a ``<table>`` whose header row names the columns; header lookup is by name,
    not position, so column reordering does not silently swap high and low.
    """
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        return []

    header_cells = [th.get_text(strip=True).lower() for th in table.find_all("th")]
    if not header_cells:
        first_row = table.find("tr")
        if first_row is None:
            return []
        header_cells = [td.get_text(strip=True).lower() for td in first_row.find_all("td")]

    def column_index(*names: str) -> int | None:
        for name in names:
            if name in header_cells:
                return header_cells.index(name)
        return None

    idx_date = column_index("date", "timestamp", "ts")
    idx_open = column_index("open")
    idx_high = column_index("high")
    idx_low = column_index("low")
    idx_close = column_index("close", "close*", "adj close")
    idx_volume = column_index("volume")

    if None in (idx_date, idx_open, idx_high, idx_low, idx_close):
        logger.warning("%s: table is missing required columns %s", symbol, header_cells)
        return []

    required = [i for i in (idx_date, idx_open, idx_high, idx_low, idx_close) if i is not None]
    widest_required_column = max(required)

    bars: list[ScrapedBar] = []
    for row in table.find_all("tr"):
        cells = [td.get_text(strip=True) for td in row.find_all("td")]
        if len(cells) <= widest_required_column:
            continue
        try:
            ts = _parse_timestamp(cells[idx_date])
            bar = ScrapedBar(
                symbol=symbol.upper(),
                ts=ts,
                open=_parse_decimal(cells[idx_open]),
                high=_parse_decimal(cells[idx_high]),
                low=_parse_decimal(cells[idx_low]),
                close=_parse_decimal(cells[idx_close]),
                volume=_parse_int(cells[idx_volume]) if idx_volume is not None else 0,
                source=source,
            )
        except (ValueError, ArithmeticError, IndexError) as exc:
            logger.debug("%s: skipping unparseable row %r (%s)", symbol, cells, exc)
            continue
        if bar.high < bar.low:
            logger.debug("%s: skipping row where high < low: %r", symbol, cells)
            continue
        bars.append(bar)

    return bars


def _parse_decimal(raw: str) -> Decimal:
    cleaned = raw.replace(",", "").replace("$", "").strip()
    if not cleaned or cleaned in {"-", "—", "N/A"}:
        raise ValueError(f"not a number: {raw!r}")
    return Decimal(cleaned)


def _parse_int(raw: str) -> int:
    cleaned = raw.replace(",", "").strip()
    if not cleaned or cleaned in {"-", "—", "N/A"}:
        return 0
    return int(Decimal(cleaned))


def _parse_timestamp(raw: str) -> datetime:
    text = raw.strip()
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%b %d, %Y", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"unrecognised date: {raw!r}") from exc
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


class MarketDataScraper:
    """Fetches and parses price pages for many symbols in parallel.

    A single shared :class:`TokenBucket` throttles the whole pool, not each thread. Per
    thread limiting would multiply the intended rate by the worker count, which is how a
    polite-looking scraper gets an IP banned.
    """

    def __init__(
        self,
        *,
        fetcher: HtmlFetcher,
        url_template: str = "https://example.invalid/quote/{symbol}/history",
        max_workers: int = 8,
        requests_per_second: float = 5.0,
        timeout: float = 10.0,
        attempts: int = 3,
        source: str = "scraper",
    ) -> None:
        self.fetcher = fetcher
        self.url_template = url_template
        self.max_workers = max_workers
        self.timeout = timeout
        self.attempts = attempts
        self.source = source
        self.bucket = TokenBucket(rate=requests_per_second, capacity=max(1.0, requests_per_second))

    def fetch_one(self, symbol: str) -> ScrapeResult:
        """Fetch and parse a single symbol. Runs on a worker thread.

        Retry is applied here rather than around the whole batch so one flaky symbol
        does not force a re-fetch of every other symbol in the run.
        """

        @retry(
            attempts=self.attempts,
            delay=0.2,
            backoff=2.0,
            exceptions=(OSError, ValueError, RuntimeError),
        )
        def _attempt() -> list[ScrapedBar]:
            self.bucket.acquire()  # shared budget across all worker threads
            url = self.url_template.format(symbol=symbol.upper())
            html = self.fetcher(url, timeout=self.timeout)
            return parse_price_table(html, symbol, source=self.source)

        try:
            return ScrapeResult(symbol=symbol.upper(), bars=_attempt())
        except Exception as exc:
            logger.warning("scrape failed for %s: %r", symbol, exc)
            return ScrapeResult(symbol=symbol.upper(), error=repr(exc))

    def scrape(self, symbols: Sequence[str]) -> Iterator[ScrapeResult]:
        """Scrape many symbols, yielding results as they complete.

        A generator, so the caller can begin writing the first symbol's bars while the
        rest are still in flight — and so a very large symbol list never has all its
        results resident at once.

        ``as_completed`` rather than ``executor.map`` because map yields in submission
        order, which means one slow symbol blocks every result behind it.
        """
        if not symbols:
            return

        with ThreadPoolExecutor(
            max_workers=self.max_workers, thread_name_prefix="scraper"
        ) as executor:
            futures = {executor.submit(self.fetch_one, symbol): symbol for symbol in symbols}
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    yield future.result()
                except Exception as exc:
                    logger.exception("worker crashed for %s", symbol)
                    yield ScrapeResult(symbol=symbol.upper(), error=repr(exc))

    def scrape_all(self, symbols: Sequence[str]) -> list[ScrapeResult]:
        """Eager wrapper around :meth:`scrape` for callers that want a list."""
        return list(self.scrape(symbols))


class SyntheticFetcher:
    """Deterministic fake that renders a plausible price page.

    Lets the whole ingestion path — pool, throttle, retry, parser, upsert — be exercised
    end to end in tests and in the demo without touching the network. Seeded per symbol,
    so the same symbol always produces the same series and assertions stay stable.
    """

    def __init__(
        self,
        *,
        days: int = 120,
        start_price: float = 100.0,
        failure_symbols: Sequence[str] = (),
        malformed_symbols: Sequence[str] = (),
    ) -> None:
        self.days = days
        self.start_price = start_price
        self.failure_symbols = {s.upper() for s in failure_symbols}
        self.malformed_symbols = {s.upper() for s in malformed_symbols}
        self.call_count = 0
        self._lock = threading.Lock()

    def __call__(self, url: str, *, timeout: float) -> str:
        with self._lock:
            self.call_count += 1

        symbol = url.rstrip("/").split("/")[-2].upper() if "/history" in url else url.split("/")[-1]
        symbol = symbol.upper()

        if symbol in self.failure_symbols:
            raise OSError(f"synthetic network failure for {symbol}")
        if symbol in self.malformed_symbols:
            return "<html><body><p>no table here</p></body></html>"

        rng = random.Random(hash(symbol) & 0xFFFFFFFF)
        price = self.start_price
        rows: list[str] = []
        start = datetime.now(UTC).replace(
            hour=0, minute=0, second=0, microsecond=0
        ) - timedelta(days=self.days)

        for day in range(self.days):
            drift = rng.uniform(-0.02, 0.021)
            open_px = price
            close_px = max(1.0, open_px * (1 + drift))
            high_px = max(open_px, close_px) * (1 + abs(rng.gauss(0, 0.004)))
            low_px = min(open_px, close_px) * (1 - abs(rng.gauss(0, 0.004)))
            volume = int(abs(rng.gauss(1_000_000, 250_000)))
            ts = (start + timedelta(days=day)).strftime("%Y-%m-%d")
            rows.append(
                f"<tr><td>{ts}</td><td>{open_px:.2f}</td><td>{high_px:.2f}</td>"
                f"<td>{low_px:.2f}</td><td>{close_px:.2f}</td><td>{volume:,}</td></tr>"
            )
            price = close_px

        body = "".join(rows)
        return (
            "<html><body><table>"
            "<tr><th>Date</th><th>Open</th><th>High</th><th>Low</th>"
            "<th>Close</th><th>Volume</th></tr>"
            f"{body}</table></body></html>"
        )


__all__ = [
    "HtmlFetcher",
    "MarketDataScraper",
    "RequestsFetcher",
    "ScrapeResult",
    "ScrapedBar",
    "SyntheticFetcher",
    "parse_price_table",
]
