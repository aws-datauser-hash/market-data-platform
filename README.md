# Market Data Platform

An async market data service on **FastAPI**, **SQLAlchemy 2.0** and **PostgreSQL**, with
thread-pool ingestion, vectorised pandas/numpy analytics and generator-based streaming
exports.

```bash
docker compose up                    # Postgres + API, migrations applied on start
open http://localhost:8000/docs

# or locally
pip install -e ".[dev]"
alembic upgrade head
python scripts/demo.py               # full pipeline, no network needed
uvicorn marketdata.api.main:app --reload
pytest                               # 178 tests
```

---

## What it does

- **Ingestion** — scrapes many symbols in parallel on a thread pool, with a shared rate
  limit, per-symbol retry and failure isolation
- **Storage** — PostgreSQL via SQLAlchemy 2.0 async, bulk `INSERT ... ON CONFLICT DO
  UPDATE`, Alembic migrations
- **Analytics** — returns, moving averages, RSI, Bollinger bands, realised volatility,
  drawdown, correlation, resampling — all vectorised
- **API** — 11 endpoints, three of them streaming (NDJSON and CSV) over a server-side
  cursor
- **Custom decorators** — `retry`, `rate_limit`, `ttl_cache`, `timed`, each working on
  both sync and async callables

---

## Architecture

```
   HTTP client
        │
        ▼
   ┌──────────────────────────────────────────────┐
   │  FastAPI (async)                             │
   │    middleware: request id, timing, throttle  │
   │    routes ──▶ repositories ──▶ analytics     │
   └──────────────────────────────────────────────┘
        │                              │
        │ asyncio.to_thread            │ async SQLAlchemy 2.0
        ▼                              ▼
   ┌────────────────────┐        ┌──────────────────┐
   │ ThreadPoolExecutor │        │   PostgreSQL     │
   │  shared TokenBucket│        │  asyncpg pool    │
   │  retry per symbol  │        │  server cursors  │
   └────────────────────┘        └──────────────────┘
```

Two concurrency models meet here, and the seam between them is the interesting part.
Scraping is blocking IO, so it runs on threads — the GIL is released around socket waits,
which is exactly where threads pay off. The database and HTTP layers are async. The two
are joined by `asyncio.to_thread`, so a blocking `requests.get` never runs on the event
loop. There is a test that proves it: a concurrent ticker keeps advancing while a scrape
is in flight.

---

## Design decisions worth defending

**Prices are `Numeric`/`Decimal` in storage, `float` only in analytics.** Binary floating
point cannot represent 0.10 exactly, so float money accumulates error. The conversion to
float happens once, at the analytics boundary, because numpy treats `Decimal` as `object`
dtype and every operation falls back to slow Python. Rounding error is irrelevant to a
volatility estimate and fatal to a ledger.

**Bulk upsert instead of ORM round trips.** `INSERT ... ON CONFLICT DO UPDATE` in chunks of
1,000 — one statement per chunk, executed by the database. The ORM alternative (select,
compare, update, per row) is one round trip per row. The chunk size is set by Postgres's
65,535 bound-parameter cap.

**Ingestion is idempotent.** The unique constraint on `(instrument_id, ts)` plus upsert
means re-running a failed scrape overwrites rather than duplicates. That property is what
makes retrying safe, and it is verified by test.

**Streaming uses a server-side cursor.** `stream_results` + `yield_per` keeps memory flat
whether the range is a thousand bars or ten million. NDJSON rather than a JSON array,
because the client can parse it line by line without waiting for a closing bracket.

**`ttl_cache` caches the awaited result, not the coroutine.** `functools.lru_cache` cannot
wrap a coroutine function usefully — it caches the coroutine object, which can only be
awaited once, so the second caller gets `RuntimeError: cannot reuse already awaited
coroutine`. There is a test for exactly this.

**One shared `TokenBucket` across all scraper threads.** Per-thread rate limiting would
multiply the intended rate by the worker count, which is how a polite-looking scraper gets
an IP banned. Token bucket rather than fixed window because a fixed window permits a burst
of `2n` across a boundary.

**Retry never retries `CancelledError`.** It inherits from `BaseException` precisely so
that shutdown is not swallowed by a broad handler. Jitter is on by default: without it, a
hundred workers that fail together back off in lockstep and hammer the recovering service
in synchronised waves.

**`expire_on_commit=False`.** With the default, every attribute access after a commit
triggers a refresh — which in async code means IO from attribute access, and a
`MissingGreenlet` error. Relationships are `lazy="raise"` for the same reason: a lazy load
that cannot be awaited should fail loudly at development time, not mysteriously in
production.

**A `UtcDateTime` type decorator normalises every timestamp.** PostgreSQL round-trips
`TIMESTAMPTZ` correctly, but SQLite has no timezone-aware type and hands back a naive
datetime — which raises `TypeError` the moment it meets an aware one. Normalising in one
place means the rest of the codebase can assume every datetime it reads is aware.

**Statistics return `None`, never `NaN`.** `NaN` serialises as the bare literal `NaN`,
which is not valid JSON and breaks strict client parsers.

---

## A bug the tests caught

`correlation_matrix` originally aligned prices onto a union index and computed returns
afterwards. When a symbol had a gap — a different holiday calendar, a missing day —
alignment inserted `NaN`, and every return touching a `NaN` became `NaN` too. One gap
destroyed two observations and could leave a pair with no usable overlap at all.

The fix computes returns on each series' own index and aligns afterwards, so a gap simply
produces one return spanning it. That is the honest treatment: the symbol really did move
that much between consecutive observations.

The failure mode is worth noting — it returned a confident `NaN` rather than crashing,
which is the kind of thing that survives to production.

---

## Testing

**178 tests.** They run against real PostgreSQL when one is reachable and fall back to
in-memory SQLite otherwise, so `pytest` works on a laptop with nothing installed while CI
exercises the real database. Postgres-specific behaviour is marked with `@requires_postgres`
and skipped rather than passing against a different engine.

| Suite | Tests | Covers |
|---|---|---|
| `test_decorators.py` | 37 | retry, backoff, token bucket, TTL cache, LRU eviction, timing |
| `test_analytics.py` | 38 | returns, indicators, statistics, correlation, resampling |
| `test_scraper.py` | 26 | HTML parsing, thread pool, retry, failure isolation |
| `test_repository.py` | 26 | upsert, idempotency, streaming, constraints, cascades |
| `test_api.py` | 40 | every endpoint, streaming, validation, OpenAPI |
| `test_ingestion.py` | 11 | end-to-end ingestion, audit trail, partial failure |

A few carry more weight than the rest:

- **`test_async_does_not_block_the_event_loop`** — schedules a ticker alongside a retrying
  async call and asserts the ticker advanced. Fails if the async branch ever uses
  `time.sleep`.
- **`test_caches_awaited_results_not_coroutines`** — awaits the same cached call twice.
  Fails with `cannot reuse already awaited coroutine` if the cache is naive.
- **`test_actually_uses_multiple_threads`** — four 50ms fetches must finish in under 180ms,
  which they cannot if the pool has silently become a serial loop.
- **`test_bulk_upsert_is_idempotent`** — the property the whole ingestion retry story rests
  on.
- **`test_early_indicator_rows_are_null_not_nan`** — a 20-day average genuinely has no
  value on day 1, and it must serialise as `null`.

---

## API

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | includes a real `SELECT 1` |
| GET | `/instruments` | paginated |
| POST | `/instruments` | 409 on duplicate |
| GET | `/instruments/{symbol}` | |
| GET | `/prices/{symbol}` | bounded page, limit capped at 5,000 |
| GET | `/prices/{symbol}/stream` | NDJSON, server-side cursor |
| GET | `/prices/{symbol}/export.csv` | streaming CSV |
| GET | `/analytics/{symbol}/statistics` | return, volatility, Sharpe, drawdown |
| GET | `/analytics/{symbol}/indicators` | streaming NDJSON, optional resample |
| POST | `/analytics/correlation` | correlation of daily log returns |
| POST | `/ingest` | scrape and store |

---

## Known limits and what I would do next

1. **Ingestion is synchronous.** `POST /ingest` blocks until the scrape finishes; fifty
   symbols can outlast any sensible HTTP timeout. The `ScrapeRun` audit row is already the
   seam where a task queue would attach — the endpoint would return `202` with a run id.
2. **API rate limiting is per process and keyed on client host.** Behind a proxy every
   request appears to come from the proxy, and the counters are not shared across replicas.
   Real deployments key on an authenticated principal and hold the buckets in Redis.
3. **No authentication.** Everything is open. This is a data platform demo, not a service
   ready to face the internet.
4. **`price_bars` is not partitioned.** At tens of millions of rows the composite index
   stops being enough; the table wants range partitioning by month, or TimescaleDB.
5. **`ttl_cache` has no single-flight guard.** Two concurrent misses for the same key both
   execute. That is the right trade for a cheap read-mostly cache and the wrong one if the
   underlying call is expensive.
6. **The scraper targets a synthetic fixture.** `SyntheticFetcher` renders a realistic page
   so the whole pipeline is exercised without hammering anyone's site. Pointing
   `url_template` at a real source is a one-line change — check their robots.txt and terms
   first.

---

## Layout

```
src/marketdata
├── core/        config (pydantic-settings), decorators
├── db/          models, session/engine, repositories
├── ingest/      scraper (thread pool), ingestion service
├── analytics/   indicators and statistics
└── api/         FastAPI app, routes, schemas
alembic/         migrations
scripts/demo.py  end-to-end demonstration
tests/           178 tests
```

Requires Python 3.12+. PostgreSQL 14+ recommended; the test suite falls back to SQLite.
