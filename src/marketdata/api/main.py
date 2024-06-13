"""Application factory, lifespan management and middleware."""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from marketdata import __version__
from marketdata.api.routes import router
from marketdata.core.config import Settings, get_settings
from marketdata.core.decorators import TokenBucket
from marketdata.db.session import dispose_engine, get_engine
from marketdata.ingest.scraper import MarketDataScraper, RequestsFetcher

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start-up and shut-down hooks.

    Expensive, long-lived objects are built once here rather than per request. The
    scraper in particular must be a singleton: its rate-limit bucket is what keeps the
    service polite, and a per-request instance would reset the budget every time.

    Disposing the engine on shutdown matters under a process manager that restarts
    workers — leaked connections accumulate on the Postgres side, where each one is a
    process, until the server refuses new ones.
    """
    settings: Settings = get_settings()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )

    get_engine()

    fetcher = RequestsFetcher(user_agent=settings.scraper_user_agent)
    app.state.scraper = MarketDataScraper(
        fetcher=fetcher,
        max_workers=settings.scraper_max_workers,
        requests_per_second=settings.scraper_requests_per_second,
        timeout=settings.scraper_timeout_seconds,
    )
    app.state.rate_buckets = defaultdict(
        lambda: TokenBucket(
            rate=settings.api_rate_limit_per_minute / 60.0,
            capacity=settings.api_rate_limit_per_minute,
        )
    )
    logger.info("market data platform %s started", __version__)

    try:
        yield
    finally:
        await dispose_engine()
        logger.info("market data platform stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application.

    A factory rather than a module-level ``app`` so tests can construct an isolated
    instance with their own settings, and so nothing connects to a database at import
    time.
    """
    settings = settings or get_settings()

    app = FastAPI(
        title="Market Data Platform",
        version=__version__,
        description=(
            "Async market data service: thread-pool ingestion, PostgreSQL storage, "
            "pandas/numpy analytics and streaming exports."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Attach a request id and timing to every response.

        The request id is echoed in a header and in the log line, which is what makes a
        user-reported failure traceable to a specific log entry.
        """
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - started
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = f"{elapsed:.4f}"
        logger.info(
            "%s %s -> %d in %.4fs [%s]",
            request.method, request.url.path, response.status_code, elapsed, request_id,
        )
        return response

    @app.middleware("http")
    async def rate_limit_requests(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Per-client token bucket.

        Keyed on client host, which is honest but naive: behind a proxy every request
        appears to come from the proxy. A real deployment keys on an authenticated
        principal or a validated ``X-Forwarded-For``, and holds the counters in Redis so
        the limit is shared across replicas rather than per process.
        """
        if request.url.path in {"/health", "/docs", "/openapi.json", "/redoc"}:
            return await call_next(request)

        buckets = getattr(request.app.state, "rate_buckets", None)
        if buckets is None:
            return await call_next(request)

        client = request.client.host if request.client else "unknown"
        bucket: TokenBucket = buckets[client]
        if not bucket.try_acquire():
            retry_after = max(1, int(bucket.time_until_available() + 0.5))
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "rate limit exceeded", "code": "rate_limited"},
                headers={"Retry-After": str(retry_after)},
            )
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def handle_value_error(request: Request, exc: ValueError) -> JSONResponse:
        """Turn a domain ValueError into a 400 rather than a 500.

        A bad symbol is the caller's problem; leaking it as a 500 both misleads the
        client and pollutes the error budget with failures the service did not cause.
        """
        logger.warning("value error on %s: %s", request.url.path, exc)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc), "code": "invalid_request"},
        )

    app.include_router(router)
    return app


app = create_app()

__all__ = ["app", "create_app", "lifespan"]
