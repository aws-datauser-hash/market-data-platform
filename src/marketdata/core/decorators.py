"""Hand-written decorators: retry, rate limiting, caching and timing.

Every decorator here works on both sync and async callables. That duality is the whole
difficulty: ``async def`` functions return a coroutine the instant they are called, so a
decorator that wraps them with a plain ``def`` wrapper returns an un-awaited coroutine and
does nothing useful. Each decorator therefore branches on
:func:`inspect.iscoroutinefunction` and builds the matching wrapper.

Two rules are applied consistently:

* ``functools.wraps`` is used everywhere, so ``__name__``, ``__doc__`` and
  ``__wrapped__`` survive. Without it, introspection, Sphinx and FastAPI's signature
  inspection all break.
* State lives in the closure, not in globals, so two decorated functions never share a
  cache or a rate limiter by accident.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import random
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from typing import Any, ParamSpec, TypeVar

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


# ---------------------------------------------------------------------------
# retry
# ---------------------------------------------------------------------------


class RetryExhaustedError(RuntimeError):
    """Raised when every attempt failed.

    Chains the final exception via ``raise ... from`` so the original traceback is not
    lost, which is the usual complaint about retry wrappers.
    """

    def __init__(self, attempts: int, last_exception: BaseException) -> None:
        super().__init__(f"failed after {attempts} attempt(s): {last_exception!r}")
        self.attempts = attempts
        self.last_exception = last_exception


def retry(
    attempts: int = 3,
    *,
    delay: float = 0.1,
    backoff: float = 2.0,
    max_delay: float = 10.0,
    jitter: bool = True,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    on_retry: Callable[[int, BaseException, float], None] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Retry a call with exponential backoff and optional jitter.

    Jitter is on by default and matters more than it looks. If a hundred workers all
    fail against the same upstream at the same moment and all back off by exactly 1s,
    2s, 4s, they retry in lockstep and hammer the recovering service in synchronised
    waves. Randomising the delay spreads them out.

    The async branch uses ``asyncio.sleep``; using ``time.sleep`` inside a coroutine
    would block the entire event loop, stalling every other request in the process.

    ``asyncio.CancelledError`` is never retried: it inherits from ``BaseException`` in
    modern Python precisely so that shutdown is not swallowed by broad handlers.

    Args:
        attempts: Total tries, including the first. Must be >= 1.
        delay: Initial wait between attempts, in seconds.
        backoff: Multiplier applied to the delay after each failure.
        max_delay: Ceiling for the delay, so backoff cannot grow without bound.
        jitter: Randomise each delay within ``[0.5d, 1.5d]``.
        exceptions: Only these are retried; anything else propagates immediately.
        on_retry: Called as ``(attempt_number, exception, next_delay)``. Useful for
            metrics without coupling this module to a metrics library.
    """
    if attempts < 1:
        raise ValueError("attempts must be at least 1")

    def _next_delay(current: float) -> float:
        wait = min(current, max_delay)
        if jitter:
            wait *= 0.5 + random.random()
        return wait

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                current = delay
                last: BaseException | None = None
                for attempt in range(1, attempts + 1):
                    try:
                        return await func(*args, **kwargs)
                    except asyncio.CancelledError:
                        raise
                    except exceptions as exc:
                        last = exc
                        if attempt == attempts:
                            break
                        wait = _next_delay(current)
                        if on_retry is not None:
                            on_retry(attempt, exc, wait)
                        logger.warning(
                            "%s failed (attempt %d/%d): %r; retrying in %.3fs",
                            func.__qualname__, attempt, attempts, exc, wait,
                        )
                        await asyncio.sleep(wait)
                        current *= backoff
                assert last is not None
                raise RetryExhaustedError(attempts, last) from last

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            current = delay
            last: BaseException | None = None
            for attempt in range(1, attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last = exc
                    if attempt == attempts:
                        break
                    wait = _next_delay(current)
                    if on_retry is not None:
                        on_retry(attempt, exc, wait)
                    logger.warning(
                        "%s failed (attempt %d/%d): %r; retrying in %.3fs",
                        func.__qualname__, attempt, attempts, exc, wait,
                    )
                    time.sleep(wait)
                    current *= backoff
            assert last is not None
            raise RetryExhaustedError(attempts, last) from last

        return sync_wrapper  # type: ignore[return-value]

    return decorator


# ---------------------------------------------------------------------------
# rate limiting
# ---------------------------------------------------------------------------


@dataclass
class TokenBucket:
    """Thread-safe token bucket.

    Chosen over a fixed window because a fixed window allows a burst of ``2n`` calls
    across a window boundary — n at the end of one window, n at the start of the next —
    which is exactly the pattern that gets a scraper blocked.

    Tokens are refilled lazily from the elapsed clock rather than by a background
    timer: no extra thread, and no drift.

    ``time.monotonic`` is used rather than ``time.time`` because the wall clock can jump
    backwards (NTP, DST) and a negative elapsed interval would corrupt the bucket.
    """

    rate: float
    capacity: float
    _tokens: float = field(init=False)
    _updated_at: float = field(init=False)
    _lock: threading.Lock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.rate <= 0:
            raise ValueError("rate must be positive")
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")
        self._tokens = float(self.capacity)
        self._updated_at = time.monotonic()
        self._lock = threading.Lock()

    def _refill_locked(self, now: float) -> None:
        elapsed = max(0.0, now - self._updated_at)
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._updated_at = now

    def try_acquire(self, tokens: float = 1.0) -> bool:
        """Take tokens if available. Never blocks."""
        with self._lock:
            self._refill_locked(time.monotonic())
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def time_until_available(self, tokens: float = 1.0) -> float:
        """Seconds until ``tokens`` can be taken; ``0.0`` if they are available now."""
        with self._lock:
            self._refill_locked(time.monotonic())
            if self._tokens >= tokens:
                return 0.0
            return (tokens - self._tokens) / self.rate

    def acquire(self, tokens: float = 1.0) -> float:
        """Block until tokens are available. Returns how long it waited.

        The sleep happens outside the lock; sleeping while holding it would serialise
        every other caller behind this one.
        """
        waited = 0.0
        while True:
            wait = self.time_until_available(tokens)
            if wait <= 0 and self.try_acquire(tokens):
                return waited
            sleep_for = max(wait, 0.001)
            time.sleep(sleep_for)
            waited += sleep_for

    async def acquire_async(self, tokens: float = 1.0) -> float:
        """Async counterpart. Yields to the event loop instead of blocking it."""
        waited = 0.0
        while True:
            wait = self.time_until_available(tokens)
            if wait <= 0 and self.try_acquire(tokens):
                return waited
            sleep_for = max(wait, 0.001)
            await asyncio.sleep(sleep_for)
            waited += sleep_for


def rate_limit(
    calls_per_second: float,
    *,
    burst: int | None = None,
    bucket: TokenBucket | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Throttle a callable to a sustained rate, allowing a configurable burst.

    Pass a shared ``bucket`` to throttle several functions against one budget — the
    common case when a single upstream API imposes one quota across all its endpoints.

    The bucket is created once, at decoration time, and captured in the closure, so all
    calls share it. Creating it inside the wrapper would reset the budget on every call
    and enforce nothing at all.
    """
    limiter = bucket or TokenBucket(
        rate=calls_per_second, capacity=burst if burst is not None else max(1.0, calls_per_second)
    )

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                await limiter.acquire_async()
                return await func(*args, **kwargs)

            async_wrapper.bucket = limiter  # type: ignore[attr-defined]
            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            limiter.acquire()
            return func(*args, **kwargs)

        sync_wrapper.bucket = limiter  # type: ignore[attr-defined]
        return sync_wrapper  # type: ignore[return-value]

    return decorator


# ---------------------------------------------------------------------------
# caching
# ---------------------------------------------------------------------------


def _default_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Hashable:
    """Build a hashable key from a call signature.

    ``kwargs`` is sorted so ``f(a=1, b=2)`` and ``f(b=2, a=1)`` hit the same entry.
    Unhashable arguments raise ``TypeError`` here, which the wrapper turns into a cache
    bypass rather than a crash — a caching layer must never break a working call.
    """
    return (args, tuple(sorted(kwargs.items())))


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def ttl_cache(
    ttl: float = 60.0,
    *,
    maxsize: int = 128,
    key_func: Callable[[tuple[Any, ...], dict[str, Any]], Hashable] | None = None,
    typed: bool = False,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Memoise with a time-to-live and LRU eviction.

    ``functools.lru_cache`` is not enough here for two reasons: entries never expire,
    which is wrong for market data, and it cannot wrap a coroutine function usefully —
    it would cache the coroutine object, which can only be awaited once, so the second
    caller gets ``RuntimeError: cannot reuse already awaited coroutine``. This caches
    the awaited *result* instead.

    An ``OrderedDict`` gives O(1) LRU: ``move_to_end`` on read, ``popitem(last=False)``
    to evict the coldest entry.

    The async path deliberately does not lock around the underlying call, so two
    concurrent misses for the same key will both execute. Preventing that (a
    single-flight guard) costs a per-key lock and is worth adding only when the
    underlying call is expensive enough to care; for a read-mostly cache the duplicate
    work is cheaper than the coordination.
    """
    if ttl <= 0:
        raise ValueError("ttl must be positive")
    if maxsize < 1:
        raise ValueError("maxsize must be at least 1")

    make_key = key_func or _default_key

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        store: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        stats = CacheStats()
        lock = threading.Lock()

        def build_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Hashable:
            key = make_key(args, kwargs)
            if typed:
                key = (key, tuple(type(a) for a in args))
            return key

        def lookup(key: Hashable) -> tuple[bool, Any]:
            with lock:
                entry = store.get(key)
                if entry is None:
                    stats.misses += 1
                    return False, None
                expires_at, value = entry
                if time.monotonic() >= expires_at:
                    del store[key]
                    stats.expirations += 1
                    stats.misses += 1
                    return False, None
                store.move_to_end(key)
                stats.hits += 1
                return True, value

        def store_value(key: Hashable, value: Any) -> None:
            with lock:
                store[key] = (time.monotonic() + ttl, value)
                store.move_to_end(key)
                while len(store) > maxsize:
                    store.popitem(last=False)
                    stats.evictions += 1

        def cache_clear() -> None:
            with lock:
                store.clear()

        def cache_info() -> CacheStats:
            return stats

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                try:
                    key = build_key(args, kwargs)
                    hash(key)
                except TypeError:
                    # Unhashable argument: bypass the cache rather than fail the call.
                    return await func(*args, **kwargs)
                found, value = lookup(key)
                if found:
                    return value
                result = await func(*args, **kwargs)
                store_value(key, result)
                return result

            wrapper: Any = async_wrapper
        else:

            @functools.wraps(func)
            def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                try:
                    key = build_key(args, kwargs)
                    hash(key)
                except TypeError:
                    return func(*args, **kwargs)
                found, value = lookup(key)
                if found:
                    return value
                result = func(*args, **kwargs)
                store_value(key, result)
                return result

            wrapper = sync_wrapper

        wrapper.cache_clear = cache_clear
        wrapper.cache_info = cache_info
        wrapper.cache_size = lambda: len(store)
        return wrapper  # type: ignore[return-value]

    return decorator


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------


def timed(
    label: str | None = None,
    *,
    sink: Callable[[str, float], None] | None = None,
    level: int = logging.DEBUG,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Measure wall-clock duration and report it.

    ``time.perf_counter`` rather than ``time.time``: it is monotonic and has far higher
    resolution, which matters when the thing being measured takes microseconds.

    The measurement is in a ``finally`` block so failed calls are timed too — a slow
    failure is usually more interesting than a slow success.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        name = label or func.__qualname__

        def report(elapsed: float) -> None:
            if sink is not None:
                sink(name, elapsed)
            else:
                logger.log(level, "%s took %.4fs", name, elapsed)

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                started = time.perf_counter()
                try:
                    return await func(*args, **kwargs)
                finally:
                    report(time.perf_counter() - started)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            started = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                report(time.perf_counter() - started)

        return sync_wrapper  # type: ignore[return-value]

    return decorator


def chunked(iterable: Iterable[Any], size: int) -> Any:
    """Yield lists of at most ``size`` items from any iterable.

    A generator, so an arbitrarily large source is never materialised — the same reason
    the ingestion and streaming paths use generators throughout.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    batch: list[Any] = []
    for item in iterable:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


__all__ = [
    "CacheStats",
    "RetryExhaustedError",
    "TokenBucket",
    "chunked",
    "rate_limit",
    "retry",
    "timed",
    "ttl_cache",
]
