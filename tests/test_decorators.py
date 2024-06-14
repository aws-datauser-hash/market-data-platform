"""Tests for the custom decorators.

Each decorator is tested on both the sync and async path, because the two use entirely
separate wrapper implementations and it is easy for one to drift.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from marketdata.core.decorators import (
    RetryExhaustedError,
    TokenBucket,
    chunked,
    rate_limit,
    retry,
    timed,
    ttl_cache,
)


class TestRetry:
    def test_returns_on_first_success(self) -> None:
        calls = []

        @retry(attempts=3, delay=0.001, jitter=False)
        def works() -> str:
            calls.append(1)
            return "ok"

        assert works() == "ok"
        assert len(calls) == 1, "a successful call must not be retried"

    def test_retries_until_success(self) -> None:
        calls = []

        @retry(attempts=5, delay=0.001, jitter=False)
        def flaky() -> str:
            calls.append(1)
            if len(calls) < 3:
                raise ConnectionError("transient")
            return "recovered"

        assert flaky() == "recovered"
        assert len(calls) == 3

    def test_raises_retry_exhausted_chaining_the_cause(self) -> None:
        @retry(attempts=2, delay=0.001, jitter=False)
        def always_fails() -> None:
            raise ValueError("permanent")

        with pytest.raises(RetryExhaustedError) as info:
            always_fails()

        assert info.value.attempts == 2
        # The original exception must survive, or debugging becomes guesswork.
        assert isinstance(info.value.__cause__, ValueError)
        assert isinstance(info.value.last_exception, ValueError)

    def test_unlisted_exception_propagates_immediately(self) -> None:
        calls = []

        @retry(attempts=5, delay=0.001, jitter=False, exceptions=(ConnectionError,))
        def wrong_error() -> None:
            calls.append(1)
            raise TypeError("not retryable")

        with pytest.raises(TypeError):
            wrong_error()
        assert len(calls) == 1, "only listed exception types should be retried"

    def test_backoff_grows_between_attempts(self) -> None:
        delays: list[float] = []

        @retry(
            attempts=4,
            delay=0.01,
            backoff=2.0,
            jitter=False,
            on_retry=lambda attempt, exc, wait: delays.append(wait),
        )
        def always_fails() -> None:
            raise RuntimeError("boom")

        with pytest.raises(RetryExhaustedError):
            always_fails()

        assert delays == pytest.approx([0.01, 0.02, 0.04])

    def test_max_delay_caps_backoff(self) -> None:
        delays: list[float] = []

        @retry(
            attempts=5,
            delay=0.01,
            backoff=10.0,
            max_delay=0.03,
            jitter=False,
            on_retry=lambda attempt, exc, wait: delays.append(wait),
        )
        def always_fails() -> None:
            raise RuntimeError("boom")

        with pytest.raises(RetryExhaustedError):
            always_fails()

        assert max(delays) <= 0.03

    def test_preserves_function_metadata(self) -> None:
        @retry(attempts=2)
        def documented() -> None:
            """Original docstring."""

        assert documented.__name__ == "documented"
        assert documented.__doc__ == "Original docstring."
        assert hasattr(documented, "__wrapped__")

    def test_rejects_zero_attempts(self) -> None:
        with pytest.raises(ValueError):
            retry(attempts=0)

    @pytest.mark.asyncio
    async def test_async_retries(self) -> None:
        calls = []

        @retry(attempts=3, delay=0.001, jitter=False)
        async def flaky() -> str:
            calls.append(1)
            if len(calls) < 3:
                raise ConnectionError("transient")
            return "recovered"

        assert await flaky() == "recovered"
        assert len(calls) == 3

    @pytest.mark.asyncio
    async def test_async_does_not_block_the_event_loop(self) -> None:
        """The async branch must use asyncio.sleep, not time.sleep.

        If it blocked, the concurrently scheduled ticker below could not run while the
        retry was backing off, and the counter would stay near zero.
        """
        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            for _ in range(30):
                ticks += 1
                await asyncio.sleep(0.002)

        @retry(attempts=3, delay=0.02, jitter=False)
        async def slow_failer() -> None:
            raise ConnectionError("transient")

        task = asyncio.create_task(ticker())
        with pytest.raises(RetryExhaustedError):
            await slow_failer()
        await task

        assert ticks > 5, "the event loop was blocked during backoff"

    @pytest.mark.asyncio
    async def test_cancellation_is_not_retried(self) -> None:
        """CancelledError must propagate so shutdown is not swallowed."""
        calls = []

        @retry(attempts=5, delay=0.001, jitter=False, exceptions=(BaseException,))
        async def cancelled() -> None:
            calls.append(1)
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await cancelled()
        assert len(calls) == 1


class TestTokenBucket:
    def test_allows_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        assert all(bucket.try_acquire() for _ in range(5))
        assert not bucket.try_acquire(), "capacity should be exhausted"

    def test_refills_over_time(self) -> None:
        bucket = TokenBucket(rate=100.0, capacity=2)
        assert bucket.try_acquire()
        assert bucket.try_acquire()
        assert not bucket.try_acquire()
        time.sleep(0.05)  # 100/s for 50ms -> ~5 tokens, capped at 2
        assert bucket.try_acquire()

    def test_never_exceeds_capacity_when_idle(self) -> None:
        bucket = TokenBucket(rate=1000.0, capacity=3)
        time.sleep(0.05)
        assert sum(bucket.try_acquire() for _ in range(10)) == 3

    def test_blocking_acquire_enforces_the_rate(self) -> None:
        bucket = TokenBucket(rate=50.0, capacity=1)
        bucket.try_acquire()
        started = time.monotonic()
        bucket.acquire()
        assert time.monotonic() - started >= 0.01

    def test_rejects_invalid_configuration(self) -> None:
        with pytest.raises(ValueError):
            TokenBucket(rate=0, capacity=1)
        with pytest.raises(ValueError):
            TokenBucket(rate=1, capacity=0)

    def test_is_thread_safe(self) -> None:
        """Concurrent callers must never collectively exceed the budget."""
        from concurrent.futures import ThreadPoolExecutor

        bucket = TokenBucket(rate=0.001, capacity=50)
        with ThreadPoolExecutor(max_workers=16) as pool:
            granted = sum(pool.map(lambda _: bucket.try_acquire(), range(500)))
        assert granted == 50


class TestRateLimit:
    def test_throttles_sync_calls(self) -> None:
        @rate_limit(calls_per_second=50.0, burst=1)
        def call() -> int:
            return 1

        call()
        started = time.monotonic()
        call()
        assert time.monotonic() - started >= 0.01

    def test_shares_one_bucket_across_functions(self) -> None:
        """A shared bucket lets several endpoints share one upstream quota."""
        shared = TokenBucket(rate=0.001, capacity=2)

        @rate_limit(calls_per_second=1, bucket=shared)
        def first() -> str:
            return "a"

        @rate_limit(calls_per_second=1, bucket=shared)
        def second() -> str:
            return "b"

        first()
        second()
        assert not shared.try_acquire(), "both functions draw on the same budget"

    @pytest.mark.asyncio
    async def test_throttles_async_calls(self) -> None:
        @rate_limit(calls_per_second=50.0, burst=1)
        async def call() -> int:
            return 1

        await call()
        started = time.monotonic()
        await call()
        assert time.monotonic() - started >= 0.01


class TestTtlCache:
    def test_caches_repeat_calls(self) -> None:
        calls = []

        @ttl_cache(ttl=60)
        def expensive(x: int) -> int:
            calls.append(x)
            return x * 2

        assert expensive(5) == 10
        assert expensive(5) == 10
        assert len(calls) == 1
        assert expensive.cache_info().hits == 1

    def test_distinguishes_arguments(self) -> None:
        @ttl_cache(ttl=60)
        def identity(x: int) -> int:
            return x

        assert identity(1) == 1
        assert identity(2) == 2
        assert identity.cache_size() == 2

    def test_keyword_order_does_not_matter(self) -> None:
        calls = []

        @ttl_cache(ttl=60)
        def add(*, a: int, b: int) -> int:
            calls.append((a, b))
            return a + b

        add(a=1, b=2)
        add(b=2, a=1)
        assert len(calls) == 1, "kwargs are sorted, so both calls share a key"

    def test_entries_expire(self) -> None:
        calls = []

        @ttl_cache(ttl=0.05)
        def expensive(x: int) -> int:
            calls.append(x)
            return x

        expensive(1)
        expensive(1)
        assert len(calls) == 1
        time.sleep(0.08)
        expensive(1)
        assert len(calls) == 2
        assert expensive.cache_info().expirations == 1

    def test_evicts_least_recently_used(self) -> None:
        @ttl_cache(ttl=60, maxsize=2)
        def identity(x: int) -> int:
            return x

        identity(1)
        identity(2)
        identity(1)  # 1 is now the most recently used, so 2 is the eviction candidate
        identity(3)

        assert identity.cache_size() == 2
        assert identity.cache_info().evictions == 1

    def test_unhashable_arguments_bypass_the_cache(self) -> None:
        """A caching layer must never break an otherwise working call."""
        calls = []

        @ttl_cache(ttl=60)
        def takes_list(values: list[int]) -> int:
            calls.append(1)
            return sum(values)

        assert takes_list([1, 2, 3]) == 6
        assert takes_list([1, 2, 3]) == 6
        assert len(calls) == 2, "unhashable args cannot be cached, but must still work"

    def test_cache_clear(self) -> None:
        @ttl_cache(ttl=60)
        def identity(x: int) -> int:
            return x

        identity(1)
        identity.cache_clear()
        assert identity.cache_size() == 0

    def test_rejects_invalid_configuration(self) -> None:
        with pytest.raises(ValueError):
            ttl_cache(ttl=0)
        with pytest.raises(ValueError):
            ttl_cache(ttl=1, maxsize=0)

    @pytest.mark.asyncio
    async def test_caches_awaited_results_not_coroutines(self) -> None:
        """Caching the coroutine object would break on the second await."""
        calls = []

        @ttl_cache(ttl=60)
        async def expensive(x: int) -> int:
            calls.append(x)
            return x * 2

        assert await expensive(5) == 10
        assert await expensive(5) == 10  # would raise if the coroutine were cached
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_async_entries_expire(self) -> None:
        calls = []

        @ttl_cache(ttl=0.05)
        async def expensive(x: int) -> int:
            calls.append(x)
            return x

        await expensive(1)
        await asyncio.sleep(0.08)
        await expensive(1)
        assert len(calls) == 2


class TestTimed:
    def test_reports_duration(self) -> None:
        recorded: list[tuple[str, float]] = []

        @timed("work", sink=lambda name, elapsed: recorded.append((name, elapsed)))
        def work() -> None:
            time.sleep(0.01)

        work()
        assert recorded[0][0] == "work"
        assert recorded[0][1] >= 0.01

    def test_times_failed_calls_too(self) -> None:
        """A slow failure is usually more interesting than a slow success."""
        recorded: list[tuple[str, float]] = []

        @timed("failing", sink=lambda name, elapsed: recorded.append((name, elapsed)))
        def failing() -> None:
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            failing()
        assert len(recorded) == 1

    @pytest.mark.asyncio
    async def test_times_async_calls(self) -> None:
        recorded: list[tuple[str, float]] = []

        @timed("async-work", sink=lambda name, elapsed: recorded.append((name, elapsed)))
        async def work() -> str:
            await asyncio.sleep(0.01)
            return "done"

        assert await work() == "done"
        assert recorded[0][1] >= 0.01


class TestChunked:
    def test_splits_into_batches(self) -> None:
        assert list(chunked(range(7), 3)) == [[0, 1, 2], [3, 4, 5], [6]]

    def test_empty_input_yields_nothing(self) -> None:
        assert list(chunked([], 3)) == []

    def test_is_lazy(self) -> None:
        """Must not materialise the source, so infinite iterators work."""
        import itertools

        batches = chunked(itertools.count(), 2)
        assert next(batches) == [0, 1]
        assert next(batches) == [2, 3]

    def test_rejects_invalid_size(self) -> None:
        with pytest.raises(ValueError):
            list(chunked([1, 2], 0))
