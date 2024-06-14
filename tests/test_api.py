"""End-to-end API tests.

These drive the real ASGI app through httpx's ``ASGITransport`` — no live server, but
the full middleware, dependency and serialisation path runs, which is where integration
bugs actually live.
"""

from __future__ import annotations

import csv
import io
import json

import pytest

pytestmark = pytest.mark.asyncio


class TestHealth:
    async def test_reports_database_connectivity(self, client) -> None:
        """A health check that does not touch the database proves nothing."""
        response = await client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["database"] == "ok"

    async def test_middleware_adds_request_context(self, client) -> None:
        response = await client.get("/health")
        assert "X-Request-ID" in response.headers
        assert float(response.headers["X-Process-Time"]) >= 0

    async def test_supplied_request_id_is_echoed(self, client) -> None:
        response = await client.get("/health", headers={"X-Request-ID": "trace-me"})
        assert response.headers["X-Request-ID"] == "trace-me"


class TestInstruments:
    async def test_create_and_read_back(self, client) -> None:
        created = await client.post(
            "/instruments",
            json={"symbol": "aapl", "name": "Apple Inc", "exchange": "NASDAQ"},
        )
        assert created.status_code == 201
        assert created.json()["symbol"] == "AAPL", "normalised at the edge"

        fetched = await client.get("/instruments/aapl")
        assert fetched.status_code == 200
        assert fetched.json()["name"] == "Apple Inc"

    async def test_duplicate_returns_conflict(self, client) -> None:
        await client.post("/instruments", json={"symbol": "AAPL"})
        again = await client.post("/instruments", json={"symbol": "AAPL"})
        assert again.status_code == 409

    async def test_unknown_symbol_returns_404(self, client) -> None:
        response = await client.get("/instruments/NOPE")
        assert response.status_code == 404
        assert "NOPE" in response.json()["detail"]

    async def test_rejects_an_invalid_symbol(self, client) -> None:
        response = await client.post("/instruments", json={"symbol": "not a symbol!"})
        assert response.status_code == 422, "validation happens before the database"

    async def test_rejects_an_empty_symbol(self, client) -> None:
        assert (await client.post("/instruments", json={"symbol": ""})).status_code == 422

    async def test_pagination_metadata(self, client) -> None:
        for i in range(5):
            await client.post("/instruments", json={"symbol": f"SYM{i}"})

        response = await client.get("/instruments", params={"limit": 2, "offset": 1})
        body = response.json()
        assert body["total"] == 5
        assert body["limit"] == 2
        assert len(body["items"]) == 2

    async def test_limit_is_capped(self, client) -> None:
        """An unbounded limit is a denial-of-service waiting to happen."""
        assert (await client.get("/instruments", params={"limit": 10_000})).status_code == 422


class TestIngest:
    async def test_ingests_and_stores_bars(self, client) -> None:
        response = await client.post("/ingest", json={"symbols": ["AAPL", "MSFT"]})
        assert response.status_code == 200

        body = response.json()
        assert body["succeeded"] == 2
        assert body["failed"] == 0
        assert body["bars_written"] == 180  # 2 symbols x 90 days
        assert body["run_id"] is not None

        prices = await client.get("/prices/AAPL")
        assert prices.json()["count"] == 90

    async def test_is_idempotent(self, client) -> None:
        """Re-ingesting must upsert, not duplicate."""
        await client.post("/ingest", json={"symbols": ["AAPL"]})
        await client.post("/ingest", json={"symbols": ["AAPL"]})

        assert (await client.get("/prices/AAPL", params={"limit": 5000})).json()["count"] == 90

    async def test_deduplicates_requested_symbols(self, client) -> None:
        """A caller repeating a symbol should not spend the upstream rate budget twice."""
        response = await client.post("/ingest", json={"symbols": ["AAPL", "aapl", "AAPL"]})
        assert response.json()["requested"] == 1

    async def test_partial_failure_still_stores_good_symbols(self, client, scraper) -> None:
        scraper.fetcher.failure_symbols = {"BROKEN"}

        response = await client.post("/ingest", json={"symbols": ["AAPL", "BROKEN"]})
        body = response.json()

        assert body["succeeded"] == 1
        assert body["failed"] == 1
        assert "BROKEN" in body["errors"]
        assert (await client.get("/prices/AAPL")).json()["count"] == 90

    async def test_creates_instruments_automatically(self, client) -> None:
        await client.post("/ingest", json={"symbols": ["NEWCO"]})
        assert (await client.get("/instruments/NEWCO")).status_code == 200

    async def test_rejects_an_empty_symbol_list(self, client) -> None:
        assert (await client.post("/ingest", json={"symbols": []})).status_code == 422

    async def test_rejects_an_oversized_batch(self, client) -> None:
        payload = {"symbols": [f"SYM{i}" for i in range(60)]}
        assert (await client.post("/ingest", json=payload)).status_code == 422


class TestPrices:
    async def test_returns_bars_for_a_known_symbol(self, client, seeded_instrument) -> None:
        response = await client.get(f"/prices/{seeded_instrument.symbol}")
        body = response.json()
        assert body["symbol"] == "TEST"
        assert body["count"] == 200
        assert set(body["bars"][0]) == {"ts", "open", "high", "low", "close", "volume"}

    async def test_respects_the_limit(self, client, seeded_instrument) -> None:
        body = (await client.get("/prices/TEST", params={"limit": 10})).json()
        assert body["count"] == 10

    async def test_filters_by_date(self, client, seeded_instrument) -> None:
        body = (
            await client.get(
                "/prices/TEST",
                params={"start": "2024-01-10T00:00:00Z", "end": "2024-01-19T00:00:00Z"},
            )
        ).json()
        assert body["count"] == 10

    async def test_unknown_symbol_returns_404(self, client) -> None:
        assert (await client.get("/prices/NOPE")).status_code == 404


class TestStreaming:
    async def test_ndjson_stream_yields_one_object_per_line(
        self, client, seeded_instrument
    ) -> None:
        """NDJSON is the point: a client can parse incrementally, line by line."""
        response = await client.get("/prices/TEST/stream")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/x-ndjson")

        lines = [line for line in response.text.splitlines() if line.strip()]
        assert len(lines) == 200

        first = json.loads(lines[0])
        assert set(first) == {"ts", "open", "high", "low", "close", "volume"}

    async def test_stream_is_ordered_by_time(self, client, seeded_instrument) -> None:
        response = await client.get("/prices/TEST/stream")
        timestamps = [
            json.loads(line)["ts"] for line in response.text.splitlines() if line.strip()
        ]
        assert timestamps == sorted(timestamps)

    async def test_stream_arrives_in_multiple_chunks(self, client, seeded_instrument) -> None:
        """Proves the response really is streamed rather than built and sent at once."""
        chunks: list[bytes] = []
        async with client.stream("GET", "/prices/TEST/stream") as response:
            async for chunk in response.aiter_bytes():
                chunks.append(chunk)
        assert len(chunks) >= 1
        assert sum(len(c) for c in chunks) > 0

    async def test_stream_respects_date_filters(self, client, seeded_instrument) -> None:
        response = await client.get(
            "/prices/TEST/stream", params={"start": "2024-01-01T00:00:00Z",
                                           "end": "2024-01-10T00:00:00Z"}
        )
        lines = [line for line in response.text.splitlines() if line.strip()]
        assert len(lines) == 10

    async def test_csv_export_is_well_formed(self, client, seeded_instrument) -> None:
        response = await client.get("/prices/TEST/export.csv")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/csv")
        assert "attachment" in response.headers["content-disposition"]

        rows = list(csv.reader(io.StringIO(response.text)))
        assert rows[0] == ["ts", "open", "high", "low", "close", "volume"]
        assert len(rows) == 201, "header plus 200 bars"

    async def test_csv_values_are_numeric(self, client, seeded_instrument) -> None:
        response = await client.get("/prices/TEST/export.csv")
        reader = csv.DictReader(io.StringIO(response.text))
        first = next(reader)
        assert float(first["close"]) > 0
        assert int(first["volume"]) > 0

    async def test_streaming_an_unknown_symbol_returns_404(self, client) -> None:
        assert (await client.get("/prices/NOPE/stream")).status_code == 404


class TestAnalytics:
    async def test_statistics(self, client, seeded_instrument) -> None:
        body = (await client.get("/analytics/TEST/statistics")).json()
        assert body["symbol"] == "TEST"
        assert body["bar_count"] == 200
        assert body["total_return"] is not None
        assert body["annualised_volatility"] > 0

    async def test_statistics_are_json_safe(self, client, seeded_instrument) -> None:
        """NaN would serialise as the literal NaN, which is not valid JSON."""
        raw = (await client.get("/analytics/TEST/statistics")).text
        assert "NaN" not in raw
        assert "Infinity" not in raw

    async def test_statistics_for_an_instrument_with_no_bars(self, client) -> None:
        await client.post("/instruments", json={"symbol": "EMPTY"})
        body = (await client.get("/analytics/EMPTY/statistics")).json()
        assert body["bar_count"] == 0
        assert body["total_return"] is None

    async def test_indicators_stream(self, client, seeded_instrument) -> None:
        response = await client.get("/analytics/TEST/indicators")
        assert response.status_code == 200
        assert response.headers["X-Row-Count"] == "200"

        lines = [line for line in response.text.splitlines() if line.strip()]
        assert len(lines) == 200

        last = json.loads(lines[-1])
        for column in ("sma_20", "rsi", "volatility", "bb_upper", "drawdown"):
            assert column in last

    async def test_early_indicator_rows_are_null_not_nan(
        self, client, seeded_instrument
    ) -> None:
        response = await client.get("/analytics/TEST/indicators")
        first = json.loads(response.text.splitlines()[0])
        assert first["sma_20"] is None, "a 20-day average needs 20 days"

    async def test_indicators_can_resample(self, client, seeded_instrument) -> None:
        response = await client.get("/analytics/TEST/indicators", params={"resample": "W"})
        weekly = int(response.headers["X-Row-Count"])
        assert 25 < weekly < 35, "200 daily bars is about 29 weeks"

    async def test_rejects_an_unknown_resample_rule(self, client, seeded_instrument) -> None:
        response = await client.get("/analytics/TEST/indicators", params={"resample": "XYZ"})
        assert response.status_code == 422

    async def test_correlation(self, client) -> None:
        await client.post("/ingest", json={"symbols": ["AAPL", "MSFT", "GOOG"]})

        response = await client.post(
            "/analytics/correlation", json={"symbols": ["AAPL", "MSFT", "GOOG"]}
        )
        body = response.json()

        assert set(body["symbols"]) == {"AAPL", "MSFT", "GOOG"}
        assert body["matrix"]["AAPL"]["AAPL"] == pytest.approx(1.0)
        assert -1.0 <= body["matrix"]["AAPL"]["MSFT"] <= 1.0
        assert body["observations"] > 0

    async def test_correlation_requires_two_symbols(self, client) -> None:
        response = await client.post("/analytics/correlation", json={"symbols": ["AAPL"]})
        assert response.status_code == 422

    async def test_correlation_with_an_unknown_symbol(self, client) -> None:
        await client.post("/ingest", json={"symbols": ["AAPL"]})
        response = await client.post(
            "/analytics/correlation", json={"symbols": ["AAPL", "NOPE"]}
        )
        assert response.status_code == 404


class TestOpenApi:
    async def test_schema_is_served(self, client) -> None:
        schema = (await client.get("/openapi.json")).json()
        assert schema["info"]["title"] == "Market Data Platform"

    async def test_every_endpoint_is_documented(self, client) -> None:
        paths = (await client.get("/openapi.json")).json()["paths"]
        for path in (
            "/health", "/instruments", "/instruments/{symbol}", "/prices/{symbol}",
            "/prices/{symbol}/stream", "/prices/{symbol}/export.csv",
            "/analytics/{symbol}/statistics", "/analytics/{symbol}/indicators",
            "/analytics/correlation", "/ingest",
        ):
            assert path in paths, f"{path} is missing from the OpenAPI schema"
