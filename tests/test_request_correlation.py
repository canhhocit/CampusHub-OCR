import asyncio
import logging
from uuid import UUID

import httpx
import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app, request_id_context


@pytest.fixture
def correlation_routes(monkeypatch):
    # Restore the application router after tests without adding production endpoints.
    monkeypatch.setattr(app.router, "routes", list(app.router.routes))

    @app.get("/correlation-test/{item}")
    async def inspect_context(item: str, request: Request):
        before = request_id_context.get()
        await asyncio.sleep(0)
        return {"before": before, "after": request_id_context.get(),
                "state": request.state.request_id}

    @app.get("/correlation-failure/{item}")
    async def fail(item: str):
        raise RuntimeError("private-exception-message")


@pytest.mark.parametrize("request_id", ["a", "valid_Request-123", "a" * 64])
def test_valid_request_ids_are_preserved(client, correlation_routes, request_id):
    response = client.get("/correlation-test/value", headers={"X-Request-ID": request_id})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == request_id
    assert response.json() == {"before": request_id, "after": request_id, "state": request_id}
    assert request_id_context.get() is None


@pytest.mark.parametrize("request_id", [None, b"", b"a" * 65, b"bad value", b" leading",
                                        b"trailing ", b"line\r\nbreak", b"a,b", b"\xe9"])
def test_missing_or_invalid_ids_are_replaced(client, request_id):
    headers = [] if request_id is None else [(b"X-Request-ID", request_id)]
    response = client.get("/api/v1/health", headers=headers)
    assert response.status_code == 200
    generated = response.headers["X-Request-ID"]
    assert str(UUID(generated)) == generated
    assert request_id_context.get() is None


def test_duplicate_header_is_replaced(client):
    response = client.get("/api/v1/health", headers=[("X-Request-ID", "one"), ("X-Request-ID", "two")])
    generated = response.headers["X-Request-ID"]
    assert str(UUID(generated)) == generated


@pytest.mark.parametrize("request_id", [None, "unauthorized-request", "invalid request"])
def test_unauthorized_response_has_id(client, monkeypatch, request_id):
    monkeypatch.setattr(settings, "OCR_API_KEY", "private-api-key")
    headers = {} if request_id is None else {"X-Request-ID": request_id}
    response = client.post("/api/v1/ocr", headers=headers)
    assert response.status_code == 401
    assert response.json() == {"detail": "Unauthorized internal service request."}
    actual = response.headers["X-Request-ID"]
    if request_id == "unauthorized-request":
        assert actual == request_id
    else:
        assert str(UUID(actual)) == actual
    assert request_id_context.get() is None


@pytest.mark.parametrize("request_id", [None, "failed-request", "invalid request"])
def test_unexpected_error_has_generic_body_and_header(correlation_routes, caplog, request_id):
    caplog.set_level(logging.INFO, logger="app.main")
    headers = {"Authorization": "Bearer private-token", "X-Internal-Api-Key": "private-api-key"}
    if request_id is not None:
        headers["X-Request-ID"] = request_id
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/correlation-failure/private-identity?token=private-query", headers=headers)
    assert response.status_code == 500
    assert "private-" not in response.text
    actual = response.headers["X-Request-ID"]
    if request_id == "failed-request":
        assert actual == request_id
    else:
        assert str(UUID(actual)) == actual
    records = [record for record in caplog.records if record.name == "app.main"]
    assert any("exceptionType=RuntimeError" in record.getMessage() for record in records)
    assert any("route=/correlation-failure/{item}" in record.getMessage() for record in records)
    assert all("private-" not in record.getMessage() and record.exc_info is None for record in records)
    assert all(f"requestId={actual}" in record.getMessage() for record in records)
    assert request_id_context.get() is None


def test_server_error_still_propagates_for_framework_and_test_server(client, correlation_routes):
    with pytest.raises(RuntimeError, match="private-exception-message"):
        client.get("/correlation-failure/value", headers={"X-Request-ID": "propagated-error"})
    assert request_id_context.get() is None


def test_independent_concurrent_requests_and_same_task_cleanup(correlation_routes):
    async def run_requests():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Sequential calls run in this task, detecting context leaks hidden by TestClient threads.
            failure = await client.get("/correlation-failure/value", headers={"X-Request-ID": "failure"})
            assert failure.status_code == 500
            assert request_id_context.get() is None
            responses = await asyncio.gather(*[
                client.get("/correlation-test/value", headers={"X-Request-ID": f"request-{index}"})
                for index in range(12)
            ])
            for index, response in enumerate(responses):
                request_id = f"request-{index}"
                assert response.headers["X-Request-ID"] == request_id
                assert response.json() == {"before": request_id, "after": request_id, "state": request_id}
            first = await client.get("/correlation-test/value")
            assert request_id_context.get() is None
            second = await client.get("/correlation-test/value")
            assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]
            assert request_id_context.get() is None

    asyncio.run(run_requests())


def test_unknown_route_log_does_not_include_raw_path_or_query(client, caplog):
    caplog.set_level(logging.INFO, logger="app.main")
    response = client.get("/private-identity?token=private-query")
    assert response.status_code == 404
    assert "X-Request-ID" in response.headers
    messages = [record.getMessage() for record in caplog.records if record.name == "app.main"]
    assert any("route=unknown" in message for message in messages)
    assert all("private-" not in message for message in messages)


def test_cors_exposes_response_id_and_accepts_request_id(client):
    response = client.get("/api/v1/health", headers={"Origin": settings.ALLOWED_ORIGINS[0]})
    assert response.headers["Access-Control-Expose-Headers"] == "X-Request-ID"
    preflight = client.options("/api/v1/ocr", headers={
        "Origin": settings.ALLOWED_ORIGINS[0],
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "X-Request-ID",
    })
    assert preflight.status_code == 200
    assert "X-Request-ID" in preflight.headers
