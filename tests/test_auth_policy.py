import os
import subprocess
import sys

import pytest
from pydantic import ValidationError

from app.config import Settings, settings


@pytest.mark.parametrize("environment", ["production", "prod"])
@pytest.mark.parametrize("key", ["", " \t\n"])
def test_production_requires_nonblank_key(environment, key):
    with pytest.raises(ValidationError, match="OCR_API_KEY must be nonblank"):
        Settings(OCR_ENVIRONMENT=environment, OCR_API_KEY=key)


def test_default_environment_is_secure(monkeypatch):
    monkeypatch.delenv("OCR_ENVIRONMENT", raising=False)
    monkeypatch.delenv("OCR_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="OCR_API_KEY must be nonblank"):
        Settings()


@pytest.mark.parametrize("environment", ["", "staging", "produciton"])
def test_unknown_environment_is_rejected(environment):
    with pytest.raises(ValidationError):
        Settings(OCR_ENVIRONMENT=environment, OCR_API_KEY="")


@pytest.mark.parametrize("environment", ["dev", "development", "test"])
def test_explicit_local_environment_allows_blank_key(environment):
    config = Settings(OCR_ENVIRONMENT=environment, OCR_API_KEY=" \t")
    assert config.OCR_API_KEY == ""


def test_environment_key_is_loaded_and_normalized(monkeypatch):
    monkeypatch.setenv("OCR_ENVIRONMENT", "production")
    monkeypatch.setenv("OCR_API_KEY", "  shared-test-key  ")
    config = Settings()
    assert config.OCR_ENVIRONMENT == "production"
    assert config.OCR_API_KEY == "shared-test-key"


def test_application_import_fails_before_loading_models_without_production_key():
    environment = {**os.environ, "OCR_ENVIRONMENT": "production", "OCR_API_KEY": ""}
    result = subprocess.run(
        [sys.executable, "-c", "import app.main"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "OCR_API_KEY must be nonblank in production" in result.stderr


@pytest.mark.parametrize("environment", ["production", "dev"])
@pytest.mark.parametrize("path", [
    "/api/v1/ocr", "/api/v1/face/verify", "/api/v1/liveness/session/create",
])
@pytest.mark.parametrize("key", [None, "", "wrong-key"])
def test_middleware_rejects_unauthorized_requests(client, monkeypatch, environment, path, key):
    monkeypatch.setattr(settings, "OCR_ENVIRONMENT", environment)
    monkeypatch.setattr(settings, "OCR_API_KEY", "shared-test-key")
    headers = {} if key is None else {"X-Internal-Api-Key": key}
    response = client.post(path, headers=headers)
    assert response.status_code == 401
    assert response.json() == {"detail": "Unauthorized internal service request."}


@pytest.mark.parametrize("key", ["shared-test-key", "  shared-test-key  "])
def test_valid_key_reaches_request_validation(client, monkeypatch, key):
    monkeypatch.setattr(settings, "OCR_API_KEY", "shared-test-key")
    response = client.post("/api/v1/ocr", headers={"X-Internal-Api-Key": key})
    assert response.status_code == 422


def test_explicit_dev_mode_allows_unauthenticated_requests(client, monkeypatch):
    monkeypatch.setattr(settings, "OCR_ENVIRONMENT", "dev")
    monkeypatch.setattr(settings, "OCR_API_KEY", "")
    assert client.post("/api/v1/ocr").status_code == 422


def test_health_and_cors_preflight_remain_public(client, monkeypatch):
    monkeypatch.setattr(settings, "OCR_API_KEY", "shared-test-key")
    assert client.get("/api/v1/health").status_code == 200
    response = client.options("/api/v1/ocr", headers={
        "Origin": settings.ALLOWED_ORIGINS[0],
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "X-Internal-Api-Key",
    })
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == settings.ALLOWED_ORIGINS[0]
