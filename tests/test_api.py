import io
import pytest
from app.services.image_processor import ImageProcessor
from app.schemas.ocr import RawDetection
from tests.conftest import create_valid_image_bytes


@pytest.mark.parametrize("option, expected", [(None, 1), ("true", 1), ("false", 0)])
def test_preprocess_defaults_on_and_respects_opt_out(client, mock_ocr, monkeypatch, option, expected):
    calls = []
    def record(image):
        calls.append(image.shape)
        return image
    monkeypatch.setattr(ImageProcessor, "preprocess_for_ocr", staticmethod(record))
    mock_ocr.set_preset_detections([RawDetection(text="Số: 001098012345", confidence=.98)])
    form = {"side": "FRONT"}
    if option is not None:
        form["preprocess"] = option
    response = client.post("/api/v1/ocr", data=form, files={
        "file": ("image.jpg", create_valid_image_bytes(width=800, height=500), "image/jpeg")
    })
    assert response.status_code == 200
    assert len(calls) == expected
    assert any("chụp lại" in message for message in response.json()["warnings"])

def test_health_endpoint(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data
    assert data["ocr_engine"] == "PaddleOCR"

def test_index_ui_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "CampusHub-OCR" in response.text
    assert "Bắt đầu Trích xuất OCR" in response.text
    assert "So khớp Khuôn mặt 1:1" in response.text
    assert "faceCardFileInput" in response.text
    assert "selfieFileInput" in response.text
    assert "openWebcamBtn" in response.text
    assert "submitFaceBtn" in response.text
    assert "proceedToFaceBtn" in response.text
    assert "ocrProceedBanner" in response.text
    assert "modeBtnLiveness" in response.text
    assert "startLivenessBtn" in response.text
    assert "livenessVideo" in response.text
    assert "Kiểm tra Thực thể sống" in response.text

def test_ocr_endpoint_validation_error_on_empty(client):
    response = client.post(
        "/api/v1/ocr",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
        data={"side": "AUTO"}
    )
    assert response.status_code == 400
    assert "rỗng" in response.json()["detail"]

def test_ocr_endpoint_validation_error_on_unsupported_type(client):
    response = client.post(
        "/api/v1/ocr",
        files={"file": ("document.pdf", b"%PDF-1.4...", "application/pdf")},
        data={"side": "AUTO"}
    )
    assert response.status_code == 415

def test_ocr_endpoint_with_mock_engine(client, mock_ocr):
    # Set mock detections
    mock_ocr.set_preset_detections([
        RawDetection(text="CĂN CƯỚC CÔNG DÂN", confidence=0.99),
        RawDetection(text="Số: 012345678912", confidence=0.99),
        RawDetection(text="Họ và tên: LÊ THỊ HOA", confidence=0.98),
        RawDetection(text="Ngày sinh: 10/10/2000", confidence=0.97),
    ])

    img_bytes = create_valid_image_bytes(width=800, height=500)
    response = client.post(
        "/api/v1/ocr",
        files={"file": ("cccd.jpg", img_bytes, "image/jpeg")},
        data={"side": "FRONT", "preprocess": "true"}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["side"] == "FRONT"
    assert data["processing_time_ms"] > 0
    assert data["fields"]["id_number"]["value"] == "012345678912"
    assert data["fields"]["full_name"]["value"] == "LÊ THỊ HOA"
    assert len(data["raw_detections"]) == 4
    assert data["disclaimer"] != ""


def test_internal_api_key_enforced_when_configured(client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "OCR_API_KEY", "test-internal-key-123")

    # Health endpoint remains public
    health_res = client.get("/api/v1/health")
    assert health_res.status_code == 200

    # Protected endpoint rejects missing/wrong key
    unauth_res = client.post("/api/v1/liveness/session/create")
    assert unauth_res.status_code == 401

    wrong_res = client.post(
        "/api/v1/liveness/session/create",
        headers={"X-Internal-Api-Key": "wrong-key"},
    )
    assert wrong_res.status_code == 401

    # Valid key succeeds
    ok_res = client.post(
        "/api/v1/liveness/session/create",
        headers={"X-Internal-Api-Key": "test-internal-key-123"},
    )
    assert ok_res.status_code == 200
