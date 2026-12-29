# CampusHub-OCR — System Architecture

> **Internal CPU-based Computer Vision Microservice** (FastAPI + PaddleOCR + OpenCV ONNX) providing Vietnamese CCCD extraction, dual-layer liveness/anti-spoofing, and 1:1 facial verification for the CampusHub eKYC pipeline.

[![CampusHub OCR CI](https://github.com/canhhocit/CampusHub-OCR/actions/workflows/ci.yml/badge.svg)](https://github.com/canhhocit/CampusHub-OCR/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.156-009688.svg)](https://fastapi.tiangolo.com/)
[![PaddleOCR](https://img.shields.io/badge/PaddleOCR-2.8.1-orange.svg)](https://github.com/PaddlePaddle/PaddleOCR)
[![ONNX CPU](https://img.shields.io/badge/Inference-CPU%20ONNX-success.svg)](https://opencv.org/)

**CampusHub Ecosystem:** [CampusHub-Frontend](https://github.com/canhhocit/CampusHub-Frontend) · [CampusHub-Backend](https://github.com/canhhocit/CampusHub-Backend) · **CampusHub-OCR**

![ImageProcessor → PaddleOCR → CCCDExtractor](docs/media/flow.svg)

The diagram follows a card image through the OCR endpoint. Liveness and face comparison use separate endpoints. The animation below shows the web locker simulator, which runs independently of OCR.

![Web simulator · Select B03, enter the sample PIN, deposit a parcel and close the door](https://raw.githubusercontent.com/canhhocit/CampusHub-Frontend/main/docs/media/locker.gif)

---

## 1. System Context & Security Boundary

`CampusHub-OCR` is deployed strictly inside the **private Docker `internal` network** (`internal: true`) and is never directly reachable from end-user browsers. Only `CampusHub-Backend` invokes it over internal HTTP with `X-Internal-Api-Key` and `X-Request-ID`.

```mermaid
flowchart LR
    subgraph INTERNAL["Docker Isolated Network (internal: true)"]
        BE["CampusHub-Backend<br/>(Authority & Policy Engine)"] -->|"POST + X-Internal-Api-Key<br/>+ X-Request-ID"| MW["FastAPI Middleware<br/>Auth · No-Cache · Correlation"]
        MW --> R1["/api/v1/ocr<br/>ImageProcessor → PaddleOCR → CCCDExtractor"]
        MW --> R2["/api/v1/liveness/*<br/>YuNet Yaw Pose + MiniFASNet PAD"]
        MW --> R3["/api/v1/face/verify<br/>YuNet Detector + SFace 128-D Cosine"]
    end
```

### Core Architectural Invariants
1. **Zero Disk Persistence:** Uploaded ID card and selfie images are decoded and processed strictly in memory (RAM); no biometric images are written to disk.
2. **Fail-Closed Policy:** Missing ONNX weights, invalid `OCR_API_KEY` in production, image corruption, or spoof detection explicitly rejects verification—never silently falling back to a permissive mock.
3. **Separation of Authority:** `CampusHub-OCR` is a stateless/ephemeral technical inference engine returning structured fields and confidence scores; approval and user verification state belong exclusively to `CampusHub-Backend`.

---

## 2. Internal Pipeline & Module Design

```text
app/
├── main.py                      # FastAPI bootstrap, X-Internal-Api-Key middleware, headers
├── config.py                    # Thresholds, model paths, environment fail-closed policy
├── api/                         # Thin HTTP boundary (routes, face_routes, liveness_routes)
├── schemas/                     # Pydantic v2 request/response contracts (ocr, face, liveness)
└── services/                    # Pure vision & inference services
    ├── image_processor.py       # Magic-byte validation (JPG/PNG ≤ 10MB) & contrast preprocessing
    ├── ocr_engine.py            # PaddleOCR CPU inference wrapper
    ├── cccd_extractor.py        # Front/Back Vietnamese CCCD field & MRZ parser
    ├── liveness_service.py      # Active head-turn challenge (YuNet 5-landmark Yaw geometry)
    ├── anti_spoofing_service.py # Passive PAD ensemble (MiniFASNetV2 2.7x + MiniFASNetV1SE 4.0x)
    └── face_verifier.py         # Quality gate (blur/brightness/size) + SFace 128-D cosine match
```

### Inference Pipeline Breakdown

```mermaid
flowchart TB
    IMG["Raw Image Bytes (RAM)"] --> VAL["Magic-Byte & Size Gate<br/>(JPG/PNG ≤ 10 MB)"]
    VAL --> P1["OCR Branch<br/>PaddleOCR (CPU) → Regex/MRZ CCCD Extractor"]
    VAL --> P2["Liveness Branch<br/>Active: YuNet Yaw Challenge<br/>Passive PAD: MiniFASNetV2 + V1SE Ensemble"]
    VAL --> P3["Face Match Branch<br/>Quality Check (Laplacian Blur / Luminance)<br/>YuNet Align → SFace 128-D Cosine (≥ 0.363)"]
```

---

## 3. Model & Runtime Architecture

| Stage | Model / Engine | Runtime & Design Choice |
|---|---|---|
| **Vietnamese Text OCR** | PaddleOCR `2.8.1` + PaddlePaddle `2.6.2` | CPU execution; deterministic field extraction for CCCD front/back |
| **Face Detection & Landmarks** | YuNet (`2023mar` ONNX) | Lightweight OpenCV DNN detector providing 5 keypoints for Yaw & alignment |
| **Passive Anti-Spoofing (PAD)** | MiniFASNetV2 (`2.7`) + MiniFASNetV1SE (`4.0`) | Dual-scale ONNX ensemble classifying `LIVE` / `SPOOF` / `UNCERTAIN` / `ERROR` |
| **Face Recognition** | SFace (`2021dec` ONNX) | 128-D normalized embedding compared via Cosine Similarity |

- **Offline inference.** Docker prepares the Vietnamese PaddleOCR detector, angle classifier and recognizer during the build and runs a prediction without network access. `download_models.py` verifies the four ONNX models against their SHA-256 checksums. A production worker runs an OCR warm-up before accepting requests.
- **Resource Containment:** Runs as non-root `uid 1000` inside `python:3.11-slim` with a `1g` Docker memory limit in production Compose.

---

## 4. Verification and deployment

Run the same checks as CI from the repository root after installing `requirements.txt` in a Python 3.11 environment.

```sh
python -m compileall -q app tests
python download_models.py
python -m pytest -q
```

The first local run needs network access to cache the models. The suite reads a synthetic card and checks its number, birth date and expiry date. It does not measure recognition accuracy on real documents. For [Compose deployments](https://github.com/canhhocit/CampusHub-Deployment), use `http://ocr:7860` from the backend container and share `OCR_API_KEY` through the deployment environment. Check service readiness with `docker compose exec ocr curl -fsS http://localhost:7860/api/v1/health` from the deployment directory.

A push to main can deploy after CI succeeds. Use `[skip cd]` in the head commit message for a CI-only push. Manual deployment is restricted to main.

```mermaid
flowchart LR
    PUSH["git push → main"] --> CI["GitHub Actions (ubuntu-latest)<br/>Python 3.11 · compileall · pytest"]
    CI -->|workflow_run: success| CD["Self-Hosted Runner (Ubuntu VM)<br/>git fetch & reset --hard origin/main"]
    CD --> BUILD["docker compose build ocr<br/>(Layer-cached pip + 4 ONNX weights)"]
    BUILD --> UP["docker compose up -d ocr"]
    UP --> HC["Health Check Loop (≤120s)<br/>docker exec ocr curl :7860/api/v1/health"]
```
