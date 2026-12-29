import hmac
import logging
import re
from contextlib import asynccontextmanager
from contextvars import ContextVar
from time import monotonic
from uuid import uuid4
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from app.config import settings
from app.api.routes import router
from app.api.face_routes import face_router
from app.api.liveness_routes import liveness_router
from app.services.ocr_engine import get_ocr_engine

logger = logging.getLogger(__name__)
request_id_context: ContextVar[str | None] = ContextVar("request_id", default=None)
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


class RequestCorrelationMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        values = Headers(scope=scope).getlist("X-Request-ID")
        candidate = values[0] if len(values) == 1 else ""
        request_id = candidate if REQUEST_ID_PATTERN.fullmatch(candidate) else str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_context.set(request_id)
        started = monotonic()
        status = 500

        async def send_with_request_id(message):
            nonlocal status
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            try:
                logger.info(
                    "request_complete requestId=%s route=%s status=%s durationMs=%s",
                    request_id, getattr(scope.get("route"), "path", "unknown"),
                    status, round((monotonic() - started) * 1000),
                )
            finally:
                request_id_context.reset(token)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Do not report readiness before the production worker can run inference.
    if settings.OCR_ENVIRONMENT in {"production", "prod"}:
        import numpy as np
        get_ocr_engine().detect_and_recognize(np.full((128, 256, 3), 255, dtype=np.uint8))
    yield


app = FastAPI(
    lifespan=lifespan,
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Dịch vụ thử nghiệm độc lập OCR nhận dạng Căn cước công dân Việt Nam (CCCD)",
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url=None,
)

# Restrictive CORS configurable via OCR_ALLOWED_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)

PUBLIC_HEALTH_PATHS = {
    "/api/v1/health",
    "/api/v1/face/health",
    "/api/v1/liveness/health",
}

@app.middleware("http")
async def verify_internal_api_key(request: Request, call_next):
    configured_key = settings.OCR_API_KEY.strip()
    if (
        configured_key
        and request.method != "OPTIONS"
        and request.url.path.startswith("/api/v1/")
        and request.url.path not in PUBLIC_HEALTH_PATHS
    ):
        provided_key = (request.headers.get("X-Internal-Api-Key") or "").strip()
        if not provided_key or not hmac.compare_digest(provided_key, configured_key):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized internal service request."},
            )
    return await call_next(request)

# Disable browser caching for static files and HTML in development
@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

# Outermost user middleware also covers authentication's early responses.
app.add_middleware(RequestCorrelationMiddleware)

# Mount static files & templates
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")

# Include API routers
app.include_router(router, prefix="/api/v1")
app.include_router(face_router, prefix="/api/v1/face")
app.include_router(liveness_router, prefix="/api/v1/liveness")

# Web testing interface
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "app_name": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "disclaimer": settings.DISCLAIMER,
        }
    )

# Generic safe error handlers
@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    # ServerErrorMiddleware runs outside user middleware, after context cleanup.
    request_id = getattr(request.state, "request_id", None) or str(uuid4())
    logger.error("request_failed requestId=%s exceptionType=%s", request_id, type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"detail": "Đã xảy ra sự cố nội bộ trong quá trình xử lý yêu cầu."},
        headers={"X-Request-ID": request_id},
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
