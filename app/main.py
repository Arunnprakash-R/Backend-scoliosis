from __future__ import annotations

import time
from contextlib import asynccontextmanager
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from structlog.contextvars import bind_contextvars, clear_contextvars

from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.core.security import RateLimitMiddleware, SecurityHeadersMiddleware
from app.core.state import AppState
from app.routers.backphoto import router as backphoto_router
from app.routers.health import router as health_router
from app.routers.report import router as report_router
from app.routers.results import router as results_router
from app.routers.survey import router as survey_router
from app.routers.xray import router as xray_router
from app.services.image_processor import ImageProcessor
from app.services.report_generator import ReportGenerator
from app.services.roboflow_client import RoboflowClient
from app.services.session_store import SessionStore
from app.services.xray_inference_service import XRayInferenceService
from app.utils.file_utils import ensure_directory


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        logger = get_logger("sicilosis.http")
        request_id = uuid4().hex
        bind_contextvars(request_id=request_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.info(
                "request_completed",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=elapsed_ms,
                client_ip=request.client.host if request.client else None,
            )
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            clear_contextvars()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings)
    ensure_directory(settings.temp_dir)
    ensure_directory(settings.report_output_dir)

    app.state.settings = settings
    session_store = SessionStore(ttl_minutes=settings.survey_session_ttl_minutes)
    image_processor = ImageProcessor()
    app.state.app_state = AppState(
        session_store=session_store,
        roboflow_client=RoboflowClient(settings=settings, image_processor=image_processor),
        xray_service=XRayInferenceService(settings=settings, image_processor=image_processor),
    )
    app.state.report_generator = ReportGenerator(settings=settings)

    logger = get_logger("sicilosis.startup")
    logger.info("application_started", environment=settings.environment, app_name=settings.app_name)
    yield

    await app.state.app_state.session_store.cleanup()


settings = get_settings()

app = FastAPI(
    title="Scoliosis Quantum-Hybrid Scoliosis Intelligence Platform",
    version=settings.app_version,
    description=(
        "Dual-path scoliosis screening backend with a Roboflow-powered back photo ensemble "
        "and a custom quantum-hybrid x-ray pipeline."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    swagger_ui_parameters={
        "displayRequestDuration": True,
        "docExpansion": "none",
        "defaultModelsExpandDepth": 0,
        "filter": True,
    },
)

_image_processor = ImageProcessor()
app.state.settings = settings
app.state.app_state = AppState(
    session_store=SessionStore(ttl_minutes=settings.survey_session_ttl_minutes),
    roboflow_client=RoboflowClient(settings=settings, image_processor=_image_processor),
    xray_service=XRayInferenceService(settings=settings, image_processor=_image_processor),
)
app.state.report_generator = ReportGenerator(settings=settings)

app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RateLimitMiddleware, settings=settings)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
if settings.trusted_hosts != ["*"]:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.trusted_hosts)

register_exception_handlers(app)

app.include_router(health_router)
app.include_router(survey_router)
app.include_router(backphoto_router)
app.include_router(xray_router)
app.include_router(results_router)
app.include_router(report_router)


@app.get("/", include_in_schema=False)
async def root():
    return {
        "service": "Scoliosis Quantum-Hybrid Engine",
        "docs": "/docs",
        "health": "/health",
        "models": ["scoliosis-dgqy2/1", "scoliosis-myka6/1", "scoliosis-detection-7bemw/1"],
    }
