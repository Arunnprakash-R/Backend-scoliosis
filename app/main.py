from __future__ import annotations

import time
from contextlib import asynccontextmanager
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse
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
    title="Sicilosis Quantum-Hybrid Scoliosis Intelligence Platform",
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


WIN2K_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sicilosis Quantum-Hybrid Engine</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      background-color: #008080;
      background-image: repeating-linear-gradient(
        45deg,
        transparent,
        transparent 2px,
        rgba(0,0,0,0.04) 2px,
        rgba(0,0,0,0.04) 4px
      );
      font-family: Tahoma, Verdana, Arial, sans-serif;
      font-size: 11px;
      color: #000;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 16px;
    }

    /* ── Window chrome ── */
    .window {
      background: #d4d0c8;
      border: 2px solid;
      border-color: #ffffff #808080 #808080 #ffffff;
      box-shadow: 1px 1px 0 #000, inset 1px 1px 0 #dfdfdf;
      width: 680px;
      max-width: 100%;
    }

    .title-bar {
      background: linear-gradient(to right, #0a246a, #a6caf0);
      padding: 3px 4px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      user-select: none;
    }
    .title-bar-text {
      color: #fff;
      font-weight: bold;
      font-size: 11px;
      display: flex;
      align-items: center;
      gap: 4px;
    }
    .title-bar-icon {
      width: 16px; height: 16px;
      background: #fff;
      border: 1px solid #000;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 9px;
      font-weight: bold;
      color: #0a246a;
    }
    .title-bar-controls {
      display: flex;
      gap: 2px;
    }
    .title-btn {
      width: 16px; height: 14px;
      background: #d4d0c8;
      border: 1px solid;
      border-color: #fff #808080 #808080 #fff;
      box-shadow: inset 1px 1px 0 #dfdfdf;
      font-size: 9px;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: bold;
      color: #000;
      line-height: 1;
    }
    .title-btn:active {
      border-color: #808080 #fff #fff #808080;
      box-shadow: none;
    }
    .title-btn.close { color: #000; }

    /* ── Menu bar ── */
    .menu-bar {
      background: #d4d0c8;
      border-bottom: 1px solid #808080;
      padding: 2px 4px;
      display: flex;
      gap: 0;
    }
    .menu-item {
      padding: 2px 8px;
      cursor: pointer;
      font-size: 11px;
    }
    .menu-item:hover {
      background: #0a246a;
      color: #fff;
    }

    /* ── Toolbar ── */
    .toolbar {
      background: #d4d0c8;
      border-bottom: 2px solid;
      border-color: #808080 #fff #fff #808080;
      padding: 2px 4px;
      display: flex;
      align-items: center;
      gap: 2px;
    }
    .tool-btn {
      width: 24px; height: 22px;
      background: #d4d0c8;
      border: 1px solid transparent;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      font-size: 11px;
    }
    .tool-btn:hover {
      border-color: #fff #808080 #808080 #fff;
      box-shadow: inset 1px 1px 0 #dfdfdf;
    }
    .tool-btn:active {
      border-color: #808080 #fff #fff #808080;
    }
    .toolbar-sep {
      width: 1px; height: 20px;
      background: #808080;
      margin: 0 4px;
      box-shadow: 1px 0 0 #fff;
    }

    /* ── Address bar ── */
    .address-bar {
      background: #d4d0c8;
      border-bottom: 1px solid #808080;
      padding: 2px 4px;
      display: flex;
      align-items: center;
      gap: 4px;
      font-size: 11px;
    }
    .address-label { font-size: 11px; }
    .address-field {
      flex: 1;
      background: #fff;
      border: 1px solid;
      border-color: #808080 #fff #fff #808080;
      padding: 1px 4px;
      font-family: Tahoma, Verdana, Arial, sans-serif;
      font-size: 11px;
    }
    .go-btn {
      background: #d4d0c8;
      border: 1px solid;
      border-color: #fff #808080 #808080 #fff;
      padding: 1px 8px;
      font-size: 11px;
      cursor: pointer;
      font-family: Tahoma, Verdana, Arial, sans-serif;
    }
    .go-btn:active {
      border-color: #808080 #fff #fff #808080;
    }

    /* ── Content area ── */
    .content {
      background: #fff;
      border: 2px inset #808080;
      margin: 6px;
      padding: 0;
      min-height: 300px;
    }

    /* ── Hero banner ── */
    .hero {
      background: linear-gradient(to bottom, #0a246a, #1a56cc);
      color: #fff;
      padding: 12px 16px 10px;
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .hero-logo {
      width: 48px; height: 48px;
      background: #fff;
      border: 2px solid #a6caf0;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 22px;
      font-weight: bold;
      color: #0a246a;
      flex-shrink: 0;
    }
    .hero h1 {
      font-size: 15px;
      font-weight: bold;
      text-shadow: 1px 1px 2px #000a;
    }
    .hero p {
      font-size: 11px;
      color: #a6caf0;
      margin-top: 2px;
    }

    /* ── Inner panels ── */
    .panels {
      padding: 8px;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    @media (max-width: 500px) {
      .panels { grid-template-columns: 1fr; }
    }

    .panel {
      background: #d4d0c8;
      border: 2px solid;
      border-color: #fff #808080 #808080 #fff;
      box-shadow: inset -1px -1px 0 #dfdfdf;
    }
    .panel-title {
      background: linear-gradient(to right, #0a246a, #1a56cc);
      color: #fff;
      font-weight: bold;
      font-size: 11px;
      padding: 2px 6px;
    }
    .panel-body {
      padding: 6px 8px;
    }

    /* ── Info list ── */
    .info-row {
      display: flex;
      align-items: flex-start;
      padding: 3px 0;
      border-bottom: 1px dotted #808080;
      gap: 6px;
      font-size: 11px;
    }
    .info-row:last-child { border-bottom: none; }
    .info-key {
      font-weight: bold;
      color: #000080;
      white-space: nowrap;
      min-width: 70px;
    }
    .info-val { color: #000; word-break: break-all; }

    /* ── Classic buttons ── */
    .btn-row {
      padding: 6px 8px;
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }
    .win-btn {
      background: #d4d0c8;
      border: 2px solid;
      border-color: #ffffff #808080 #808080 #ffffff;
      box-shadow: inset 1px 1px 0 #dfdfdf;
      padding: 3px 14px;
      font-family: Tahoma, Verdana, Arial, sans-serif;
      font-size: 11px;
      cursor: pointer;
      color: #000;
      text-decoration: none;
      display: inline-block;
    }
    .win-btn:hover { background: #e0dcd4; }
    .win-btn:active {
      border-color: #808080 #ffffff #ffffff #808080;
      box-shadow: none;
      padding: 4px 13px 2px 15px;
    }
    .win-btn.primary {
      background: #d4d0c8;
      border: 2px solid;
      border-color: #ffffff #808080 #808080 #ffffff;
      outline: 1px solid #000;
      outline-offset: -3px;
    }

    /* ── Model chips ── */
    .model-chip {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      background: #fff;
      border: 1px solid;
      border-color: #808080 #fff #fff #808080;
      padding: 2px 6px;
      font-size: 10px;
      margin: 2px 0;
    }
    .chip-dot {
      width: 8px; height: 8px;
      background: #008000;
      border: 1px solid #004000;
      border-radius: 50%;
    }

    /* ── Status bar ── */
    .status-bar {
      background: #d4d0c8;
      border-top: 2px solid;
      border-color: #808080 #fff #fff #808080;
      padding: 2px 6px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 10px;
      gap: 4px;
      margin: 0 6px 6px;
    }
    .status-panel {
      border: 1px solid;
      border-color: #808080 #fff #fff #808080;
      padding: 1px 6px;
      flex: 1;
    }
    .status-grip {
      display: grid;
      grid-template-columns: repeat(3, 3px);
      grid-template-rows: repeat(3, 3px);
      gap: 1px;
      margin-left: 4px;
    }
    .grip-dot {
      width: 3px; height: 3px;
      background: #808080;
      box-shadow: 1px 1px 0 #fff;
    }

    /* ── Taskbar ── */
    .taskbar {
      position: fixed;
      bottom: 0; left: 0; right: 0;
      background: #d4d0c8;
      border-top: 2px solid #fff;
      display: flex;
      align-items: center;
      padding: 2px 4px;
      gap: 4px;
      height: 30px;
      z-index: 100;
    }
    .start-btn {
      background: #d4d0c8;
      border: 2px solid;
      border-color: #fff #808080 #808080 #fff;
      box-shadow: inset 1px 1px 0 #dfdfdf;
      padding: 1px 8px;
      font-family: Tahoma, Verdana, Arial, sans-serif;
      font-size: 11px;
      font-weight: bold;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 4px;
    }
    .start-btn:active {
      border-color: #808080 #fff #fff #808080;
      box-shadow: none;
    }
    .start-logo {
      width: 16px; height: 16px;
      background: linear-gradient(135deg, #f00 25%, #0f0 25%, #0f0 50%, #00f 50%, #00f 75%, #ff0 75%);
    }
    .taskbar-sep { width: 1px; height: 22px; background: #808080; box-shadow: 1px 0 0 #fff; }
    .task-window-btn {
      background: #d4d0c8;
      border: 2px solid;
      border-color: #808080 #fff #fff #808080;
      box-shadow: inset -1px -1px 0 #dfdfdf;
      padding: 1px 8px;
      font-size: 11px;
      font-family: Tahoma, Verdana, Arial, sans-serif;
      cursor: pointer;
      min-width: 120px;
      text-align: left;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .taskbar-clock {
      margin-left: auto;
      border: 1px solid;
      border-color: #808080 #fff #fff #808080;
      padding: 2px 8px;
      font-size: 11px;
      min-width: 60px;
      text-align: center;
    }

    body { padding-bottom: 36px; }
  </style>
</head>
<body>

  <!-- ══ Window ══ -->
  <div class="window" role="main" aria-label="Sicilosis Application Window">

    <!-- Title bar -->
    <div class="title-bar" role="banner">
      <div class="title-bar-text">
        <span class="title-bar-icon" aria-hidden="true">S</span>
        Sicilosis Quantum-Hybrid Engine &mdash; Microsoft Internet Explorer
      </div>
      <div class="title-bar-controls" aria-label="Window controls">
        <button class="title-btn" title="Minimize" aria-label="Minimize">&#x2012;</button>
        <button class="title-btn" title="Maximize" aria-label="Maximize">&#x25A1;</button>
        <button class="title-btn close" title="Close" aria-label="Close">&#x2715;</button>
      </div>
    </div>

    <!-- Menu bar -->
    <nav class="menu-bar" aria-label="Application menu">
      <span class="menu-item" tabindex="0">File</span>
      <span class="menu-item" tabindex="0">Edit</span>
      <span class="menu-item" tabindex="0">View</span>
      <span class="menu-item" tabindex="0">Favorites</span>
      <span class="menu-item" tabindex="0">Tools</span>
      <span class="menu-item" tabindex="0">Help</span>
    </nav>

    <!-- Toolbar -->
    <div class="toolbar" role="toolbar" aria-label="Navigation toolbar">
      <button class="tool-btn" title="Back" aria-label="Back">&larr;</button>
      <button class="tool-btn" title="Forward" aria-label="Forward">&rarr;</button>
      <button class="tool-btn" title="Stop" aria-label="Stop">&#x25A0;</button>
      <button class="tool-btn" title="Refresh" aria-label="Refresh">&#x21BB;</button>
      <button class="tool-btn" title="Home" aria-label="Home">&#x2302;</button>
      <div class="toolbar-sep" aria-hidden="true"></div>
      <button class="tool-btn" title="Search" aria-label="Search">&#x1F50D;</button>
      <button class="tool-btn" title="Favorites" aria-label="Favorites">&#x2605;</button>
      <button class="tool-btn" title="History" aria-label="History">&#x1F4C4;</button>
    </div>

    <!-- Address bar -->
    <div class="address-bar" aria-label="Address bar">
      <label class="address-label" for="addr">Address</label>
      <input class="address-field" id="addr" type="text"
        value="http://localhost/api/sicilosis-engine" readonly
        aria-label="Current URL" />
      <button class="go-btn">Go</button>
    </div>

    <!-- Page content -->
    <div class="content" role="region" aria-label="Page content">

      <!-- Hero -->
      <div class="hero">
        <div class="hero-logo" aria-hidden="true">SQ</div>
        <div>
          <h1>Sicilosis Quantum-Hybrid Scoliosis Intelligence Platform</h1>
          <p>Dual-path scoliosis screening &mdash; Roboflow ensemble &amp; quantum-hybrid X-ray pipeline</p>
        </div>
      </div>

      <!-- Panels -->
      <div class="panels">

        <!-- Service Info -->
        <section class="panel" aria-labelledby="panel-info">
          <div class="panel-title" id="panel-info">&#x2139; Service Information</div>
          <div class="panel-body">
            <div class="info-row">
              <span class="info-key">Service:</span>
              <span class="info-val">Sicilosis Quantum-Hybrid Engine</span>
            </div>
            <div class="info-row">
              <span class="info-key">Version:</span>
              <span class="info-val">v2.0</span>
            </div>
            <div class="info-row">
              <span class="info-key">Status:</span>
              <span class="info-val" style="color:#008000;font-weight:bold;">&#x25CF; Online</span>
            </div>
            <div class="info-row">
              <span class="info-key">Health:</span>
              <span class="info-val"><a href="/health" style="color:#000080;">/health</a></span>
            </div>
            <div class="info-row">
              <span class="info-key">API Docs:</span>
              <span class="info-val"><a href="/docs" style="color:#000080;">/docs</a></span>
            </div>
            <div class="info-row">
              <span class="info-key">ReDoc:</span>
              <span class="info-val"><a href="/redoc" style="color:#000080;">/redoc</a></span>
            </div>
          </div>
        </section>

        <!-- Active Models -->
        <section class="panel" aria-labelledby="panel-models">
          <div class="panel-title" id="panel-models">&#x25B6; Active Roboflow Models</div>
          <div class="panel-body">
            <div class="model-chip">
              <span class="chip-dot" aria-hidden="true"></span>
              scoliosis-dgqy2/1
            </div><br/>
            <div class="model-chip">
              <span class="chip-dot" aria-hidden="true"></span>
              scoliosis-myka6/1
            </div><br/>
            <div class="model-chip">
              <span class="chip-dot" aria-hidden="true"></span>
              scoliosis-detection-7bemw/1
            </div>
            <div class="info-row" style="margin-top:6px;">
              <span class="info-key">Pipeline:</span>
              <span class="info-val">Quantum-Hybrid X-Ray</span>
            </div>
          </div>
        </section>

        <!-- Quick Links -->
        <section class="panel" style="grid-column: 1 / -1;" aria-labelledby="panel-links">
          <div class="panel-title" id="panel-links">&#x1F517; Quick Navigation</div>
          <div class="btn-row">
            <a href="/docs" class="win-btn primary">&#x1F4C4; API Docs (Swagger)</a>
            <a href="/redoc" class="win-btn">&#x1F4CB; ReDoc</a>
            <a href="/health" class="win-btn">&#x2665; Health Check</a>
            <a href="/openapi.json" class="win-btn">&#x7B; OpenAPI JSON</a>
          </div>
        </section>

      </div>
    </div>

    <!-- Status bar -->
    <div class="status-bar" role="status" aria-live="polite">
      <div class="status-panel">&#x2714; Done</div>
      <div class="status-panel">Sicilosis API v2.0</div>
      <div class="status-panel">Internet</div>
      <div class="status-grip" aria-hidden="true">
        <div class="grip-dot"></div><div class="grip-dot"></div><div class="grip-dot"></div>
        <div class="grip-dot"></div><div class="grip-dot"></div><div class="grip-dot"></div>
        <div class="grip-dot"></div><div class="grip-dot"></div><div class="grip-dot"></div>
      </div>
    </div>

  </div><!-- /window -->

  <!-- ══ Taskbar ══ -->
  <footer class="taskbar" role="contentinfo" aria-label="Windows taskbar">
    <button class="start-btn" aria-label="Start menu">
      <span class="start-logo" aria-hidden="true"></span>
      Start
    </button>
    <div class="taskbar-sep" aria-hidden="true"></div>
    <button class="task-window-btn" aria-label="Sicilosis window">
      <span aria-hidden="true">&#x1F5BC;</span> Sicilosis Quantum-Hybrid Engine
    </button>
    <div class="taskbar-clock" aria-label="System clock" id="clock">12:00 PM</div>
  </footer>

  <script>
    (function updateClock() {
      var el = document.getElementById('clock');
      function tick() {
        var d = new Date();
        var h = d.getHours(), m = d.getMinutes();
        var ampm = h >= 12 ? 'PM' : 'AM';
        h = h % 12 || 12;
        el.textContent = h + ':' + (m < 10 ? '0' : '') + m + ' ' + ampm;
      }
      tick();
      setInterval(tick, 30000);
    })();
  </script>

</body>
</html>
"""


@app.get("/", include_in_schema=False, response_class=HTMLResponse)
async def root():
    return HTMLResponse(content=WIN2K_HTML, status_code=200)
