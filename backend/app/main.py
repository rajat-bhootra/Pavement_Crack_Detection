"""FastAPI application entry point for Pavement AI."""

from __future__ import annotations

import sys
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from .api.routes import router  # noqa: E402
from .config import (  # noqa: E402
    ANALYSES_ROOT,
    CORS_ORIGINS,
    DATA_ROOT,
    ensure_directories,
    load_runtime_settings,
    runtime,
)
from .errors import ServiceError  # noqa: E402
from .services.sam_service import sam_status  # noqa: E402
from .services.yolo_service import device_status  # noqa: E402
from .storage import store  # noqa: E402

FRONTEND_DIST = ROOT / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_directories()
    load_runtime_settings()
    removed = store.cleanup_expired(runtime.retention_days)
    device = device_status()
    sam = sam_status()
    print("=" * 70)
    print("Pavement AI — Crack Detection & Measurement")
    print(f"  Device: {device['device_description']}")
    print(f"  CUDA available: {device['cuda_available']}")
    print(f"  Default YOLO model: {runtime.default_model}")
    print(f"  MobileSAM checkpoint present: {sam['checkpoint_present']}")
    print(f"  Public demo mode: {runtime.public_demo_mode}")
    if removed:
        print(f"  Removed {removed} expired analyses")
    print("=" * 70)
    yield


app = FastAPI(
    title="Pavement AI — Crack Detection & Measurement",
    version="1.0.0",
    lifespan=lifespan,
)

_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS or _default_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ServiceError)
async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "validation_error",
                "message": "Request validation failed",
                "details": exc.errors(),
            }
        },
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "internal_error",
                "message": f"{type(exc).__name__}: {exc}",
                "details": None,
            }
        },
    )


app.include_router(router)

ensure_directories()
app.mount("/files", StaticFiles(directory=str(ANALYSES_ROOT)), name="files")

if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
else:

    @app.get("/")
    def index() -> dict:
        return {
            "message": (
                "Pavement AI backend is running. Build the frontend with "
                "`cd frontend && npm install && npm run build`, or run the Vite "
                "dev server on http://localhost:5173."
            ),
            "docs": "/docs",
            "health": "/api/health",
        }
