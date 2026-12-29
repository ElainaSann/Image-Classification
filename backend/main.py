"""FastAPI server entry point for VisionLab Image Classification AI."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.api import classification, datasets, models, training
from backend.config import (
    FRONTEND_DIR,
    SUPPORTED_ARCHITECTURES,
    SUPPORTED_OPTIMIZERS,
    ensure_directories,
)
from backend.database import (
    get_all_settings,
    get_connection,
    get_recent_activity,
    init_db,
    row_to_model_dict,
    update_settings,
)
from backend.utils.system_info import get_system_info


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_directories()
    init_db()
    training.training_manager.set_event_loop(asyncio.get_running_loop())
    yield


app = FastAPI(
    title="VisionLab Image Classification AI",
    description="Local PyTorch image classification training, evaluation, and inference server.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
app.include_router(datasets.router)
app.include_router(training.router)
app.include_router(models.router)
app.include_router(classification.router)


class SettingsUpdatePayload(BaseModel):
    max_upload_mb: int | None = None
    auto_activate_best: bool | None = None
    device_preference: str | None = None
    default_training_config: dict[str, Any] | None = None


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Server health and readiness endpoint."""
    return {
        "status": "online",
        "service": "VisionLab Image Classification AI",
        "training_running": training.training_manager.get_status()["is_running"],
    }


@app.get("/api/system")
def system_status() -> dict[str, Any]:
    """Return CPU, RAM, Python, PyTorch, and GPU/CUDA details."""
    return get_system_info()


@app.get("/api/meta")
def app_metadata() -> dict[str, Any]:
    """Return supported architectures and optimizers for UI configuration."""
    return {
        "architectures": SUPPORTED_ARCHITECTURES,
        "optimizers": sorted(SUPPORTED_OPTIMIZERS),
    }


@app.get("/api/dashboard")
def get_dashboard() -> dict[str, Any]:
    """Aggregate KPI counts, latest model, system info, and recent activity."""
    with get_connection() as conn:
        total_datasets = int(conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0])
        total_models = int(conn.execute("SELECT COUNT(*) FROM models").fetchone()[0])
        total_sessions = int(conn.execute("SELECT COUNT(*) FROM training_sessions").fetchone()[0])
        last_model_row = conn.execute("SELECT * FROM models ORDER BY id DESC LIMIT 1").fetchone()
        active_model_row = conn.execute(
            "SELECT * FROM models WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()

    return {
        "total_datasets": total_datasets,
        "total_models": total_models,
        "total_training_sessions": total_sessions,
        "last_model": row_to_model_dict(last_model_row) if last_model_row else None,
        "active_model": row_to_model_dict(active_model_row) if active_model_row else None,
        "server_status": "online",
        "training_status": training.training_manager.get_status(),
        "system": get_system_info(),
        "recent_activity": get_recent_activity(limit=10),
    }


@app.get("/api/settings")
def read_settings() -> dict[str, Any]:
    """Return current application settings."""
    return get_all_settings()


@app.put("/api/settings")
def write_settings(payload: SettingsUpdatePayload) -> dict[str, Any]:
    """Validate and update application settings."""
    updates: dict[str, Any] = {}
    if payload.max_upload_mb is not None:
        if payload.max_upload_mb < 1 or payload.max_upload_mb > 100:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="max_upload_mb must be between 1 and 100.",
            )
        updates["max_upload_mb"] = payload.max_upload_mb

    if payload.auto_activate_best is not None:
        updates["auto_activate_best"] = payload.auto_activate_best

    if payload.device_preference is not None:
        pref = payload.device_preference.lower()
        if pref not in {"auto", "cpu", "cuda"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="device_preference must be 'auto', 'cpu', or 'cuda'.",
            )
        updates["device_preference"] = pref

    if payload.default_training_config is not None:
        updates["default_training_config"] = payload.default_training_config

    if not updates:
        return get_all_settings()
    return update_settings(updates)


@app.websocket("/ws/training")
async def websocket_training(ws: WebSocket) -> None:
    """Real-time WebSocket stream for training epoch progress and status events."""
    await training.training_manager.register_ws(ws)
    try:
        while True:
            # Keep connection alive; ignore client messages unless ping
            data = await ws.receive_text()
            if data == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        training.training_manager.unregister_ws(ws)
    except Exception:
        training.training_manager.unregister_ws(ws)


# Serve static frontend assets
if (FRONTEND_DIR / "css").exists():
    app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
if (FRONTEND_DIR / "js").exists():
    app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")
if (FRONTEND_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")


@app.get("/", include_in_schema=False)
def serve_index():
    """Serve the single-page frontend application."""
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(path=index_file)
