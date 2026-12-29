"""Training control API, background worker, and WebSocket broadcast manager."""
from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from fastapi import APIRouter, HTTPException, WebSocket, status
from pydantic import BaseModel, Field

from backend.config import DATASETS_DIR, SUPPORTED_ARCHITECTURES, SUPPORTED_OPTIMIZERS
from backend.database import (
    get_all_settings,
    get_connection,
    log_activity,
    row_to_training_dict,
    utc_now_iso,
)
from backend.engine.trainer import ImageClassificationTrainer, TrainingJobConfig
from backend.utils.image_utils import safe_resolve_within

router = APIRouter(prefix="/api/training", tags=["Training"])


class StartTrainingPayload(BaseModel):
    dataset_id: int
    model_name: str = Field(..., min_length=1, max_length=80)
    architecture: str = Field(default="mobilenet_v3_small")
    epochs: int = Field(default=10, ge=1, le=200)
    batch_size: int = Field(default=16, ge=1, le=256)
    learning_rate: float = Field(default=0.001, gt=0.0, le=1.0)
    train_split: float = Field(default=0.8, ge=0.5, le=0.95)
    image_size: int = Field(default=224, ge=32, le=512)
    optimizer: str = Field(default="adam")
    early_stopping: bool = Field(default=True)
    early_stopping_patience: int = Field(default=4, ge=1, le=50)
    use_pretrained: bool = Field(default=True)


class TrainingManager:
    """Coordinates a single active PyTorch training thread and broadcasts events over WebSocket."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._state: dict[str, Any] = self._idle_state()

    @staticmethod
    def _idle_state() -> dict[str, Any]:
        return {
            "is_running": False,
            "session_id": None,
            "status": "idle",
            "message": "Ready to train.",
            "current_epoch": 0,
            "total_epochs": 0,
            "progress_percent": 0.0,
            "train_loss": None,
            "val_loss": None,
            "train_accuracy": None,
            "val_accuracy": None,
            "best_val_accuracy": None,
            "elapsed_seconds": 0.0,
            "model_name": None,
            "dataset_name": None,
            "architecture": None,
            "device": None,
            "history": [],
        }

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def register_ws(self, ws: WebSocket) -> None:
        await ws.accept()
        with self._lock:
            self._clients.add(ws)
            snapshot = dict(self._state)
        await ws.send_json({"type": "snapshot", **snapshot})

    def unregister_ws(self, ws: WebSocket) -> None:
        with self._lock:
            self._clients.discard(ws)

    def _broadcast_sync(self, payload: dict[str, Any]) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._broadcast_async(payload), self._loop)

    async def _broadcast_async(self, payload: dict[str, Any]) -> None:
        with self._lock:
            clients = list(self._clients)
        stale: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        if stale:
            with self._lock:
                for ws in stale:
                    self._clients.discard(ws)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self, job: TrainingJobConfig, dataset_id: int) -> dict[str, Any]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="A training job is already running. Stop it before starting a new one.",
                )

            self._stop_event.clear()
            started_at = utc_now_iso()

            with get_connection() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO training_sessions (
                        dataset_id, dataset_name, model_name, architecture, status,
                        epochs, completed_epochs, batch_size, learning_rate, train_split,
                        image_size, optimizer, loss_function, started_at
                    ) VALUES (?, ?, ?, ?, 'running', ?, 0, ?, ?, ?, ?, ?, 'CrossEntropyLoss', ?)
                    """,
                    (
                        dataset_id,
                        job.dataset_name,
                        job.model_name,
                        job.architecture,
                        job.epochs,
                        job.batch_size,
                        job.learning_rate,
                        job.train_split,
                        job.image_size,
                        job.optimizer,
                        started_at,
                    ),
                )
                session_id = int(cursor.lastrowid)

            self._state = {
                **self._idle_state(),
                "is_running": True,
                "session_id": session_id,
                "status": "preparing",
                "message": "Initializing training job...",
                "total_epochs": job.epochs,
                "model_name": job.model_name,
                "dataset_name": job.dataset_name,
                "architecture": job.architecture,
            }

            self._thread = threading.Thread(
                target=self._worker,
                args=(session_id, job),
                daemon=True,
                name=f"training-session-{session_id}",
            )
            self._thread.start()

        log_activity(
            "training_started",
            f"Started training '{job.model_name}' ({job.architecture}) on '{job.dataset_name}'",
            {"session_id": session_id},
        )
        return self.get_status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                return {"stopped": False, "message": "No training job is currently running."}
            self._stop_event.set()
            self._state["status"] = "stopping"
            self._state["message"] = "Stopping training safely after current step..."
            snapshot = dict(self._state)
        self._broadcast_sync({"type": "status", **snapshot})
        return {"stopped": True, "message": "Stop signal sent to training engine."}

    def _on_progress(self, session_id: int, event: dict[str, Any]) -> None:
        with self._lock:
            if event.get("type") == "status":
                self._state["status"] = event.get("status", self._state["status"])
                self._state["message"] = event.get("message", self._state["message"])
                if "device" in event:
                    self._state["device"] = event["device"]
            elif event.get("type") == "epoch":
                self._state["status"] = "running"
                self._state["current_epoch"] = event["epoch"]
                self._state["total_epochs"] = event["total_epochs"]
                self._state["progress_percent"] = event["progress_percent"]
                self._state["train_loss"] = event["train_loss"]
                self._state["val_loss"] = event["val_loss"]
                self._state["train_accuracy"] = event["train_accuracy"]
                self._state["val_accuracy"] = event["val_accuracy"]
                self._state["best_val_accuracy"] = event["best_val_accuracy"]
                self._state["elapsed_seconds"] = event["elapsed_seconds"]
                self._state["history"].append(
                    {
                        "epoch": event["epoch"],
                        "train_loss": event["train_loss"],
                        "val_loss": event["val_loss"],
                        "train_accuracy": event["train_accuracy"],
                        "val_accuracy": event["val_accuracy"],
                    }
                )
            payload = {"session_id": session_id, **event}
        self._broadcast_sync(payload)

    def _worker(self, session_id: int, job: TrainingJobConfig) -> None:
        try:
            trainer = ImageClassificationTrainer(
                config=job,
                stop_event=self._stop_event,
                progress_callback=lambda ev: self._on_progress(session_id, ev),
            )
            result = trainer.run()
            finished_at = utc_now_iso()

            with get_connection() as conn:
                conn.execute(
                    """
                    UPDATE training_sessions
                    SET status = ?, completed_epochs = ?, final_train_loss = ?, final_val_loss = ?,
                        final_train_accuracy = ?, final_val_accuracy = ?, best_val_accuracy = ?,
                        duration_seconds = ?, history_json = ?, error_message = ?, finished_at = ?
                    WHERE id = ?
                    """,
                    (
                        result["status"],
                        result["completed_epochs"],
                        result.get("final_train_loss"),
                        result.get("final_val_loss"),
                        result.get("final_train_accuracy"),
                        result.get("final_val_accuracy"),
                        result.get("best_val_accuracy"),
                        result["duration_seconds"],
                        json.dumps(result.get("history", [])),
                        result.get("error_message"),
                        finished_at,
                        session_id,
                    ),
                )

                if result.get("model_saved"):
                    settings = get_all_settings()
                    auto_activate = bool(settings.get("auto_activate_best", True))
                    if auto_activate:
                        conn.execute("UPDATE models SET is_active = 0")
                    conn.execute(
                        """
                        INSERT INTO models (
                            name, slug, architecture, dataset_name, num_classes,
                            class_names_json, image_size, norm_mean_json, norm_std_json,
                            val_accuracy, val_loss, train_config_json, weights_path,
                            metadata_path, file_size_bytes, is_active, training_session_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            job.model_name,
                            result["slug"],
                            job.architecture,
                            job.dataset_name,
                            result["num_classes"],
                            json.dumps(result["class_names"]),
                            job.image_size,
                            json.dumps(result["norm_mean"]),
                            json.dumps(result["norm_std"]),
                            result["best_val_accuracy"],
                            result["best_val_loss"],
                            json.dumps(result["train_config"]),
                            result["weights_path"],
                            result["metadata_path"],
                            result["file_size_bytes"],
                            1 if auto_activate else 0,
                            session_id,
                            finished_at,
                        ),
                    )

            with self._lock:
                self._state["is_running"] = False
                self._state["status"] = result["status"]
                self._state["message"] = (
                    "Training completed successfully."
                    if result["status"] == "completed"
                    else "Training stopped safely."
                )
                if result["status"] == "completed":
                    self._state["progress_percent"] = 100.0
                self._state["elapsed_seconds"] = result["duration_seconds"]
                final_snapshot = dict(self._state)

            log_activity(
                f"training_{result['status']}",
                f"Training '{job.model_name}' {result['status']} ({result.get('best_val_accuracy', 0)}% best val acc)",
                {"session_id": session_id},
            )
            self._broadcast_sync({"type": "completed", **final_snapshot, "model_saved": result.get("model_saved", False)})
        except Exception as exc:
            err_msg = str(exc)
            with get_connection() as conn:
                conn.execute(
                    "UPDATE training_sessions SET status = 'failed', error_message = ?, finished_at = ? WHERE id = ?",
                    (err_msg, utc_now_iso(), session_id),
                )
            with self._lock:
                self._state["is_running"] = False
                self._state["status"] = "failed"
                self._state["message"] = err_msg
                final_snapshot = dict(self._state)
            log_activity("training_failed", f"Training '{job.model_name}' failed: {err_msg}", {"session_id": session_id})
            self._broadcast_sync({"type": "error", **final_snapshot, "error": err_msg})


training_manager = TrainingManager()


@router.get("/status")
def get_training_status() -> dict[str, Any]:
    """Return current live training state."""
    return training_manager.get_status()


@router.post("/start")
def start_training(payload: StartTrainingPayload) -> dict[str, Any]:
    """Validate parameters and launch a background PyTorch training job."""
    arch = payload.architecture.lower()
    if arch not in SUPPORTED_ARCHITECTURES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported architecture '{payload.architecture}'.",
        )
    opt = payload.optimizer.lower()
    if opt not in SUPPORTED_OPTIMIZERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported optimizer '{payload.optimizer}'. Choose 'adam' or 'sgd'.",
        )

    with get_connection() as conn:
        ds = conn.execute("SELECT * FROM datasets WHERE id = ?", (payload.dataset_id,)).fetchone()
    if ds is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Selected dataset not found.")

    dataset_dir = safe_resolve_within(DATASETS_DIR, ds["slug"])
    settings = get_all_settings()

    job = TrainingJobConfig(
        dataset_name=ds["name"],
        dataset_dir=dataset_dir,
        model_name=payload.model_name.strip(),
        architecture=arch,
        epochs=payload.epochs,
        batch_size=payload.batch_size,
        learning_rate=payload.learning_rate,
        train_split=payload.train_split,
        image_size=payload.image_size,
        optimizer=opt,
        early_stopping=payload.early_stopping,
        early_stopping_patience=payload.early_stopping_patience,
        use_pretrained=payload.use_pretrained,
        device_preference=str(settings.get("device_preference", "auto")),
    )
    return training_manager.start(job=job, dataset_id=payload.dataset_id)


@router.post("/stop")
def stop_training() -> dict[str, Any]:
    """Safely request cancellation of the active training job."""
    return training_manager.stop()


@router.get("/history")
def list_training_history(limit: int = 50) -> dict[str, Any]:
    """Return past training sessions stored in SQLite."""
    safe_limit = max(1, min(int(limit), 200))
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM training_sessions ORDER BY id DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    return {"sessions": [row_to_training_dict(r) for r in rows]}
