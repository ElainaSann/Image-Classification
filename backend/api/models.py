"""Model management API routes."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, status

from backend.config import MODELS_DIR
from backend.database import get_connection, log_activity, row_to_model_dict
from backend.engine.classifier import classifier_service
from backend.utils.image_utils import safe_resolve_within

router = APIRouter(prefix="/api/models", tags=["Models"])


@router.get("")
def list_models() -> dict[str, Any]:
    """Return all saved trained models."""
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM models ORDER BY is_active DESC, id DESC").fetchall()
    models = []
    for row in rows:
        item = row_to_model_dict(row)
        item["files_present"] = Path(item["weights_path"]).is_file() and Path(item["metadata_path"]).is_file()
        models.append(item)
    return {"models": models}


@router.get("/{model_id}")
def get_model(model_id: int) -> dict[str, Any]:
    """Return metadata for a single model."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found.")
    item = row_to_model_dict(row)
    item["files_present"] = Path(item["weights_path"]).is_file() and Path(item["metadata_path"]).is_file()
    return item


@router.post("/{model_id}/activate")
def activate_model(model_id: int) -> dict[str, Any]:
    """Set a model as the active model for image classification."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found.")
        if not Path(row["weights_path"]).is_file():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Model weights file is missing on disk.",
            )
        conn.execute("UPDATE models SET is_active = 0")
        conn.execute("UPDATE models SET is_active = 1 WHERE id = ?", (model_id,))
        updated = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()

    classifier_service.clear_cache()
    log_activity("model_activated", f"Activated model '{updated['name']}' for classification")
    return row_to_model_dict(updated)


@router.delete("/{model_id}")
def delete_model(model_id: int) -> dict[str, Any]:
    """Delete a model record and its weights/metadata files inside storage/models."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found.")
        slug = row["slug"]
        name = row["name"]
        conn.execute("DELETE FROM models WHERE id = ?", (model_id,))

    classifier_service.clear_cache(slug=slug)

    for suffix in (".pth", ".json"):
        try:
            target = safe_resolve_within(MODELS_DIR, f"{slug}{suffix}")
            if target.exists():
                target.unlink()
        except ValueError:
            pass

    log_activity("model_deleted", f"Deleted model '{name}'")
    return {"deleted": True, "id": model_id}
