"""Image classification inference API route."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.config import MAX_UPLOAD_SIZE_BYTES
from backend.database import get_all_settings, get_connection, log_activity
from backend.engine.classifier import classifier_service
from backend.utils.image_utils import validate_and_load_image

router = APIRouter(prefix="/api/classification", tags=["Classification"])


@router.post("/predict")
async def classify_image(
    file: UploadFile = File(...),
    model_id: int | None = Form(default=None),
) -> dict[str, Any]:
    """Classify an uploaded image using the chosen or active trained model."""
    with get_connection() as conn:
        if model_id is not None:
            model_row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        else:
            model_row = conn.execute(
                "SELECT * FROM models WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if model_row is None:
                model_row = conn.execute("SELECT * FROM models ORDER BY id DESC LIMIT 1").fetchone()

    if model_row is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No trained model is available yet. Train a model first before classifying images.",
        )

    weights_path = Path(model_row["weights_path"])
    metadata_path = Path(model_row["metadata_path"])
    if not weights_path.is_file() or not metadata_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model checkpoint or metadata file is missing on disk.",
        )

    try:
        raw_bytes = await file.read()
        image, _ = validate_and_load_image(
            raw_bytes=raw_bytes,
            filename=file.filename or "image.jpg",
            max_size_bytes=MAX_UPLOAD_SIZE_BYTES,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    finally:
        await file.close()

    settings = get_all_settings()
    try:
        result = classifier_service.predict(
            image=image,
            weights_path=weights_path,
            metadata_path=metadata_path,
            device_preference=str(settings.get("device_preference", "auto")),
            top_k=3,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        ) from exc

    log_activity(
        "image_classified",
        f"Classified image as '{result['predicted_class']}' ({result['confidence']}%) using '{model_row['name']}'",
    )
    return {
        "model_id": model_row["id"],
        **result,
    }
