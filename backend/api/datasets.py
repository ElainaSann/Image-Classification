"""Dataset management API routes (ImageFolder compatible)."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from backend.config import DATASETS_DIR, MAX_FILES_PER_UPLOAD, MAX_UPLOAD_SIZE_BYTES
from backend.database import get_connection, log_activity, utc_now_iso
from backend.utils.image_utils import (
    create_thumbnail_bytes,
    is_valid_image_file,
    safe_resolve_within,
    save_sanitized_image,
    slugify_name,
)

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])


class DatasetCreatePayload(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(default="", max_length=400)


class ClassCreatePayload(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)


def _get_dataset_row(dataset_id: int) -> dict[str, Any]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    return dict(row)


def _scan_dataset_classes(dataset_dir: Path) -> list[dict[str, Any]]:
    if not dataset_dir.exists():
        return []
    classes = []
    for entry in sorted(dataset_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        images = [p.name for p in sorted(entry.iterdir()) if is_valid_image_file(p)]
        classes.append(
            {
                "name": entry.name,
                "image_count": len(images),
                "sample_images": images[:6],
            }
        )
    return classes


def _serialize_dataset(row: dict[str, Any], include_classes: bool = True) -> dict[str, Any]:
    dataset_dir = safe_resolve_within(DATASETS_DIR, row["slug"])
    classes = _scan_dataset_classes(dataset_dir) if include_classes else []
    total_images = sum(c["image_count"] for c in classes)
    return {
        "id": row["id"],
        "name": row["name"],
        "slug": row["slug"],
        "description": row["description"],
        "class_count": len(classes),
        "total_images": total_images,
        "classes": classes,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


@router.get("")
def list_datasets() -> dict[str, Any]:
    """List all datasets with class and image counts."""
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()
    return {"datasets": [_serialize_dataset(dict(r)) for r in rows]}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_dataset(payload: DatasetCreatePayload) -> dict[str, Any]:
    """Create a new dataset folder and database record."""
    clean_name = payload.name.strip()
    slug = slugify_name(clean_name, "dataset")
    dataset_dir = safe_resolve_within(DATASETS_DIR, slug)
    now = utc_now_iso()

    with get_connection() as conn:
        existing = conn.execute(
            "SELECT id FROM datasets WHERE lower(name) = lower(?) OR slug = ?",
            (clean_name, slug),
        ).fetchone()
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"A dataset named '{clean_name}' already exists.",
            )
        dataset_dir.mkdir(parents=True, exist_ok=True)
        cursor = conn.execute(
            "INSERT INTO datasets (name, slug, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (clean_name, slug, payload.description.strip(), now, now),
        )
        dataset_id = int(cursor.lastrowid)

    log_activity("dataset_created", f"Created dataset '{clean_name}'", {"dataset_id": dataset_id})
    return _serialize_dataset(_get_dataset_row(dataset_id))


@router.get("/{dataset_id}")
def get_dataset(dataset_id: int) -> dict[str, Any]:
    """Return details for a single dataset."""
    return _serialize_dataset(_get_dataset_row(dataset_id))


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: int) -> dict[str, Any]:
    """Delete a dataset record and all associated image folders."""
    row = _get_dataset_row(dataset_id)
    dataset_dir = safe_resolve_within(DATASETS_DIR, row["slug"])
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    with get_connection() as conn:
        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
    log_activity("dataset_deleted", f"Deleted dataset '{row['name']}'")
    return {"deleted": True, "id": dataset_id}


@router.post("/{dataset_id}/classes", status_code=status.HTTP_201_CREATED)
def create_class(dataset_id: int, payload: ClassCreatePayload) -> dict[str, Any]:
    """Create a new class/category folder inside a dataset."""
    row = _get_dataset_row(dataset_id)
    class_slug = slugify_name(payload.name, "class")
    class_dir = safe_resolve_within(DATASETS_DIR, row["slug"], class_slug)
    if class_dir.exists():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Class '{class_slug}' already exists in this dataset.",
        )
    class_dir.mkdir(parents=True, exist_ok=False)
    with get_connection() as conn:
        conn.execute("UPDATE datasets SET updated_at = ? WHERE id = ?", (utc_now_iso(), dataset_id))
    log_activity("class_created", f"Added class '{class_slug}' to dataset '{row['name']}'")
    return {"dataset_id": dataset_id, "class_name": class_slug, "image_count": 0}


@router.delete("/{dataset_id}/classes/{class_name}")
def delete_class(dataset_id: int, class_name: str) -> dict[str, Any]:
    """Delete a class/category folder and its images."""
    row = _get_dataset_row(dataset_id)
    try:
        class_dir = safe_resolve_within(DATASETS_DIR, row["slug"], class_name)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not class_dir.exists() or not class_dir.is_dir():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Class folder not found.")
    shutil.rmtree(class_dir)
    with get_connection() as conn:
        conn.execute("UPDATE datasets SET updated_at = ? WHERE id = ?", (utc_now_iso(), dataset_id))
    log_activity("class_deleted", f"Deleted class '{class_name}' from dataset '{row['name']}'")
    return {"deleted": True, "class_name": class_name}


@router.get("/{dataset_id}/classes/{class_name}/images")
def list_class_images(dataset_id: int, class_name: str) -> dict[str, Any]:
    """List all validated image filenames in a dataset class."""
    row = _get_dataset_row(dataset_id)
    try:
        class_dir = safe_resolve_within(DATASETS_DIR, row["slug"], class_name)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not class_dir.exists() or not class_dir.is_dir():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Class folder not found.")
    images = [
        {
            "filename": p.name,
            "size_bytes": p.stat().st_size,
            "thumbnail_url": f"/api/datasets/{dataset_id}/classes/{class_name}/images/{p.name}?thumb=true",
            "url": f"/api/datasets/{dataset_id}/classes/{class_name}/images/{p.name}",
        }
        for p in sorted(class_dir.iterdir())
        if is_valid_image_file(p)
    ]
    return {"dataset_id": dataset_id, "class_name": class_name, "images": images}


@router.post("/{dataset_id}/classes/{class_name}/images")
async def upload_class_images(
    dataset_id: int,
    class_name: str,
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    """Upload and validate multiple images into a dataset class folder."""
    row = _get_dataset_row(dataset_id)
    if len(files) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"You can upload at most {MAX_FILES_PER_UPLOAD} images at once.",
        )

    try:
        class_dir = safe_resolve_within(DATASETS_DIR, row["slug"], class_name)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if not class_dir.exists() or not class_dir.is_dir():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Class folder not found.")

    saved: list[str] = []
    rejected: list[dict[str, str]] = []

    for upload in files:
        orig_name = upload.filename or "upload"
        try:
            raw = await upload.read()
            safe_name, _ = save_sanitized_image(
                raw_bytes=raw,
                filename=orig_name,
                dest_dir=class_dir,
                max_size_bytes=MAX_UPLOAD_SIZE_BYTES,
            )
            saved.append(safe_name)
        except ValueError as exc:
            rejected.append({"filename": orig_name, "reason": str(exc)})
        finally:
            await upload.close()

    with get_connection() as conn:
        conn.execute("UPDATE datasets SET updated_at = ? WHERE id = ?", (utc_now_iso(), dataset_id))

    if saved:
        log_activity(
            "images_uploaded",
            f"Uploaded {len(saved)} image(s) to '{row['name']}/{class_name}'",
        )

    return {
        "dataset_id": dataset_id,
        "class_name": class_name,
        "uploaded_count": len(saved),
        "saved_files": saved,
        "rejected": rejected,
    }


@router.get("/{dataset_id}/classes/{class_name}/images/{filename}")
def get_class_image(dataset_id: int, class_name: str, filename: str, thumb: bool = False):
    """Safely serve a dataset image or thumbnail preview."""
    row = _get_dataset_row(dataset_id)
    try:
        img_path = safe_resolve_within(DATASETS_DIR, row["slug"], class_name, filename)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if not is_valid_image_file(img_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")

    if thumb:
        data = create_thumbnail_bytes(img_path)
        return Response(content=data, media_type="image/jpeg")
    return FileResponse(path=img_path)


@router.delete("/{dataset_id}/classes/{class_name}/images/{filename}")
def delete_class_image(dataset_id: int, class_name: str, filename: str) -> dict[str, Any]:
    """Delete a single image from a dataset class folder."""
    row = _get_dataset_row(dataset_id)
    try:
        img_path = safe_resolve_within(DATASETS_DIR, row["slug"], class_name, filename)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if not is_valid_image_file(img_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")

    img_path.unlink()
    with get_connection() as conn:
        conn.execute("UPDATE datasets SET updated_at = ? WHERE id = ?", (utc_now_iso(), dataset_id))
    return {"deleted": True, "filename": filename}
