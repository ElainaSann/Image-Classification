"""Image validation, safe filename handling, and path traversal protection."""
from __future__ import annotations

import io
import re
import uuid
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_IMAGE_FORMATS,
    MAX_UPLOAD_SIZE_BYTES,
)

# Prevent decompression bomb attacks
Image.MAX_IMAGE_PIXELS = 40_000_000

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


def slugify_name(value: str, fallback: str = "item") -> str:
    """Normalize a user-provided name into a filesystem-safe slug."""
    cleaned = value.strip().lower().replace(" ", "-")
    cleaned = _SLUG_RE.sub("-", cleaned).strip("-_")
    if not cleaned:
        return fallback
    return cleaned[:64]


def safe_resolve_within(base_dir: Path, *parts: str) -> Path:
    """Resolve a path strictly inside base_dir, raising ValueError on traversal."""
    base_resolved = base_dir.resolve()
    target = (base_resolved.joinpath(*parts)).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError("Invalid path: directory traversal is not permitted.") from exc
    return target


def validate_image_extension(filename: str) -> str:
    """Validate that a filename has an allowed image extension."""
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_IMAGE_EXTENSIONS))
        raise ValueError(f"Unsupported file extension '{ext}'. Allowed: {allowed}.")
    return ext


def validate_and_load_image(
    raw_bytes: bytes,
    filename: str | None = None,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> tuple[Image.Image, str]:
    """Validate image bytes by actual content and return an RGB PIL Image and format.

    Rejects spoofed extensions, corrupted files, non-images, and oversized payloads.
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        raise ValueError(f"File exceeds the maximum allowed size of {limit_mb:.1f} MB.")

    if filename:
        validate_image_extension(filename)

    # Step 1: verify file integrity and detect real format
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            img_format = (probe.format or "").upper()
            if img_format not in ALLOWED_IMAGE_FORMATS:
                allowed = ", ".join(sorted(ALLOWED_IMAGE_FORMATS))
                raise ValueError(f"Unsupported image content format '{img_format}'. Allowed: {allowed}.")
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("File is not a valid or safe image.") from exc

    # Step 2: reopen and decode pixels into RGB with EXIF orientation fix
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode not in ("RGB", "RGBA", "L", "P"):
                img = img.convert("RGB")
            elif img.mode == "RGBA":
                background = Image.new("RGB", img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[3])
                img = background
            else:
                img = img.convert("RGB")
            img.load()
            return img, img_format
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Failed to decode image pixels.") from exc


def save_sanitized_image(
    raw_bytes: bytes,
    filename: str,
    dest_dir: Path,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> tuple[str, Path]:
    """Validate and re-encode an uploaded image safely into dest_dir."""
    img, img_format = validate_and_load_image(raw_bytes, filename=filename, max_size_bytes=max_size_bytes)
    ext_map = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
    ext = ext_map.get(img_format, ".jpg")
    safe_filename = f"{uuid.uuid4().hex}{ext}"
    dest_path = safe_resolve_within(dest_dir, safe_filename)

    save_kwargs: dict[str, object] = {}
    if img_format == "JPEG":
        save_kwargs = {"quality": 92, "optimize": True}
    elif img_format == "WEBP":
        save_kwargs = {"quality": 90}

    # Re-encoding strips unsafe payloads/metadata chunks
    img.save(dest_path, format=img_format, **save_kwargs)
    return safe_filename, dest_path


def create_thumbnail_bytes(image_path: Path, size: tuple[int, int] = (240, 240)) -> bytes:
    """Create a JPEG thumbnail for gallery preview."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail(size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
        return buf.getvalue()


def is_valid_image_file(path: Path) -> bool:
    """Quickly check whether a path on disk is a supported image file."""
    return path.is_file() and path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
