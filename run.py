#!/usr/bin/env python3
"""Single-command launcher for VisionLab Image Classification AI.

Checks required dependencies (without auto-installing them), initializes SQLite
and storage directories, then starts the FastAPI server via Uvicorn.
"""
from __future__ import annotations

import importlib.util
import sys

REQUIRED_MODULES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("PIL", "Pillow"),
    ("numpy", "numpy"),
    ("multipart", "python-multipart"),
]


def check_dependencies() -> bool:
    """Verify required Python packages are installed without modifying the environment."""
    missing = [pkg for mod, pkg in REQUIRED_MODULES if importlib.util.find_spec(mod) is None]
    if missing:
        print("Missing required dependencies:")
        for pkg in missing:
            print(f"  - {pkg}")
        print("\nInstall them manually with:")
        print("  pip install -r backend/requirements.txt")
        return False
    return True


def main() -> int:
    if not check_dependencies():
        return 1

    import uvicorn

    from backend.config import DEFAULT_HOST, DEFAULT_PORT, ensure_directories
    from backend.database import init_db

    ensure_directories()
    init_db()

    url = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
    print("=" * 60)
    print("VisionLab Image Classification AI")
    print(f"Web Interface : {url}")
    print(f"API Docs      : {url}/docs")
    print("=" * 60)

    uvicorn.run(
        "backend.main:app",
        host=DEFAULT_HOST,
        port=DEFAULT_PORT,
        reload=False,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
