"""SQLite database management for datasets, training history, models, and settings."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from backend.config import DATABASE_PATH, DEFAULT_TRAINING_CONFIG, ensure_directories


def utc_now_iso() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection configured with row factory and foreign keys."""
    ensure_directories()
    conn = sqlite3.connect(str(DATABASE_PATH), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create database tables and default settings if they do not exist."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                slug TEXT NOT NULL UNIQUE,
                description TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS training_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER,
                dataset_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                architecture TEXT NOT NULL,
                status TEXT NOT NULL,
                epochs INTEGER NOT NULL,
                completed_epochs INTEGER NOT NULL DEFAULT 0,
                batch_size INTEGER NOT NULL,
                learning_rate REAL NOT NULL,
                train_split REAL NOT NULL,
                image_size INTEGER NOT NULL,
                optimizer TEXT NOT NULL,
                loss_function TEXT NOT NULL DEFAULT 'CrossEntropyLoss',
                final_train_loss REAL,
                final_val_loss REAL,
                final_train_accuracy REAL,
                final_val_accuracy REAL,
                best_val_accuracy REAL,
                duration_seconds REAL DEFAULT 0,
                history_json TEXT DEFAULT '[]',
                error_message TEXT,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                slug TEXT NOT NULL UNIQUE,
                architecture TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                num_classes INTEGER NOT NULL,
                class_names_json TEXT NOT NULL,
                image_size INTEGER NOT NULL,
                norm_mean_json TEXT NOT NULL,
                norm_std_json TEXT NOT NULL,
                val_accuracy REAL,
                val_loss REAL,
                train_config_json TEXT NOT NULL,
                weights_path TEXT NOT NULL,
                metadata_path TEXT NOT NULL,
                file_size_bytes INTEGER DEFAULT 0,
                is_active INTEGER NOT NULL DEFAULT 0,
                training_session_id INTEGER,
                created_at TEXT NOT NULL,
                FOREIGN KEY (training_session_id) REFERENCES training_sessions(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                message TEXT NOT NULL,
                metadata_json TEXT DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            """
        )

        # Seed default settings if absent
        now = utc_now_iso()
        defaults = {
            "default_training_config": DEFAULT_TRAINING_CONFIG,
            "max_upload_mb": 15,
            "auto_activate_best": True,
            "device_preference": "auto",
        }
        for key, value in defaults.items():
            conn.execute(
                "INSERT OR IGNORE INTO settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                (key, json.dumps(value), now),
            )


def log_activity(event_type: str, message: str, metadata: dict[str, Any] | None = None) -> None:
    """Record an activity log entry."""
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO activity_logs (event_type, message, metadata_json, created_at) VALUES (?, ?, ?, ?)",
            (event_type, message, json.dumps(metadata or {}), utc_now_iso()),
        )


def get_recent_activity(limit: int = 12) -> list[dict[str, Any]]:
    """Fetch most recent activity log records."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, event_type, message, metadata_json, created_at "
            "FROM activity_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "event_type": r["event_type"],
            "message": r["message"],
            "metadata": json.loads(r["metadata_json"] or "{}"),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def get_all_settings() -> dict[str, Any]:
    """Return all application settings as a dictionary."""
    with get_connection() as conn:
        rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
    return {r["key"]: json.loads(r["value_json"]) for r in rows}


def update_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """Update one or more settings keys and return all settings."""
    now = utc_now_iso()
    with get_connection() as conn:
        for key, value in updates.items():
            conn.execute(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), now),
            )
    return get_all_settings()


def row_to_model_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite models row into a JSON-serializable dictionary."""
    return {
        "id": row["id"],
        "name": row["name"],
        "slug": row["slug"],
        "architecture": row["architecture"],
        "dataset_name": row["dataset_name"],
        "num_classes": row["num_classes"],
        "class_names": json.loads(row["class_names_json"]),
        "image_size": row["image_size"],
        "norm_mean": json.loads(row["norm_mean_json"]),
        "norm_std": json.loads(row["norm_std_json"]),
        "val_accuracy": row["val_accuracy"],
        "val_loss": row["val_loss"],
        "train_config": json.loads(row["train_config_json"]),
        "weights_path": row["weights_path"],
        "metadata_path": row["metadata_path"],
        "file_size_bytes": row["file_size_bytes"],
        "is_active": bool(row["is_active"]),
        "training_session_id": row["training_session_id"],
        "created_at": row["created_at"],
    }


def row_to_training_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite training_sessions row into a JSON-serializable dictionary."""
    return {
        "id": row["id"],
        "dataset_id": row["dataset_id"],
        "dataset_name": row["dataset_name"],
        "model_name": row["model_name"],
        "architecture": row["architecture"],
        "status": row["status"],
        "epochs": row["epochs"],
        "completed_epochs": row["completed_epochs"],
        "batch_size": row["batch_size"],
        "learning_rate": row["learning_rate"],
        "train_split": row["train_split"],
        "image_size": row["image_size"],
        "optimizer": row["optimizer"],
        "loss_function": row["loss_function"],
        "final_train_loss": row["final_train_loss"],
        "final_val_loss": row["final_val_loss"],
        "final_train_accuracy": row["final_train_accuracy"],
        "final_val_accuracy": row["final_val_accuracy"],
        "best_val_accuracy": row["best_val_accuracy"],
        "duration_seconds": row["duration_seconds"],
        "history": json.loads(row["history_json"] or "[]"),
        "error_message": row["error_message"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
    }
