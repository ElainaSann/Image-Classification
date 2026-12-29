"""Real-time PyTorch image classification inference engine."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from backend.engine.architectures import build_model
from backend.engine.dataset_loader import build_inference_transform
from backend.utils.system_info import get_torch_device


class ImageClassifier:
    """Loads a saved PyTorch checkpoint and metadata to classify new images."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached_key: str | None = None
        self._cached_model: torch.nn.Module | None = None
        self._cached_metadata: dict[str, Any] | None = None
        self._cached_transform = None
        self._cached_device: torch.device | None = None

    def clear_cache(self, slug: str | None = None) -> None:
        """Clear cached model weights (e.g. when a model is deleted)."""
        with self._lock:
            if slug is None or (self._cached_metadata and self._cached_metadata.get("slug") == slug):
                self._cached_key = None
                self._cached_model = None
                self._cached_metadata = None
                self._cached_transform = None
                self._cached_device = None

    def _load_model(
        self,
        weights_path: Path,
        metadata_path: Path,
        device_preference: str = "auto",
    ) -> tuple[torch.nn.Module, dict[str, Any], Any, torch.device]:
        if not weights_path.is_file():
            raise FileNotFoundError(f"Model weights file not found: {weights_path.name}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Model metadata file not found: {metadata_path.name}")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        device = get_torch_device(device_preference)
        cache_key = f"{weights_path.resolve()}::{weights_path.stat().st_mtime_ns}::{device}"

        with self._lock:
            if self._cached_key == cache_key and self._cached_model is not None:
                return self._cached_model, self._cached_metadata or metadata, self._cached_transform, self._cached_device or device

            model = build_model(
                architecture=metadata["architecture"],
                num_classes=int(metadata["num_classes"]),
                use_pretrained=False,
            )
            state_dict = torch.load(str(weights_path), map_location=device)
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()

            transform = build_inference_transform(
                image_size=int(metadata["image_size"]),
                norm_mean=list(metadata["norm_mean"]),
                norm_std=list(metadata["norm_std"]),
            )

            self._cached_key = cache_key
            self._cached_model = model
            self._cached_metadata = metadata
            self._cached_transform = transform
            self._cached_device = device
            return model, metadata, transform, device

    def predict(
        self,
        image: Image.Image,
        weights_path: Path,
        metadata_path: Path,
        device_preference: str = "auto",
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Run inference on a validated RGB PIL image and return class predictions."""
        start = time.perf_counter()
        model, metadata, transform, device = self._load_model(
            weights_path=weights_path,
            metadata_path=metadata_path,
            device_preference=device_preference,
        )

        class_names: list[str] = list(metadata["class_names"])
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probabilities = F.softmax(logits, dim=1).squeeze(0)

        k = max(1, min(int(top_k), len(class_names)))
        top_probs, top_indices = torch.topk(probabilities, k=k)

        predictions = [
            {
                "class_name": class_names[int(idx.item())],
                "confidence": round(float(prob.item()) * 100.0, 2),
                "probability": round(float(prob.item()), 6),
            }
            for prob, idx in zip(top_probs, top_indices)
        ]

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "predicted_class": predictions[0]["class_name"],
            "confidence": predictions[0]["confidence"],
            "top_predictions": predictions,
            "processing_time_ms": elapsed_ms,
            "device": str(device),
            "model_name": metadata.get("name"),
            "architecture": metadata.get("architecture"),
            "image_size": metadata.get("image_size"),
        }


classifier_service = ImageClassifier()
