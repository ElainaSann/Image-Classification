"""Real PyTorch training engine with checkpointing, early stopping, and safe cancellation."""
from __future__ import annotations

import copy
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.optim as optim

from backend.config import CHECKPOINTS_DIR, MODELS_DIR, SUPPORTED_OPTIMIZERS
from backend.database import utc_now_iso
from backend.engine.architectures import build_model
from backend.engine.dataset_loader import prepare_dataloaders
from backend.engine.evaluator import evaluate_model
from backend.utils.image_utils import slugify_name
from backend.utils.system_info import get_torch_device


@dataclass
class TrainingJobConfig:
    dataset_name: str
    dataset_dir: Path
    model_name: str
    architecture: str = "mobilenet_v3_small"
    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 0.001
    train_split: float = 0.8
    image_size: int = 224
    optimizer: str = "adam"
    early_stopping: bool = True
    early_stopping_patience: int = 4
    use_pretrained: bool = True
    device_preference: str = "auto"
    seed: int = 42


ProgressCallback = Callable[[dict[str, Any]], None]


class ImageClassificationTrainer:
    """Executes end-to-end PyTorch image classification training."""

    def __init__(
        self,
        config: TrainingJobConfig,
        stop_event: threading.Event,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.config = config
        self.stop_event = stop_event
        self.progress_callback = progress_callback

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.progress_callback is not None:
            self.progress_callback(payload)

    def run(self) -> dict[str, Any]:
        """Run training and return final metrics, history, and saved artifact paths."""
        start_time = time.time()
        torch.manual_seed(int(self.config.seed))

        device = get_torch_device(self.config.device_preference)
        use_cuda = device.type == "cuda"

        self._emit(
            {
                "type": "status",
                "status": "preparing",
                "message": f"Loading dataset '{self.config.dataset_name}' on {device.type.upper()}...",
                "device": str(device),
            }
        )

        loaders = prepare_dataloaders(
            dataset_dir=self.config.dataset_dir,
            architecture=self.config.architecture,
            image_size=self.config.image_size,
            batch_size=self.config.batch_size,
            train_split=self.config.train_split,
            seed=self.config.seed,
            use_cuda=use_cuda,
        )

        model = build_model(
            architecture=self.config.architecture,
            num_classes=loaders.num_classes,
            use_pretrained=self.config.use_pretrained,
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        opt_name = self.config.optimizer.lower()
        if opt_name not in SUPPORTED_OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer '{self.config.optimizer}'. Choose 'adam' or 'sgd'.")

        if opt_name == "adam":
            optimizer: optim.Optimizer = optim.Adam(model.parameters(), lr=float(self.config.learning_rate))
        else:
            optimizer = optim.SGD(
                model.parameters(),
                lr=float(self.config.learning_rate),
                momentum=0.9,
                weight_decay=1e-4,
            )

        best_val_acc = -1.0
        best_val_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improve = 0
        history: list[dict[str, Any]] = []
        stopped_early = False
        cancelled = False

        timestamp = int(time.time())
        base_slug = f"{slugify_name(self.config.model_name, 'model')}-{timestamp}"
        checkpoint_path = CHECKPOINTS_DIR / f"{base_slug}_best.pt"
        CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        total_epochs = max(1, int(self.config.epochs))

        self._emit(
            {
                "type": "status",
                "status": "running",
                "message": (
                    f"Training {self.config.architecture} on {loaders.train_count} train / "
                    f"{loaders.val_count} val images ({loaders.num_classes} classes)."
                ),
                "total_epochs": total_epochs,
                "class_names": loaders.class_names,
                "device": str(device),
            }
        )

        for epoch in range(1, total_epochs + 1):
            if self.stop_event.is_set():
                cancelled = True
                break

            model.train()
            running_loss = 0.0
            correct = 0
            seen = 0

            for images, labels in loaders.train_loader:
                if self.stop_event.is_set():
                    cancelled = True
                    break

                images = images.to(device, non_blocking=use_cuda)
                labels = labels.to(device, non_blocking=use_cuda)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                batch_len = labels.size(0)
                running_loss += loss.item() * batch_len
                _, preds = torch.max(outputs, dim=1)
                correct += (preds == labels).sum().item()
                seen += batch_len

            if cancelled:
                break

            train_loss = (running_loss / seen) if seen > 0 else 0.0
            train_acc = (correct / seen * 100.0) if seen > 0 else 0.0

            val_loss, val_acc, _ = evaluate_model(
                model=model,
                dataloader=loaders.val_loader,
                criterion=criterion,
                device=device,
                stop_event=self.stop_event,
            )

            if self.stop_event.is_set():
                cancelled = True
                break

            elapsed = round(time.time() - start_time, 2)
            epoch_record = {
                "epoch": epoch,
                "total_epochs": total_epochs,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "train_accuracy": round(train_acc, 2),
                "val_accuracy": round(val_acc, 2),
                "elapsed_seconds": elapsed,
            }
            history.append(epoch_record)

            # Checkpoint best model based on validation accuracy (tie-break by lower val loss)
            improved = (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss)
            if improved:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                torch.save(best_state, str(checkpoint_path))
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1

            self._emit(
                {
                    "type": "epoch",
                    "status": "running",
                    **epoch_record,
                    "best_val_accuracy": round(best_val_acc, 2),
                    "progress_percent": round((epoch / total_epochs) * 100.0, 1),
                }
            )

            if (
                self.config.early_stopping
                and epochs_without_improve >= max(1, int(self.config.early_stopping_patience))
            ):
                stopped_early = True
                break

        duration = round(time.time() - start_time, 2)
        completed_epochs = len(history)

        if completed_epochs == 0:
            if checkpoint_path.exists():
                checkpoint_path.unlink(missing_ok=True)
            return {
                "status": "stopped" if cancelled else "failed",
                "completed_epochs": 0,
                "duration_seconds": duration,
                "history": [],
                "model_saved": False,
                "error_message": "Training stopped before the first epoch completed." if cancelled else "No epochs ran.",
            }

        # Save final best weights & metadata
        weights_path = MODELS_DIR / f"{base_slug}.pth"
        metadata_path = MODELS_DIR / f"{base_slug}.json"
        torch.save(best_state, str(weights_path))
        file_size_bytes = weights_path.stat().st_size

        train_config_dict = {
            "architecture": self.config.architecture,
            "epochs": total_epochs,
            "completed_epochs": completed_epochs,
            "batch_size": self.config.batch_size,
            "learning_rate": self.config.learning_rate,
            "train_split": self.config.train_split,
            "image_size": self.config.image_size,
            "optimizer": opt_name,
            "loss_function": "CrossEntropyLoss",
            "early_stopping": self.config.early_stopping,
            "early_stopping_patience": self.config.early_stopping_patience,
            "use_pretrained": self.config.use_pretrained,
            "seed": self.config.seed,
            "device": str(device),
            "stopped_early": stopped_early,
        }

        metadata = {
            "name": self.config.model_name,
            "slug": base_slug,
            "architecture": self.config.architecture,
            "dataset_name": self.config.dataset_name,
            "num_classes": loaders.num_classes,
            "class_names": loaders.class_names,
            "image_size": self.config.image_size,
            "norm_mean": loaders.norm_mean,
            "norm_std": loaders.norm_std,
            "val_accuracy": round(best_val_acc, 2),
            "val_loss": round(best_val_loss, 5),
            "train_config": train_config_dict,
            "weights_file": weights_path.name,
            "created_at": utc_now_iso(),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        final_epoch = history[-1]
        final_status = "stopped" if cancelled else "completed"

        return {
            "status": final_status,
            "stopped_early": stopped_early,
            "completed_epochs": completed_epochs,
            "final_train_loss": final_epoch["train_loss"],
            "final_val_loss": final_epoch["val_loss"],
            "final_train_accuracy": final_epoch["train_accuracy"],
            "final_val_accuracy": final_epoch["val_accuracy"],
            "best_val_accuracy": round(best_val_acc, 2),
            "best_val_loss": round(best_val_loss, 5),
            "duration_seconds": duration,
            "history": history,
            "model_saved": True,
            "slug": base_slug,
            "class_names": loaders.class_names,
            "num_classes": loaders.num_classes,
            "norm_mean": loaders.norm_mean,
            "norm_std": loaders.norm_std,
            "train_config": train_config_dict,
            "weights_path": str(weights_path),
            "metadata_path": str(metadata_path),
            "file_size_bytes": file_size_bytes,
            "checkpoint_path": str(checkpoint_path),
        }
