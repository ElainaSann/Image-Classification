"""Model evaluation helpers for validation loss, accuracy, and confusion metrics."""
from __future__ import annotations

import threading
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    stop_event: threading.Event | None = None,
) -> tuple[float, float, int]:
    """Evaluate a PyTorch model on a DataLoader.

    Returns (average_loss, accuracy_percent, total_samples).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            if stop_event is not None and stop_event.is_set():
                break
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            _, predicted = torch.max(outputs, dim=1)
            correct += (predicted == labels).sum().item()
            total += batch_size

    if total == 0:
        return 0.0, 0.0, 0
    avg_loss = running_loss / total
    accuracy = (correct / total) * 100.0
    return avg_loss, accuracy, total


def compute_detailed_metrics(
    model: nn.Module,
    dataloader: DataLoader,
    class_names: list[str],
    device: torch.device,
) -> dict[str, Any]:
    """Compute per-class accuracy and confusion matrix for a trained model."""
    num_classes = len(class_names)
    confusion = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    per_class_correct = [0] * num_classes
    per_class_total = [0] * num_classes

    model.eval()
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, dim=1)

            for true_label, pred_label in zip(labels.cpu().tolist(), preds.cpu().tolist()):
                confusion[true_label][pred_label] += 1
                per_class_total[true_label] += 1
                if true_label == pred_label:
                    per_class_correct[true_label] += 1

    per_class = []
    for idx, name in enumerate(class_names):
        total = per_class_total[idx]
        acc = (per_class_correct[idx] / total * 100.0) if total > 0 else 0.0
        per_class.append({"class_name": name, "correct": per_class_correct[idx], "total": total, "accuracy": round(acc, 2)})

    return {
        "class_names": class_names,
        "per_class": per_class,
        "confusion_matrix": confusion,
    }
