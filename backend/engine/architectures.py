"""PyTorch model architectures for image classification."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from backend.config import (
    CUSTOM_CNN_MEAN,
    CUSTOM_CNN_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUPPORTED_ARCHITECTURES,
)


class CustomCNN(nn.Module):
    """Compact convolutional neural network designed to train from scratch on CPU or GPU."""

    def __init__(self, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def get_normalization_params(architecture: str) -> tuple[list[float], list[float]]:
    """Return channel normalization mean and std for a given architecture."""
    if architecture == "custom_cnn":
        return list(CUSTOM_CNN_MEAN), list(CUSTOM_CNN_STD)
    return list(IMAGENET_MEAN), list(IMAGENET_STD)


def build_model(
    architecture: str,
    num_classes: int,
    use_pretrained: bool = True,
) -> nn.Module:
    """Build a classification model dynamically sized for num_classes."""
    arch = architecture.lower()
    if arch not in SUPPORTED_ARCHITECTURES:
        supported = ", ".join(sorted(SUPPORTED_ARCHITECTURES))
        raise ValueError(f"Unsupported architecture '{architecture}'. Choose from: {supported}.")
    if num_classes < 2:
        raise ValueError("At least 2 classes are required for image classification.")

    if arch == "custom_cnn":
        return CustomCNN(num_classes=num_classes)

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if use_pretrained else None
        try:
            model = models.resnet18(weights=weights)
        except Exception:
            # Graceful fallback if offline and weights are not cached locally
            model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if use_pretrained else None
        try:
            model = models.mobilenet_v3_small(weights=weights)
        except Exception:
            model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unhandled architecture: {architecture}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
